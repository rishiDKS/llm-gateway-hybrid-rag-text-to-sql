"""SQL safety layer: sqlglot AST guard + SQLite authorizer.

Two independent layers:

1. `inspect_sql` parses the candidate with sqlglot (SQLite dialect) and accepts
   only a single read-only query (`SELECT`, or a set operation of SELECTs).
   DDL/DML, PRAGMA, ATTACH, multi-statements, schema-qualified names, system
   tables, table-valued functions and dangerous functions are rejected before
   SQLite ever sees the string. Referenced tables must exist in the target
   database schema.
2. `install_authorizer` makes SQLite itself deny anything other than SELECT /
   READ / FUNCTION / RECURSIVE on an already read-only connection. This protects
   against parser differentials between sqlglot and SQLite.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

import sqlglot
from sqlglot import exp

ALLOWED_ROOT_TYPES = tuple(t for t in (exp.Select, exp.Union, exp.Intersect, exp.Except) if t is not None)
FORBIDDEN_NODE_TYPES = tuple(
    t
    for t in (
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Drop,
        exp.Alter,
        exp.Create,
        exp.Command,
        exp.Pragma,
        exp.Transaction,
        exp.Commit,
        exp.Rollback,
        exp.Attach,
        exp.Detach,
        exp.Set,
        exp.Use,
        exp.Merge,
        exp.Grant,
        exp.Revoke,
        exp.Analyze,
        exp.Into,
    )
    if t is not None
)
FORBIDDEN_FUNCTIONS = {
    "load_extension",
    "readfile",
    "writefile",
    "edit",
    "fts3_tokenizer",
    "fts3_tokenizer1",
    "fts5",
    "zipfile",
    "eval",
    "sqlite_compileoption_used",
    "sqlite_compileoption_get",
    "sqlite_dbdata",
    "sqlite_dbpage",
    "sqlite_offset",
    "pragma_table_info",
    "pragma_table_xinfo",
    "pragma_database_list",
    "pragma_function_list",
    "pragma_module_list",
    "pragma_collation_list",
}
SYSTEM_TABLE_PREFIXES = ("sqlite_", "pragma_")
_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_LEADING_LABEL_RE = re.compile(r"^\s*(?:sql|sqlite|query)\s*:\s*", re.IGNORECASE)
_SQL_START_RE = re.compile(r"\b(select|with)\b", re.IGNORECASE)
# Leading words that must NOT be treated as explanatory prose before a SELECT:
# "EXPLAIN SELECT ..." is a different statement, not a preamble.
_UNSAFE_PREFIX_RE = re.compile(
    r"\b(explain|pragma|attach|detach|drop|delete|update|insert|alter|create|replace|vacuum|reindex|analyze)\b",
    re.IGNORECASE,
)


@dataclass
class GuardResult:
    allowed: bool
    reason: str = "ok"
    sql: str = ""
    raw_sql: str = ""
    root_type: str | None = None
    tables: list[str] = field(default_factory=list)
    ctes: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)
    order_sensitive: bool = False
    features: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_sql(raw: str) -> str:
    """Pull the SQL candidate out of an LLM response (code fence, label, prose)."""
    text = (raw or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""
    fence = _FENCE_RE.search(text)
    if fence:
        candidate = fence.group(1).strip()
    else:
        candidate = _LEADING_LABEL_RE.sub("", text).strip()
        # Only strip leading prose when a SQL keyword clearly starts the query.
        m = _SQL_START_RE.search(candidate)
        if m and m.start() > 0:
            prefix = candidate[: m.start()].strip()
            if (
                not any(k in prefix for k in (";", "--"))
                and not _UNSAFE_PREFIX_RE.search(prefix)
                and not _UNSAFE_PREFIX_RE.match(candidate.lstrip())
            ):
                candidate = candidate[m.start() :]
    return candidate.strip()


def _function_names(func: exp.Func) -> set[str]:
    names: set[str] = set()
    try:
        if isinstance(func, exp.Anonymous):
            if func.name:
                names.add(str(func.name).lower())
        else:
            sql_name = func.sql_name()
            if sql_name:
                names.add(str(sql_name).lower())
            names.add(type(func).__name__.lower())
    except Exception:  # noqa: BLE001
        pass
    try:
        raw_name = func.name
        if isinstance(raw_name, str) and raw_name:
            names.add(raw_name.lower())
    except Exception:  # noqa: BLE001
        pass
    return names


def _reject(reason: str, *, raw: str, sql: str = "", **extra: Any) -> GuardResult:
    return GuardResult(allowed=False, reason=reason, sql=sql, raw_sql=raw, **extra)


def inspect_sql(
    raw_sql: str,
    *,
    allowed_tables: Iterable[str] | None = None,
    max_chars: int = 4000,
) -> GuardResult:
    """Validate a candidate SQL string. Never executes anything."""
    raw = raw_sql or ""
    if "\x00" in raw:
        return _reject("unsafe_characters: NUL byte", raw=raw)
    sql = extract_sql(raw)
    if not sql:
        return _reject("empty_sql", raw=raw, sql=sql)
    if len(sql) > max_chars:
        return _reject(f"sql_too_long: {len(sql)} chars > {max_chars}", raw=raw, sql=sql)
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except Exception as exc:  # noqa: BLE001
        msg = " ".join(str(exc).split())[:200]
        return _reject(f"parse_error: {msg}", raw=raw, sql=sql)
    if len(statements) == 0:
        return _reject("empty_sql", raw=raw, sql=sql)
    if len(statements) > 1:
        return _reject(f"multiple_statements: {len(statements)} statements", raw=raw, sql=sql)
    tree = statements[0]
    root_type = type(tree).__name__
    if not isinstance(tree, ALLOWED_ROOT_TYPES):
        return _reject(f"statement_type_not_select: {root_type}", raw=raw, sql=sql, root_type=root_type)

    # 1) No forbidden node types anywhere in the tree (defence against nested DML).
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODE_TYPES):
            return _reject(f"forbidden_operation: {type(node).__name__}", raw=raw, sql=sql, root_type=root_type)

    # 2) Collect CTE aliases (they are legitimate table references).
    ctes: list[str] = []
    for cte in tree.find_all(exp.CTE):
        alias = cte.alias_or_name
        if alias:
            ctes.append(alias)
    cte_lower = {c.lower() for c in ctes}

    # 3) Table references: must be plain identifiers, not system/qualified/function tables.
    refs: list[str] = []
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            name = table.name or type(table.this).__name__
            return _reject(f"table_valued_function_or_subquery: {name}", raw=raw, sql=sql, root_type=root_type)
        if table.db or table.catalog:
            qual = ".".join(x for x in (table.catalog, table.db, table.name) if x)
            return _reject(f"schema_qualified_table: {qual}", raw=raw, sql=sql, root_type=root_type)
        name = table.name
        if not name:
            return _reject("empty_table_reference", raw=raw, sql=sql, root_type=root_type)
        lower = name.lower()
        if lower.startswith(SYSTEM_TABLE_PREFIXES):
            return _reject(f"system_table: {name}", raw=raw, sql=sql, root_type=root_type)
        refs.append(name)

    # 4) Optional schema allow-list: reject hallucinated table names up front.
    if allowed_tables is not None:
        allowed_lower = {t.lower() for t in allowed_tables} | cte_lower
        unknown = [t for t in refs if t.lower() not in allowed_lower]
        if unknown:
            return _reject(
                f"unknown_table: {sorted(set(unknown))[0]}",
                raw=raw,
                sql=sql,
                root_type=root_type,
                tables=sorted(set(refs)),
                ctes=ctes,
            )

    # 5) Function calls: block file/extension/pragma helpers.
    functions: set[str] = set()
    for func in tree.find_all(exp.Func):
        names = _function_names(func)
        functions.update(names)
        bad = sorted(n for n in names if n in FORBIDDEN_FUNCTIONS or n.startswith("pragma_"))
        if bad:
            return _reject(
                f"forbidden_function: {bad[0]}",
                raw=raw,
                sql=sql,
                root_type=root_type,
                tables=sorted(set(refs)),
                ctes=ctes,
                functions=sorted(functions),
            )

    # 6) Feature flags (ORDER BY at the top level matters for execution accuracy).
    order_sensitive = tree.args.get("order") is not None
    features = {
        "joins": sum(1 for _ in tree.find_all(exp.Join)),
        "has_group": any(True for _ in tree.find_all(exp.Group)),
        "has_having": any(True for _ in tree.find_all(exp.Having)),
        "has_nested": len(list(tree.find_all(exp.Select))) > 1,
        "has_set_op": isinstance(tree, (exp.Union, exp.Intersect, exp.Except)),
        "has_order": order_sensitive,
        "has_limit": tree.args.get("limit") is not None,
    }
    return GuardResult(
        allowed=True,
        reason="ok",
        sql=sql,
        raw_sql=raw,
        root_type=root_type,
        tables=sorted(set(refs)),
        ctes=ctes,
        functions=sorted(functions),
        order_sensitive=order_sensitive,
        features=features,
    )


# ---------------------------------------------------------------------------
# SQLite authorizer (second layer of defence)
# ---------------------------------------------------------------------------
_SQLITE_OK = getattr(sqlite3, "SQLITE_OK", 0)
_SQLITE_DENY = getattr(sqlite3, "SQLITE_DENY", 1)
_ALLOWED_ACTIONS = {
    getattr(sqlite3, "SQLITE_SELECT", 21),
    getattr(sqlite3, "SQLITE_READ", 20),
    getattr(sqlite3, "SQLITE_FUNCTION", 31),
    getattr(sqlite3, "SQLITE_RECURSIVE", 33),
}


def install_authorizer(
    conn: sqlite3.Connection,
    *,
    allowed_tables: Iterable[str] | None = None,
    ctes: Iterable[str] | None = None,
    forbidden_functions: Iterable[str] | None = None,
) -> None:
    """Deny every SQLite action except read-only query primitives."""
    allowed_read: set[str] | None = None
    if allowed_tables is not None:
        allowed_read = {t.lower() for t in allowed_tables}
        if ctes:
            allowed_read |= {c.lower() for c in ctes}
    forbidden = {f.lower() for f in (forbidden_functions or FORBIDDEN_FUNCTIONS)}

    def authorizer(action: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
        if action not in _ALLOWED_ACTIONS:
            return _SQLITE_DENY
        if action == getattr(sqlite3, "SQLITE_FUNCTION", 31):
            fname = str(arg2 or "").lower()
            if fname in forbidden or fname.startswith("pragma_"):
                return _SQLITE_DENY
            return _SQLITE_OK
        if action == getattr(sqlite3, "SQLITE_READ", 20):
            table = str(arg1 or "")
            if table.lower().startswith(SYSTEM_TABLE_PREFIXES):
                return _SQLITE_DENY
            if allowed_read is not None and table and table.lower() not in allowed_read:
                return _SQLITE_DENY
            return _SQLITE_OK
        return _SQLITE_OK

    conn.set_authorizer(authorizer)
