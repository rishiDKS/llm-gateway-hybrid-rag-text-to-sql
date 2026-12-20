"""Read-only SQLite execution with row caps and timeouts, plus result comparison."""

from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .safety import GuardResult, inspect_sql, install_authorizer
from .spider import SpiderCatalog


@dataclass
class ExecResult:
    ok: bool
    executed: bool
    blocked: bool
    timed_out: bool
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    latency_ms: float = 0.0
    reason: str = "ok"
    error: str | None = None
    sql: str = ""
    raw_sql: str = ""
    guard: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_rows: bool = True) -> dict[str, Any]:
        data = asdict(self)
        if not include_rows:
            data.pop("rows", None)
        return data


def _json_safe(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "0x" + bytes(value).hex()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return str(value)
    return value


class QueryExecutor:
    """Execute validated SELECT queries against one Spider database, read-only."""

    def __init__(
        self,
        catalog: SpiderCatalog,
        db_id: str,
        *,
        max_rows: int = 500,
        timeout_s: float = 3.0,
        max_sql_chars: int = 4000,
    ) -> None:
        self.catalog = catalog
        self.db_id = catalog.validate_db_id(db_id)
        self.max_rows = max_rows
        self.timeout_s = timeout_s
        self.max_sql_chars = max_sql_chars
        self.allowed_tables = catalog.tables(self.db_id)
        self.db_path = catalog.db_path(self.db_id)

    # -- guard only ---------------------------------------------------------
    def check(self, raw_sql: str) -> GuardResult:
        return inspect_sql(raw_sql, allowed_tables=self.allowed_tables, max_chars=self.max_sql_chars)

    # -- connection ---------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        uri = self.db_path.resolve().as_uri() + "?mode=ro&immutable=1"
        con = sqlite3.connect(uri, uri=True, timeout=1.0)
        con.execute("PRAGMA query_only = ON")
        return con

    # -- execution ----------------------------------------------------------
    def execute(
        self,
        raw_sql: str,
        *,
        max_rows: int | None = None,
        timeout_s: float | None = None,
        enforce_guard: bool = True,
    ) -> ExecResult:
        """Validate and run one query.

        enforce_guard=False exists only for white-box tests of the SQLite
        read-only layer; application code must keep the default True.
        """
        started = time.perf_counter()
        limit = self.max_rows if max_rows is None else max_rows
        budget = self.timeout_s if timeout_s is None else timeout_s
        if enforce_guard:
            guard = self.check(raw_sql)
        else:
            # Still collect metadata for reporting, but do not act on the verdict.
            guard = inspect_sql(raw_sql, allowed_tables=None, max_chars=self.max_sql_chars)
        guard_dict = guard.to_dict()
        if enforce_guard and not guard.allowed:
            return ExecResult(
                ok=False,
                executed=False,
                blocked=True,
                timed_out=False,
                reason=f"blocked: {guard.reason}",
                error=f"Blocked by safety layer: {guard.reason}",
                sql=guard.sql,
                raw_sql=raw_sql,
                guard=guard_dict,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
        sql_to_run = guard.sql or (raw_sql or "").strip()
        con: sqlite3.Connection | None = None
        try:
            con = self._connect()
            install_authorizer(con, allowed_tables=self.allowed_tables, ctes=guard.ctes)
            deadline = time.perf_counter() + max(0.001, budget)

            def _progress() -> int:
                return 1 if time.perf_counter() > deadline else 0

            con.set_progress_handler(_progress, 1000)
            cur = con.execute(sql_to_run)
            columns = [str(d[0]) for d in (cur.description or [])]
            fetched = cur.fetchmany(limit + 1)
            truncated = len(fetched) > limit
            rows = [[_json_safe(v) for v in row] for row in fetched[:limit]]
            return ExecResult(
                ok=True,
                executed=True,
                blocked=False,
                timed_out=False,
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=truncated,
                reason="ok",
                sql=sql_to_run,
                raw_sql=raw_sql,
                guard=guard_dict,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
        except sqlite3.Error as exc:
            elapsed = time.perf_counter() - started
            msg = str(exc)
            timed_out = "interrupted" in msg.lower()
            return ExecResult(
                ok=False,
                executed=True,
                blocked=False,
                timed_out=timed_out,
                reason="timeout" if timed_out else "sqlite_error",
                error=f"Query timed out after {budget:.2f}s" if timed_out else msg[:400],
                sql=sql_to_run,
                raw_sql=raw_sql,
                guard=guard_dict,
                latency_ms=round(elapsed * 1000.0, 3),
            )
        except Exception as exc:  # noqa: BLE001
            return ExecResult(
                ok=False,
                executed=False,
                blocked=False,
                timed_out=False,
                reason="executor_error",
                error=f"{type(exc).__name__}: {exc}"[:400],
                sql=sql_to_run,
                raw_sql=raw_sql,
                guard=guard_dict,
                latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
        finally:
            if con is not None:
                try:
                    con.close()
                except Exception:  # noqa: BLE001
                    pass


# ---------------------------------------------------------------------------
# Result comparison (execution accuracy)
# ---------------------------------------------------------------------------
def _norm_cell(value: Any, ndigits: int = 6) -> tuple[str, Any]:
    if value is None:
        return ("null", "")
    if isinstance(value, bool):
        return ("num", round(float(int(value)), ndigits))
    if isinstance(value, (int, float)):
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return ("special", str(f))
        return ("num", round(f, ndigits))
    if isinstance(value, (bytes, bytearray, memoryview)):
        return ("bytes", bytes(value).hex())
    return ("str", str(value).strip())


def _norm_rows(rows: list[list[Any]], ndigits: int = 6) -> list[tuple[tuple[str, Any], ...]]:
    return [tuple(_norm_cell(v, ndigits) for v in row) for row in rows]


def compare_exec_results(
    gold: ExecResult,
    pred: ExecResult,
    *,
    ordered: bool | None = None,
    ndigits: int = 6,
) -> dict[str, Any]:
    """Compare predicted rows to gold rows using Spider's execution-accuracy rule.

    Order matters only when the gold query has a top-level ORDER BY (or when the
    caller explicitly says so). Floats compare rounded to `ndigits` decimals.
    """
    if ordered is None:
        ordered = bool((gold.guard or {}).get("order_sensitive"))
    base = {"ordered": bool(ordered), "match": False, "diff_kind": "unknown"}
    if not gold.ok:
        base.update({"diff_kind": "gold_error", "error": gold.error or gold.reason})
        return base
    if not pred.executed and pred.blocked:
        base.update({"diff_kind": "blocked", "error": pred.error})
        return base
    if not pred.ok:
        base.update({"diff_kind": "timeout" if pred.timed_out else "execution_error", "error": pred.error})
        return base
    base["gold_rows"] = gold.row_count
    base["pred_rows"] = pred.row_count
    if len(gold.columns) != len(pred.columns):
        base.update(
            {
                "diff_kind": "column_count_mismatch",
                "gold_columns": gold.columns,
                "pred_columns": pred.columns,
            }
        )
        return base
    if pred.row_count == 0 and gold.row_count > 0:
        base.update({"diff_kind": "empty_result"})
        return base
    if gold.row_count != pred.row_count:
        base.update({"diff_kind": "row_count_mismatch"})
        return base
    g = _norm_rows(gold.rows, ndigits)
    p = _norm_rows(pred.rows, ndigits)
    if ordered:
        match = g == p
        base["match"] = match
        if match:
            base["diff_kind"] = "ok"
        elif sorted(g) == sorted(p):
            base["diff_kind"] = "order_mismatch"
        else:
            base["diff_kind"] = "value_mismatch"
    else:
        match = sorted(g) == sorted(p)
        base["match"] = match
        base["diff_kind"] = "ok" if match else "value_mismatch"
    return base
