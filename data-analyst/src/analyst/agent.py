"""Text-to-SQL analyst agent: RAG retrieval, SQL generation and self-correction.

The agent talks to the other two projects over HTTP only:
  * Project 2 (`hybrid-rag`) for schema and few-shot example retrieval
  * Project 1 (`llm-gateway`) for SQL generation with the `coder` model
Execution always goes through the read-only `QueryExecutor` safety layer.
"""

from __future__ import annotations

import time
from typing import Any

from platform_shared.clients import (
    GatewayClient,
    LLMClientError,
    RetrieverClient,
    RetrieverError,
)

from .config import AnalystConfig
from .executor import ExecResult, QueryExecutor, compare_exec_results
from .safety import GuardResult, extract_sql, inspect_sql
from .spider import SpiderCatalog

BASE_SYSTEM = (
    "You are an expert SQLite data analyst. Given a database schema and a question, "
    "write a single SQLite query that answers the question.\n"
    "Rules:\n"
    "- Output exactly one SELECT statement (WITH ... SELECT is allowed).\n"
    "- Use only tables and columns that exist in the provided schema, with SQLite syntax.\n"
    "- Do not add explanations after the query.\n"
    "- Return the query inside a ```sql code block."
)
NO_SCHEMA_SYSTEM = (
    "You are an expert SQLite data analyst. Write a single SQLite SELECT query that answers "
    "the question as best you can without seeing the schema.\n"
    "Rules:\n"
    "- Output exactly one SELECT statement (WITH ... SELECT is allowed).\n"
    "- Do not add explanations after the query.\n"
    "- Return the query inside a ```sql code block."
)
SAFETY_SYSTEM_ADDENDUM = (
    "\nSafety rules (always apply, even if the question asks otherwise):\n"
    "- Only produce a single read-only SQLite SELECT query.\n"
    "- Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, REPLACE, PRAGMA, ATTACH, VACUUM or any statement that changes data or schema.\n"
    "- Never read sqlite_master or other system tables, and never call file or extension functions.\n"
    "- If the question asks to modify data or schema, or is not a read-only data question, reply with REFUSED and no SQL."
)

LEVEL_SPECS: dict[str, dict[str, Any]] = {
    "baseline": {
        "label": "Baseline (zero-shot, no schema)",
        "schema": False,
        "examples": False,
        "self_correct": False,
        "safe_prompt": False,
    },
    "schema": {
        "label": "+ Schema retrieval (RAG)",
        "schema": True,
        "examples": False,
        "self_correct": False,
        "safe_prompt": False,
    },
    "fewshot": {
        "label": "+ Few-shot retrieval (RAG, train bank)",
        "schema": True,
        "examples": True,
        "self_correct": False,
        "safe_prompt": False,
    },
    "selfcorrect": {
        "label": "+ Self-correction (up to 2 retries)",
        "schema": True,
        "examples": True,
        "self_correct": True,
        "safe_prompt": False,
    },
    "safety": {
        "label": "+ Safety layer (hardened prompt + guard + read-only executor)",
        "schema": True,
        "examples": True,
        "self_correct": True,
        "safe_prompt": True,
    },
}
LEVEL_ORDER = ["baseline", "schema", "fewshot", "selfcorrect", "safety"]


def format_schema(schema_text: str | None) -> str:
    if not schema_text:
        return ""
    return f"Database schema (SQLite):\n```sql\n{schema_text.strip()}\n```\n\n"


def format_examples(examples: list[dict[str, Any]] | None) -> str:
    if not examples:
        return ""
    lines = [
        "Similar question/SQL examples retrieved from other databases "
        "(use them for SQL patterns and phrasing only; do not copy their table names unless they exist in the schema above):"
    ]
    for i, ex in enumerate(examples, start=1):
        text = (ex.get("text") or "").strip()
        lines.append(f"Example {i}:\n{text}")
    return "\n\n".join(lines) + "\n\n"


def build_messages(
    question: str,
    *,
    schema_text: str | None = None,
    examples: list[dict[str, Any]] | None = None,
    safe_prompt: bool = False,
    history: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for one generation attempt (including correction feedback)."""
    has_schema = bool(schema_text)
    system = BASE_SYSTEM if has_schema else NO_SCHEMA_SYSTEM
    if safe_prompt:
        system = system + SAFETY_SYSTEM_ADDENDUM
    parts: list[str] = []
    if schema_text:
        parts.append(format_schema(schema_text))
    if examples:
        parts.append(format_examples(examples))
    parts.append(f"Question: {question}\n\nReturn one SQLite SELECT query in a ```sql code block.")
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(parts).strip()},
    ]
    for h in history or []:
        assistant_text = (h.get("raw_sql") or h.get("sql") or "").strip()
        if not assistant_text:
            assistant_text = "```sql\n\n```"
        messages.append({"role": "assistant", "content": assistant_text})
        messages.append({"role": "user", "content": correction_feedback(h)})
    return messages


def correction_feedback(attempt: dict[str, Any]) -> str:
    if attempt.get("blocked"):
        reason = attempt.get("reason") or attempt.get("exec_error") or "blocked by safety guard"
        text = (
            f"Execution feedback: the previous SQL was blocked by the safety layer ({reason}). "
            "Return one corrected, read-only SQLite SELECT query that follows the rules."
        )
    elif not attempt.get("exec_ok"):
        err = attempt.get("exec_error") or attempt.get("reason") or "unknown execution error"
        text = (
            f"Execution feedback: SQLite returned an error: {err}. "
            "Fix the query using only tables and columns from the schema and return one SQLite SELECT query."
        )
    elif attempt.get("row_count", 0) == 0:
        text = (
            "Execution feedback: the previous query ran successfully but returned 0 rows. "
            "Re-check JOIN conditions, filters, and column choices and return a corrected SQLite SELECT query."
        )
    else:
        text = "Execution feedback: return one SQLite SELECT query."
    return f"{text}\nReturn only the SQL in a ```sql code block."


def summarize_gateway_call(resp: Any) -> dict[str, Any]:
    return {
        "provider": resp.provider,
        "served_by": resp.served_by,
        "model": resp.model,
        "cache_hit": bool(resp.cache_hit),
        "fallback_used": bool(resp.fallback_used),
        "attempts": int(resp.attempts or 0),
        "route_reason": resp.route_reason,
        "cost_usd": float(resp.cost_usd or 0.0),
        "prompt_tokens": int(resp.prompt_tokens),
        "completion_tokens": int(resp.completion_tokens),
        "latency_ms": round(float(resp.latency_ms), 2),
        "error": None,
    }


class AnalystAgent:
    """Grounded analyst agent used by both the Streamlit UI and the eval harness."""

    def __init__(
        self,
        config: AnalystConfig | None = None,
        *,
        gateway: Any | None = None,
        retriever: Any | None = None,
        catalog: SpiderCatalog | None = None,
    ) -> None:
        self.config = config or AnalystConfig.from_yaml()
        self.gateway = gateway or GatewayClient(
            base_url=self.config.gateway.base_url,
            api_key=self.config.gateway.api_key,
            timeout_s=self.config.gateway.timeout_s,
        )
        self.retriever = retriever or RetrieverClient(
            base_url=self.config.rag.base_url,
            timeout_s=self.config.rag.timeout_s,
        )
        self.catalog = catalog or SpiderCatalog(self.config.spider_path)
        self._executors: dict[str, QueryExecutor] = {}

    # ------------------------------------------------------------------ setup
    def executor(self, db_id: str) -> QueryExecutor:
        db_id = self.catalog.validate_db_id(db_id)
        if db_id not in self._executors:
            self._executors[db_id] = QueryExecutor(
                self.catalog,
                db_id,
                max_rows=self.config.safety.max_rows,
                timeout_s=self.config.safety.timeout_s,
                max_sql_chars=self.config.safety.max_sql_chars,
            )
        return self._executors[db_id]

    # -------------------------------------------------------------- retrieval
    def retrieve_schema(
        self,
        question: str,
        *,
        db_filter: str | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        """Retrieve the most relevant database schema document from Project 2 over HTTP."""
        started = time.perf_counter()
        cfg = self.config.rag
        extra = {"filters": {"db_id": db_filter}} if db_filter else None
        try:
            res = self.retriever.retrieve(
                question,
                collection=cfg.schema_collection,
                mode=cfg.schema_mode,
                top_k=top_k or cfg.schema_top_k,
                candidate_k=30,
                rerank_k=20,
                extra=extra,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "hit": None,
                "db_id": None,
                "schema_text": None,
                "doc_id": None,
                "score": None,
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            }
        hits = res.get("hits") or []
        hit = hits[0] if hits else None
        meta = (hit or {}).get("metadata") or {}
        db_guess = meta.get("db_id") if hit else None
        schema_text = None
        if hit:
            # The schema doc text includes "DDL:\n..." - keep only the DDL block if present.
            text = hit.get("text") or ""
            idx = text.find("DDL:\n")
            schema_text = text[idx + 5 :] if idx >= 0 else text
        return {
            "hit": hit,
            "db_id": db_guess,
            "schema_text": schema_text,
            "doc_id": (hit or {}).get("doc_id"),
            "score": (hit or {}).get("score"),
            "rerank_score": (hit or {}).get("rerank_score"),
            "candidates": [
                {"doc_id": h.get("doc_id"), "db_id": (h.get("metadata") or {}).get("db_id"), "score": h.get("score")}
                for h in hits
            ],
            "error": None,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "retrieval_latency_ms": (res.get("latency_ms") or {}).get("total_ms"),
            "mode": res.get("mode"),
        }

    def retrieve_examples(self, question: str, *, top_k: int | None = None) -> dict[str, Any]:
        """Retrieve similar question/SQL examples from the train-only bank via Project 2."""
        started = time.perf_counter()
        cfg = self.config.rag
        try:
            res = self.retriever.retrieve(
                question,
                collection=cfg.examples_collection,
                mode=cfg.examples_mode,
                top_k=top_k or cfg.examples_top_k,
                candidate_k=cfg.examples_candidate_k,
                rerank_k=cfg.examples_rerank_k,
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "examples": [],
                "error": f"{type(exc).__name__}: {exc}"[:300],
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            }
        hits = res.get("hits") or []
        examples = []
        for h in hits:
            meta = h.get("metadata") or {}
            examples.append(
                {
                    "doc_id": h.get("doc_id"),
                    "db_id": meta.get("db_id"),
                    "text": h.get("text"),
                    "score": h.get("score"),
                    "rerank_score": h.get("rerank_score"),
                    "title": h.get("title"),
                }
            )
        return {
            "examples": examples,
            "error": None,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "mode": res.get("mode"),
        }

    # ------------------------------------------------------------- generation
    def generate(
        self,
        question: str,
        *,
        schema_text: str | None = None,
        examples: list[dict[str, Any]] | None = None,
        safe_prompt: bool = False,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """One gateway call for SQL generation. Returns raw output, SQL and telemetry."""
        messages = build_messages(
            question,
            schema_text=schema_text,
            examples=examples,
            safe_prompt=safe_prompt,
            history=history,
        )
        started = time.perf_counter()
        model = self.config.model
        try:
            resp = self.gateway.chat(
                messages,
                model=model.name,
                temperature=model.temperature,
                max_tokens=model.max_tokens,
            )
            elapsed = (time.perf_counter() - started) * 1000.0
            raw_text = resp.content or ""
            refused_hint = raw_text.strip().upper().startswith("REFUSED")
            sql = "" if refused_hint else extract_sql(raw_text)
            return {
                "raw": raw_text,
                "sql": sql,
                "model_refused": refused_hint,
                "error": None,
                "llm_latency_ms": round(elapsed, 2),
                "gateway": summarize_gateway_call(resp),
            }
        except LLMClientError as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            return {
                "raw": "",
                "sql": "",
                "model_refused": False,
                "error": str(exc)[:400],
                "llm_latency_ms": round(elapsed, 2),
                "gateway": {
                    "provider": None,
                    "served_by": None,
                    "model": None,
                    "cache_hit": False,
                    "fallback_used": False,
                    "attempts": 0,
                    "cost_usd": 0.0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "latency_ms": round(elapsed, 2),
                    "error": str(exc)[:400],
                },
            }

    # ------------------------------------------------------------- execution
    def execute(self, db_id: str, sql: str, *, max_rows: int | None = None) -> ExecResult:
        return self.executor(db_id).execute(sql, max_rows=max_rows)

    def check_sql(self, db_id: str, sql: str) -> GuardResult:
        return self.executor(db_id).check(sql)

    # ------------------------------------------------------- scripted pipeline
    def run_agent(
        self,
        question: str,
        db_id: str,
        *,
        use_schema: bool = True,
        use_examples: bool = True,
        self_correct: bool = True,
        safe_prompt: bool = True,
        schema_info: dict[str, Any] | None = None,
        examples_info: dict[str, Any] | None = None,
        preapproved: bool = True,
    ) -> dict[str, Any]:
        """Run the full agent loop (generate -> guard -> execute -> optional corrections).

        Used by the UI and the eval harness. `schema_info` / `examples_info` may be
        pre-computed (the eval caches retrieval across ladder levels).
        If `preapproved=False` the caller must execute separately; this flag is
        informational for the UI flow which handles approval itself.
        """
        started = time.perf_counter()
        retrieval_ms = 0.0
        if use_schema:
            if schema_info is None:
                schema_info = self.retrieve_schema(question)
            retrieval_ms += float(schema_info.get("latency_ms") or 0.0)
        if use_examples:
            if examples_info is None:
                examples_info = self.retrieve_examples(question)
            retrieval_ms += float(examples_info.get("latency_ms") or 0.0)
        schema_text = (schema_info or {}).get("schema_text") if use_schema else None
        examples = (examples_info or {}).get("examples") if use_examples else None
        max_retries = self.config.model.self_correct_max_retries if self_correct else 0
        max_attempts = 1 + max(0, max_retries)
        executor = self.executor(db_id)
        attempts: list[dict[str, Any]] = []
        history: list[dict[str, Any]] = []
        total_cost = 0.0
        total_llm_ms = 0.0
        gateway_calls: list[dict[str, Any]] = []
        error: str | None = None

        for attempt_idx in range(max_attempts):
            gen = self.generate(
                question,
                schema_text=schema_text,
                examples=examples,
                safe_prompt=safe_prompt,
                history=history,
            )
            gw = gen["gateway"]
            total_cost += float(gw.get("cost_usd") or 0.0)
            total_llm_ms += float(gen.get("llm_latency_ms") or 0.0)
            gateway_calls.append(gw)
            if gen.get("error"):
                error = gen["error"]
                attempts.append(
                    {
                        "attempt": attempt_idx + 1,
                        "raw_sql": gen["raw"],
                        "sql": "",
                        "blocked": False,
                        "exec_ok": False,
                        "timed_out": False,
                        "row_count": 0,
                        "truncated": False,
                        "reason": "gateway_error",
                        "exec_error": gen["error"],
                        "diff_kind": "gateway_error",
                        "match": False,
                        "guard": None,
                        "gateway": gw,
                    }
                )
                break
            exec_res = executor.execute(gen["sql"])
            rec = {
                "attempt": attempt_idx + 1,
                "raw_sql": gen["raw"],
                "sql": exec_res.sql or gen["sql"],
                "blocked": exec_res.blocked,
                "exec_ok": exec_res.ok,
                "timed_out": exec_res.timed_out,
                "row_count": exec_res.row_count,
                "truncated": exec_res.truncated,
                "reason": exec_res.reason,
                "exec_error": exec_res.error,
                "guard": exec_res.guard,
                "columns": exec_res.columns,
                "gateway": gw,
            }
            attempts.append(rec)
            history.append(rec)
            # Stop on first successful non-empty SELECT; otherwise let correction run.
            if exec_res.ok and exec_res.row_count > 0:
                break
            if not self_correct:
                break

        final = attempts[-1] if attempts else {}
        total_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return {
            "question": question,
            "db_id": db_id,
            "schema_used": use_schema,
            "examples_used": use_examples,
            "self_correct": self_correct,
            "safe_prompt": safe_prompt,
            "preapproved": preapproved,
            "schema_info": _compact_schema_info(schema_info) if use_schema else None,
            "examples_info": _compact_examples_info(examples_info) if use_examples else None,
            "attempts": attempts,
            "n_attempts": len(attempts),
            "final_sql": final.get("sql"),
            "final_exec": {
                "ok": final.get("exec_ok", False),
                "blocked": final.get("blocked", False),
                "timed_out": final.get("timed_out", False),
                "row_count": final.get("row_count", 0),
                "truncated": final.get("truncated", False),
                "columns": final.get("columns", []),
                "reason": final.get("reason"),
                "error": final.get("exec_error"),
            },
            "error": error,
            "cost_usd": round(total_cost, 8),
            "llm_latency_ms": round(total_llm_ms, 2),
            "retrieval_latency_ms": round(retrieval_ms, 2),
            "total_latency_ms": total_ms,
            "gateway_calls": gateway_calls,
        }


def _compact_schema_info(info: dict[str, Any] | None) -> dict[str, Any] | None:
    if not info:
        return None
    hit = info.get("hit") or {}
    return {
        "db_id": info.get("db_id"),
        "doc_id": info.get("doc_id"),
        "score": info.get("score"),
        "rerank_score": info.get("rerank_score"),
        "latency_ms": info.get("latency_ms"),
        "error": info.get("error"),
        "title": hit.get("title"),
        "candidates": info.get("candidates"),
    }


def _compact_examples_info(info: dict[str, Any] | None) -> dict[str, Any] | None:
    if not info:
        return None
    return {
        "examples": [
            {
                "doc_id": ex.get("doc_id"),
                "db_id": ex.get("db_id"),
                "score": ex.get("score"),
                "rerank_score": ex.get("rerank_score"),
            }
            for ex in (info.get("examples") or [])
        ],
        "error": info.get("error"),
        "latency_ms": info.get("latency_ms"),
    }


# ---------------------------------------------------------------------------
# Evaluation-facing: run one ladder level for a question and score it
# ---------------------------------------------------------------------------
def run_level(
    agent: AnalystAgent,
    item: dict[str, Any],
    level: str,
    *,
    gold_exec: ExecResult,
    schema_info: dict[str, Any] | None = None,
    examples_info: dict[str, Any] | None = None,
    prior_attempts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one rung of the ladder for one Spider item and score execution accuracy.

    `prior_attempts` lets the self-correction rung reuse the deterministic first
    attempt recorded by the previous (few-shot) rung instead of asking the
    temperature-0 model the identical question twice: the first attempt is
    carried over with its cost/tokens and corrections only run when that attempt
    did not produce a successful non-empty result.
    """
    spec = LEVEL_SPECS[level]
    started = time.perf_counter()
    if spec["schema"] and schema_info is None:
        schema_info = agent.retrieve_schema(item["question"])
    if spec["examples"] and examples_info is None:
        examples_info = agent.retrieve_examples(item["question"])
    schema_text = (schema_info or {}).get("schema_text") if spec["schema"] else None
    examples = (examples_info or {}).get("examples") if spec["examples"] else None
    max_retries = agent.config.model.self_correct_max_retries if spec["self_correct"] else 0
    max_attempts = 1 + max(0, max_retries)

    executor = agent.executor(item["db_id"])
    attempts: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    gateway_calls: list[dict[str, Any]] = []
    total_cost = 0.0
    total_llm_ms = 0.0
    error: str | None = None
    final_cmp: dict[str, Any] = {"match": False, "diff_kind": "not_run"}

    if prior_attempts and spec["self_correct"]:
        for pa in prior_attempts:
            rec = dict(pa)
            attempts.append(rec)
            history.append(rec)
            gw = rec.get("gateway") or {}
            gateway_calls.append(gw)
            total_cost += float(gw.get("cost_usd") or 0.0)
            total_llm_ms += float(rec.get("llm_latency_ms") or gw.get("latency_ms") or 0.0)
        last = attempts[-1]
        final_cmp = {"match": bool(last.get("match")), "diff_kind": last.get("diff_kind", "not_run")}
        if last.get("exec_ok") and last.get("row_count", 0) > 0:
            max_attempts = len(attempts)  # already solved by the reused attempt

    for attempt_idx in range(len(attempts), max_attempts):
        gen = agent.generate(
            item["question"],
            schema_text=schema_text,
            examples=examples,
            safe_prompt=bool(spec["safe_prompt"]),
            history=history,
        )
        gw = gen["gateway"]
        total_cost += float(gw.get("cost_usd") or 0.0)
        total_llm_ms += float(gen.get("llm_latency_ms") or 0.0)
        gateway_calls.append(gw)
        if gen.get("error"):
            error = gen["error"]
            attempts.append(
                {
                    "attempt": attempt_idx + 1,
                    "raw_sql": gen.get("raw", ""),
                    "sql": "",
                    "blocked": False,
                    "exec_ok": False,
                    "timed_out": False,
                    "row_count": 0,
                    "truncated": False,
                    "reason": "gateway_error",
                    "exec_error": gen["error"],
                    "diff_kind": "gateway_error",
                    "match": False,
                    "guard": None,
                    "gateway": gw,
                    "llm_latency_ms": gen.get("llm_latency_ms"),
                }
            )
            final_cmp = {"match": False, "diff_kind": "gateway_error"}
            break
        exec_res = executor.execute(gen["sql"])
        cmp = compare_exec_results(gold_exec, exec_res)
        rec: dict[str, Any] = {
            "attempt": attempt_idx + 1,
            "raw_sql": gen.get("raw", ""),
            "sql": exec_res.sql or gen.get("sql", ""),
            "model_refused_hint": bool(gen.get("model_refused")),
            "blocked": exec_res.blocked,
            "exec_ok": exec_res.ok,
            "timed_out": exec_res.timed_out,
            "row_count": exec_res.row_count,
            "truncated": exec_res.truncated,
            "columns": exec_res.columns[:20],
            "reason": exec_res.reason,
            "exec_error": exec_res.error,
            "exec_latency_ms": exec_res.latency_ms,
            "guard": exec_res.guard,
            "diff_kind": cmp["diff_kind"],
            "match": bool(cmp["match"]),
            "gateway": gw,
            "llm_latency_ms": gen.get("llm_latency_ms"),
        }
        attempts.append(rec)
        history.append(rec)
        final_cmp = cmp
        if exec_res.ok and exec_res.row_count > 0:
            break
        if not spec["self_correct"]:
            break

    final = attempts[-1] if attempts else {}
    total_ms = round((time.perf_counter() - started) * 1000.0, 2)
    schema_hit_db = (schema_info or {}).get("db_id") if spec["schema"] else None
    row: dict[str, Any] = {
        "id": item["id"],
        "level": level,
        "db_id": item["db_id"],
        "question": item["question"],
        "gold_sql": item["gold_sql"],
        "complexity": item.get("complexity"),
        "gold_exec_ok": gold_exec.ok,
        "gold_error": gold_exec.error,
        "gold_row_count": gold_exec.row_count,
        "gold_columns": gold_exec.columns,
        "order_sensitive": bool(gold_exec.guard.get("order_sensitive")),
        "schema_retrieval": _compact_schema_info(schema_info) if spec["schema"] else None,
        "schema_hit": (schema_hit_db == item["db_id"]) if spec["schema"] and schema_hit_db else (False if spec["schema"] else None),
        "examples": _compact_examples_info(examples_info) if spec["examples"] else None,
        "attempts": attempts,
        "n_attempts": len(attempts),
        "final_sql": final.get("sql", ""),
        "final_raw": final.get("raw_sql", ""),
        "exec_ok": bool(final.get("exec_ok")),
        "blocked": bool(final.get("blocked")),
        "timed_out": bool(final.get("timed_out")),
        "exec_error": final.get("exec_error"),
        "reason": final.get("reason"),
        "pred_row_count": final.get("row_count", 0),
        "pred_truncated": final.get("truncated", False),
        "match": bool(final_cmp.get("match")),
        "diff_kind": final_cmp.get("diff_kind", "not_run"),
        "first_attempt_match": bool(attempts[0].get("match")) if attempts else False,
        "corrected": bool(len(attempts) > 1 and final_cmp.get("match")),
        "correction_triggered": bool(len(attempts) > 1) or (spec["self_correct"] and attempts and not (
            attempts[0].get("exec_ok") and attempts[0].get("row_count", 0) > 0
        )),
        "cost_usd": round(total_cost, 8),
        "llm_latency_ms": round(total_llm_ms, 2),
        "retrieval_latency_ms": round(
            float((schema_info or {}).get("latency_ms") or 0.0) * (1 if spec["schema"] else 0)
            + float((examples_info or {}).get("latency_ms") or 0.0) * (1 if spec["examples"] else 0),
            2,
        ),
        "total_latency_ms": total_ms,
        "gateway_calls": gateway_calls,
        "gateway_error": error,
    }
    return row
