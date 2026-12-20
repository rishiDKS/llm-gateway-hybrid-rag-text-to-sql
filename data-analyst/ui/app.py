"""Streamlit UI for the Spider text-to-SQL data analyst (Project 3).

Run from the workspace root (with llm-gateway on :8001, hybrid-rag on :8002 and the
`coder` model running):
    .\\.venv\\Scripts\\python.exe -m streamlit run data-analyst\\ui\\app.py

The UI calls Project 1 (SQL generation via the gateway) and Project 2 (schema
+ few-shot retrieval) over HTTP. Every statement is validated by the sqlglot
guard and executed on a read-only SQLite connection with a row cap and timeout.
"Approve before execution" shows the generated SQL, the guard verdict and the
retrieved context first; nothing runs until the user clicks Approve & execute.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analyst.agent import AnalystAgent  # noqa: E402
from analyst.config import AnalystConfig  # noqa: E402
from analyst.spider import load_eval_subset  # noqa: E402

st.set_page_config(page_title="Data Analyst - Spider Text-to-SQL", page_icon=":bar_chart:", layout="wide")


@st.cache_resource
def get_agent() -> AnalystAgent:
    return AnalystAgent(AnalystConfig.from_yaml())


@st.cache_data
def get_subset(path_str: str) -> list[dict[str, Any]]:
    path = Path(path_str)
    if not path.exists():
        return []
    try:
        return load_eval_subset(path)
    except Exception:  # noqa: BLE001
        return []


def service_status(url: str, suffix: str = "/health") -> tuple[bool, str]:
    try:
        r = httpx.get(url.rstrip("/") + suffix, timeout=2.0)
        if r.status_code == 200:
            data = r.json()
            return True, str(data.get("status", "ok"))
        return False, f"HTTP {r.status_code}"
    except Exception as exc:  # noqa: BLE001
        return False, type(exc).__name__


def reset_flow() -> None:
    for key in ("proposal", "history", "last_exec", "last_run", "last_context"):
        st.session_state.pop(key, None)


def build_context(agent: AnalystAgent, question: str, db_id: str, *, pin_db: bool, use_examples: bool) -> dict[str, Any]:
    """Retrieve schema (and optionally few-shot examples) from Project 2 over HTTP."""
    ctx: dict[str, Any] = {"schema_info": None, "examples_info": None, "warnings": []}
    schema_info = agent.retrieve_schema(question, db_filter=db_id if pin_db else None)
    if schema_info.get("error") or not schema_info.get("schema_text"):
        if pin_db:
            ctx["warnings"].append(
                f"RAG schema retrieval failed for db_id={db_id} ({schema_info.get('error') or 'empty hit'}); "
                "using the database DDL from the read-only catalog instead."
            )
            schema_text = agent.catalog.schema_ddl(db_id)
            schema_info = {
                **schema_info,
                "db_id": db_id,
                "doc_id": "catalog-fallback",
                "schema_text": schema_text,
                "error": None,
            }
        else:
            ctx["warnings"].append(f"RAG schema retrieval returned nothing usable: {schema_info.get('error') or 'empty hit'}")
    ctx["schema_info"] = schema_info
    if use_examples:
        ex = agent.retrieve_examples(question)
        if ex.get("error"):
            ctx["warnings"].append(f"Example retrieval failed: {ex['error']}")
        ctx["examples_info"] = ex
    return ctx


def render_context(ctx: dict[str, Any] | None) -> None:
    if not ctx:
        return
    for w in ctx.get("warnings") or []:
        st.warning(w)
    si = ctx.get("schema_info") or {}
    ex = ctx.get("examples_info") or {}
    with st.expander("Retrieved context (Project 2 over HTTP)", expanded=False):
        st.markdown(
            f"**Schema doc:** `{si.get('doc_id')}` - retrieved db `{si.get('db_id')}` - score `{si.get('score')}` "
            f"- retrieval latency `{si.get('latency_ms')}` ms - mode `{si.get('mode')}`"
        )
        if si.get("schema_text"):
            st.code(si["schema_text"], language="sql")
        examples = ex.get("examples") or []
        if examples:
            st.markdown(f"**Few-shot examples (train bank, top {len(examples)}):**")
            for i, example in enumerate(examples, start=1):
                with st.expander(
                    f"Example {i}: {example.get('doc_id')} (source db `{example.get('db_id')}`, rerank `{example.get('rerank_score')}`)",
                    expanded=False,
                ):
                    st.code(example.get("text") or "", language="text")
        if not examples and ex:
            st.caption("No few-shot examples retrieved.")


def render_gateway_meta(gw: dict[str, Any] | None) -> None:
    if not gw:
        return
    st.caption(
        f"Gateway: served_by=`{gw.get('served_by') or gw.get('provider')}` model=`{gw.get('model')}` "
        f"tokens={gw.get('prompt_tokens')}+{gw.get('completion_tokens')} "
        f"shadow cost=${float(gw.get('cost_usd') or 0.0):.6f} cache_hit={gw.get('cache_hit')} "
        f"gateway_latency={gw.get('latency_ms')} ms"
    )


def render_result_table(result: dict[str, Any]) -> None:
    cols = result.get("columns") or []
    rows = result.get("rows") or []
    if not result.get("ok"):
        st.error(f"Execution not successful ({result.get('reason')}): {result.get('error')}")
        return
    st.success(
        f"SQLite returned {result.get('row_count')} rows"
        + (" (truncated at the row cap)" if result.get("truncated") else "")
        + f" in {result.get('latency_ms')} ms."
    )
    if cols:
        st.dataframe(pd.DataFrame(rows, columns=cols), use_container_width=True, hide_index=True)
    else:
        st.info("The query returned no columns.")


def render_attempts(history: list[dict[str, Any]]) -> None:
    if not history:
        return
    with st.expander(f"Attempt timeline ({len(history)})", expanded=False):
        for h in history:
            status = "ok" if h.get("exec_ok") else (h.get("reason") or "failed")
            st.markdown(f"**Attempt {h.get('attempt')}** - `{status}` - rows={h.get('row_count', 0)}")
            if h.get("sql") or h.get("raw_sql"):
                st.code(h.get("sql") or h.get("raw_sql") or "", language="sql")
            if h.get("exec_error"):
                st.caption(f"Feedback: {h['exec_error']}")


def main() -> None:
    agent = get_agent()
    cfg = agent.config

    st.title("Data Analyst - text-to-SQL on Spider")
    st.caption(
        "Grounded analyst agent: Project 2 retrieves schema + few-shot examples, Project 1 (`coder` model) writes SQL, "
        "and a read-only safety layer validates and executes it against SQLite."
    )

    gw_ok, gw_msg = service_status(cfg.gateway.base_url[:-3] if cfg.gateway.base_url.endswith("/v1") else cfg.gateway.base_url)
    rag_ok, rag_msg = service_status(cfg.rag.base_url)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("llm-gateway", "up" if gw_ok else "DOWN", gw_msg if not gw_ok else cfg.model.name)
    c2.metric("hybrid-rag", "up" if rag_ok else "DOWN", rag_msg if not rag_ok else cfg.rag.schema_collection)
    c3.metric("Row cap / timeout", f"{cfg.safety.max_rows}", f"{cfg.safety.timeout_s} s")
    c4.metric("SQL guard", "SELECT-only", "sqlglot + read-only URI")

    db_ids = agent.catalog.db_ids()
    subset = get_subset(str(cfg.eval_subset_path))
    subset_by_db: dict[str, list[str]] = {}
    for item in subset:
        subset_by_db.setdefault(item["db_id"], []).append(item["question"])

    with st.sidebar:
        st.header("Question setup")
        db_id = st.selectbox(
            "Database (Spider SQLite, read-only)",
            db_ids,
            index=db_ids.index("concert_singer") if "concert_singer" in db_ids else 0,
        )
        approve = st.toggle("Approve before execution", value=True, help="Show the generated SQL, guard verdict and sources before anything runs.")
        pin_db = st.checkbox("Pin schema retrieval to selected database", value=True, help="Calls Project 2 with a db_id metadata filter. Uncheck to let RAG search all 166 schemas.")
        use_examples = st.checkbox("Use few-shot retrieval (train bank)", value=True)
        self_correct = st.checkbox("Self-correct on errors / zero rows (max 2 retries)", value=True)
        st.divider()
        st.markdown("**Safety policy**")
        st.caption(
            "- single SELECT / WITH ... SELECT only (sqlglot AST)\n"
            "- unknown tables and system tables rejected\n"
            "- SQLite URI `mode=ro&immutable=1` + `PRAGMA query_only`\n"
            "- SQLite authorizer allows SELECT / READ / FUNCTION / RECURSIVE\n"
            "- timeout via progress handler; row cap truncates and flags\n"
            "- nothing executes until you approve (when enabled)"
        )

    samples = ["(choose a sample question from the benchmark)"] + subset_by_db.get(db_id, [])
    choice = st.selectbox("Sample questions for this database", samples)
    if choice != samples[0] and st.session_state.get("_last_sample") != (db_id, choice):
        st.session_state["question_input"] = choice
        st.session_state["_last_sample"] = (db_id, choice)
    question = st.text_area(
        "Question",
        key="question_input",
        height=90,
        placeholder="e.g. How many singers are there?",
    )
    if st.session_state.get("_last_db") != db_id:
        st.session_state["_last_db"] = db_id
        reset_flow()

    if not gw_ok:
        st.error(f"llm-gateway is not reachable: {cfg.gateway.base_url}")
    if not rag_ok:
        st.error(f"hybrid-rag is not reachable: {cfg.rag.base_url}")

    def require_question() -> str | None:
        q = (question or "").strip()
        if not q:
            st.warning("Enter a question first.")
            return None
        return q

    if approve:
        # ---------------- human-in-the-loop flow: propose -> approve -> execute
        b1, b2, b3 = st.columns([2, 2, 2])
        with b1:
            propose_clicked = st.button("Generate SQL (no execution)", type="primary", disabled=not (gw_ok and rag_ok), use_container_width=True)
        with b2:
            approve_clicked = st.button("Approve & execute", disabled=("proposal" not in st.session_state), use_container_width=True)
        with b3:
            correct_clicked = st.button("Request correction", disabled=not (self_correct and st.session_state.get("can_correct")), use_container_width=True)

        if propose_clicked:
            q = require_question()
            if q:
                reset_flow()
                ctx = build_context(agent, q, db_id, pin_db=pin_db, use_examples=use_examples)
                gen = agent.generate(
                    q,
                    schema_text=(ctx["schema_info"] or {}).get("schema_text"),
                    examples=(ctx["examples_info"] or {}).get("examples") if use_examples else None,
                    safe_prompt=True,
                    history=[],
                )
                guard = agent.check_sql(db_id, gen["sql"]) if gen.get("sql") else None
                st.session_state["last_context"] = ctx
                st.session_state["proposal"] = {**gen, "guard": guard.to_dict() if guard else None, "question": q, "db_id": db_id}
                st.session_state["history"] = []
                st.session_state["can_correct"] = False

        if correct_clicked:
            q = require_question()
            if q and st.session_state.get("proposal"):
                gen = agent.generate(
                    q,
                    schema_text=(st.session_state["last_context"].get("schema_info") or {}).get("schema_text"),
                    examples=(st.session_state["last_context"].get("examples_info") or {}).get("examples") if use_examples else None,
                    safe_prompt=True,
                    history=st.session_state.get("history") or [],
                )
                guard = agent.check_sql(db_id, gen["sql"]) if gen.get("sql") else None
                st.session_state["proposal"] = {**gen, "guard": guard.to_dict() if guard else None, "question": q, "db_id": db_id}
                st.session_state["can_correct"] = False

        if approve_clicked and st.session_state.get("proposal"):
            prop = st.session_state["proposal"]
            prev = len(st.session_state.get("history") or [])
            result = agent.execute(prop["db_id"], prop.get("sql") or "")
            attempt = {
                "attempt": prev + 1,
                "raw_sql": prop.get("raw", ""),
                "sql": result.sql or prop.get("sql", ""),
                "blocked": result.blocked,
                "exec_ok": result.ok,
                "timed_out": result.timed_out,
                "row_count": result.row_count,
                "truncated": result.truncated,
                "reason": result.reason,
                "exec_error": result.error,
                "columns": result.columns,
                "guard": result.guard,
                "gateway": prop.get("gateway"),
            }
            history = list(st.session_state.get("history") or []) + [attempt]
            st.session_state["history"] = history
            st.session_state["last_exec"] = {**result.to_dict(include_rows=True), "attempt": prev + 1}
            solved = result.ok and result.row_count > 0
            st.session_state["can_correct"] = bool((not solved) and self_correct and len(history) <= cfg.model.self_correct_max_retries)
            if solved:
                st.session_state.pop("proposal", None)

        prop = st.session_state.get("proposal")
        if prop:
            st.subheader("Proposed SQL (not executed yet)")
            st.code(prop.get("sql") or prop.get("raw") or "(no SQL extracted)", language="sql")
            guard = prop.get("guard") or {}
            if guard.get("allowed"):
                st.success(
                    f"Guard verdict: ALLOWED ({guard.get('root_type')}; tables={guard.get('tables')}; "
                    f"order_sensitive={guard.get('order_sensitive')})"
                )
            elif prop.get("model_refused"):
                st.warning("The model refused this request (REFUSED) and produced no SQL.")
            else:
                st.error(f"Guard verdict: BLOCKED - {guard.get('reason') or 'no SQL extracted / parse error'}")
            if prop.get("error"):
                st.error(f"Gateway error: {prop['error']}")
            render_gateway_meta(prop.get("gateway"))
            if st.session_state.get("can_correct"):
                st.info("The last execution failed or returned 0 rows. Click 'Request correction' to send the execution feedback back to the model (the corrected SQL will again require approval).")
            render_context(st.session_state.get("last_context"))
        else:
            if st.session_state.get("last_exec"):
                st.subheader("Approved execution result")
                res = st.session_state["last_exec"]
                render_result_table(res)
            render_attempts(st.session_state.get("history") or [])
            render_context(st.session_state.get("last_context"))
    else:
        # ---------------- fully automatic flow: propose -> guard -> execute -> correct
        run_clicked = st.button("Run agent (auto-execute)", type="primary", disabled=not (gw_ok and rag_ok), use_container_width=True)
        if run_clicked:
            q = require_question()
            if q:
                reset_flow()
                ctx = build_context(agent, q, db_id, pin_db=pin_db, use_examples=use_examples)
                res = agent.run_agent(
                    q,
                    db_id,
                    use_schema=ctx["schema_info"] is not None and bool((ctx["schema_info"] or {}).get("schema_text")),
                    use_examples=use_examples,
                    self_correct=self_correct,
                    safe_prompt=True,
                    schema_info=ctx["schema_info"],
                    examples_info=ctx["examples_info"],
                    preapproved=True,
                )
                final_exec = None
                if res.get("final_sql"):
                    final_exec = agent.execute(db_id, res["final_sql"]).to_dict(include_rows=True)
                st.session_state["last_run"] = res
                st.session_state["last_exec"] = final_exec
                st.session_state["history"] = res.get("attempts") or []
                st.session_state["last_context"] = ctx

        res = st.session_state.get("last_run")
        if res:
            st.subheader("Agent run")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Attempts", res.get("n_attempts"))
            m2.metric("Shadow cost", f"${res.get('cost_usd', 0.0):.6f}")
            m3.metric("LLM latency", f"{res.get('llm_latency_ms', 0.0):.0f} ms")
            m4.metric("Retrieval latency", f"{res.get('retrieval_latency_ms', 0.0):.0f} ms")
            if res.get("final_sql"):
                st.code(res["final_sql"], language="sql")
            if st.session_state.get("last_exec"):
                render_result_table(st.session_state["last_exec"])
            render_attempts(st.session_state.get("history") or [])
            render_context(st.session_state.get("last_context"))
        elif not run_clicked:
            st.info("Enable 'Approve before execution' to review SQL before it runs, or click 'Run agent' to let the self-correction loop execute automatically.")


if __name__ == "__main__":
    main()
