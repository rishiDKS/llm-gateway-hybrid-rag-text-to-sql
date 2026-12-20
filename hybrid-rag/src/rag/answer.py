"""Query rewriting, cited answer generation and LLM-as-judge prompts."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from platform_shared.clients import GatewayClient, LLMClientError, LLMResponse

REFUSAL_MARKER = "INSUFFICIENT_CONTEXT"
REFUSAL_TEXT = "I don't know based on the provided Kubernetes documentation."
CITATION_RE = re.compile(r"\[S(\d+)\]")
REFUSAL_PHRASES = (
    "insufficient_context",
    "insufficient context",
    "i don't know based on the provided documents",
    "i don't know based on the provided documentation",
    "i don't know based on the provided kubernetes documentation",
    "the provided documents do not contain",
    "the provided sources do not contain",
)

REWRITE_SYSTEM = (
    "You rewrite search queries for a Kubernetes documentation search engine. "
    "Given a user question, write 2 alternative search queries that use different wording or "
    "more specific Kubernetes terminology while preserving the original intent. "
    'Return only a JSON object of the form {"queries": ["query 1", "query 2"]}.'
)

ANSWER_SYSTEM = (
    "You answer questions about Kubernetes using ONLY the numbered sources provided.\n"
    "Rules:\n"
    "1. Use only facts stated in the sources. Do not use outside knowledge.\n"
    "2. Cite every factual sentence with the bracketed source IDs that support it, e.g. [S1] or [S2][S3].\n"
    f"3. If the sources do not contain enough information to answer the question, reply with exactly {REFUSAL_MARKER} and nothing else.\n"
    "4. Keep the answer concise: at most 3 sentences.\n"
    "5. Every sentence must end with at least one [S#] citation copied from the numbered sources. "
    "Never write a factual sentence without a citation."
)

REPAIR_SYSTEM = ANSWER_SYSTEM + (
    "\n6. Your previous answer was rejected because it had no valid [S#] citations. "
    "Rewrite it so that EVERY sentence ends with one or more [S#] citations from the numbered sources (e.g. [S1] or [S2][S3]). "
    f"If the sources do not answer the question, reply with exactly {REFUSAL_MARKER} and nothing else."
)

JUDGE_SYSTEM = (
    "You grade whether an ANSWER is faithful to the CITED SOURCES. Return only a JSON object.\n"
    "Rubric:\n"
    "- faithful=true when every factual claim in the answer is supported by the cited sources. "
    "Paraphrasing, brevity and missing details are allowed: do NOT fail an answer because it is incomplete.\n"
    "- faithful=false when the answer states a fact (number, name, list, behavior, comparison) that contradicts the cited sources, "
    "adds information absent from them, or makes claims while no sources are cited.\n"
    "- If the answer is a refusal (INSUFFICIENT_CONTEXT or I don't know / cannot answer), set refused=true and faithful=true.\n"
    "- Use only the cited sources, never outside knowledge.\n"
    "Examples:\n"
    '1. Sources: "[S1] A ConfigMap stores configuration data. The data stored cannot exceed 1 MiB." '
    'Answer: "A ConfigMap can store at most 1 MiB of data. [S1]" -> '
    '{"faithful": true, "refused": false, "reason": "supported by S1"}\n'
    '2. Sources: "[S1] The default value of the parameter is 6." '
    'Answer: "The default value is 6. [S1]" -> '
    '{"faithful": true, "refused": false, "reason": "concise but supported by S1"}\n'
    '3. Sources: "[S1] The default value of the parameter is 6." '
    'Answer: "The default value is 6, or 10 when batching is enabled. [S1]" -> '
    '{"faithful": false, "refused": false, "reason": "10 and batching are not in S1"}\n'
    '4. Sources: "(no sources cited)" Answer: "The default port is 6379." -> '
    '{"faithful": false, "refused": false, "reason": "claim with no cited source"}\n'
    'Return exactly: {"faithful": bool, "refused": bool, "reason": "one short sentence, max 20 words"}.'
)


def make_gateway_client(cfg: Any) -> GatewayClient:
    return GatewayClient(
        base_url=cfg.gateway.base_url,
        api_key=cfg.gateway.api_key,
        timeout_s=cfg.gateway.timeout_s,
    )


def _parse_rewrite_response(text: str) -> list[str]:
    text = (text or "").strip()
    # 1) direct JSON
    candidates = [text]
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.append(fence.group(1).strip())
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        candidates.append(brace.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict):
            qs = obj.get("queries")
            if isinstance(qs, list):
                return [str(q).strip() for q in qs if str(q).strip()]
        if isinstance(obj, list):
            return [str(q).strip() for q in obj if str(q).strip()]
    # 2) fall back to numbered/bulleted lines
    lines = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().strip('"')
        if line:
            lines.append(line)
    return lines[:2]


def rewrite_query(
    client: GatewayClient,
    query: str,
    *,
    model: str,
    n: int = 2,
    max_tokens: int = 120,
) -> tuple[list[str], dict[str, Any]]:
    """Ask the gateway (cheap tier) for alternative queries.

    Returns (variants, info). On any failure variants is empty and generation
    falls back to the original query; the failure is recorded in info.
    """
    started = time.perf_counter()
    info: dict[str, Any] = {
        "model": model,
        "variants": [],
        "raw": "",
        "error": None,
        "provider": None,
        "cost_usd": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_ms": 0.0,
        "cache_hit": False,
    }
    try:
        resp: LLMResponse = client.chat(
            [
                {"role": "system", "content": REWRITE_SYSTEM},
                {"role": "user", "content": f"Question: {query}\nReturn exactly {n} alternative queries as JSON."},
            ],
            model=model,
            temperature=0.2,
            max_tokens=max_tokens,
            extra={"response_format": {"type": "json_object"}},
        )
        variants = _parse_rewrite_response(resp.content)
        # De-duplicate against the original and cap
        seen = {query.strip().lower()}
        clean: list[str] = []
        for v in variants:
            v = v.strip()
            if v and v.lower() not in seen:
                seen.add(v.lower())
                clean.append(v)
        info.update(
            {
                "variants": clean[:n],
                "raw": resp.content[:500],
                "provider": resp.provider,
                "cost_usd": resp.cost_usd,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "cache_hit": resp.cache_hit,
            }
        )
        return clean[:n], info
    except LLMClientError as exc:
        info["error"] = str(exc)[:300]
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        info["latency_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
    return [], info


def build_answer_messages(query: str, hits: list[dict[str, Any]]) -> list[dict[str, str]]:
    blocks = []
    for i, hit in enumerate(hits, start=1):
        section = f" — {hit['section']}" if hit.get("section") else ""
        blocks.append(f"[S{i}] {hit.get('title', hit.get('doc_path', ''))}{section}\n{hit['text']}")
    user = (
        "Sources:\n\n"
        + "\n\n".join(blocks)
        + f"\n\nQuestion: {query}\nAnswer using only the sources above, with [S#] citations."
    )
    return [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": user}]


def is_refusal(text: str) -> bool:
    lowered = (text or "").lower()
    return any(p in lowered for p in REFUSAL_PHRASES)


def parse_answer(content: str, hits: list[dict[str, Any]]) -> dict[str, Any]:
    raw = (content or "").strip()
    if is_refusal(raw) or not raw:
        return {
            "answer": REFUSAL_TEXT,
            "raw_answer": raw,
            "refused": True,
            "citation_ids": [],
            "invalid_citation_ids": [],
        }
    cited_nums: list[int] = []
    invalid: list[str] = []
    for match in CITATION_RE.finditer(raw):
        n = int(match.group(1))
        if 1 <= n <= len(hits):
            if n not in cited_nums:
                cited_nums.append(n)
        else:
            token = f"S{n}"
            if token not in invalid:
                invalid.append(token)
    return {
        "answer": raw,
        "raw_answer": raw,
        "refused": False,
        "citation_ids": [f"S{n}" for n in cited_nums],
        "invalid_citation_ids": invalid,
    }


def citations_from_ids(hits: list[dict[str, Any]], citation_ids: list[str]) -> list[dict[str, Any]]:
    out = []
    for cid in citation_ids:
        n = int(cid[1:]) - 1
        hit = hits[n]
        out.append(
            {
                "id": cid,
                "chunk_id": hit["chunk_id"],
                "doc_id": hit["doc_id"],
                "doc_path": hit["doc_path"],
                "title": hit["title"],
                "section": hit.get("section", ""),
                "text": hit["text"],
            }
        )
    return out


def build_repair_messages(query: str, hits: list[dict[str, Any]], previous_answer: str) -> list[dict[str, str]]:
    """One-shot citation-repair prompt: same sources/question plus the rejected draft."""
    base = build_answer_messages(query, hits)
    user = (
        base[1]["content"]
        + "\n\nYour previous answer was rejected because it had no valid [S#] citations:\n"
        + (previous_answer or "").strip()[:1200]
        + "\n\nRewrite the answer. End EVERY sentence with [S#] citations copied from the numbered sources. "
        + f"If the sources do not answer the question, reply with exactly {REFUSAL_MARKER}."
    )
    return [{"role": "system", "content": REPAIR_SYSTEM}, {"role": "user", "content": user}]


def generate_answer(
    client: GatewayClient,
    query: str,
    hits: list[dict[str, Any]],
    *,
    model: str,
    max_tokens: int = 180,
    citation_retry: bool = True,
) -> dict[str, Any]:
    """Generate a grounded answer; if it answers with no valid [S#] citation, retry once.

    The repair retry is deterministic (temperature 0, same sources, stricter system
    prompt). Gateway cost/tokens/latency in the returned record cover both calls,
    and `citation_repair` records exactly what happened.
    """
    messages = build_answer_messages(query, hits)
    started = time.perf_counter()
    try:
        resp = client.chat(messages, model=model, temperature=0.0, max_tokens=max_tokens)
    except LLMClientError as exc:
        return {
            "answer": "",
            "raw_answer": "",
            "refused": False,
            "citation_ids": [],
            "citations": [],
            "invalid_citation_ids": [],
            "citation_repair": None,
            "error": str(exc)[:400],
            "llm_latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "gateway": None,
        }
    parsed = parse_answer(resp.content, hits)
    final_resp = resp
    total_cost = float(resp.cost_usd or 0.0)
    total_prompt = int(resp.prompt_tokens or 0)
    total_completion = int(resp.completion_tokens or 0)
    total_gateway_ms = float(resp.latency_ms or 0.0)
    repair: dict[str, Any] | None = None
    if citation_retry and not parsed["refused"] and not parsed["citation_ids"]:
        repair = {
            "attempted": True,
            "succeeded": False,
            "trigger": "answer had no valid [S#] citation",
            "first_raw_answer": (resp.content or "")[:500],
            "first_cost_usd": round(total_cost, 8),
            "first_prompt_tokens": total_prompt,
            "first_completion_tokens": total_completion,
            "second_cost_usd": 0.0,
            "second_raw_answer": None,
            "error": None,
        }
        try:
            resp2 = client.chat(
                build_repair_messages(query, hits, resp.content),
                model=model,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            total_cost += float(resp2.cost_usd or 0.0)
            total_prompt += int(resp2.prompt_tokens or 0)
            total_completion += int(resp2.completion_tokens or 0)
            total_gateway_ms += float(resp2.latency_ms or 0.0)
            parsed = parse_answer(resp2.content, hits)
            final_resp = resp2
            repair["second_cost_usd"] = round(float(resp2.cost_usd or 0.0), 8)
            repair["succeeded"] = bool(parsed["citation_ids"])
            repair["second_raw_answer"] = (resp2.content or "")[:500]
        except LLMClientError as exc:
            # Keep the first answer; the failed repair call is recorded.
            repair["error"] = str(exc)[:300]
    parsed["citations"] = citations_from_ids(hits, parsed["citation_ids"])
    parsed["error"] = None
    parsed["llm_latency_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
    parsed["citation_repair"] = repair
    parsed["gateway"] = {
        "requested_model": model,
        "provider": final_resp.provider,
        "served_by": final_resp.served_by,
        "model": final_resp.model,
        "cache_hit": final_resp.cache_hit,
        "fallback_used": final_resp.fallback_used,
        "attempts": final_resp.attempts,
        "route_reason": final_resp.route_reason,
        "cost_usd": round(total_cost, 8),
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "latency_ms": round(total_gateway_ms, 2),
        "repair_attempted": bool(repair and repair["attempted"]),
        "repair_succeeded": bool(repair and repair["succeeded"]),
    }
    return parsed


def judge_prompt(query: str, answer: str, citations: list[dict[str, Any]]) -> list[dict[str, str]]:
    if citations:
        sources = "\n\n".join(f"[{c['id']}] {c.get('title', '')}\n{c.get('text', '')}" for c in citations)
    else:
        sources = "(no sources cited)"
    user = (
        f"Question: {query}\n\n"
        f"Answer: {answer}\n\n"
        f"Cited sources:\n{sources}\n\n"
        "Check every factual claim in the Answer against the Cited sources, then return the JSON verdict now."
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return bool(value)


def _parse_judge(content: str) -> dict[str, Any] | None:
    text = (content or "").strip()
    candidates = [text]
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.append(fence.group(1).strip())
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        candidates.append(brace.group(0))
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:  # noqa: BLE001
            continue
        if isinstance(obj, dict) and "faithful" in obj:
            return {
                "faithful": _as_bool(obj.get("faithful")),
                "refused": _as_bool(obj.get("refused", False)),
                "reason": str(obj.get("reason", ""))[:300],
                "parse_error": False,
                "parsed_fallback": False,
            }
    # Truncated JSON can still contain the explicit boolean fields; recover them.
    m = re.search(r'"faithful"\s*:\s*(true|false)', text, re.IGNORECASE)
    if m:
        r = re.search(r'"refused"\s*:\s*(true|false)', text, re.IGNORECASE)
        return {
            "faithful": m.group(1).lower() == "true",
            "refused": bool(r and r.group(1).lower() == "true"),
            "reason": "fallback parse: " + " ".join(text.split())[:220],
            "parse_error": False,
            "parsed_fallback": True,
        }
    return None


def judge_record(
    client: GatewayClient,
    query: str,
    answer_record: dict[str, Any],
    *,
    model: str,
    max_tokens: int = 220,
) -> dict[str, Any]:
    """Judge an answer record. Returns verdict + gateway cost/latency."""
    answer = answer_record.get("answer", "")
    citations = answer_record.get("citations", [])
    started = time.perf_counter()
    try:
        resp = client.chat(
            judge_prompt(query, answer, citations),
            model=model,
            temperature=0.0,
            max_tokens=max_tokens,
            extra={"response_format": {"type": "json_object"}},
        )
        parsed = _parse_judge(resp.content)
        if parsed is None:
            parsed = {
                "faithful": False,
                "refused": False,
                "reason": "unparseable judge output",
                "parse_error": True,
                "parsed_fallback": False,
            }
        parsed.update(
            {
                "provider": resp.provider,
                "cost_usd": resp.cost_usd,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
                "raw": resp.content[:600],
                "error": None,
                "method": "llm",
            }
        )
        return parsed
    except LLMClientError as exc:
        return {
            "faithful": None,
            "refused": None,
            "reason": "",
            "parse_error": True,
            "parsed_fallback": False,
            "error": str(exc)[:300],
            "cost_usd": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "method": "llm",
        }
