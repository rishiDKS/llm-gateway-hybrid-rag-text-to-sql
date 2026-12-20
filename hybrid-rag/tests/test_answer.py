"""Answer parsing, refusal detection, rewrite/judge response parsing."""
from __future__ import annotations

import pytest
from platform_shared.clients import LLMClientError, LLMResponse

from rag.answer import (
    REFUSAL_TEXT,
    _parse_judge,
    _parse_rewrite_response,
    build_answer_messages,
    build_repair_messages,
    citations_from_ids,
    generate_answer,
    is_refusal,
    parse_answer,
)

HITS = [
    {"chunk_id": "d1::struct::000", "doc_id": "d1", "doc_path": "d1.md", "title": "Pods", "section": "Pods > Lifecycle", "text": "A Pod is the smallest deployable unit."},
    {"chunk_id": "d2::struct::001", "doc_id": "d2", "doc_path": "d2.md", "title": "Services", "section": "Services > Types", "text": "A Service exposes Pods as a network service."},
]


def test_parse_answer_extracts_valid_citations_and_flags_out_of_range():
    out = parse_answer("Pods are the smallest deployable unit [S1][S2]. They are ephemeral [S7].", HITS)
    assert out["refused"] is False
    assert out["citation_ids"] == ["S1", "S2"]
    assert out["invalid_citation_ids"] == ["S7"]
    assert out["answer"].startswith("Pods are the smallest")


def test_parse_answer_dedupes_repeated_citations():
    out = parse_answer("First claim [S1]. Second claim also [S1][S1].", HITS)
    assert out["citation_ids"] == ["S1"]
    assert out["invalid_citation_ids"] == []


def test_parse_answer_detects_refusals_and_empty_output():
    for text in (
        "INSUFFICIENT_CONTEXT",
        "insufficient_context",
        "I don't know based on the provided Kubernetes documentation.",
        "The provided documents do not contain that information.",
        "   ",
    ):
        out = parse_answer(text, HITS)
        assert out["refused"] is True, text
        assert out["answer"] == REFUSAL_TEXT
        assert out["citation_ids"] == []
        assert out["invalid_citation_ids"] == []


def test_is_refusal_and_citations_from_ids_map_back_to_chunks():
    assert is_refusal("INSUFFICIENT_CONTEXT")
    assert not is_refusal("Pods are deployable units [S1].")
    cites = citations_from_ids(HITS, ["S1", "S2"])
    assert [c["doc_id"] for c in cites] == ["d1", "d2"]
    assert cites[0]["chunk_id"] == "d1::struct::000"
    assert cites[1]["section"] == "Services > Types"


def test_build_answer_messages_numbers_sources_and_keeps_question():
    msgs = build_answer_messages("What is a Pod?", HITS)
    assert msgs[0]["role"] == "system" and "INSUFFICIENT_CONTEXT" in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "[S1] Pods — Pods > Lifecycle" in user
    assert "[S2] Services — Services > Types" in user
    assert "A Service exposes Pods as a network service." in user
    assert "Question: What is a Pod?" in user


def test_parse_rewrite_response_accepts_json_fences_and_lists():
    assert _parse_rewrite_response('{"queries": ["a b", "c d"]}') == ["a b", "c d"]
    assert _parse_rewrite_response('```json\n{"queries": ["x", "y", ""]}\n```') == ["x", "y"]
    assert _parse_rewrite_response('Sure: {"queries": ["only one"]}') == ["only one"]
    assert _parse_rewrite_response('["arr one", "arr two"]') == ["arr one", "arr two"]
    assert _parse_rewrite_response("1. first variant\n2. second variant") == ["first variant", "second variant"]
    assert _parse_rewrite_response("- bullet one\n- bullet two") == ["bullet one", "bullet two"]
    assert _parse_rewrite_response("") == []


def test_parse_judge_accepts_json_fences_and_recovers_truncated_output():
    v = _parse_judge('{"faithful": true, "refused": false, "reason": "supported"}')
    assert v["faithful"] is True and v["refused"] is False and v["reason"] == "supported"
    assert v["parse_error"] is False and v["parsed_fallback"] is False
    v = _parse_judge('```json\n{"faithful": false, "reason": "unsupported claim [S1]"}\n```')
    assert v["faithful"] is False and v["refused"] is False
    assert _parse_judge("not json at all") is None
    assert _parse_judge('{"verdict": "yes"}') is None
    v = _parse_judge('{"faithful": true, "refused": true, "reason": "' + "x" * 500 + '"}')
    assert len(v["reason"]) == 300
    # truncated JSON: explicit booleans are recovered and flagged as a fallback parse
    v = _parse_judge('{\n  "faithful": false,\n  "refused": false,\n  "reason": "output cut off')
    assert v["faithful"] is False and v["refused"] is False
    assert v["parse_error"] is False and v["parsed_fallback"] is True
    # string booleans are coerced explicitly instead of by truthiness
    v = _parse_judge('{"faithful": "false", "refused": "false", "reason": "x"}')
    assert v["faithful"] is False and v["refused"] is False


class _ScriptedClient:
    def __init__(self, contents: list[str]):
        self.contents = list(contents)
        self.calls: list[dict] = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        return LLMResponse(
            content=self.contents.pop(0),
            model="strong",
            provider="strong",
            served_by="strong",
            usage={"prompt_tokens": 100, "completion_tokens": 10},
            latency_ms=25.0,
            cost_usd=0.0002,
        )


def test_generate_answer_repairs_missing_citation_once_and_tracks_total_cost():
    client = _ScriptedClient(["Kubernetes runs Pods (S1)", "Kubernetes runs Pods [S1]"])
    out = generate_answer(client, "What runs Pods?", HITS, model="strong")
    assert len(client.calls) == 2
    assert out["citation_ids"] == ["S1"]
    assert out["raw_answer"] == "Kubernetes runs Pods [S1]"
    rep = out["citation_repair"]
    assert rep["attempted"] is True and rep["succeeded"] is True
    assert rep["first_raw_answer"] == "Kubernetes runs Pods (S1)"
    assert out["gateway"]["cost_usd"] == pytest.approx(0.0004)
    assert out["gateway"]["prompt_tokens"] == 200
    assert out["gateway"]["completion_tokens"] == 20
    assert out["gateway"]["repair_attempted"] is True and out["gateway"]["repair_succeeded"] is True
    assert "rejected" in client.calls[1]["messages"][1]["content"]
    msgs = build_repair_messages("What runs Pods?", HITS, "Kubernetes runs Pods (S1)")
    assert "INSUFFICIENT_CONTEXT" in msgs[0]["content"] and "[S1] Pods" in msgs[1]["content"]


def test_generate_answer_does_not_retry_when_a_citation_or_refusal_is_present():
    client = _ScriptedClient(["Kubernetes runs Pods [S1]"])
    out = generate_answer(client, "Q", HITS, model="strong")
    assert len(client.calls) == 1 and out["citation_repair"] is None
    assert out["citation_ids"] == ["S1"]
    client = _ScriptedClient(["INSUFFICIENT_CONTEXT"])
    out = generate_answer(client, "Q", HITS, model="strong")
    assert len(client.calls) == 1 and out["refused"] is True and out["citation_repair"] is None
    # citation_retry can be disabled explicitly
    client = _ScriptedClient(["No marker (S1)"])
    out = generate_answer(client, "Q", HITS, model="strong", citation_retry=False)
    assert len(client.calls) == 1 and out["citation_repair"] is None and out["citation_ids"] == []


def test_generate_answer_keeps_first_answer_when_repair_call_fails():
    class _FailingSecond(_ScriptedClient):
        def chat(self, messages, **kwargs):
            if self.calls:
                raise LLMClientError("gateway down")
            return super().chat(messages, **kwargs)

    client = _FailingSecond(["Kubernetes runs Pods (S1)"])
    out = generate_answer(client, "Q", HITS, model="strong")
    assert out["answer"] == "Kubernetes runs Pods (S1)" and out["refused"] is False
    assert out["citation_ids"] == []
    assert out["citation_repair"]["attempted"] is True and out["citation_repair"]["succeeded"] is False
    assert "gateway down" in out["citation_repair"]["error"]
    assert out["gateway"]["cost_usd"] == pytest.approx(0.0002)
