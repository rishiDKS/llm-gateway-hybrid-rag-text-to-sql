"""Cost-aware routing: transparent rules, plus safe cheap→strong escalation.

The router never looks at benchmark metadata. It only sees the request
(messages + max tokens) and produces a provider choice with a human-readable
reason that is logged and returned in gateway metadata.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .config import ProviderConfig, RoutingConfig
from .schemas import ChatCompletionRequest
from .tokens import count_message_tokens


@dataclass
class RouteRequest:
    messages: list[Any]
    max_tokens: int
    response_format: dict[str, Any] | None = None


@dataclass
class RouteDecision:
    provider: str
    tier: str
    policy: str
    reason: str
    features: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "tier": self.tier,
            "policy": self.policy,
            "reason": self.reason,
            "features": self.features,
        }


def _messages_text(messages: list[Any]) -> str:
    parts: list[str] = []
    for m in messages:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", "")
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
        if isinstance(content, list):
            content = " ".join(
                str(block.get("text", "")) if isinstance(block, dict) else str(block) for block in content
            )
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


def _last_user_text(messages: list[Any]) -> str:
    for m in reversed(messages):
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", "")
        if role == "user":
            content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
            if isinstance(content, list):
                content = " ".join(
                    str(block.get("text", "")) if isinstance(block, dict) else str(block) for block in content
                )
            return str(content or "")
    return ""


class RuleRouter:
    """Length + keyword router.

    The feature extraction is separate from the policy so the evaluation and the
    unit tests can inspect why a request was routed where it was.
    """

    def __init__(self, config: RoutingConfig, providers: dict[str, ProviderConfig]) -> None:
        self.config = config
        self.providers = providers
        self._strong_patterns = [re.compile(p, re.IGNORECASE) for p in config.strong_keywords]
        self._classification_patterns = [re.compile(p, re.IGNORECASE) for p in config.classification_keywords]

    def features(self, request: RouteRequest) -> dict[str, Any]:
        # Signals are extracted from the last user message, not the whole
        # transcript: system instructions (e.g. a long classification rubric)
        # should not by themselves push an easy request onto the expensive tier.
        last_user = _last_user_text(request.messages)
        strong_hits: list[str] = []
        for pattern in self._strong_patterns:
            match = pattern.search(last_user)
            if match:
                hit = match.group(0).strip().lower()
                if hit not in strong_hits:
                    strong_hits.append(hit)
        class_hits: list[str] = []
        for pattern in self._classification_patterns:
            match = pattern.search(last_user)
            if match:
                hit = match.group(0).strip().lower()
                if hit not in class_hits:
                    class_hits.append(hit)
        user_tokens = count_message_tokens([{"role": "user", "content": last_user}])
        return {
            "user_tokens": user_tokens,
            "last_user_chars": len(last_user),
            "has_digits": bool(re.search(r"\d", last_user)),
            "strong_keyword_hits": strong_hits,
            "classification_keyword_hits": class_hits,
            "asks_for_json": (request.response_format or {}).get("type") == "json_object",
        }

    def decide(self, request: RouteRequest) -> RouteDecision:
        policy = self.config.policy
        strong = self.config.strong_provider
        cheap = self.config.cheap_provider
        feats = self.features(request)
        if policy == "always_strong":
            return RouteDecision(strong, "strong", policy, "policy=always_strong", feats)
        if policy == "always_cheap":
            return RouteDecision(cheap, "cheap", policy, "policy=always_cheap", feats)
        if policy != "routed":
            raise ValueError(f"unknown routing policy: {policy!r}")

        reasons: list[str] = []
        if feats["strong_keyword_hits"]:
            reasons.append("reasoning keywords: " + ", ".join(feats["strong_keyword_hits"][:4]))
        if feats["user_tokens"] >= self.config.strong_if_prompt_tokens_gte:
            reasons.append(
                f"user prompt tokens {feats['user_tokens']} >= {self.config.strong_if_prompt_tokens_gte}"
            )
        if reasons:
            return RouteDecision(strong, "strong", policy, "; ".join(reasons), feats)
        if feats["classification_keyword_hits"]:
            reason = "classification task: " + ", ".join(feats["classification_keyword_hits"][:3])
        else:
            reason = "short prompt, no strong-reasoning signal"
        return RouteDecision(cheap, "cheap", policy, reason, feats)


def extracted_json_valid(content: str | None) -> bool:
    """True if `content` is a JSON object, tolerating markdown code fences."""
    if not content or not content.strip():
        return False
    text = content.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except Exception:
        return False
    return isinstance(parsed, (dict, list))


def request_wants_json(request: ChatCompletionRequest) -> bool:
    rf = request.response_format or {}
    if rf.get("type") == "json_object":
        return True
    if rf.get("type") == "json_schema":
        return True
    return False


def route_from_request(router: RuleRouter, request: ChatCompletionRequest) -> RouteDecision:
    return router.decide(
        RouteRequest(
            messages=request.messages,
            max_tokens=request.effective_max_tokens(),
            response_format=request.response_format,
        )
    )
