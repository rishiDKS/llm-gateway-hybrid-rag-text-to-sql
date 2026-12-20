"""Token estimation with a zero-network fallback."""

from __future__ import annotations

import functools
from typing import Any

try:  # tiktoken downloads its BPE file once; fall back gracefully when offline.
    import tiktoken
except Exception:  # pragma: no cover - optional at import time
    tiktoken = None  # type: ignore[assignment]


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif "text" in block:
                    parts.append(str(block["text"]))
                elif "content" in block:
                    parts.append(str(block["content"]))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def heuristic_tokens(text: str) -> int:
    """Approximate tokenizer: ~4 chars/token, min 1 for non-empty text."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@functools.lru_cache(maxsize=1)
def _encoding():
    if tiktoken is None:
        return None
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_text_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _encoding()
    if enc is not None:
        try:
            return len(enc.encode(text, disallowed_special=()))
        except Exception:
            pass
    return heuristic_tokens(text)


def count_message_tokens(messages: list[Any]) -> int:
    """Estimate prompt tokens including small per-message framing overhead."""
    total = 2
    for message in messages:
        if hasattr(message, "model_dump"):
            message = message.model_dump()
        if not isinstance(message, dict):
            total += count_text_tokens(str(message))
            continue
        total += 4
        total += count_text_tokens(_content_text(message.get("content")))
        if message.get("role"):
            total += 1
        if message.get("name"):
            total += count_text_tokens(str(message["name"])) + 1
    return total
