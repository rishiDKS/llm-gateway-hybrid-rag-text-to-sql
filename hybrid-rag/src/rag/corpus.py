"""Corpus cleaning and chunking.

The corpus is real upstream Kubernetes documentation, so it has YAML front
matter, Hugo shortcodes, HTML comments, code fences and tables. Two chunkers
are implemented so they can be compared on the same golden set:

  - ``fixed``: token sliding windows with overlap (no document structure);
  - ``structure``: heading-aware sections packed to a token budget, long
    sections split on paragraph/code-block boundaries with overlap.

Both return the same chunk schema so retrieval is agnostic to the chunker.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import tiktoken
import yaml

_ENC = tiktoken.get_encoding("cl100k_base")

FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
FENCE_RE = re.compile(r"(^```.*?^```\s*$|^~~~.*?^~~~\s*$)", re.DOTALL | re.MULTILINE)
SHORTCODE_RE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)
GLOSSARY_RE = re.compile(r"\{\{<\s*glossary_tooltip\b(.*?)>\}\}", re.DOTALL)
ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s[^<>]*)?/?>")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
ANCHOR_RE = re.compile(r"\s*\{#[^}]+\}\s*$")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_ENC.encode(text, disallowed_special=()))


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    raw = raw.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    match = FRONTMATTER_RE.match(raw)
    if not match:
        return {}, raw
    meta: dict[str, Any] = {}
    try:
        parsed = yaml.safe_load(match.group(1))
        if isinstance(parsed, dict):
            meta = parsed
    except yaml.YAMLError:
        # Real docs occasionally contain colon-heavy frontmatter; fall back to
        # a line parser for title/weight.
        for line in match.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                if k.strip() in {"title", "weight"}:
                    meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, raw[match.end() :]


def _extract_attr(attrs: str, name: str) -> str | None:
    for match in ATTR_RE.finditer(attrs):
        if match.group(1) == name:
            return match.group(2)
    return None


def _clean_prose(segment: str) -> str:
    segment = HTML_COMMENT_RE.sub("", segment)

    def _glossary(match: re.Match[str]) -> str:
        attrs = match.group(1)
        text = _extract_attr(attrs, "text") or _extract_attr(attrs, "term_id")
        return text.replace("-", " ") if text else ""

    segment = GLOSSARY_RE.sub(_glossary, segment)
    # Other shortcodes: note/caution/tabs tags are dropped but the prose between
    # them stays; include/param shortcodes collapse to nothing.
    segment = SHORTCODE_RE.sub("", segment)
    segment = HTML_TAG_RE.sub("", segment)
    segment = html.unescape(segment)
    # Lines that only held an anchor or shortcode become blank.
    lines = []
    for line in segment.splitlines():
        stripped = line.rstrip()
        if stripped.strip() in {"---", "***", "___"}:
            # markdown horizontal rules carry no retrieval value
            lines.append("")
        else:
            lines.append(stripped)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def clean_markdown(raw: str) -> tuple[str, str, dict[str, Any]]:
    """Return (title, cleaned_markdown, frontmatter)."""
    meta, body = parse_frontmatter(raw)
    title = str(meta.get("title") or "").strip()
    # Protect fenced code blocks from shortcode/HTML stripping.
    parts = FENCE_RE.split(body)
    cleaned_parts: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:  # code fence
            cleaned_parts.append(part.strip("\n"))
        else:
            cleaned_parts.append(_clean_prose(part))
    body = "\n\n".join(p for p in cleaned_parts if p.strip())
    if not title:
        m = re.search(r"^#\s+(.+)$", body, re.MULTILINE)
        if m:
            title = ANCHOR_RE.sub("", m.group(1)).strip()
    if title:
        # Drop the first H1 (we keep the title in metadata and chunk headers).
        body = re.sub(r"^#\s+.*\n?", "", body, count=1, flags=re.MULTILINE).lstrip()
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    return title, body, meta


def load_k8s_documents(corpus_dir: str | Path) -> list[dict[str, Any]]:
    corpus_dir = Path(corpus_dir)
    manifest_path = corpus_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    docs: list[dict[str, Any]] = []
    for item in manifest["docs"]:
        raw = (corpus_dir / "docs" / item["rel_path"]).read_text(encoding="utf-8")
        title, cleaned, meta = clean_markdown(raw)
        docs.append(
            {
                "doc_id": item["doc_id"],
                "doc_path": item["rel_path"],
                "title": title or item["rel_path"],
                "text": cleaned,
                "raw_chars": len(raw),
                "clean_chars": len(cleaned),
                "frontmatter": {k: str(v) for k, v in meta.items() if k in {"title", "content_type", "weight"}},
            }
        )
    return docs


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_path: str
    title: str
    section: str
    text: str
    n_tokens: int
    position: int
    strategy: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _split_fenced_blocks(text: str) -> list[str]:
    """Split into blank-line separated blocks while keeping code fences whole."""
    blocks: list[str] = []
    current: list[str] = []
    in_code = False
    for line in text.splitlines():
        if line.startswith("```") or line.startswith("~~~"):
            if not in_code:
                if current:
                    blocks.append("\n".join(current).strip())
                    current = []
                in_code = True
            current.append(line)
            if in_code and len(current) > 1 and (line.startswith("```") or line.startswith("~~~")):
                blocks.append("\n".join(current).strip())
                current = []
                in_code = False
            continue
        if in_code:
            current.append(line)
            continue
        if not line.strip():
            if current:
                blocks.append("\n".join(current).strip())
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current).strip())
    return [b for b in blocks if b]


def _sliding_token_windows(text: str, window: int, overlap: int) -> list[str]:
    ids = _ENC.encode(text, disallowed_special=())
    if len(ids) <= window:
        return [text]
    step = max(1, window - overlap)
    out = []
    for start in range(0, len(ids), step):
        piece = ids[start : start + window]
        if not piece:
            break
        out.append(_ENC.decode(piece).strip())
        if start + window >= len(ids):
            break
    return [p for p in out if p]


def _split_long_block(block: str, max_body_tokens: int, overlap: int) -> list[str]:
    """Split an oversized paragraph/code block; every returned piece fits the budget."""
    if count_tokens(block) <= max_body_tokens:
        return [block]
    # Prefer line boundaries for code blocks and tables.
    out: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for line in block.splitlines():
        lt = count_tokens(line) + 1
        if lt > max_body_tokens:
            if buf:
                out.append("\n".join(buf).strip())
                buf, buf_tokens = [], 0
            out.extend(_sliding_token_windows(line, max_body_tokens, min(overlap, max_body_tokens // 4)))
            continue
        if buf and buf_tokens + lt > max_body_tokens:
            out.append("\n".join(buf).strip())
            buf, buf_tokens = [], 0
        buf.append(line)
        buf_tokens += lt
    if buf:
        out.append("\n".join(buf).strip())
    return [p for p in out if p]


def chunk_fixed(doc: dict[str, Any], *, window_tokens: int = 320, overlap_tokens: int = 64) -> list[Chunk]:
    pieces = _sliding_token_windows(doc["text"], window_tokens, overlap_tokens)
    chunks = []
    for i, piece in enumerate(pieces):
        text = piece.strip()
        if not text:
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{doc['doc_id']}::fixed::{i:03d}",
                doc_id=doc["doc_id"],
                doc_path=doc["doc_path"],
                title=doc["title"],
                section="",
                text=text,
                n_tokens=count_tokens(text),
                position=i,
                strategy="fixed",
            )
        )
    return chunks


def _parse_sections(title: str, text: str) -> list[tuple[list[str], str]]:
    """Return (heading_path, body) sections. Code fences are respected."""
    sections: list[tuple[list[str], str]] = []
    h2 = ""
    h3 = ""
    current_path = [title]
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append((list(current_path), body))

    for line in text.splitlines():
        if line.startswith("```") or line.startswith("~~~"):
            in_code = not in_code
            buf.append(line)
            continue
        if not in_code:
            m = HEADING_RE.match(line)
            if m and len(m.group(1)) in (2, 3):
                flush()
                buf = []
                level = len(m.group(1))
                heading = ANCHOR_RE.sub("", m.group(2)).strip()
                if level == 2:
                    h2, h3 = heading, ""
                else:
                    if not h2:
                        h2 = heading
                        h3 = ""
                    else:
                        h3 = heading
                current_path = [title, h2] + ([h3] if h3 else [])
                continue
        buf.append(line)
    flush()
    # Drop a leading section that only repeats the title/overview marker.
    return [(path, body) for path, body in sections if body.strip()]


def chunk_structure(
    doc: dict[str, Any],
    *,
    target_tokens: int = 380,
    max_tokens: int = 480,
    min_tokens: int = 80,
    overlap_tokens: int = 60,
) -> list[Chunk]:
    sections = _parse_sections(doc["title"], doc["text"])
    raw_chunks: list[tuple[str, str]] = []  # (section label, text)
    for path, body in sections:
        prefix = " > ".join(p for p in path if p)
        prefix_tokens = count_tokens(prefix)
        body_full = f"{prefix}\n{body}".strip()
        if count_tokens(body_full) <= max_tokens:
            raw_chunks.append((prefix, body_full))
            continue
        budget = max(120, target_tokens - prefix_tokens)
        hard_body_max = max(120, max_tokens - prefix_tokens)
        blocks = _split_fenced_blocks(body)
        pieces: list[str] = []
        buf: list[str] = []
        buf_tokens = 0
        for block in blocks:
            for piece in _split_long_block(block, hard_body_max, overlap_tokens):
                pt = count_tokens(piece)
                if buf and buf_tokens + pt + 2 > budget:
                    pieces.append("\n\n".join(buf).strip())
                    # overlap the tail of the previous piece to avoid cutting context
                    tail_ids = _ENC.encode("\n\n".join(buf), disallowed_special=())[-overlap_tokens:]
                    tail = _ENC.decode(tail_ids).strip() if overlap_tokens else ""
                    buf = [tail] if tail else []
                    buf_tokens = count_tokens(tail) if tail else 0
                    # An overlap must never push the next large piece past the hard cap.
                    if buf_tokens + pt + 2 > hard_body_max:
                        buf, buf_tokens = [], 0
                buf.append(piece)
                buf_tokens += pt + 2
        if buf:
            pieces.append("\n\n".join(buf).strip())
        for piece in pieces:
            if piece:
                raw_chunks.append((prefix, f"{prefix}\n{piece}".strip()))

    chunks: list[Chunk] = []
    for i, (section, text) in enumerate(raw_chunks):
        if not text.strip():
            continue
        chunks.append(
            Chunk(
                chunk_id=f"{doc['doc_id']}::struct::{i:03d}",
                doc_id=doc["doc_id"],
                doc_path=doc["doc_path"],
                title=doc["title"],
                section=section,
                text=text,
                n_tokens=count_tokens(text),
                position=i,
                strategy="structure",
            )
        )
    return chunks


def chunk_documents(docs: Iterable[dict[str, Any]], strategy: str = "structure", **kwargs: Any) -> list[Chunk]:
    if strategy == "fixed":
        return [c for d in docs for c in chunk_fixed(d, **{k: v for k, v in kwargs.items() if k in {"window_tokens", "overlap_tokens"}})]
    if strategy == "structure":
        allowed = {"target_tokens", "max_tokens", "min_tokens", "overlap_tokens"}
        return [c for d in docs for c in chunk_structure(d, **{k: v for k, v in kwargs.items() if k in allowed})]
    raise ValueError(f"unknown chunking strategy: {strategy!r}")


def chunk_plain_documents(documents: Iterable[dict[str, Any]], *, strategy: str = "fixed", window_tokens: int = 220, overlap_tokens: int = 40) -> list[Chunk]:
    """Chunk generic {id,text,metadata} documents (used for dynamic collections).

    With `strategy="whole"` or short documents each document is one chunk.
    """
    chunks: list[Chunk] = []
    for doc in documents:
        doc_id = str(doc["id"])
        meta = doc.get("metadata") or {}
        title = str(doc.get("title") or meta.get("title") or doc_id)
        text = str(doc["text"]).strip()
        pieces = [text] if strategy == "whole" else _sliding_token_windows(text, window_tokens, overlap_tokens)
        for i, piece in enumerate(pieces):
            piece = piece.strip()
            if not piece:
                continue
            ch = Chunk(
                chunk_id=f"{doc_id}::{i:03d}",
                doc_id=doc_id,
                doc_path=str(meta.get("doc_path") or doc_id),
                title=title,
                section=str(meta.get("section") or ""),
                text=piece,
                n_tokens=count_tokens(piece),
                position=i,
                strategy=strategy,
            )
            # Extra metadata is preserved in the serialized chunk.
            d = ch.to_dict()
            d["metadata"] = meta
            chunks.append(d)  # type: ignore[arg-type]
    return chunks
