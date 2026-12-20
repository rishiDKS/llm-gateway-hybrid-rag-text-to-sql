"""Chunking and corpus-cleaning tests."""
from __future__ import annotations

from rag.corpus import (
    chunk_documents,
    chunk_fixed,
    chunk_plain_documents,
    chunk_structure,
    clean_markdown,
    count_tokens,
    normalize_ws,
    parse_frontmatter,
)


def _doc(text: str, *, title: str = "Test Page", doc_id: str = "test__page") -> dict:
    return {"doc_id": doc_id, "doc_path": "test/page.md", "title": title, "text": text}


def test_parse_frontmatter_and_clean_markdown_strip_site_markup():
    raw = (
        "---\ntitle: Pod Lifecycle\ncontent_type: concept\nweight: 30\n---\n\n"
        "# Pod Lifecycle\n\n"
        "Pods follow a defined lifecycle. See [the API reference](/docs/reference/x) for details.\n\n"
        "{{< note >}}\nA note with a [glossary term](https://example.com) inside.\n{{< /note >}}\n\n"
        "```yaml\napiVersion: v1\n```\n"
    )
    meta, body = parse_frontmatter(raw)
    assert meta["title"] == "Pod Lifecycle"
    assert body.startswith("# Pod Lifecycle")
    title, cleaned, meta2 = clean_markdown(raw)
    assert title == "Pod Lifecycle"
    assert meta2["weight"] == 30
    assert cleaned.startswith("Pods follow a defined lifecycle")
    # Markdown links are kept (the answer prompt reads them fine); site shortcodes are stripped.
    assert "[the API reference](/docs/reference/x)" in cleaned
    assert "{{<" not in cleaned and "{{</" not in cleaned
    assert "A note with a" in cleaned
    assert "apiVersion: v1" in cleaned


def test_structure_chunking_splits_on_headings_and_records_paths():
    body = (
        "## Alpha Section\n\n" + "Alpha sentence about widgets. " * 3 + "\n\n"
        "### Alpha Detail\n\n" + "Detail text about widgets and gadgets. " * 3 + "\n\n"
        "## Beta Section\n\n" + "Beta sentence about other things. " * 3 + "\n"
    )
    chunks = chunk_structure(_doc(body), target_tokens=380, max_tokens=480, overlap_tokens=60)
    assert len(chunks) >= 3
    sections = [c.section for c in chunks]
    assert any("Alpha Section" in s for s in sections)
    assert any("Alpha Section > Alpha Detail" in s for s in sections)
    assert any("Beta Section" in s for s in sections)
    assert all(c.strategy == "structure" for c in chunks)
    assert [c.chunk_id for c in chunks] == [f"test__page::struct::{i:03d}" for i in range(len(chunks))]
    assert all(c.text.startswith(c.section) for c in chunks)


def test_structure_chunking_respects_hard_token_cap_on_long_section():
    long_body = "## Long Section\n\n" + "\n\n".join(
        f"Paragraph {i}: " + ("Kubernetes schedules containers across nodes. " * 6) for i in range(25)
    )
    chunks = chunk_structure(_doc(long_body), target_tokens=120, max_tokens=200, overlap_tokens=20)
    assert len(chunks) > 3
    assert max(c.n_tokens for c in chunks) <= 200
    # Heading path is repeated at the start of every chunk from the same section
    assert all(c.text.startswith("Test Page > Long Section") for c in chunks)
    assert all(c.section == "Test Page > Long Section" for c in chunks)


def test_structure_chunking_does_not_treat_headings_inside_code_fences_as_sections():
    body = (
        "## Real Section\n\n"
        "Intro text.\n\n"
        "```bash\n# Not a heading that matters\n## Also inside fence\nkubectl get pods\n```\n\n"
        "Trailing prose.\n"
    )
    chunks = chunk_structure(_doc(body), target_tokens=380, max_tokens=480)
    assert len(chunks) == 1
    assert chunks[0].section == "Test Page > Real Section"
    assert "## Also inside fence" in chunks[0].text  # code content preserved verbatim


def test_fixed_chunking_windows_overlap_and_never_exceed_window():
    paragraph = " ".join(f"word{i}" for i in range(900))
    chunks = chunk_fixed(_doc(paragraph), window_tokens=120, overlap_tokens=24)
    assert len(chunks) >= 5
    assert all(c.n_tokens <= 120 for c in chunks)
    assert [c.chunk_id for c in chunks] == [f"test__page::fixed::{i:03d}" for i in range(len(chunks))]
    # consecutive windows overlap: a suffix of chunk i's words reappears as a prefix of chunk i+1's
    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    overlap_words = 0
    for k in range(min(len(first_words), len(second_words)), 0, -1):
        if first_words[-k:] == second_words[:k]:
            overlap_words = k
            break
    assert overlap_words >= 10, f"expected overlap between windows, got {overlap_words} words"


def test_fixed_chunking_short_document_is_single_chunk():
    chunks = chunk_fixed(_doc("short text here"), window_tokens=320, overlap_tokens=64)
    assert len(chunks) == 1
    assert chunks[0].text == "short text here"


def test_chunk_documents_dispatch_and_unknown_strategy():
    docs = [_doc("## A\n\n" + "text " * 50)]
    struct = chunk_documents(docs, strategy="structure", target_tokens=100, max_tokens=140)
    fixed = chunk_documents(docs, strategy="fixed", window_tokens=60, overlap_tokens=10)
    assert all(c.strategy == "structure" for c in struct)
    assert all(c.strategy == "fixed" for c in fixed)
    try:
        chunk_documents(docs, strategy="semantic")
    except ValueError as exc:
        assert "unknown chunking strategy" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_plain_documents_keep_metadata_and_support_whole_and_fixed():
    docs = [
        {"id": "t1", "text": "CREATE TABLE singer (id INT, name TEXT)", "metadata": {"db": "music", "kind": "schema"}},
        {"id": "t2", "text": " ".join(f"tok{i}" for i in range(400)), "title": "Long doc", "metadata": {"db": "music"}},
    ]
    whole = chunk_plain_documents(docs, strategy="whole")
    assert [c["doc_id"] for c in whole] == ["t1", "t2"]
    assert whole[0]["metadata"] == {"db": "music", "kind": "schema"}
    assert whole[1]["title"] == "Long doc"
    fixed = chunk_plain_documents(docs, strategy="fixed", window_tokens=80, overlap_tokens=16)
    assert len([c for c in fixed if c["doc_id"] == "t2"]) > 1
    assert all(c["n_tokens"] <= 80 for c in fixed)
    assert all(c["metadata"]["db"] == "music" for c in fixed)


def test_token_counting_and_whitespace_normalisation():
    assert count_tokens("") == 0
    assert count_tokens("hello world") >= 2
    assert normalize_ws("  a\n\n b\tc  ") == "a b c"
