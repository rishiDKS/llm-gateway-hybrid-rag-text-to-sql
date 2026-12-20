"""Fetch the pinned Kubernetes documentation corpus.

Source: kubernetes/website on GitHub, pinned to one commit so results are
reproducible. We take every Markdown page under content/en/docs/concepts
(landing `_index.md` pages are skipped). The pages are real upstream docs and
contain Hugo shortcodes, front matter, HTML, code fences and tables, which the
cleaning step in `rag.corpus` deals with.

Usage:
  python scripts/fetch_corpus.py            # fetch missing pages + write manifest
  python scripts/fetch_corpus.py --force    # re-download everything

Output:
  data/corpus/docs/<path relative to content/en/docs/concepts/>
  data/corpus/manifest.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "corpus"
REPO = "kubernetes/website"
COMMIT = "11d429727d28a840af686364573c5fee0f3f3b9c"
PREFIX = "content/en/docs/concepts/"
LICENSE_NOTE = (
    "Kubernetes documentation content is licensed under CC BY 4.0 "
    "(https://github.com/kubernetes/website/blob/main/LICENSE). "
    "Fetched from kubernetes/website at commit " + COMMIT + "."
)


def list_pages(client: httpx.Client) -> list[dict]:
    url = f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"
    resp = client.get(url, headers={"User-Agent": "hybrid-rag-corpus-fetch"})
    resp.raise_for_status()
    tree = resp.json()
    if tree.get("truncated"):
        raise RuntimeError("GitHub tree response was truncated; refusing to guess the corpus")
    pages = []
    for entry in tree["tree"]:
        path = entry["path"]
        if entry["type"] != "blob" or not path.startswith(PREFIX) or not path.endswith(".md"):
            continue
        if path.rsplit("/", 1)[-1] == "_index.md":
            continue
        pages.append({"repo_path": path, "rel_path": path[len(PREFIX):], "size": entry.get("size", 0)})
    pages.sort(key=lambda p: p["rel_path"])
    return pages


def fetch_one(client: httpx.Client, page: dict, out_dir: Path, *, force: bool = False) -> dict:
    dest = out_dir / "docs" / page["rel_path"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    urls = [
        f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{page['repo_path']}",
        f"https://cdn.jsdelivr.net/gh/{REPO}@{COMMIT}/{page['repo_path']}",
    ]
    if dest.exists() and not force:
        data = dest.read_bytes()
        source_url = page["repo_path"]
    else:
        last_exc: Exception | None = None
        data = b""
        source_url = ""
        for url in urls:
            try:
                resp = client.get(url, timeout=60.0, headers={"User-Agent": "hybrid-rag-corpus-fetch"})
                resp.raise_for_status()
                data = resp.content
                source_url = url
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
        else:
            raise RuntimeError(f"failed to download {page['repo_path']}: {last_exc}")
        dest.write_bytes(data)
    return {
        "doc_id": page["rel_path"][:-3].replace("/", "__"),
        "rel_path": page["rel_path"],
        "repo_path": page["repo_path"],
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "source_url": source_url,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with httpx.Client(follow_redirects=True) as client:
        pages = list_pages(client)
        if len(pages) < 50:
            sys.exit(f"unexpectedly few pages in tree: {len(pages)}")
        results: list[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(fetch_one, client, p, out_dir, force=args.force) for p in pages]
            for i, fut in enumerate(futures, 1):
                results.append(fut.result())
                if i % 25 == 0 or i == len(futures):
                    print(f"fetched {i}/{len(futures)} pages", flush=True)
    results.sort(key=lambda r: r["rel_path"])
    manifest = {
        "repo": REPO,
        "commit": COMMIT,
        "source_prefix": PREFIX,
        "license": LICENSE_NOTE,
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_docs": len(results),
        "total_bytes": sum(r["bytes"] for r in results),
        "docs": results,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"done: {manifest['num_docs']} docs, {manifest['total_bytes']/1024:.0f} KB in {time.time()-started:.1f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
