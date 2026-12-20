"""One-command local setup for the three-project AI platform.

Run from the workspace root with any Python 3.11+ interpreter:

    python scripts/bootstrap.py                 # everything (idempotent)
    python scripts/bootstrap.py --skip-models   # data/corpus/index only
    python scripts/bootstrap.py --check         # report what is present, download nothing
    python scripts/bootstrap.py --force-index   # rebuild RAG indexes even if present

Steps
  1. pip install the separate shared package (shared/, distribution platform-shared)
     and then the three project packages in editable mode (llm-gateway, hybrid-rag,
     data-analyst); each project depends on platform-shared>=0.1
  2. download llama.cpp b13435 CPU build (Windows x64) into vendor/llama/       [~30 MB zip]
  3. download the three Qwen2.5 GGUF models into vendor/models/                 [~5.4 GB]
  4. download Spider (parquet train/validation + spider_data.zip) into data/raw/spider/
     and prune the test-only databases that no project needs                   [~1.2 GB]
  5. fetch the pinned Kubernetes docs corpus into hybrid-rag/data/corpus/       [169 pages]
  6. download the Hugging Face embedding + reranker models (honours HF_HOME)
  7. build both K8s RAG indexes (structure + fixed chunking)
  8. build the deterministic 150-question Spider eval subset

Notes
  * Every step is skipped when its output already exists, so re-running is safe.
  * Large folders can live on another drive via directory junctions/symlinks:
    `vendor/models` and `data/raw` in this workspace are junctions to E:\\OpenCodeData.
    The script writes through whatever path exists; create junctions before running if needed.
  * The local model servers target Windows x64 (the llama.cpp release asset is win-cpu-x64).
    On Linux/macOS use Docker (see README) or install llama.cpp yourself with the same model files.
  * No secrets are needed: everything runs locally on CPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"

LLAMA_VERSION = "b13435"
LLAMA_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_VERSION}/llama-{LLAMA_VERSION}-bin-win-cpu-x64.zip"
LLAMA_DIR = ROOT / "vendor" / "llama"

MODELS = {
    "qwen2.5-3b-instruct-q4_k_m.gguf": "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf",
    "qwen2.5-1.5b-instruct-q4_k_m.gguf": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "qwen2.5-coder-3b-instruct-q4_k_m.gguf": "https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct-GGUF/resolve/main/qwen2.5-coder-3b-instruct-q4_k_m.gguf",
}
MODELS_DIR = ROOT / "vendor" / "models"

SPIDER_DIR = ROOT / "data" / "raw" / "spider"
SPIDER_PARQUET = {
    "train.parquet": "https://huggingface.co/datasets/xlangai/spider/resolve/main/spider/train-00000-of-00001.parquet",
    "validation.parquet": "https://huggingface.co/datasets/xlangai/spider/resolve/main/spider/validation-00000-of-00001.parquet",
}
# Official Spider dataset link from https://yale-lily.github.io/spider (Google Drive, 196 MB zip).
SPIDER_DRIVE_ID = "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"
SPIDER_ZIP_URL = f"https://drive.google.com/uc?export=download&id={SPIDER_DRIVE_ID}"
# The six "train_others" databases are kept so the schema collection has 166 docs (matches results).
EXTRA_KEEP_DBS = {"academic", "geo", "imdb", "restaurants", "scholar", "yelp"}


def log(msg: str) -> None:
    print(f"[bootstrap] {msg}", flush=True)


def venv_python() -> Path:
    return VENV_PY if VENV_PY.exists() else Path(sys.executable)


def run(cmd: list[str], *, cwd: Path = ROOT, env: dict[str, str] | None = None) -> None:
    log("$ " + " ".join(str(c) for c in cmd[:6]) + (" ..." if len(cmd) > 6 else ""))
    proc = subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=env)
    if proc.returncode != 0:
        raise SystemExit(f"command failed with exit code {proc.returncode}: {' '.join(str(c) for c in cmd[:4])}")


# --------------------------------------------------------------------- downloads
def download(url: str, dest: Path, *, min_bytes: int = 1024, timeout_s: float = 120.0) -> None:
    if dest.exists() and dest.stat().st_size >= min_bytes:
        log(f"exists, skipping: {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"downloading {url[:96]} -> {dest.relative_to(ROOT)}")
    started = time.time()
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(timeout_s, connect=30.0)) as client:
        with client.stream("GET", url) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length") or 0)
            done = 0
            last = 0.0
            with tmp.open("wb") as f:
                for chunk in r.iter_bytes(1024 * 512):
                    f.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if now - last >= 2.0:
                        last = now
                        if total:
                            log(f"  {done / 1e6:.1f}/{total / 1e6:.1f} MB ({100 * done / total:.0f}%)")
                        else:
                            log(f"  {done / 1e6:.1f} MB")
    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"download too small ({tmp}): {url}")
    tmp.replace(dest)
    log(f"  done in {time.time() - started:.1f}s ({dest.stat().st_size / 1e6:.1f} MB)")


def download_google_drive(file_id: str, dest: Path, *, timeout_s: float = 120.0) -> None:
    """Download a large public Google Drive file, confirming the virus-scan warning form."""
    if dest.exists() and dest.stat().st_size > 50_000_000:
        log(f"exists, skipping: {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    log(f"resolving {url}")
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        r = client.get(url)
        r.raise_for_status()
        target = str(r.url)
        if "text/html" in r.headers.get("content-type", ""):
            form = re.search(r'<form[^>]+action="([^"]+)"[^>]*>(.*?)</form>', r.text, re.S)
            if not form:
                raise RuntimeError("Google Drive confirmation form not found; download spider_data.zip manually")
            action = form.group(1).replace("&amp;", "&")
            fields = dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"', form.group(2)))
            fields.pop("submit", None)
            target = action
            log(f"confirming Google Drive download for spider_data.zip ({fields.get('uuid', '')[:8]})")
            started = time.time()
            with client.stream("GET", action, params=fields, timeout=httpx.Timeout(timeout_s, connect=30.0)) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                done = 0
                with tmp.open("wb") as f:
                    for chunk in resp.iter_bytes(1024 * 512):
                        f.write(chunk)
                        done += len(chunk)
                        if done % (50 * 1024 * 1024) < 1024 * 512:
                            log(f"  {done / 1e6:.1f}/{total / 1e6:.1f} MB")
    if not tmp.exists() or tmp.stat().st_size < 50_000_000:
        raise RuntimeError("spider_data.zip download looks incomplete; retry or download it manually from yale-lily.github.io/spider")
    tmp.replace(dest)
    log(f"  saved {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")


# ------------------------------------------------------------------------ steps
def step_pip() -> None:
    py = venv_python()
    log(f"installing shared package and local project packages with {py}")
    # shared/ must be installed first so the projects' platform-shared>=0.1
    # dependency resolves to the local editable package instead of PyPI.
    run([py, "-m", "pip", "install", "-q", "-e", "shared"])
    run([py, "-m", "pip", "install", "-q", "-e", "llm-gateway[eval]", "-e", "hybrid-rag", "-e", "data-analyst[dev]", "pytest", "pytest-asyncio"])


def step_llama() -> None:
    if (LLAMA_DIR / "llama-server.exe").exists():
        log("llama-server.exe present, skipping download")
        return
    if sys.platform != "win32":
        log("not Windows: skipping llama.cpp Windows binary; install llama.cpp manually or use Docker")
        return
    zip_path = LLAMA_DIR / "llama-cpu.zip"
    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    download(LLAMA_URL, zip_path, min_bytes=1_000_000)
    log(f"extracting {zip_path.name} -> vendor/llama/")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(LLAMA_DIR)
    if not (LLAMA_DIR / "llama-server.exe").exists():
        raise RuntimeError("llama-server.exe missing after extracting llama.cpp zip")


def step_models() -> None:
    for name, url in MODELS.items():
        download(url, MODELS_DIR / name, min_bytes=100_000_000)


def step_spider() -> None:
    SPIDER_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in SPIDER_PARQUET.items():
        download(url, SPIDER_DIR / name, min_bytes=50_000)
    data_dir = SPIDER_DIR / "spider_data"
    if (data_dir / "database").exists() and (data_dir / "tables.json").exists():
        n = sum(1 for p in (data_dir / "database").iterdir() if p.is_dir())
        log(f"spider_data present ({n} databases), skipping zip")
        return
    zip_path = SPIDER_DIR / "spider_data.zip"
    download_google_drive(SPIDER_DRIVE_ID, zip_path)
    log("extracting spider_data.zip (keeping train/validation/train_others databases only)")
    tmp_dir = SPIDER_DIR / "_extract"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        kept = [n for n in names if not n.endswith("/")]
        log(f"  zip contains {len(kept)} files")
        zf.extractall(tmp_dir)
    src = tmp_dir / "spider_data" if (tmp_dir / "spider_data").exists() else tmp_dir
    # Determine which databases to keep from the parquet splits (+ the six train_others DBs).
    keep: set[str] = set(EXTRA_KEEP_DBS)
    try:
        import pyarrow.parquet as pq  # type: ignore

        for name in ("train.parquet", "validation.parquet"):
            col = pq.read_table(SPIDER_DIR / name, columns=["db_id"]).column(0).to_pylist()
            keep.update(col)
    except Exception as exc:  # noqa: BLE001
        log(f"  could not read parquet db ids ({exc}); keeping all databases")
        keep = set()
    if data_dir.exists():
        shutil.rmtree(data_dir)
    shutil.move(str(src), str(data_dir))
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    db_root = data_dir / "database"
    if keep and db_root.exists():
        removed = 0
        for db_dir in list(db_root.iterdir()):
            if db_dir.is_dir() and db_dir.name not in keep:
                shutil.rmtree(db_dir, ignore_errors=True)
                removed += 1
        log(f"  pruned {removed} test-only databases (kept {sum(1 for p in db_root.iterdir() if p.is_dir())})")
    zip_path.unlink(missing_ok=True)
    log("spider_data ready")


def step_corpus() -> None:
    manifest = ROOT / "hybrid-rag" / "data" / "corpus" / "manifest.json"
    if manifest.exists():
        try:
            n = json.loads(manifest.read_text(encoding="utf-8")).get("num_docs")
            log(f"K8s corpus present ({n} docs), skipping fetch (use hybrid-rag/scripts/fetch_corpus.py --force to refresh)")
            return
        except Exception:  # noqa: BLE001
            pass
    run([venv_python(), ROOT / "hybrid-rag" / "scripts" / "fetch_corpus.py"], cwd=ROOT / "hybrid-rag")


def step_hf_models() -> None:
    log("ensuring Hugging Face models are downloaded (bge-small-en-v1.5 + ms-marco-MiniLM-L-6-v2; honours HF_HOME)")
    code = (
        "from sentence_transformers import SentenceTransformer, CrossEncoder\n"
        "SentenceTransformer('BAAI/bge-small-en-v1.5')\n"
        "CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')\n"
        "print('hf models ready')\n"
    )
    run([venv_python(), "-c", code], cwd=ROOT / "hybrid-rag")


def step_index(force: bool) -> None:
    index_dir = ROOT / "hybrid-rag" / "data" / "index"
    have = all((index_dir / name / "meta.json").exists() for name in ("k8s_docs", "k8s_docs_fixed"))
    if have and not force:
        log("RAG indexes present, skipping build (use --force-index to rebuild)")
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "hybrid-rag" / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env["PYTHONIOENCODING"] = "utf-8"
    run([venv_python(), "-m", "rag.cli", "build-index"], cwd=ROOT / "hybrid-rag", env=env)


def step_subset() -> None:
    subset = ROOT / "data-analyst" / "data" / "eval_subset.jsonl"
    if subset.exists() and subset.with_name("eval_subset_stats.json").exists():
        log("Spider eval subset present, skipping build")
        return
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "data-analyst" / "src"), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    run([venv_python(), ROOT / "data-analyst" / "scripts" / "build_eval_subset.py"], cwd=ROOT, env=env)


def check() -> dict[str, Any]:
    index_dir = ROOT / "hybrid-rag" / "data" / "index"
    manifest = ROOT / "hybrid-rag" / "data" / "corpus" / "manifest.json"
    info: dict[str, Any] = {
        "llama_server": (LLAMA_DIR / "llama-server.exe").exists(),
        "models": {name: (MODELS_DIR / name).exists() for name in MODELS},
        "spider_parquet": {name: (SPIDER_DIR / name).exists() for name in SPIDER_PARQUET},
        "spider_databases": len([p for p in (SPIDER_DIR / "spider_data" / "database").glob("*") if p.is_dir()]) if (SPIDER_DIR / "spider_data" / "database").exists() else 0,
        "k8s_corpus_docs": json.loads(manifest.read_text(encoding="utf-8")).get("num_docs") if manifest.exists() else 0,
        "rag_indexes": {name: (index_dir / name / "meta.json").exists() for name in ("k8s_docs", "k8s_docs_fixed")},
        "eval_subset": (ROOT / "data-analyst" / "data" / "eval_subset.jsonl").exists(),
        "hf_home": os.environ.get("HF_HOME", "(default ~/.cache/huggingface)"),
    }
    print(json.dumps(info, indent=2))
    return info


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="report what is present and exit")
    parser.add_argument("--skip-pip", action="store_true")
    parser.add_argument("--skip-llama", action="store_true")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--skip-data", action="store_true")
    parser.add_argument("--skip-corpus", action="store_true")
    parser.add_argument("--skip-index", action="store_true")
    parser.add_argument("--skip-subset", action="store_true")
    parser.add_argument("--force-index", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
        return
    started = time.time()
    if not args.skip_pip:
        step_pip()
    if not args.skip_llama:
        step_llama()
    if not args.skip_models:
        step_models()
    if not args.skip_data:
        step_spider()
    if not args.skip_corpus:
        step_corpus()
    if not (args.skip_index or args.skip_models):
        step_hf_models()
    if not args.skip_index:
        step_index(args.force_index)
    if not args.skip_subset:
        step_subset()
    log(f"bootstrap complete in {time.time() - started:.1f}s")
    check()


if __name__ == "__main__":
    main()
