#!/usr/bin/env python
"""Run every package's pytest suite in its own process.

Each project folder keeps a ``tests/conftest.py`` and imports it as a top-level
``conftest`` module. Running all suites in one pytest process makes those
same-named modules collide (the first one imported wins). This wrapper runs
one suite at a time from that folder with its own ``src/`` first on PYTHONPATH,
and fails if any suite fails. The shared-package suite runs the same way from
``shared/``. All four packages are installed editable in the workspace venv
(``platform-shared`` first, then the three projects, which depend on it).

Usage:
    python scripts/test_all.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUITES = (
    ("shared (platform-shared)", "shared"),
    ("llm-gateway", "llm-gateway"),
    ("hybrid-rag", "hybrid-rag"),
    ("data-analyst", "data-analyst"),
)


def main() -> int:
    failed: list[str] = []
    for label, rel in SUITES:
        root = ROOT / rel
        env = dict(os.environ)
        py_path = str(root / "src")
        if env.get("PYTHONPATH"):
            py_path = py_path + os.pathsep + env["PYTHONPATH"]
        env["PYTHONPATH"] = py_path
        env["PYTHONIOENCODING"] = "utf-8"
        print(f"\n== {label} ({rel}/tests) ==", flush=True)
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "tests", "-q"],
            cwd=root,
            env=env,
        )
        if result.returncode != 0:
            failed.append(label)

    print()
    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print(f"All {len(SUITES)} suites passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
