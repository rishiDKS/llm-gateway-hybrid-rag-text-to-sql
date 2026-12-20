#!/usr/bin/env python
"""Verify the shared-workspace package layout.

Checks that:
  * ``shared/`` is the single home of ``platform_shared`` and the imported
    package resolves inside ``shared/src/platform_shared``;
  * none of the three project folders carries a vendored copy of
    ``platform_shared`` or a copy of its test file;
  * each project's ``pyproject.toml`` declares the ``platform-shared``
    dependency.

Usage:
    python scripts/check_shared_layout.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECTS = ("llm-gateway", "hybrid-rag", "data-analyst")
SHARED_MODULES = ("__init__.py", "clients.py", "metrics.py", "paths.py")


def main() -> int:
    package_src = (ROOT / "shared" / "src" / "platform_shared").resolve()
    problems: list[str] = []

    if not (ROOT / "shared" / "pyproject.toml").is_file():
        problems.append("shared/pyproject.toml is missing")
    for module in SHARED_MODULES:
        if not (package_src / module).is_file():
            problems.append(f"shared/src/platform_shared/{module} is missing")
    if not (ROOT / "shared" / "tests" / "test_platform_shared.py").is_file():
        problems.append("shared/tests/test_platform_shared.py is missing")

    import platform_shared  # imported after the file checks for a clear error when uninstalled

    imported = Path(platform_shared.__file__).resolve()
    if not imported.is_relative_to(package_src):
        problems.append(f"platform_shared imported from {imported}, expected under {package_src}")

    for project in PROJECTS:
        project_root = ROOT / project
        if (project_root / "src" / "platform_shared").exists():
            problems.append(f"{project}/src/platform_shared exists (vendored copy not allowed in shared-workspace)")
        if (project_root / "tests" / "test_platform_shared.py").exists():
            problems.append(f"{project}/tests/test_platform_shared.py exists (shared tests live only in shared/tests)")
        pyproject = (project_root / "pyproject.toml").read_text(encoding="utf-8")
        if '"platform-shared' not in pyproject:
            problems.append(f"{project}/pyproject.toml does not declare the platform-shared dependency")
        dockerfile = (project_root / "Dockerfile").read_text(encoding="utf-8")
        if "COPY shared /app/shared" not in dockerfile or "-e /app/shared" not in dockerfile:
            problems.append(f"{project}/Dockerfile does not copy and install shared/ into /app/shared")

    if problems:
        for problem in problems:
            print(f"[FAIL] {problem}")
        return 1
    print(
        f"[PASS] platform_shared imports from {imported}; "
        f"{len(PROJECTS)} projects declare platform-shared; no vendored copies"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
