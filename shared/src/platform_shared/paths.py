"""Project path helpers.

Each of the three projects keeps its own ``pyproject.toml`` and ``configs/``
folder, so its project root is the nearest directory holding both. The search
starts from ``start`` (a caller's ``__file__`` is ideal) and walks up.
``PLATFORM_ROOT`` overrides discovery; the Docker images set it to ``/app``.
"""

from __future__ import annotations

import os
from pathlib import Path

_PROJECT_MARKERS = ("pyproject.toml", "configs")


def _is_project_root(path: Path) -> bool:
    return all((path / marker).exists() for marker in _PROJECT_MARKERS)


def find_repo_root(start: str | os.PathLike[str] | None = None) -> Path:
    env = os.environ.get("PLATFORM_ROOT")
    if env and Path(env).exists():
        return Path(env).resolve()

    here = Path(start).resolve() if start is not None else Path(__file__).resolve()
    if here.is_file():
        here = here.parent
    for candidate in (here, *here.parents):
        if _is_project_root(candidate):
            return candidate
    return Path.cwd().resolve()
