"""Tests for the separate ``platform-shared`` package (metrics + path discovery)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import platform_shared  # noqa: E402
from platform_shared.metrics import (  # noqa: E402
    bootstrap_ci,
    cohens_kappa,
    mrr,
    ndcg_at_k,
    percentile,
    recall_at_k,
    safe_div,
    summarize_latencies,
)
from platform_shared.paths import find_repo_root  # noqa: E402


# ------------------------------------------------------------------- package origin
def test_platform_shared_imports_from_shared_package_src():
    path = Path(platform_shared.__file__).resolve()
    assert path.is_relative_to(_SRC.resolve()), f"imported {path}, expected under {_SRC.resolve()}"


# --------------------------------------------------------------------- metrics
def test_percentile_matches_numpy_style_linear_interpolation():
    assert percentile([], 50) == 0.0
    assert percentile([5.0], 95) == 5.0
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([1, 2, 3, 4], 25) == pytest.approx(1.75)
    assert percentile([1, 2, 3, 4], 100) == 4.0
    with pytest.raises(ValueError):
        percentile([1], 101)


def test_summarize_latencies():
    s = summarize_latencies([100, 200, 300, 400, 500])
    assert s["mean"] == 300.0
    assert s["p50"] == 300.0
    assert s["p95"] == pytest.approx(480.0)
    assert s["max"] == 500.0
    assert summarize_latencies([])["p95"] == 0.0


def test_ranking_metrics():
    assert recall_at_k(["a", "b", "c"], ["b", "z"], 2) == 0.5
    assert recall_at_k(["a"], [], 1) == 0.0
    assert mrr(["x", "a", "b"], ["a", "b"]) == 0.5
    assert mrr(["a"], ["a"]) == 1.0
    assert ndcg_at_k(["a", "b"], ["a", "b"], 2) == 1.0
    assert ndcg_at_k(["b", "a"], ["a", "b"], 2) == 1.0  # both relevant in top-2 -> ideal ranking
    assert ndcg_at_k(["x", "a", "b"], ["a", "b"], 2) == pytest.approx(0.3869, abs=1e-4)
    assert ndcg_at_k(["a", "x", "b"], ["a", "b"], 3) == pytest.approx(0.9197, abs=1e-4)
    assert ndcg_at_k(["x"], ["a"], 1) == 0.0
    # duplicate retrieved ids do not double count
    assert ndcg_at_k(["a", "a"], ["a", "b"], 2) < 1.0


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    vals = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    lo, hi = bootstrap_ci(vals, seed=42)
    assert 0.0 <= lo <= sum(vals) / len(vals) <= hi <= 1.0
    assert (lo, hi) == bootstrap_ci(vals, seed=42)
    assert bootstrap_ci([], seed=1) == (0.0, 0.0)
    assert bootstrap_ci([0.5], seed=1) == (0.5, 0.5)


def test_cohens_kappa():
    assert cohens_kappa(["yes", "no", "yes", "no"], ["yes", "no", "yes", "no"]) == 1.0
    # observed agreement 0.6, chance agreement 0.5 -> kappa 0.2
    a = ["y", "y", "y", "y", "y", "y", "y", "n", "n", "n"]
    b = ["y", "y", "y", "y", "n", "n", "n", "y", "n", "n"]
    assert cohens_kappa(a, b) == pytest.approx(0.2)
    assert cohens_kappa(["a"], ["b"]) == 0.0
    assert cohens_kappa(["a", "a"], ["a", "a"]) == 1.0
    with pytest.raises(ValueError):
        cohens_kappa(["a"], ["a", "b"])
    assert safe_div(4, 2) == 2.0 and safe_div(1, 0, default=-1) == -1


# ---------------------------------------------------------------- path helpers
def _fake_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'demo'\n", encoding="utf-8")
    (root / "configs").mkdir()
    nested = root / "src" / "pkg"
    nested.mkdir(parents=True)
    return nested


def test_find_repo_root_walks_up_to_project_markers(tmp_path, monkeypatch):
    monkeypatch.delenv("PLATFORM_ROOT", raising=False)
    nested = _fake_repo(tmp_path)
    module_file = nested / "config.py"
    module_file.write_text("", encoding="utf-8")
    assert find_repo_root(nested) == tmp_path.resolve()
    assert find_repo_root(module_file) == tmp_path.resolve()


def test_find_repo_root_honours_platform_root(tmp_path, monkeypatch):
    explicit = tmp_path / "app"
    (explicit / "configs").mkdir(parents=True)
    nested = _fake_repo(tmp_path / "repo")
    monkeypatch.setenv("PLATFORM_ROOT", str(explicit))
    assert find_repo_root(nested) == explicit.resolve()


def test_find_repo_root_falls_back_to_cwd_without_markers(tmp_path, monkeypatch):
    monkeypatch.delenv("PLATFORM_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    orphan = tmp_path / "somewhere" / "else"
    orphan.mkdir(parents=True)
    assert find_repo_root(orphan) == tmp_path.resolve()
