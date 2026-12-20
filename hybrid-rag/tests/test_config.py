"""Project-folder configuration path tests."""

from __future__ import annotations

from pathlib import Path

from rag.config import RagConfig, project_root


def test_config_paths_anchor_to_repo_root_regardless_of_cwd(tmp_path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.delenv("RAG_CONFIG", raising=False)
    monkeypatch.delenv("PLATFORM_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    cfg = RagConfig.from_yaml()
    assert project_root() == repo_root.resolve()
    assert cfg.root == repo_root.resolve()
    assert cfg.corpus_path == repo_root.resolve() / "data" / "corpus"
    assert cfg.index_path == repo_root.resolve() / "data" / "index"
    assert cfg.corpus_path.is_dir()


def test_relative_rag_config_works_from_repo_and_workspace_roots(monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.delenv("PLATFORM_ROOT", raising=False)
    monkeypatch.setenv("RAG_CONFIG", "configs/rag.yaml")

    monkeypatch.chdir(repo_root)
    assert RagConfig.from_yaml().root == repo_root.resolve()

    monkeypatch.chdir(repo_root.parent)
    cfg = RagConfig.from_yaml()
    assert cfg.root == repo_root.resolve()
    assert cfg.corpus_path == repo_root.resolve() / "data" / "corpus"

    monkeypatch.setenv("RAG_CONFIG", f"{repo_root.name}/configs/rag.yaml")
    monkeypatch.chdir(repo_root)
    assert RagConfig.from_yaml().root == repo_root.resolve()
    monkeypatch.chdir(repo_root.parent)
    assert RagConfig.from_yaml().root == repo_root.resolve()
