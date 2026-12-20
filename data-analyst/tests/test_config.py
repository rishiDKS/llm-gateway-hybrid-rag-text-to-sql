"""Project-folder configuration path tests."""

from __future__ import annotations

from pathlib import Path

from analyst.config import AnalystConfig, project_root


def test_config_anchors_to_repo_root_regardless_of_cwd(tmp_path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.delenv("ANALYST_CONFIG", raising=False)
    monkeypatch.delenv("PLATFORM_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    cfg = AnalystConfig.from_yaml()
    assert project_root() == repo_root.resolve()
    assert cfg.root == repo_root.resolve()
    assert cfg.eval_subset_path == repo_root.resolve() / "data" / "eval_subset.jsonl"
    assert cfg.eval_subset_path.is_file()
    assert cfg.model.name == "coder"


def test_relative_analyst_config_works_from_repo_and_workspace_roots(monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.delenv("PLATFORM_ROOT", raising=False)
    monkeypatch.setenv("ANALYST_CONFIG", "configs/analyst.yaml")

    monkeypatch.chdir(repo_root)
    assert AnalystConfig.from_yaml().root == repo_root.resolve()

    monkeypatch.chdir(repo_root.parent)
    cfg = AnalystConfig.from_yaml()
    assert cfg.root == repo_root.resolve()
    assert cfg.eval_subset_path == repo_root.resolve() / "data" / "eval_subset.jsonl"

    monkeypatch.setenv("ANALYST_CONFIG", f"{repo_root.name}/configs/analyst.yaml")
    monkeypatch.chdir(repo_root)
    assert AnalystConfig.from_yaml().model.name == "coder"
    monkeypatch.chdir(repo_root.parent)
    assert AnalystConfig.from_yaml().model.name == "coder"


def test_spider_dir_env_overrides_configured_default(tmp_path, monkeypatch):
    spider = tmp_path / "spider"
    (spider / "spider_data" / "database").mkdir(parents=True)
    (spider / "validation.parquet").write_bytes(b"placeholder")
    monkeypatch.setenv("SPIDER_DIR", str(spider))
    cfg = AnalystConfig()
    assert cfg.spider_path == spider.resolve()
