"""Configuration loading for the data analyst agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from platform_shared.paths import find_repo_root


def project_root() -> Path:
    """Root of the data-analyst project folder (found via pyproject.toml + configs/)."""
    return find_repo_root(Path(__file__))


def _resolve_config_path(explicit_path: str | os.PathLike[str] | None, *, root: Path) -> Path:
    """Resolve a config path from cwd or the project folder, preferring an existing file.

    Defaults to ``<project>/configs/analyst.yaml``. Relative ``path`` /
    ``ANALYST_CONFIG`` values work from the project folder, its parent workspace
    root and the workspace root itself (e.g. ``data-analyst/configs/analyst.yaml``).
    """
    raw_arg = explicit_path if explicit_path is not None else os.environ.get("ANALYST_CONFIG")
    if not raw_arg:
        return root / "configs" / "analyst.yaml"
    raw = Path(raw_arg)
    if raw.is_absolute():
        return raw
    candidates = [Path.cwd() / raw, root / raw]
    if raw.parts and raw.parts[0] == root.name:
        candidates.append(root.parent / raw)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if raw.parts and raw.parts[0] == root.name:
        return root.parent / raw
    return root / raw


@dataclass
class GatewaySettings:
    base_url: str = "http://127.0.0.1:8001/v1"
    api_key: str = "sk-local-dev"
    timeout_s: float = 180.0


@dataclass
class RagSettings:
    base_url: str = "http://127.0.0.1:8002"
    timeout_s: float = 120.0
    schema_collection: str = "spider_schema"
    examples_collection: str = "spider_examples"
    schema_mode: str = "hybrid"
    schema_top_k: int = 1
    examples_mode: str = "hybrid_rerank"
    examples_top_k: int = 3
    examples_candidate_k: int = 30
    examples_rerank_k: int = 10


@dataclass
class ModelSettings:
    name: str = "coder"
    temperature: float = 0.0
    max_tokens: int = 400
    self_correct_max_retries: int = 2


@dataclass
class SafetySettings:
    max_rows: int = 500
    timeout_s: float = 3.0
    max_sql_chars: int = 4000


@dataclass
class DataSettings:
    spider_dir: str = "../data/raw/spider"
    eval_subset: str = "data/eval_subset.jsonl"
    sample_size: int = 150
    sample_seed: int = 20261219


@dataclass
class AnalystConfig:
    gateway: GatewaySettings = field(default_factory=GatewaySettings)
    rag: RagSettings = field(default_factory=RagSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    safety: SafetySettings = field(default_factory=SafetySettings)
    data: DataSettings = field(default_factory=DataSettings)

    @property
    def root(self) -> Path:
        return project_root()

    @property
    def spider_path(self) -> Path:
        """Resolve the Spider raw-data directory (env > config > shared fallback)."""
        env = os.environ.get("SPIDER_DIR")
        candidates: list[Path] = []
        if env:
            candidates.append(Path(env))
        configured = Path(self.data.spider_dir)
        if configured.is_absolute():
            candidates.append(configured)
        else:
            candidates.append(self.root / configured)
            candidates.append(self.root / "data" / "raw" / "spider")
            candidates.append(self.root.parent / "data" / "raw" / "spider")
        for cand in candidates:
            if (cand / "validation.parquet").exists() and (cand / "spider_data" / "database").exists():
                return cand.resolve()
        # Return the first candidate so error messages point somewhere concrete.
        return candidates[0]

    @property
    def eval_subset_path(self) -> Path:
        p = Path(self.data.eval_subset)
        return p if p.is_absolute() else self.root / p

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "AnalystConfig":
        root = project_root()
        cfg_path = _resolve_config_path(path, root=root)
        raw: dict[str, Any] = {}
        if cfg_path.exists():
            raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        cfg = cls()
        for section_name in ("gateway", "rag", "model", "safety", "data"):
            section = raw.get(section_name) or {}
            target = getattr(cfg, section_name)
            for key, value in section.items():
                if hasattr(target, key):
                    setattr(target, key, value)
        # Environment overrides for deployment (never secrets committed to config).
        if os.environ.get("GATEWAY_BASE_URL"):
            cfg.gateway.base_url = os.environ["GATEWAY_BASE_URL"]
        if os.environ.get("GATEWAY_API_KEY"):
            cfg.gateway.api_key = os.environ["GATEWAY_API_KEY"]
        if os.environ.get("RAG_BASE_URL"):
            cfg.rag.base_url = os.environ["RAG_BASE_URL"]
        if os.environ.get("ANALYST_MODEL"):
            cfg.model.name = os.environ["ANALYST_MODEL"]
        return cfg
