"""Configuration loading for the gateway.

YAML is the source of truth; a handful of environment variables override the
pieces that change between local demo and Docker/hosted deployments.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from platform_shared.paths import find_repo_root

_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _gateway_root() -> Path:
    """Project folder root of this gateway, independent of cwd/import order."""
    return find_repo_root(Path(__file__))


def _resolve_config_path(
    explicit_path: str | os.PathLike[str] | None,
    *,
    root: Path,
) -> Path:
    """Resolve an explicit/default config path against the gateway project root.

    Defaults to ``<project>/configs/gateway.yaml``. Relative paths (``path`` or
    ``GATEWAY_CONFIG``) work from the gateway project folder, its workspace
    parent (e.g. ``llm-gateway/configs/gateway.hosted.yaml``) and the workspace
    root itself, preferring a candidate that exists.
    """
    raw_arg = explicit_path if explicit_path is not None else os.environ.get("GATEWAY_CONFIG")
    if not raw_arg:
        return root / "configs" / "gateway.yaml"
    raw = Path(raw_arg)
    if raw.is_absolute():
        return raw
    candidates = [Path.cwd() / raw, root / raw]
    if raw.parts and raw.parts[0] == root.name:
        candidates.append(root.parent / raw)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    # Fall back to the most likely intended location for a clear FileNotFoundError.
    if raw.parts and raw.parts[0] == root.name:
        return root.parent / raw
    return root / raw


def expand_env_placeholders(text: str) -> str:
    """Expand `${VAR}` and `${VAR:-default}` in config files.

    This lets a config file reference secrets (e.g. `${TOKENHARBOUR_API_KEY}`)
    without storing them in the file. Unset variables expand to the default or
    an empty string.
    """

    def _replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2) if match.group(2) is not None else ""
        return os.environ.get(name, default)

    return _ENV_PLACEHOLDER_RE.sub(_replace, text)


@dataclass
class ProviderConfig:
    name: str
    base_url: str
    model: str
    api_key: str = ""
    tier: str = "strong"
    input_cost_per_1m: float = 0.0
    output_cost_per_1m: float = 0.0
    timeout_s: float = 60.0
    max_context_tokens: int = 8192
    extra_headers: dict[str, str] = field(default_factory=dict)

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (
            prompt_tokens * self.input_cost_per_1m + completion_tokens * self.output_cost_per_1m
        ) / 1_000_000.0


@dataclass
class RoutingConfig:
    policy: str = "routed"
    strong_provider: str = "strong"
    cheap_provider: str = "cheap"
    strong_if_prompt_tokens_gte: int = 90
    strong_keywords: list[str] = field(default_factory=list)
    classification_keywords: list[str] = field(default_factory=list)
    escalate_on_invalid_json: bool = True


@dataclass
class RetryConfig:
    max_attempts: int = 3
    base_delay_s: float = 0.25
    max_delay_s: float = 2.0


@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 5
    cooldown_s: float = 10.0
    half_open_max_calls: int = 1


@dataclass
class SemanticCacheConfig:
    enabled: bool = False
    threshold: float = 0.93
    max_entries: int = 1024
    model: str = "BAAI/bge-small-en-v1.5"


@dataclass
class CacheConfig:
    enabled: bool = True
    backend: str = "memory"
    ttl_s: int = 3600
    max_entries: int = 4096
    only_temperature_zero: bool = True
    semantic: SemanticCacheConfig = field(default_factory=SemanticCacheConfig)


@dataclass
class StorageConfig:
    backend: str = "sqlite"
    sqlite_path: str = "artifacts/gateway/gateway.db"
    postgres_dsn: str = ""


@dataclass
class BudgetsConfig:
    backend: str = "memory"
    redis_url: str = "redis://127.0.0.1:6379/0"


@dataclass
class ApiKeyConfig:
    key: str
    id: str
    rpm: int = 60
    daily_budget_usd: float = 5.0


@dataclass
class GatewayConfig:
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    fallback_order: list[str] = field(default_factory=lambda: ["strong", "cheap"])
    providers: list[ProviderConfig] = field(default_factory=list)
    retry: RetryConfig = field(default_factory=RetryConfig)
    circuit_breaker: CircuitBreakerConfig = field(default_factory=CircuitBreakerConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    budgets: BudgetsConfig = field(default_factory=BudgetsConfig)
    api_keys: list[ApiKeyConfig] = field(default_factory=list)
    request_timeout_s: float = 120.0
    repo_root: Path = field(default_factory=_gateway_root)
    loaded_from: str = ""

    def provider(self, name: str) -> ProviderConfig | None:
        for p in self.providers:
            if p.name == name:
                return p
        return None

    def resolve_path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.repo_root / path

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, repo_root: Path | None = None) -> "GatewayConfig":
        root = repo_root or _gateway_root()
        rd = data.get("routing") or {}
        rules = rd.get("rules") or {}
        routing = RoutingConfig(
            policy=rd.get("policy", "routed"),
            strong_provider=rd.get("strong_provider", "strong"),
            cheap_provider=rd.get("cheap_provider", "cheap"),
            strong_if_prompt_tokens_gte=int(rules.get("strong_if_prompt_tokens_gte", 90)),
            strong_keywords=list(rules.get("strong_keywords") or []),
            classification_keywords=list(rules.get("classification_keywords") or []),
            escalate_on_invalid_json=bool(rules.get("escalate_on_invalid_json", True)),
        )
        providers = []
        for p in data.get("providers") or []:
            providers.append(
                ProviderConfig(
                    name=p["name"],
                    base_url=p["base_url"],
                    model=p.get("model", p["name"]),
                    api_key=p.get("api_key") or "",
                    tier=p.get("tier", "strong"),
                    input_cost_per_1m=float(p.get("input_cost_per_1m", 0.0)),
                    output_cost_per_1m=float(p.get("output_cost_per_1m", 0.0)),
                    timeout_s=float(p.get("timeout_s", 60.0)),
                    max_context_tokens=int(p.get("max_context_tokens", 8192)),
                    extra_headers=dict(p.get("extra_headers") or {}),
                )
            )
        rt = data.get("retry") or {}
        cb = data.get("circuit_breaker") or {}
        ca = data.get("cache") or {}
        sem = ca.get("semantic") or {}
        st = data.get("storage") or {}
        bu = data.get("budgets") or {}
        keys = [
            ApiKeyConfig(
                key=k["key"],
                id=k.get("id", k["key"][-6:]),
                rpm=int(k.get("rpm", 60)),
                daily_budget_usd=float(k.get("daily_budget_usd", 5.0)),
            )
            for k in (data.get("api_keys") or [])
        ]
        cfg = cls(
            routing=routing,
            fallback_order=list(data.get("fallback_order") or [p.name for p in providers]),
            providers=providers,
            retry=RetryConfig(
                max_attempts=int(rt.get("max_attempts", 3)),
                base_delay_s=float(rt.get("base_delay_s", 0.25)),
                max_delay_s=float(rt.get("max_delay_s", 2.0)),
            ),
            circuit_breaker=CircuitBreakerConfig(
                failure_threshold=int(cb.get("failure_threshold", 5)),
                cooldown_s=float(cb.get("cooldown_s", 10.0)),
                half_open_max_calls=int(cb.get("half_open_max_calls", 1)),
            ),
            cache=CacheConfig(
                enabled=bool(ca.get("enabled", True)),
                backend=ca.get("backend", "memory"),
                ttl_s=int(ca.get("ttl_s", 3600)),
                max_entries=int(ca.get("max_entries", 4096)),
                only_temperature_zero=bool(ca.get("only_temperature_zero", True)),
                semantic=SemanticCacheConfig(
                    enabled=bool(sem.get("enabled", False)),
                    threshold=float(sem.get("threshold", 0.93)),
                    max_entries=int(sem.get("max_entries", 1024)),
                    model=sem.get("model", "BAAI/bge-small-en-v1.5"),
                ),
            ),
            storage=StorageConfig(
                backend=st.get("backend", "sqlite"),
                sqlite_path=st.get("sqlite_path", "artifacts/gateway/gateway.db"),
                postgres_dsn=st.get("postgres_dsn", ""),
            ),
            budgets=BudgetsConfig(
                backend=bu.get("backend", "memory"),
                redis_url=bu.get("redis_url", "redis://127.0.0.1:6379/0"),
            ),
            api_keys=keys,
            repo_root=root,
        )
        cfg.apply_env_overrides()
        return cfg

    def apply_env_overrides(self) -> None:
        if os.environ.get("GATEWAY_POLICY"):
            self.routing.policy = os.environ["GATEWAY_POLICY"]
        if os.environ.get("GATEWAY_CACHE_ENABLED") is not None:
            self.cache.enabled = os.environ["GATEWAY_CACHE_ENABLED"].strip().lower() in {"1", "true", "yes", "on"}
        if os.environ.get("GATEWAY_STORAGE_BACKEND"):
            self.storage.backend = os.environ["GATEWAY_STORAGE_BACKEND"]
        if os.environ.get("GATEWAY_SQLITE_PATH"):
            self.storage.sqlite_path = os.environ["GATEWAY_SQLITE_PATH"]
        if os.environ.get("GATEWAY_POSTGRES_DSN"):
            self.storage.postgres_dsn = os.environ["GATEWAY_POSTGRES_DSN"]
        if os.environ.get("GATEWAY_BUDGETS_BACKEND"):
            self.budgets.backend = os.environ["GATEWAY_BUDGETS_BACKEND"]
        if os.environ.get("GATEWAY_REDIS_URL"):
            self.budgets.redis_url = os.environ["GATEWAY_REDIS_URL"]
        if os.environ.get("GATEWAY_API_KEYS_JSON"):
            raw = json.loads(os.environ["GATEWAY_API_KEYS_JSON"])
            self.api_keys = [
                ApiKeyConfig(
                    key=k["key"],
                    id=k.get("id", k["key"][-6:]),
                    rpm=int(k.get("rpm", 60)),
                    daily_budget_usd=float(k.get("daily_budget_usd", 5.0)),
                )
                for k in raw
            ]

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str] | None = None) -> "GatewayConfig":
        root = _gateway_root()
        cfg_path = _resolve_config_path(path, root=root)
        data = yaml.safe_load(expand_env_placeholders(cfg_path.read_text(encoding="utf-8"))) or {}
        cfg = cls.from_dict(data, repo_root=root)
        cfg.loaded_from = str(cfg_path)
        return cfg
