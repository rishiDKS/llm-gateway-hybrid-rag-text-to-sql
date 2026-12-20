from __future__ import annotations

from pathlib import Path

import pytest

from conftest import make_config
from gateway.config import GatewayConfig
from gateway.routing import RouteRequest, RuleRouter, extracted_json_valid
from gateway.schemas import ChatCompletionRequest


def build_router(**kwargs) -> RuleRouter:
    cfg = make_config(**kwargs)
    return RuleRouter(cfg.routing, {p.name: p for p in cfg.providers})


def req(content: str, system: str | None = None, **kwargs) -> RouteRequest:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})
    return RouteRequest(messages=messages, max_tokens=64, response_format=kwargs.get("response_format"))


def test_math_keywords_route_to_strong():
    r = build_router()
    d = r.decide(req("Natalia sold 48 clips in April and half as many in May. How many clips did she sell altogether?"))
    assert d.provider == "strong"
    assert "reasoning keywords" in d.reason
    assert "how many" in d.features["strong_keyword_hits"]


def test_classification_with_short_review_routes_to_cheap():
    r = build_router()
    d = r.decide(req("Classify the sentiment: I loved this movie.", system="You are a helpful assistant."))
    assert d.provider == "cheap"
    assert d.policy == "routed"
    assert "classification" in d.reason


def test_long_system_prompt_does_not_force_strong():
    r = build_router(strong_if_tokens=20)
    long_system = "You are a careful classifier. " * 30
    d = r.decide(req("Classify the sentiment: great film", system=long_system))
    assert d.provider == "cheap"
    assert d.features["user_tokens"] < 20


def test_long_user_prompt_routes_to_strong():
    r = build_router(strong_if_tokens=20)
    d = r.decide(req("word " * 40))
    assert d.provider == "strong"
    assert "user prompt tokens" in d.reason


def test_always_policies_override_signals():
    assert build_router(policy="always_strong").decide(req("Classify sentiment: good")).provider == "strong"
    assert build_router(policy="always_cheap").decide(req("How many apples altogether?")).provider == "cheap"


def test_unknown_policy_raises():
    r = build_router()
    r.config.policy = "bogus"
    with pytest.raises(ValueError, match="unknown routing policy"):
        r.decide(req("hello"))


def test_features_only_inspect_last_user_message():
    r = build_router()
    messages = [
        {"role": "system", "content": "Calculate carefully."},
        {"role": "user", "content": "First question: how many?"},
        {"role": "assistant", "content": "3"},
        {"role": "user", "content": "Thanks, classify the sentiment of this review as positive or negative: wonderful."},
    ]
    d = r.decide(RouteRequest(messages=messages, max_tokens=32))
    assert d.provider == "cheap"
    assert d.features["strong_keyword_hits"] == []


def test_json_validation_helper():
    assert extracted_json_valid('{"a": 1}')
    assert extracted_json_valid('```json\n{"a": 1}\n```')
    assert extracted_json_valid("[1, 2]")
    assert not extracted_json_valid("not json")
    assert not extracted_json_valid('"just a string"')
    assert not extracted_json_valid(None)
    assert not extracted_json_valid("")


def test_config_expands_env_placeholders(tmp_path, monkeypatch):
    import yaml

    from gateway.config import expand_env_placeholders

    assert expand_env_placeholders("a=${FOO} b=${MISSING} c=${MISSING:-fallback}") == "a= b= c=fallback"
    monkeypatch.setenv("MY_TEST_KEY", "sk-secret-123")
    cfg_file = tmp_path / "hosted.yaml"
    cfg_file.write_text(
        yaml.safe_dump(
            {
                "providers": [
                    {
                        "name": "strong",
                        "base_url": "https://api.example.test/v1",
                        "model": "hosted-model",
                        "api_key": "${MY_TEST_KEY}",
                        "tier": "strong",
                        "input_cost_per_1m": 1.0,
                        "output_cost_per_1m": 2.0,
                    },
                    {
                        "name": "cheap",
                        "base_url": "https://api.example.test/v1",
                        "model": "hosted-model-small",
                        "api_key": "${UNSET_KEY}",
                    },
                ],
                "api_keys": [{"key": "sk-x", "id": "x"}],
            }
        ),
        encoding="utf-8",
    )
    cfg = GatewayConfig.from_yaml(cfg_file)
    assert cfg.provider("strong").api_key == "sk-secret-123"
    assert cfg.provider("cheap").api_key == ""
    assert cfg.loaded_from == str(cfg_file)
    assert cfg.fallback_order == ["strong", "cheap"]


def test_default_config_yaml_roundtrip():
    cfg = GatewayConfig.from_yaml()
    assert cfg.routing.strong_provider == "strong"
    assert cfg.provider("cheap").tier == "cheap"
    assert cfg.fallback_order == ["strong", "cheap"]
    req_model = ChatCompletionRequest(model="auto", messages=[{"role": "user", "content": "Classify sentiment: good"}])
    assert req_model.effective_max_tokens() == 512


def test_default_config_anchors_to_gateway_repo_not_cwd(tmp_path, monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    monkeypatch.delenv("GATEWAY_CONFIG", raising=False)
    monkeypatch.delenv("PLATFORM_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    cfg = GatewayConfig.from_yaml()
    assert cfg.repo_root == repo_root.resolve()
    assert Path(cfg.loaded_from).resolve() == (repo_root / "configs" / "gateway.yaml").resolve()


def test_relative_gateway_config_works_from_repo_and_workspace_roots(monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    expected = (repo_root / "configs" / "gateway.docker.yaml").resolve()
    monkeypatch.delenv("PLATFORM_ROOT", raising=False)
    monkeypatch.setenv("GATEWAY_CONFIG", "configs/gateway.docker.yaml")

    monkeypatch.chdir(repo_root)
    cfg = GatewayConfig.from_yaml()
    assert Path(cfg.loaded_from).resolve() == expected
    assert cfg.repo_root == repo_root.resolve()

    monkeypatch.chdir(repo_root.parent)
    cfg = GatewayConfig.from_yaml()
    assert Path(cfg.loaded_from).resolve() == expected

    monkeypatch.setenv("GATEWAY_CONFIG", f"{repo_root.name}/configs/gateway.docker.yaml")
    cfg = GatewayConfig.from_yaml()
    assert Path(cfg.loaded_from).resolve() == expected

    monkeypatch.chdir(repo_root)
    cfg = GatewayConfig.from_yaml()
    assert Path(cfg.loaded_from).resolve() == expected
