from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from textrag_lab.core.checkpoint import (
    ResumeCompatibilityError,
    checkpoint_metadata,
    validate_resume_compatibility,
)
from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.settings import load_user_settings, save_user_settings
from textrag_lab.core.manifest import create_run_manifest
from textrag_lab.core.readiness import check_generator_credentials, check_generator_endpoint
from textrag_lab.generation.anthropic_generator import AnthropicGenerator
from textrag_lab.generation.base import GeneratorError
from textrag_lab.generation.custom_generator import CustomGenerator
from textrag_lab.generation.factory import (
    make_configured_generator,
    test_configured_generator as run_generator_health_test,
)
from textrag_lab.generation.gemini_generator import GeminiGenerator
from textrag_lab.generation.ollama_generator import OllamaGenerator
from textrag_lab.generation.openai_generator import OpenAIGenerator
from textrag_lab.generation.openrouter_generator import OpenRouterGenerator
from textrag_lab.generation.providers import model_presets_for_provider, sanitize_base_url
from textrag_lab.ui.pages import make_uploaded_simulation, render_generator_model_selector


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self.body

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def capture_http(monkeypatch: pytest.MonkeyPatch, response: dict[str, object]) -> list[object]:
    requests: list[object] = []

    def fake_urlopen(request: object, timeout: int) -> FakeResponse:
        requests.append(request)
        return FakeResponse(response)

    monkeypatch.setattr("textrag_lab.generation.http.urlopen", fake_urlopen)
    return requests


def request_payload(request: object) -> dict[str, object]:
    return json.loads(request.data.decode("utf-8"))


def test_openai_builds_responses_request_and_parses_text(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = capture_http(
        monkeypatch,
        {"output": [{"type": "message", "content": [{"type": "output_text", "text": "hello"}]}]},
    )
    generator = OpenAIGenerator(model="fake-openai", api_key="openai-secret", temperature=0.1, max_tokens=17)

    assert generator.generate("prompt") == "hello"
    request = requests[0]
    assert request.full_url == "https://api.openai.com/v1/responses"
    assert request_payload(request) == {
        "model": "fake-openai",
        "input": "prompt",
        "temperature": 0.1,
        "max_output_tokens": 17,
    }
    assert request.get_header("Authorization") == "Bearer openai-secret"


def test_openai_auth_failure_is_clean_and_redacted(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "never-print-this"

    def fail(*args: object, **kwargs: object) -> object:
        body = BytesIO(json.dumps({"error": {"message": f"bad credential {secret}"}}).encode())
        raise HTTPError("https://api.openai.com/v1/responses", 401, "Unauthorized", {}, body)

    monkeypatch.setattr("textrag_lab.generation.http.urlopen", fail)
    with pytest.raises(GeneratorError, match="authentication failed") as caught:
        OpenAIGenerator(model="fake", api_key=secret).generate("prompt")
    assert secret not in str(caught.value)


def test_gemini_builds_native_request_and_parses_text(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = capture_http(
        monkeypatch,
        {"candidates": [{"content": {"parts": [{"text": "gemini answer"}]}}]},
    )
    generator = GeminiGenerator(model="fake-gemini", api_key="gemini-secret", max_tokens=19)

    assert generator.generate("prompt") == "gemini answer"
    request = requests[0]
    assert request.full_url.endswith("/models/fake-gemini:generateContent")
    assert request.get_header("X-goog-api-key") == "gemini-secret"
    assert request_payload(request)["generationConfig"]["maxOutputTokens"] == 19


def test_anthropic_builds_messages_request_and_parses_text(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = capture_http(monkeypatch, {"content": [{"type": "text", "text": "claude answer"}]})
    generator = AnthropicGenerator(model="fake-claude", api_key="anthropic-secret", max_tokens=23)

    assert generator.generate("prompt") == "claude answer"
    request = requests[0]
    assert request.full_url == "https://api.anthropic.com/v1/messages"
    assert request.get_header("X-api-key") == "anthropic-secret"
    assert request.get_header("Anthropic-version") == "2023-06-01"
    assert request_payload(request)["max_tokens"] == 23


@pytest.mark.parametrize("with_key", [False, True])
def test_custom_chat_completions_supports_optional_auth(
    monkeypatch: pytest.MonkeyPatch,
    with_key: bool,
) -> None:
    requests = capture_http(monkeypatch, {"choices": [{"message": {"content": "custom answer"}}]})
    key = "custom-secret" if with_key else None
    generator = CustomGenerator(model="fake-local", base_url="http://localhost:1234/v1", api_key=key)

    assert generator.generate("prompt") == "custom answer"
    request = requests[0]
    assert request.full_url == "http://localhost:1234/v1/chat/completions"
    assert request.get_header("Authorization") == ("Bearer custom-secret" if with_key else None)


def test_existing_openrouter_and_ollama_request_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = capture_http(monkeypatch, {"choices": [{"message": {"content": "router"}}]})
    assert OpenRouterGenerator(model="fake/router", api_key="router-secret").generate("prompt") == "router"
    assert requests[-1].full_url.endswith("/chat/completions")

    requests = capture_http(monkeypatch, {"message": {"content": "local"}})
    assert OllamaGenerator(model="fake-local").generate("prompt") == "local"
    assert requests[-1].full_url == "http://localhost:11434/api/chat"


@pytest.mark.parametrize(
    ("provider", "expected_type", "extra"),
    [
        ("mock", "MockGenerator", {}),
        ("ollama", "OllamaGenerator", {}),
        ("openai", "OpenAIGenerator", {}),
        ("gemini", "GeminiGenerator", {}),
        ("anthropic", "AnthropicGenerator", {}),
        ("openrouter", "OpenRouterGenerator", {}),
        (
            "custom",
            "CustomGenerator",
            {"generator_base_url": "http://localhost:1234/v1", "generator_api_style": "openai_chat_completions"},
        ),
    ],
)
def test_factory_recognizes_every_provider(provider: str, expected_type: str, extra: dict[str, str]) -> None:
    generator = make_configured_generator({"generator": provider, "model": "fake", **extra})
    assert type(generator).__name__ == expected_type


def test_factory_rejects_unknown_provider() -> None:
    with pytest.raises(GeneratorError, match="Unknown generator provider"):
        make_configured_generator({"generator": "mystery", "model": "fake"})


def test_environment_credential_fallback_is_provider_specific(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = capture_http(monkeypatch, {"output_text": "ok"})
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env-secret")

    assert OpenAIGenerator(model="fake").generate("prompt") == "ok"
    assert requests[0].get_header("Authorization") == "Bearer openai-env-secret"
    assert "gemini-env-secret" not in str(requests[0].header_items())


def test_experiment_config_checkpoint_and_manifest_inputs_never_serialize_api_keys(tmp_path: Path) -> None:
    config = provider_config("custom")
    serialized = json.dumps(config.to_dict())
    assert "api_key" not in serialized.lower()

    paths = {name: tmp_path / name for name in ("chunk", "bm25", "faiss_index", "faiss_metadata", "graph", "raptor_hierarchy")}
    checkpoint = checkpoint_metadata(
        project_root=tmp_path,
        run_dir=tmp_path / "runs" / "run_test",
        config=config,
        dataset_snapshot={},
        readiness_paths=paths,
        selected_query_ids=["q1"],
        started_at="2026-01-01T00:00:00Z",
    )
    checkpoint_text = json.dumps(checkpoint)
    assert "api_key" not in checkpoint_text.lower()
    assert checkpoint["generator_base_url"] == "http://localhost:1234/v1"
    assert checkpoint["generator_api_style"] == "openai_chat_completions"

    secret = "manifest-secret"
    manifest = create_run_manifest(
        project_root=tmp_path,
        run_dir=tmp_path / "runs" / "run_test",
        config=config,
        generator_mode="custom",
        dataset_paths={"corpus": tmp_path / "corpus", "queries": tmp_path / "queries", "qrels": tmp_path / "qrels"},
        readiness_paths=paths,
        dataset_snapshot={},
        seed_state={},
        started_at="2026-01-01T00:00:00Z",
        ended_at="2026-01-01T00:00:01Z",
        query_selection={"query_ids": ["q1"]},
    )
    manifest_text = json.dumps(manifest)
    assert secret not in manifest_text
    assert "api_key" not in manifest_text.lower()
    assert manifest["generator"]["base_url"] == "http://localhost:1234/v1"


@pytest.mark.parametrize("provider", ["ollama", "openrouter", "openai", "gemini", "anthropic", "custom"])
def test_uploaded_yaml_provider_fields_parse_without_credentials(provider: str, tmp_path: Path) -> None:
    raw = {"generator_mode": provider, "generator_model": f"fake-{provider}"}
    if provider == "custom":
        raw.update(
            generator_base_url="http://localhost:1234/v1",
            generator_api_style="openai_chat_completions",
        )
    item = make_uploaded_simulation({"name": provider, "config": raw}, 1, provider_config("mock"), tmp_path)
    assert item["config"].generator_mode == provider
    assert item["config"].generator_model == f"fake-{provider}"
    assert item["api_key"] is None


def test_uploaded_yaml_rejects_api_keys(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="api_key is not accepted"):
        make_uploaded_simulation(
            {"config": {"generator_mode": "openai", "generator_model": "fake", "api_key": "secret"}},
            1,
            provider_config("mock"),
            tmp_path,
        )


def test_provider_configuration_survives_checkpoint_and_change_blocks_resume(tmp_path: Path) -> None:
    config = provider_config("custom")
    paths = {name: tmp_path / name for name in ("chunk", "bm25", "faiss_index", "faiss_metadata", "graph", "raptor_hierarchy")}
    checkpoint = checkpoint_metadata(
        project_root=tmp_path,
        run_dir=tmp_path / "run",
        config=config,
        dataset_snapshot={},
        readiness_paths=paths,
        selected_query_ids=["q1"],
        started_at="2026-01-01T00:00:00Z",
    )
    assert checkpoint["config"]["generator_mode"] == "custom"
    assert checkpoint["config"]["generator_model"] == "fake-custom"
    changed = provider_config("gemini")
    with pytest.raises(ResumeCompatibilityError, match="frozen experiment configuration has changed"):
        validate_resume_compatibility(tmp_path, checkpoint, paths, changed)


def test_model_presets_filter_by_native_provider() -> None:
    registry = {
        "models": [
            {"id": "o", "model_id": "openai-model", "provider_id": "openai", "status": "implemented"},
            {"id": "g", "model_id": "gemini-model", "provider_id": "gemini", "status": "implemented"},
        ]
    }
    assert model_presets_for_provider(registry, "openai") == [{"id": "openai-model", "label": "openai-model"}]


def test_custom_model_selector_returns_arbitrary_exact_id() -> None:
    class Container:
        def selectbox(self, *args: object, **kwargs: object) -> str:
            return "__custom_model_id__"

        def text_input(self, *args: object, **kwargs: object) -> str:
            return "new-model-id"

    assert render_generator_model_selector(Container(), "openai", {"models": []}, "") == "new-model-id"


def test_health_test_uses_normal_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeGenerator:
        def generate(self, prompt: str) -> str:
            return f"tested:{prompt}"

    calls = []

    def fake_factory(config: dict[str, object], max_tokens: int | None = None) -> FakeGenerator:
        calls.append((config, max_tokens))
        return FakeGenerator()

    monkeypatch.setattr("textrag_lab.generation.factory.make_configured_generator", fake_factory)
    assert run_generator_health_test({"generator": "openai", "model": "fake"}, "ping") == "tested:ping"
    assert calls[0][0]["generator"] == "openai"


def test_settings_drop_api_keys_and_preserve_provider_defaults(tmp_path: Path) -> None:
    path = save_user_settings(
        tmp_path,
        {
            "default_generator_mode": "openai",
            "default_generator_models": {"openai": "fake-openai"},
            "openai_api_key": "must-not-save",
        },
    )
    text = path.read_text(encoding="utf-8")
    assert "must-not-save" not in text
    assert "api_key" not in text
    settings = load_user_settings(tmp_path)
    assert settings["default_generator_models"]["openai"] == "fake-openai"


def test_custom_url_rejects_embedded_credentials_and_secret_query_parameters() -> None:
    with pytest.raises(GeneratorError, match="embedded credentials"):
        sanitize_base_url("https://user:password@example.test/v1")
    with pytest.raises(GeneratorError, match="query parameters"):
        sanitize_base_url("https://example.test/v1?api_key=secret")
    config = provider_config("custom")
    config.generator_base_url = "https://user:password@example.test/v1"
    with pytest.raises(GeneratorError, match="embedded credentials"):
        config.to_dict()


def test_readiness_checks_provider_credentials_without_network(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-only")
    ready = check_generator_credentials(tmp_path, {"generator_mode": "anthropic"}, None)
    missing = check_generator_credentials(tmp_path, {"generator_mode": "gemini"}, None)
    custom = check_generator_endpoint(
        {
            "generator_mode": "custom",
            "generator_base_url": "http://localhost:1234/v1",
            "generator_api_style": "openai_chat_completions",
        }
    )
    assert ready["status"] == "ready"
    assert missing["status"] == "missing"
    assert custom["status"] == "optional"


def provider_config(provider: str) -> ExperimentConfig:
    return ExperimentConfig(
        dataset_id="toyrag_demo",
        dataset_mode="demo",
        technique_id="No-RAG",
        benchmark_id="QA Benchmark",
        benchmark_ids=["QA Benchmark"],
        chunk_size=300,
        overlap=50,
        top_k=5,
        generator_model="mock" if provider == "mock" else f"fake-{provider}",
        generator_mode=provider,
        generator_base_url="http://localhost:1234/v1" if provider == "custom" else None,
        generator_api_style="openai_chat_completions" if provider == "custom" else None,
        sample_size=1,
        temperature=0.0,
        max_tokens=32,
    )
