"""User settings for the TextRAG-Lab Streamlit interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from textrag_lab.retrieval.dense_retriever import DEFAULT_EMBEDDING_MODEL
from textrag_lab.reranking.cross_encoder_reranker import DEFAULT_RERANKER_MODEL
from textrag_lab.generation.base import GeneratorError
from textrag_lab.generation.providers import canonical_provider_id, sanitize_base_url


DEFAULT_USER_SETTINGS: dict[str, Any] = {
    "default_dataset": "ToyRAG-Demo",
    "default_benchmark": "QA Benchmark",
    "default_technique": "BM25-RAG",
    "default_embedding_model": DEFAULT_EMBEDDING_MODEL,
    "default_generator_mode": "mock",
    "default_generator_models": {
        "mock": "mock",
        "ollama": "",
        "openai": "",
        "gemini": "",
        "anthropic": "",
        "openrouter": "",
        "custom": "",
    },
    "default_openrouter_model": "",
    "default_custom_generator_base_url": "http://localhost:1234/v1",
    "default_custom_generator_api_style": "openai_chat_completions",
    "default_reranker_model": DEFAULT_RERANKER_MODEL,
    "default_chunk_size": 300,
    "default_overlap": 50,
    "default_top_k": 5,
    "default_sample_size": 5,
    "default_temperature": 0.2,
    "default_max_tokens": 512,
}


class SettingsError(Exception):
    """Raised when user settings cannot be loaded or saved."""


def get_settings_path(project_root: Path) -> Path:
    """Return the user settings path."""
    return project_root / "configs" / "user_settings.yaml"


def load_user_settings(project_root: Path) -> dict[str, Any]:
    """Load user settings, creating defaults when the file is missing."""
    settings_path = get_settings_path(project_root)
    if not settings_path.exists():
        save_user_settings(project_root, DEFAULT_USER_SETTINGS)
        return DEFAULT_USER_SETTINGS.copy()

    try:
        data = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise SettingsError(f"Invalid YAML in {settings_path}: {exc}") from exc

    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise SettingsError(f"User settings file must contain a mapping: {settings_path}")

    settings = DEFAULT_USER_SETTINGS.copy()
    settings.update(data)
    return normalize_settings(settings)


def save_user_settings(project_root: Path, settings: dict[str, Any]) -> Path:
    """Save user settings to configs/user_settings.yaml."""
    settings_path = get_settings_path(project_root)
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_settings(settings)
    with settings_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(normalized, file, sort_keys=False)
    return settings_path


def normalize_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Normalize setting types and fill defaults."""
    normalized = DEFAULT_USER_SETTINGS.copy()
    normalized.update(
        {
            key: value
            for key, value in settings.items()
            if key in DEFAULT_USER_SETTINGS
        }
    )

    for key in (
        "default_dataset",
        "default_benchmark",
        "default_technique",
        "default_embedding_model",
        "default_openrouter_model",
        "default_custom_generator_base_url",
        "default_custom_generator_api_style",
        "default_reranker_model",
    ):
        normalized[key] = str(normalized[key])

    normalized["default_generator_mode"] = canonical_provider_id(normalized["default_generator_mode"])
    models = normalized.get("default_generator_models")
    if not isinstance(models, dict):
        models = {}
    normalized_models = {
        provider: str(models.get(provider) or "")
        for provider in DEFAULT_USER_SETTINGS["default_generator_models"]
    }
    if not normalized_models["openrouter"] and normalized["default_openrouter_model"]:
        normalized_models["openrouter"] = normalized["default_openrouter_model"]
    normalized["default_generator_models"] = normalized_models
    try:
        normalized["default_custom_generator_base_url"] = sanitize_base_url(
            normalized["default_custom_generator_base_url"]
        ) or ""
    except GeneratorError as exc:
        raise SettingsError(str(exc)) from exc

    for key in (
        "default_chunk_size",
        "default_overlap",
        "default_top_k",
        "default_sample_size",
        "default_max_tokens",
    ):
        normalized[key] = int(normalized[key])

    normalized["default_temperature"] = float(normalized["default_temperature"])

    return normalized
