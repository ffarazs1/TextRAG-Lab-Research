"""Canonical generator-provider metadata and configuration helpers."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from textrag_lab.generation.base import GeneratorError


PROVIDER_ORDER = ("ollama", "openai", "gemini", "anthropic", "openrouter", "custom", "mock")
PROVIDER_LABELS = {
    "mock": "Mock",
    "ollama": "Ollama",
    "openai": "OpenAI",
    "gemini": "Google Gemini",
    "anthropic": "Anthropic Claude",
    "openrouter": "OpenRouter",
    "custom": "Custom / OpenAI-compatible",
}
PROVIDER_ENV_VARS = {
    "ollama": "OLLAMA_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "custom": "CUSTOM_GENERATOR_API_KEY",
}
HOSTED_PROVIDERS = {"openai", "gemini", "anthropic", "openrouter"}
REAL_GENERATOR_MODES = set(PROVIDER_ORDER) - {"mock"}
SUPPORTED_GENERATOR_MODES = set(PROVIDER_ORDER)

_PROVIDER_ALIASES = {
    "google": "gemini",
    "google gemini": "gemini",
    "claude": "anthropic",
    "anthropic claude": "anthropic",
    "custom / openai-compatible": "custom",
    "custom/openai-compatible": "custom",
}


def canonical_provider_id(value: Any) -> str:
    """Return a stable provider id while accepting legacy display values."""
    normalized = str(value or "mock").strip().lower().replace("_", " ")
    normalized = " ".join(normalized.split())
    provider = _PROVIDER_ALIASES.get(normalized, normalized.replace(" ", ""))
    return provider


def display_provider(value: Any) -> str:
    provider = canonical_provider_id(value)
    return PROVIDER_LABELS.get(provider, str(value))


def provider_api_key(provider: Any, explicit_key: str | None = None) -> str | None:
    """Resolve only the selected provider's explicit or environment credential."""
    if explicit_key:
        return explicit_key
    env_name = PROVIDER_ENV_VARS.get(canonical_provider_id(provider))
    return os.getenv(env_name) if env_name else None


def provider_requires_api_key(provider: Any) -> bool:
    return canonical_provider_id(provider) in HOSTED_PROVIDERS


def sanitize_base_url(value: str | None, *, required: bool = False) -> str | None:
    """Validate and sanitize a configurable HTTP(S) base URL.

    User information, query strings, and fragments are rejected so credentials
    cannot be embedded in persisted endpoint configuration.
    """
    raw = str(value or "").strip()
    if not raw:
        if required:
            raise GeneratorError("Custom generator base URL is required.")
        return None
    parts = urlsplit(raw)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise GeneratorError("Generator base URL must be a valid http:// or https:// URL.")
    if parts.username is not None or parts.password is not None:
        raise GeneratorError("Generator base URL must not contain embedded credentials.")
    if parts.query or parts.fragment:
        raise GeneratorError("Generator base URL must not contain query parameters or a fragment.")
    host = parts.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    netloc = host if parts.port is None else f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


def join_api_url(base_url: str, endpoint: str) -> str:
    return f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}"


def model_presets_for_provider(models_registry: dict[str, Any], provider: str) -> list[dict[str, str]]:
    """Return implemented/available convenience presets for one provider."""
    target = canonical_provider_id(provider)
    presets = []
    for entry in models_registry.get("models", []):
        if not isinstance(entry, dict):
            continue
        entry_provider = canonical_provider_id(entry.get("provider_id") or entry.get("provider"))
        if entry_provider != target or str(entry.get("status")) not in {"implemented", "available"}:
            continue
        model_id = str(entry.get("model_id") or entry.get("id") or "").strip()
        if target == "ollama" and model_id.startswith("ollama:"):
            model_id = model_id.removeprefix("ollama:")
        if model_id and model_id != "mock":
            presets.append({"id": model_id, "label": str(entry.get("display_name") or model_id)})
    return presets
