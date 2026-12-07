"""Generator factory helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from textrag_lab.generation.base import BaseGenerator, GeneratorError
from textrag_lab.generation.anthropic_generator import DEFAULT_ANTHROPIC_URL, AnthropicGenerator
from textrag_lab.generation.custom_generator import CustomGenerator, OPENAI_CHAT_COMPLETIONS
from textrag_lab.generation.gemini_generator import GeminiGenerator
from textrag_lab.generation.ollama_generator import DEFAULT_OLLAMA_URL, OllamaGenerator
from textrag_lab.generation.openai_generator import DEFAULT_OPENAI_URL, OpenAIGenerator
from textrag_lab.generation.openrouter_generator import OpenRouterGenerator, load_env_file
from textrag_lab.generation.providers import (
    REAL_GENERATOR_MODES,
    canonical_provider_id,
    display_provider,
    sanitize_base_url,
)


@dataclass
class MockGenerator(BaseGenerator):
    """Deterministic local generator used by tests and smoke runs."""

    def generate(self, prompt: str) -> str:
        return "Mock response: local generator health check passed."


def is_real_generator_mode(generator_name: str) -> bool:
    """Return whether a generator mode calls a real model backend."""
    return canonical_provider_id(generator_name) in REAL_GENERATOR_MODES


def make_configured_generator(
    config: dict[str, Any],
    max_tokens: int | None = None,
) -> BaseGenerator:
    """Build the configured generator backend."""
    load_env_file()
    generator_name = canonical_provider_id(config.get("generator") or config.get("generator_mode") or "mock")
    if generator_name == "mock":
        return MockGenerator()
    model = str(config.get("model") or "").strip()
    if not model:
        raise GeneratorError(f"{display_generator_backend(generator_name)} model name is missing.")
    tokens = int(max_tokens if max_tokens is not None else config.get("max_tokens", 512))
    temperature = float(config.get("temperature", 0.2))
    api_key = config.get("api_key")

    if generator_name == "openrouter":
        return OpenRouterGenerator(
            api_key=str(api_key) if api_key else None,
            model=model,
            temperature=temperature,
            max_tokens=tokens,
        )
    if generator_name == "ollama":
        return OllamaGenerator(
            api_key=str(api_key) if api_key else None,
            model=model,
            base_url=str(
                config.get("generator_base_url")
                or config.get("ollama_base_url")
                or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL)
            ),
            temperature=temperature,
            max_tokens=tokens,
        )
    if generator_name == "openai":
        return OpenAIGenerator(
            api_key=str(api_key) if api_key else None,
            model=model,
            base_url=str(config.get("generator_base_url") or DEFAULT_OPENAI_URL),
            temperature=temperature,
            max_tokens=tokens,
        )
    if generator_name == "gemini":
        return GeminiGenerator(
            api_key=str(api_key) if api_key else None,
            model=model,
            temperature=temperature,
            max_tokens=tokens,
        )
    if generator_name == "anthropic":
        return AnthropicGenerator(
            api_key=str(api_key) if api_key else None,
            model=model,
            base_url=str(config.get("generator_base_url") or DEFAULT_ANTHROPIC_URL),
            temperature=temperature,
            max_tokens=tokens,
        )
    if generator_name == "custom":
        base_url = sanitize_base_url(str(config.get("generator_base_url") or ""), required=True)
        return CustomGenerator(
            api_key=str(api_key) if api_key else None,
            model=model,
            base_url=base_url or "",
            api_style=str(config.get("generator_api_style") or OPENAI_CHAT_COMPLETIONS),
            temperature=temperature,
            max_tokens=tokens,
        )
    raise GeneratorError(
        "Unknown generator provider. Choose mock, ollama, openai, gemini, "
        "anthropic, openrouter, or custom."
    )


def display_generator_backend(generator_name: str) -> str:
    """Return a user-facing backend name."""
    return display_provider(generator_name)


def test_configured_generator(config: dict[str, Any], prompt: str | None = None) -> str:
    """Exercise the same factory and generation path used by experiments."""
    provider = canonical_provider_id(config.get("generator") or config.get("generator_mode") or "mock")
    generator = make_configured_generator(config, max_tokens=min(32, int(config.get("max_tokens", 32))))
    return generator.generate(prompt or "Reply with one short sentence.")
