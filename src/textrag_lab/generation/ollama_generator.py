"""Ollama local chat generator."""

from __future__ import annotations

from dataclasses import dataclass

from textrag_lab.generation.base import BaseGenerator, GeneratorError
from textrag_lab.generation.http import post_json
from textrag_lab.generation.openrouter_generator import load_env_file
from textrag_lab.generation.providers import join_api_url, provider_api_key, sanitize_base_url


DEFAULT_OLLAMA_URL = "http://localhost:11434"


def verify_ollama_model_digest(base_url: str, model: str, expected_digest: str) -> dict:
    """Read serving metadata only; never calls a generation or loading endpoint."""
    import json
    import urllib.request
    endpoint = sanitize_base_url(base_url, required=True)
    payloads = {}
    for route in ("tags", "version"):
        with urllib.request.urlopen(join_api_url(endpoint, "api/" + route), timeout=5) as response:
            payloads[route] = json.load(response)
    matches = [row for row in payloads["tags"].get("models", []) if row.get("name") == model]
    if len(matches) != 1 or matches[0].get("digest") != expected_digest:
        raise GeneratorError("Serving Ollama model digest differs from the frozen model identity")
    return {"digest": expected_digest, "runtime_version": payloads["version"].get("version"),
            "base_url": endpoint, "identity_source": "Ollama metadata inspection; no inference"}


@dataclass
class OllamaGenerator(BaseGenerator):
    """Generate text through an Ollama-compatible chat API."""

    model: str
    api_key: str | None = None
    base_url: str = DEFAULT_OLLAMA_URL
    timeout_seconds: int = 120
    temperature: float = 0.2
    max_tokens: int = 512

    def generate(self, prompt: str) -> str:
        """Generate text using Ollama's chat endpoint."""
        load_env_file()
        model = self.model.strip()
        if not model:
            raise GeneratorError("Ollama model name is missing.")

        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        headers = {}
        api_key = provider_api_key("ollama", self.api_key)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        base_url = sanitize_base_url(self.base_url) or DEFAULT_OLLAMA_URL
        result = post_json(
            provider="Ollama",
            url=join_api_url(base_url, "api/chat"),
            payload=payload,
            headers=headers,
            timeout_seconds=self.timeout_seconds,
            model=model,
            sensitive_values=(api_key,) if api_key else (),
        )

        message = result.get("message")
        if not isinstance(message, dict):
            raise GeneratorError("Ollama response did not include a message.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise GeneratorError("Ollama response did not include generated text.")
        return content.strip()


def test_ollama_generator(
    api_key: str | None,
    model: str,
    prompt: str | None = None,
    base_url: str | None = None,
) -> str:
    """Run a short prompt through Ollama for GUI health checks."""
    import os

    load_env_file()
    generator = OllamaGenerator(
        api_key=api_key,
        model=model,
        base_url=base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL),
    )
    return generator.generate(prompt or "Reply with one short sentence.")
