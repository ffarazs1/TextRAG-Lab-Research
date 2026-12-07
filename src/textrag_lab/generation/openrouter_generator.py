"""OpenRouter chat-completions generator."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from textrag_lab.generation.base import BaseGenerator, GeneratorError
from textrag_lab.generation.http import post_json
from textrag_lab.generation.providers import join_api_url, provider_api_key


DEFAULT_OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = ""


@dataclass
class OpenRouterGenerator(BaseGenerator):
    """Generate text through OpenRouter's OpenAI-compatible API."""

    api_key: str | None = None
    model: str = DEFAULT_MODEL
    base_url: str = DEFAULT_OPENROUTER_URL
    timeout_seconds: int = 60
    temperature: float = 0.2
    max_tokens: int = 512

    def generate(self, prompt: str) -> str:
        """Generate text using OpenRouter chat completions."""
        load_env_file()
        model = self.model.strip()
        if not model:
            raise GeneratorError("OpenRouter model name is missing.")
        api_key = provider_api_key("openrouter", self.api_key)
        if not api_key:
            raise GeneratorError(
                "OpenRouter API key is missing. Enter it in the GUI or set "
                "OPENROUTER_API_KEY."
            )

        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        result = post_json(
            provider="OpenRouter",
            url=join_api_url(self.base_url, "chat/completions"),
            payload=payload,
            headers={
                "Authorization": f"Bearer {api_key}",
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "TextRAG-Lab",
            },
            timeout_seconds=self.timeout_seconds,
            model=model,
            sensitive_values=(api_key,),
        )

        choices = result.get("choices")
        if not isinstance(choices, list) or not choices:
            raise GeneratorError("OpenRouter response did not include choices.")

        message = choices[0].get("message")
        if not isinstance(message, dict):
            raise GeneratorError("OpenRouter response did not include a message.")

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise GeneratorError("OpenRouter response did not include generated text.")

        return content.strip()


def test_openrouter_generator(
    api_key: str | None,
    model: str,
    prompt: str | None = None,
) -> str:
    """Run a short prompt through OpenRouter for GUI health checks."""
    generator = OpenRouterGenerator(api_key=api_key, model=model)
    return generator.generate(prompt or "Reply with one short sentence.")


def load_env_file(path: Path | None = None) -> None:
    """Load simple KEY=VALUE entries from .env without overwriting existing env."""
    env_path = path or find_env_file()
    if env_path is None or not env_path.exists():
        return

    with env_path.open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue

            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def find_env_file() -> Path | None:
    """Find .env from the current directory or one of its parents."""
    for directory in (Path.cwd(), *Path.cwd().parents):
        candidate = directory / ".env"
        if candidate.exists():
            return candidate

    return None
