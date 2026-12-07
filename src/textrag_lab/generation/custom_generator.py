"""Custom OpenAI-compatible generator."""

from __future__ import annotations

from dataclasses import dataclass

from textrag_lab.generation.base import BaseGenerator, GeneratorError
from textrag_lab.generation.http import post_json
from textrag_lab.generation.openrouter_generator import load_env_file
from textrag_lab.generation.providers import join_api_url, provider_api_key, sanitize_base_url


OPENAI_CHAT_COMPLETIONS = "openai_chat_completions"


@dataclass
class CustomGenerator(BaseGenerator):
    model: str
    base_url: str
    api_key: str | None = None
    api_style: str = OPENAI_CHAT_COMPLETIONS
    timeout_seconds: int = 60
    temperature: float = 0.2
    max_tokens: int = 512

    def generate(self, prompt: str) -> str:
        load_env_file()
        model = self.model.strip()
        if not model:
            raise GeneratorError("Custom generator model name is missing.")
        if self.api_style != OPENAI_CHAT_COMPLETIONS:
            raise GeneratorError("Custom generator API style must be openai_chat_completions.")
        base_url = sanitize_base_url(self.base_url, required=True)
        headers = {}
        api_key = provider_api_key("custom", self.api_key)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        result = post_json(
            provider="Custom generator",
            url=join_api_url(base_url or "", "chat/completions"),
            payload={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            headers=headers,
            timeout_seconds=self.timeout_seconds,
            model=model,
            sensitive_values=(api_key,) if api_key else (),
        )
        choices = result.get("choices")
        message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise GeneratorError("Custom generator response did not include generated text.")
        return content.strip()
