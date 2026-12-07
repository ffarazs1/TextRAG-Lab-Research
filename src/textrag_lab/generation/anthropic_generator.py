"""Direct Anthropic Messages API generator."""

from __future__ import annotations

from dataclasses import dataclass

from textrag_lab.generation.base import BaseGenerator, GeneratorError
from textrag_lab.generation.http import post_json
from textrag_lab.generation.openrouter_generator import load_env_file
from textrag_lab.generation.providers import join_api_url, provider_api_key, sanitize_base_url


DEFAULT_ANTHROPIC_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"


@dataclass
class AnthropicGenerator(BaseGenerator):
    model: str
    api_key: str | None = None
    base_url: str = DEFAULT_ANTHROPIC_URL
    timeout_seconds: int = 60
    temperature: float = 0.2
    max_tokens: int = 512

    def generate(self, prompt: str) -> str:
        load_env_file()
        model = self.model.strip()
        if not model:
            raise GeneratorError("Anthropic Claude model name is missing.")
        api_key = provider_api_key("anthropic", self.api_key)
        if not api_key:
            raise GeneratorError("Anthropic API key is missing. Enter it in the GUI or set ANTHROPIC_API_KEY.")
        base_url = sanitize_base_url(self.base_url) or DEFAULT_ANTHROPIC_URL
        result = post_json(
            provider="Anthropic Claude",
            url=join_api_url(base_url, "messages"),
            payload={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            headers={"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION},
            timeout_seconds=self.timeout_seconds,
            model=model,
            sensitive_values=(api_key,),
        )
        pieces = [
            block["text"]
            for block in result.get("content", []) if isinstance(result.get("content"), list)
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
        ]
        text = "\n".join(piece.strip() for piece in pieces if piece.strip())
        if not text:
            raise GeneratorError("Anthropic Claude response did not include generated text.")
        return text
