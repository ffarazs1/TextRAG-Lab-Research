"""Direct OpenAI Responses API generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from textrag_lab.generation.base import BaseGenerator, GeneratorError
from textrag_lab.generation.http import post_json
from textrag_lab.generation.openrouter_generator import load_env_file
from textrag_lab.generation.providers import join_api_url, provider_api_key, sanitize_base_url


DEFAULT_OPENAI_URL = "https://api.openai.com/v1"


@dataclass
class OpenAIGenerator(BaseGenerator):
    model: str
    api_key: str | None = None
    base_url: str = DEFAULT_OPENAI_URL
    timeout_seconds: int = 60
    temperature: float = 0.2
    max_tokens: int = 512

    def generate(self, prompt: str) -> str:
        load_env_file()
        model = self.model.strip()
        if not model:
            raise GeneratorError("OpenAI model name is missing.")
        api_key = provider_api_key("openai", self.api_key)
        if not api_key:
            raise GeneratorError("OpenAI API key is missing. Enter it in the GUI or set OPENAI_API_KEY.")
        base_url = sanitize_base_url(self.base_url) or DEFAULT_OPENAI_URL
        result = post_json(
            provider="OpenAI",
            url=join_api_url(base_url, "responses"),
            payload={
                "model": model,
                "input": prompt,
                "temperature": self.temperature,
                "max_output_tokens": self.max_tokens,
            },
            headers={"Authorization": f"Bearer {api_key}"},
            timeout_seconds=self.timeout_seconds,
            model=model,
            sensitive_values=(api_key,),
        )
        text = _response_text(result)
        if not text:
            raise GeneratorError("OpenAI response did not include generated text.")
        return text


def _response_text(result: dict[str, Any]) -> str:
    direct = result.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    pieces = []
    for item in result.get("output", []) if isinstance(result.get("output"), list) else []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []) if isinstance(item.get("content"), list) else []:
            if isinstance(content, dict) and content.get("type") in {"output_text", "text"}:
                value = content.get("text")
                if isinstance(value, str):
                    pieces.append(value)
    return "\n".join(piece.strip() for piece in pieces if piece.strip())
