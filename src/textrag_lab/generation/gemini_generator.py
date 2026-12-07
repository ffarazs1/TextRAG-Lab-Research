"""Direct Google Gemini generateContent generator."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import quote

from textrag_lab.generation.base import BaseGenerator, GeneratorError
from textrag_lab.generation.http import post_json
from textrag_lab.generation.openrouter_generator import load_env_file
from textrag_lab.generation.providers import join_api_url, provider_api_key


DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"


@dataclass
class GeminiGenerator(BaseGenerator):
    model: str
    api_key: str | None = None
    base_url: str = DEFAULT_GEMINI_URL
    timeout_seconds: int = 60
    temperature: float = 0.2
    max_tokens: int = 512

    def generate(self, prompt: str) -> str:
        load_env_file()
        model = self.model.strip()
        if not model:
            raise GeneratorError("Google Gemini model name is missing.")
        api_key = provider_api_key("gemini", self.api_key)
        if not api_key:
            raise GeneratorError("Gemini API key is missing. Enter it in the GUI or set GEMINI_API_KEY.")
        result = post_json(
            provider="Google Gemini",
            url=join_api_url(self.base_url, f"models/{quote(model, safe='-._')}:generateContent"),
            payload={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": self.temperature,
                    "maxOutputTokens": self.max_tokens,
                },
            },
            headers={"x-goog-api-key": api_key},
            timeout_seconds=self.timeout_seconds,
            model=model,
            sensitive_values=(api_key,),
        )
        pieces = []
        candidates = result.get("candidates")
        for candidate in candidates if isinstance(candidates, list) else []:
            content = candidate.get("content") if isinstance(candidate, dict) else None
            parts = content.get("parts") if isinstance(content, dict) else None
            for part in parts if isinstance(parts, list) else []:
                if isinstance(part, dict) and isinstance(part.get("text"), str):
                    pieces.append(part["text"])
        text = "\n".join(piece.strip() for piece in pieces if piece.strip())
        if not text:
            raise GeneratorError("Google Gemini response did not include generated text.")
        return text
