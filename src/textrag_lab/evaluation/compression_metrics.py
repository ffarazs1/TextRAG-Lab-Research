"""Lightweight metrics for context compression experiments."""

from __future__ import annotations

from typing import Any


def count_context_tokens(context: str | list[dict[str, Any]]) -> int:
    """Count whitespace tokens in a context string or retrieved document list."""
    if isinstance(context, str):
        return len(context.split())
    return sum(len(str(doc.get("text", "")).split()) for doc in context)


def compression_ratio(original_tokens: int | float, compressed_tokens: int | float) -> float:
    """Return compressed/original token ratio, or 0.0 when there is no source context."""
    original = float(original_tokens)
    if original <= 0:
        return 0.0
    return float(compressed_tokens) / original
