"""Lightweight faithfulness proxy metrics.

These metrics use citations and lexical overlap only. They are useful for quick
screening, but they are not entailment or contradiction detection.
"""

from __future__ import annotations

import re
import string
from typing import Any


DEFAULT_OVERLAP_THRESHOLD = 0.10
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "with",
}


def citation_coverage(answer: str, citations: list[Any]) -> float:
    """Return 1.0 when a non-empty answer includes at least one citation."""
    if not answer.strip():
        return 0.0
    return float(bool(citations))


def citation_overlap_score(
    answer: str,
    retrieved_docs: list[dict[str, Any]],
    citations: list[Any],
) -> float:
    """Return answer-token overlap with cited chunks, falling back to retrieved chunks."""
    answer_tokens = content_tokens(answer)
    if not answer_tokens:
        return 0.0

    context = selected_context_text(retrieved_docs, citations)
    context_tokens = content_tokens(context)
    if not context_tokens:
        return 0.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def unsupported_answer_flag(
    answer: str,
    retrieved_docs: list[dict[str, Any]],
    citations: list[Any],
    threshold: float = DEFAULT_OVERLAP_THRESHOLD,
) -> bool:
    """Return true when lexical overlap with retrieved context is below threshold."""
    return citation_overlap_score(answer, retrieved_docs, citations) < threshold


def selected_context_text(
    retrieved_docs: list[dict[str, Any]],
    citations: list[Any],
) -> str:
    """Return text from cited docs when possible, otherwise all retrieved docs."""
    citation_ids = {str(citation) for citation in citations}
    selected_docs = []
    if citation_ids:
        for doc in retrieved_docs:
            doc_ids = {
                str(value)
                for value in (
                    doc.get("chunk_id"),
                    doc.get("doc_id"),
                    doc.get("id"),
                )
                if value is not None
            }
            if citation_ids & doc_ids:
                selected_docs.append(doc)

    docs = selected_docs or retrieved_docs
    return " ".join(str(doc.get("text", "")) for doc in docs)


def content_tokens(text: str) -> set[str]:
    """Return normalized content tokens for lexical overlap."""
    lowered = text.lower().translate(str.maketrans("", "", string.punctuation))
    tokens = re.findall(r"[a-z0-9]+", lowered)
    return {token for token in tokens if len(token) > 2 and token not in STOPWORDS}
