"""Lightweight critique helpers for inference-time Self-RAG-style runs."""

from __future__ import annotations

import re
from typing import Any

from textrag_lab.evaluation.answer_verification import verify_answer_support


def critique_answer_support(
    question: str,
    answer: str,
    retrieved_docs: list[dict[str, Any]],
    citations: list[str],
    mode: str,
    threshold: float,
    generator: Any | None = None,
) -> dict[str, Any]:
    """Critique whether an answer is supported by retrieved evidence."""
    if mode in {"lexical_overlap", "citation_overlap", "lightweight_claim_check"}:
        result = verify_answer_support(
            question,
            answer,
            retrieved_docs,
            citations,
            mode,
            threshold,
            generator=None,
        )
        result["mode"] = mode
        return result

    if mode == "generator_critique":
        if generator is not None:
            try:
                response = generator.generate(
                    build_generator_critique_prompt(question, answer, retrieved_docs)
                )
                supported = parse_supported(response)
                if supported is not None:
                    return {
                        "mode": mode,
                        "score": 1.0 if supported else 0.0,
                        "passed": supported,
                        "reason": response.strip()[:500],
                        "supported_claim_count": 0,
                        "unsupported_claim_count": 0,
                    }
            except Exception as exc:  # noqa: BLE001 - fall back cleanly.
                fallback = critique_answer_support(
                    question,
                    answer,
                    retrieved_docs,
                    citations,
                    "lexical_overlap",
                    threshold,
                    None,
                )
                fallback["mode"] = mode
                fallback["reason"] = (
                    f"Generator critique failed ({type(exc).__name__}: {exc}); "
                    f"{fallback['reason']}"
                )
                return fallback
        fallback = critique_answer_support(
            question,
            answer,
            retrieved_docs,
            citations,
            "lexical_overlap",
            threshold,
            None,
        )
        fallback["mode"] = mode
        fallback["reason"] = "Generator critique unavailable; " + str(fallback["reason"])
        return fallback

    raise ValueError(
        "critique_mode must be one of: lexical_overlap, citation_overlap, "
        "lightweight_claim_check, generator_critique."
    )


def build_generator_critique_prompt(
    question: str,
    answer: str,
    retrieved_docs: list[dict[str, Any]],
) -> str:
    """Build a SUPPORTED/UNSUPPORTED critique prompt."""
    context = "\n\n".join(
        f"[{doc.get('chunk_id', '')}] {doc.get('title', '')}\n{doc.get('text', '')}"
        for doc in retrieved_docs
    )
    return (
        "Given the question, retrieved evidence, and answer, is the answer supported "
        "by the evidence? Reply SUPPORTED or UNSUPPORTED and give a short reason.\n\n"
        f"Question: {question}\n\n"
        f"Retrieved evidence:\n{context or 'No retrieved evidence.'}\n\n"
        f"Answer: {answer}\n\n"
        "Critique:"
    )


def parse_supported(text: str) -> bool | None:
    """Parse SUPPORTED/UNSUPPORTED from a generator critique."""
    cleaned = text.strip().lower()
    if re.match(r"^supported\b", cleaned):
        return True
    if re.match(r"^unsupported\b", cleaned):
        return False
    return None
