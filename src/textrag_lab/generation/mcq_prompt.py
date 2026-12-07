"""Prompt templates for multiple-choice QA."""

from __future__ import annotations

from typing import Any

from textrag_lab.evaluation.mcq_metrics import normalize_choices


def build_mcq_prompt(
    question: str,
    choices: dict[str, str] | list[Any],
    retrieved_docs: list[dict[str, Any]] | None = None,
) -> str:
    """Build a grounded multiple-choice prompt."""
    choice_lines = [
        f"{label}. {text}"
        for label, text in normalize_choices(choices).items()
    ]
    context_blocks = []
    for doc in retrieved_docs or []:
        context_blocks.append(
            f"[{doc.get('chunk_id', doc.get('id', 'doc'))}] {doc.get('title', '')}\n{doc.get('text', '')}"
        )
    context = "\n\n".join(context_blocks) or "No retrieved context."
    choices_text = "\n".join(choice_lines) or "No answer choices provided."
    return (
        "You are answering a multiple-choice question. "
        "Use only the retrieved context and the provided choices. "
        "Your entire response must be exactly one option label from the choices, such as A, B, C, or D. "
        "Do not include explanation, punctuation, words, or markdown. "
        "If unsure, choose the best supported option label.\n\n"
        f"Question: {question}\n\n"
        f"Choices:\n{choices_text}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Option label only:"
    )
