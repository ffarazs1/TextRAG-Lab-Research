"""No-RAG technique with a mock generator fallback."""

from __future__ import annotations

from typing import Any

from textrag_lab.evaluation.mcq_metrics import normalize_choices
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result


MOCK_ANSWER = "Mock answer without retrieval"


class NoRAGTechnique(BaseTechnique):
    """Answer without retrieving any context."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Generate an answer without retrieved documents."""
        generator_name = str(config.get("generator") or "mock").strip().lower()
        answer = MOCK_ANSWER
        if is_real_generator_mode(generator_name):
            generator = make_configured_generator(config)
            answer = generator.generate(build_no_rag_prompt(question, config))

        return make_result(
            answer=answer,
            metadata={
                "technique": "No-RAG",
                "question": question,
                "generator": generator_name,
                "model": config.get("model"),
                "retrieval_context": "none",
            },
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run No-RAG for one question."""
    return NoRAGTechnique().run_query(question, config)


def build_no_rag_prompt(question: str, config: dict[str, Any]) -> str:
    """Build a generator-only prompt with no retrieved context."""
    query = config.get("current_query", {})
    choices = query.get("choices") if isinstance(query, dict) else None
    if choices:
        choice_lines = [
            f"{label}. {text}"
            for label, text in normalize_choices(choices).items()
        ]
        choices_text = "\n".join(choice_lines) or "No answer choices provided."
        return (
            "You are answering a multiple-choice question without retrieved context. "
            "Use only your parametric knowledge and the provided choices. "
            "Your entire response must be exactly one option label from the choices, such as A, B, C, or D. "
            "Do not include explanation, punctuation, words, or markdown.\n\n"
            f"Question: {question}\n\n"
            f"Choices:\n{choices_text}\n\n"
            "Option label only:"
        )
    return (
        "Answer the question without retrieved context. "
        "Use only your parametric knowledge. If you do not know, say you do not know.\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
