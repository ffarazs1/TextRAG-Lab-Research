"""Inference-time Self-RAG-style Retrieve-Generate-Critique RAG.

This is a lightweight runnable TextRAG-Lab technique. It is not a reproduction
of the original trained Self-RAG method or its reflection-token training setup.
"""

from __future__ import annotations

import re
from typing import Any

from textrag_lab.evaluation.self_critique import critique_answer_support
from textrag_lab.generation.base import BaseGenerator
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.retrieval.bm25_retriever import RetrieverError
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt
from textrag_lab.techniques.verifier_rag import (
    build_revision_prompt,
    make_openrouter_generator,
    retrieve_verifier_docs,
    revise_answer as revise_with_evidence,
)


ABSTENTION_ANSWER = "Insufficient evidence in the retrieved context to answer reliably."
WARNING_PREFIX = "Warning: retrieved evidence may not fully support this answer. "
MOCK_RETRIEVED_ANSWER = "Mock answer using Self-RAG retrieved evidence"
MOCK_CLOSED_BOOK_ANSWER = "Mock answer without Self-RAG retrieval"
FACT_SEEKING_TERMS = {
    "who",
    "what",
    "when",
    "where",
    "why",
    "how",
    "cite",
    "source",
    "evidence",
    "according",
    "claim",
    "verify",
    "support",
}


class SelfRAGTechnique(BaseTechnique):
    """Decide retrieval need, generate, critique support, and revise or abstain."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run Self-RAG Style for one question."""
        retrieval_backend = str(config.get("retrieval_backend") or config.get("retriever_type", "bm25"))
        retrieval_decision_mode = str(config.get("retrieval_decision_mode", "always_retrieve"))
        critique_mode = str(config.get("critique_mode", "lexical_overlap"))
        revision_mode = str(config.get("revision_mode", "revise_once"))
        max_revision_rounds = clamp_int(config.get("max_revision_rounds", 1), 0, 3)
        support_threshold = float(config.get("support_threshold", config.get("verification_threshold", 0.25)))
        top_k = max(1, int(config.get("top_k", 5)))
        candidate_count = max(int(config.get("candidate_count", 20)), top_k)
        generator_name = str(config.get("generator", "mock"))
        generator = make_openrouter_generator(config) if is_real_generator_mode(generator_name) else None

        retrieval_needed, decision_reason = decide_retrieval_needed(
            question,
            retrieval_decision_mode,
            generator,
        )
        retrieved_docs = (
            retrieve_self_rag_docs(question, config, retrieval_backend, top_k, candidate_count)
            if retrieval_needed
            else []
        )
        citations = [doc["chunk_id"] for doc in retrieved_docs]
        initial_answer = generate_initial_answer(question, retrieved_docs, config, generator)
        initial_critique = critique_self_rag_answer(
            question,
            initial_answer,
            retrieved_docs,
            citations,
            critique_mode,
            support_threshold,
            generator,
            retrieval_needed,
        )

        final_answer = initial_answer
        final_critique = initial_critique
        revised_answers: list[str] = []
        revision_rounds_used = 0
        abstained = False
        warning_added = False

        if not bool(initial_critique["passed"]):
            if revision_mode == "revise_once":
                if max_revision_rounds > 0:
                    final_answer, final_critique, revision_rounds_used = revise_and_recritique(
                        question,
                        final_answer,
                        retrieved_docs,
                        citations,
                        config,
                        generator,
                        critique_mode,
                        support_threshold,
                        revised_answers,
                        1,
                    )
            elif revision_mode == "revise_until_supported":
                final_answer, final_critique, revision_rounds_used = revise_and_recritique(
                    question,
                    final_answer,
                    retrieved_docs,
                    citations,
                    config,
                    generator,
                    critique_mode,
                    support_threshold,
                    revised_answers,
                    max_revision_rounds,
                )
            elif revision_mode == "abstain_if_unsupported":
                final_answer = ABSTENTION_ANSWER
                abstained = True
            elif revision_mode == "keep_with_warning":
                final_answer = WARNING_PREFIX + final_answer
                warning_added = True
            else:
                raise RetrieverError(
                    "revision_mode must be one of: revise_once, revise_until_supported, "
                    "abstain_if_unsupported, keep_with_warning."
                )

        metadata = {
            "technique": "Self-RAG Style",
            "question": question,
            "generator": generator_name,
            "model": config.get("model"),
            "retrieval_backend": retrieval_backend,
            "retriever_type": retrieval_backend,
            "retrieval_decision_mode": retrieval_decision_mode,
            "critique_mode": critique_mode,
            "revision_mode": revision_mode,
            "max_revision_rounds": max_revision_rounds,
            "support_threshold": support_threshold,
            "candidate_count": candidate_count,
            "retrieval_needed": retrieval_needed,
            "retrieval_decision_reason": decision_reason,
            "initial_answer": initial_answer,
            "final_answer": final_answer,
            "critique_passed_initially": bool(initial_critique["passed"]),
            "critique_passed_finally": bool(final_critique["passed"]),
            "initial_support_score": float(initial_critique["score"]),
            "final_support_score": float(final_critique["score"]),
            "critique_reason": final_critique["reason"],
            "initial_critique_reason": initial_critique["reason"],
            "revision_rounds_used": revision_rounds_used,
            "abstained": abstained,
            "warning_added": warning_added,
            "supported_claim_count": int(final_critique.get("supported_claim_count", 0)),
            "unsupported_claim_count": int(final_critique.get("unsupported_claim_count", 0)),
            "retrieved_chunks": retrieved_docs,
            "revised_answers": revised_answers,
        }
        return make_result(
            answer=final_answer,
            retrieved_docs=retrieved_docs,
            citations=citations,
            metadata=metadata,
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Self-RAG Style for one query."""
    return SelfRAGTechnique().run_query(question, config)


def decide_retrieval_needed(
    question: str,
    mode: str,
    generator: BaseGenerator | None,
) -> tuple[bool, str]:
    """Decide whether retrieval should be used for a question."""
    if mode == "always_retrieve":
        return True, "always_retrieve selected."
    if mode == "lexical_need":
        tokens = set(re.findall(r"[a-z0-9]+", question.lower()))
        if len(tokens) <= 2 and not tokens.intersection(FACT_SEEKING_TERMS):
            return False, "Very short non-factual prompt."
        if tokens.intersection(FACT_SEEKING_TERMS):
            return True, "Question contains fact-seeking terms."
        return False, "No fact-seeking lexical cues found."
    if mode == "generator_decision":
        if generator is None:
            return True, "Generator decision unavailable; fell back to retrieval."
        try:
            response = generator.generate(build_retrieval_decision_prompt(question))
            decision = response.strip().upper()
            if decision.startswith("NO_RETRIEVE"):
                return False, response.strip()[:500]
            if decision.startswith("RETRIEVE"):
                return True, response.strip()[:500]
        except Exception as exc:  # noqa: BLE001 - fall back cleanly.
            return True, f"Generator retrieval decision failed ({type(exc).__name__}: {exc}); fell back to retrieval."
        return True, "Generator decision was not parseable; fell back to retrieval."
    raise RetrieverError(
        "retrieval_decision_mode must be one of: always_retrieve, lexical_need, generator_decision."
    )


def retrieve_self_rag_docs(
    question: str,
    config: dict[str, Any],
    retrieval_backend: str,
    top_k: int,
    candidate_count: int,
) -> list[dict[str, Any]]:
    """Retrieve evidence using the selected Self-RAG backend."""
    docs = retrieve_verifier_docs(question, config, retrieval_backend, top_k, candidate_count)
    annotated = []
    for doc in docs:
        row = doc.copy()
        row["self_rag_retriever"] = retrieval_backend
        annotated.append(row)
    return annotated


def generate_initial_answer(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    config: dict[str, Any],
    generator: BaseGenerator | None,
) -> str:
    """Generate the first answer with retrieved evidence or closed-book."""
    if generator is None:
        return MOCK_RETRIEVED_ANSWER if retrieved_docs else MOCK_CLOSED_BOOK_ANSWER
    if retrieved_docs:
        return generator.generate(build_answer_prompt(question, retrieved_docs, config))
    return generator.generate(build_closed_book_prompt(question, config))


def critique_self_rag_answer(
    question: str,
    answer: str,
    retrieved_docs: list[dict[str, Any]],
    citations: list[str],
    critique_mode: str,
    support_threshold: float,
    generator: BaseGenerator | None,
    retrieval_needed: bool,
) -> dict[str, Any]:
    """Critique answer support, treating intentional closed-book answers separately."""
    if not retrieval_needed:
        return {
            "mode": critique_mode,
            "score": 1.0,
            "passed": True,
            "reason": "Retrieval was not needed, so no evidence-support critique was required.",
            "supported_claim_count": 0,
            "unsupported_claim_count": 0,
        }
    return critique_answer_support(
        question,
        answer,
        retrieved_docs,
        citations,
        critique_mode,
        support_threshold,
        generator=generator,
    )


def revise_and_recritique(
    question: str,
    answer: str,
    retrieved_docs: list[dict[str, Any]],
    citations: list[str],
    config: dict[str, Any],
    generator: BaseGenerator | None,
    critique_mode: str,
    support_threshold: float,
    revised_answers: list[str],
    max_rounds: int,
) -> tuple[str, dict[str, Any], int]:
    """Revise an unsupported answer and critique each revision."""
    current_answer = answer
    current_critique = critique_answer_support(
        question,
        current_answer,
        retrieved_docs,
        citations,
        critique_mode,
        support_threshold,
        generator=generator,
    )
    rounds_used = 0
    for _ in range(max(0, max_rounds)):
        rounds_used += 1
        current_answer = revise_with_evidence(question, current_answer, retrieved_docs, config, generator)
        revised_answers.append(current_answer)
        current_critique = critique_answer_support(
            question,
            current_answer,
            retrieved_docs,
            citations,
            critique_mode,
            support_threshold,
            generator=generator,
        )
        if bool(current_critique["passed"]):
            break
    return current_answer, current_critique, rounds_used


def build_retrieval_decision_prompt(question: str) -> str:
    """Build a retrieval decision prompt."""
    return (
        "Decide whether external retrieval is needed to answer the user question "
        "reliably. Reply exactly RETRIEVE or NO_RETRIEVE.\n\n"
        f"Question: {question}\n\n"
        "Decision:"
    )


def build_closed_book_prompt(question: str, config: dict[str, Any]) -> str:
    """Build a closed-book answer prompt for no-retrieval cases."""
    query = config.get("current_query", {})
    choices = query.get("choices") if isinstance(query, dict) else None
    choices_text = ""
    if isinstance(choices, dict) and choices:
        choices_text = "\nChoices:\n" + "\n".join(f"{key}. {value}" for key, value in choices.items())
    return (
        "Answer the question directly and concisely. If you are not sure, say so."
        f"\n\nQuestion: {question}{choices_text}\n\nAnswer:"
    )


def clamp_int(value: Any, minimum: int, maximum: int) -> int:
    """Clamp an integer setting."""
    return max(minimum, min(maximum, int(value)))
