"""Lightweight confidence scoring for inference-time abstention-aware RAG.

These helpers are simple proxies, not a trained calibration model.
"""

from __future__ import annotations

from statistics import mean, median
from typing import Any

from textrag_lab.evaluation.answer_verification import lexical_overlap
from textrag_lab.evaluation.evidence_sufficiency import keyword_terms


COMBINED_CONFIDENCE_WEIGHTS = {
    "retrieval_score": 0.35,
    "evidence_overlap": 0.30,
    "answer_support": 0.35,
}


def score_confidence(
    question: str,
    answer: str,
    retrieved_docs: list[dict[str, Any]],
    mode: str,
    weights: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Return component and final confidence scores for an answer."""
    retrieval_score = retrieval_score_confidence(retrieved_docs)
    evidence_score = evidence_overlap_confidence(question, retrieved_docs)
    answer_score = answer_support_confidence(answer, retrieved_docs)
    if mode == "retrieval_score":
        final_score = retrieval_score
    elif mode == "evidence_overlap":
        final_score = evidence_score
    elif mode == "answer_support":
        final_score = answer_score
    elif mode == "combined":
        active_weights = weights or COMBINED_CONFIDENCE_WEIGHTS
        final_score = (
            float(active_weights.get("retrieval_score", 0.35)) * retrieval_score
            + float(active_weights.get("evidence_overlap", 0.30)) * evidence_score
            + float(active_weights.get("answer_support", 0.35)) * answer_score
        )
    else:
        raise ValueError(
            "confidence_mode must be one of: retrieval_score, evidence_overlap, "
            "answer_support, combined."
        )

    return {
        "confidence_mode": mode,
        "final_confidence_score": clamp01(final_score),
        "retrieval_score_confidence": clamp01(retrieval_score),
        "evidence_overlap_confidence": clamp01(evidence_score),
        "answer_support_confidence": clamp01(answer_score),
        "confidence_explanation": explain_confidence(
            mode,
            final_score,
            retrieval_score,
            evidence_score,
            answer_score,
        ),
    }


def retrieval_score_confidence(retrieved_docs: list[dict[str, Any]]) -> float:
    """Estimate confidence from normalized retrieval scores and top-score gap."""
    scores = [float(doc.get("score", 0.0) or 0.0) for doc in retrieved_docs]
    if not scores:
        return 0.0
    positive_scores = [max(0.0, score) for score in scores]
    max_score = max(positive_scores)
    if max_score <= 0.0:
        return 0.0
    normalized = [score / max_score for score in positive_scores]
    max_component = normalized[0]
    mean_component = mean(normalized)
    gap_component = (
        max(0.0, normalized[0] - normalized[1])
        if len(normalized) > 1
        else normalized[0]
    )
    return clamp01(0.45 * max_component + 0.35 * mean_component + 0.20 * gap_component)


def evidence_overlap_confidence(question: str, retrieved_docs: list[dict[str, Any]]) -> float:
    """Estimate confidence from question keyword coverage in retrieved evidence."""
    question_terms = keyword_terms(question)
    if not question_terms:
        return 0.0
    evidence_terms: set[str] = set()
    for doc in retrieved_docs:
        evidence_terms.update(keyword_terms(str(doc.get("title", ""))))
        evidence_terms.update(keyword_terms(str(doc.get("text", ""))))
    return len(question_terms & evidence_terms) / len(question_terms)


def answer_support_confidence(answer: str, retrieved_docs: list[dict[str, Any]]) -> float:
    """Estimate confidence from answer-term support in retrieved evidence."""
    return lexical_overlap(answer, retrieved_docs)


def apply_abstention_policy(
    answer: str,
    confidence_score: float,
    confidence_explanation: str,
    policy: str,
    confidence_threshold: float,
    warning_threshold: float,
    include_confidence_in_answer: bool,
) -> dict[str, Any]:
    """Apply an abstention policy and return the final answer and decision."""
    abstention_answer = "Insufficient evidence in the retrieved context to answer reliably."
    warning_prefix = (
        "Warning: confidence is low because the retrieved evidence may be insufficient. "
    )
    decision = "answer"
    final_answer = answer
    abstained = False
    warning_added = False

    if policy == "abstain_below_threshold":
        if confidence_score < confidence_threshold:
            final_answer = abstention_answer
            decision = "abstain"
            abstained = True
    elif policy == "warn_below_threshold":
        if confidence_score < warning_threshold:
            final_answer = warning_prefix + answer
            decision = "warn"
            warning_added = True
    elif policy == "answer_with_confidence":
        decision = "answer"
    elif policy == "strict_abstention":
        if confidence_score < warning_threshold:
            final_answer = abstention_answer
            decision = "abstain"
            abstained = True
    else:
        raise ValueError(
            "abstention_policy must be one of: abstain_below_threshold, "
            "warn_below_threshold, answer_with_confidence, strict_abstention."
        )

    if (include_confidence_in_answer or policy == "answer_with_confidence") and not abstained:
        final_answer = (
            f"{final_answer}\n\nConfidence: {confidence_score:.2f}. "
            f"{confidence_explanation}"
        )

    return {
        "answer": final_answer,
        "confidence_decision": decision,
        "abstained": abstained,
        "warning_added": warning_added,
    }


def aggregate_confidence_values(values: list[float]) -> dict[str, float]:
    """Return simple aggregate statistics for confidence scores."""
    if not values:
        return {"average": 0.0, "median": 0.0}
    return {"average": mean(values), "median": median(values)}


def explain_confidence(
    mode: str,
    final_score: float,
    retrieval_score: float,
    evidence_score: float,
    answer_score: float,
) -> str:
    """Build a compact confidence explanation."""
    return (
        f"{mode} confidence={clamp01(final_score):.3f}; "
        f"retrieval={clamp01(retrieval_score):.3f}, "
        f"evidence_overlap={clamp01(evidence_score):.3f}, "
        f"answer_support={clamp01(answer_score):.3f}."
    )


def clamp01(value: float) -> float:
    """Clamp a float to the 0-1 confidence range."""
    return max(0.0, min(1.0, float(value)))
