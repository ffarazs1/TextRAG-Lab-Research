"""Lightweight evidence sufficiency checks for corrective RAG."""

from __future__ import annotations

import re
from typing import Any


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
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
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def evaluate_evidence_sufficiency(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    mode: str,
    threshold: float,
    generator: Any | None = None,
) -> dict[str, Any]:
    """Return a sufficiency decision and score for retrieved evidence."""
    if mode == "lexical_overlap":
        score = lexical_overlap_score(question, retrieved_docs)
        return {
            "mode": mode,
            "score": score,
            "sufficient": score >= threshold,
            "reason": f"Question/evidence keyword overlap score={score:.4f}.",
        }
    if mode == "retrieval_score_threshold":
        score = normalized_retrieval_score(retrieved_docs)
        return {
            "mode": mode,
            "score": score,
            "sufficient": score >= threshold,
            "reason": f"Normalized retrieval score={score:.4f}.",
        }
    if mode == "generator_judge":
        if generator is not None:
            try:
                response = generator.generate(build_judge_prompt(question, retrieved_docs))
                sufficient = parse_yes_no(response)
                if sufficient is not None:
                    return {
                        "mode": mode,
                        "score": 1.0 if sufficient else 0.0,
                        "sufficient": sufficient,
                        "reason": response.strip()[:500],
                    }
            except Exception as exc:  # noqa: BLE001 - fall back to lexical proxy.
                fallback = evaluate_evidence_sufficiency(
                    question,
                    retrieved_docs,
                    "lexical_overlap",
                    threshold,
                    generator=None,
                )
                fallback["mode"] = mode
                fallback["reason"] = (
                    f"Generator judge failed ({type(exc).__name__}: {exc}); "
                    + str(fallback["reason"])
                )
                return fallback

        fallback = evaluate_evidence_sufficiency(
            question,
            retrieved_docs,
            "lexical_overlap",
            threshold,
            generator=None,
        )
        fallback["mode"] = mode
        fallback["reason"] = "Generator judge unavailable; " + str(fallback["reason"])
        return fallback

    raise ValueError(
        "evidence_check_mode must be one of: lexical_overlap, "
        "retrieval_score_threshold, generator_judge."
    )


def lexical_overlap_score(question: str, retrieved_docs: list[dict[str, Any]]) -> float:
    """Compute query keyword coverage in retrieved evidence."""
    query_terms = keyword_terms(question)
    if not query_terms:
        return 0.0
    evidence_terms: set[str] = set()
    for doc in retrieved_docs:
        evidence_terms.update(keyword_terms(str(doc.get("title", ""))))
        evidence_terms.update(keyword_terms(str(doc.get("text", ""))))
    return len(query_terms & evidence_terms) / len(query_terms)


def normalized_retrieval_score(retrieved_docs: list[dict[str, Any]]) -> float:
    """Convert retriever scores to a compact 0..1 sufficiency proxy."""
    if not retrieved_docs:
        return 0.0
    scores = [
        float(doc.get("normalized_score", doc.get("combined_score", doc.get("score", 0.0))))
        for doc in retrieved_docs
    ]
    if not scores:
        return 0.0
    if all(0.0 <= score <= 1.0 for score in scores):
        return max(scores)
    min_score = min(scores)
    max_score = max(scores)
    if max_score <= 0:
        return 0.0
    if max_score == min_score:
        return 1.0
    return (max_score - min_score) / max_score


def build_judge_prompt(question: str, retrieved_docs: list[dict[str, Any]]) -> str:
    """Build a yes/no evidence sufficiency judge prompt."""
    context = []
    for doc in retrieved_docs:
        context.append(f"[{doc.get('chunk_id', '')}] {doc.get('title', '')}\n{doc.get('text', '')}")
    return (
        "Is the retrieved evidence sufficient to answer the question? "
        "Answer yes or no and give a short reason.\n\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{chr(10).join(context) or 'No retrieved evidence.'}\n\n"
        "Judgment:"
    )


def parse_yes_no(text: str) -> bool | None:
    """Parse a yes/no judgment from generator output."""
    cleaned = text.strip().lower()
    if re.match(r"^(yes|y)\b", cleaned):
        return True
    if re.match(r"^(no|n)\b", cleaned):
        return False
    return None


def keyword_terms(text: str) -> set[str]:
    """Return normalized non-stopword terms."""
    return {
        token
        for token in re.findall(r"[A-Za-z0-9]+", text.lower())
        if token not in STOPWORDS and len(token) > 1
    }
