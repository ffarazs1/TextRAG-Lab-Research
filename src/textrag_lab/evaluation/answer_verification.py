"""Reusable lightweight answer verification helpers."""

from __future__ import annotations

import re
from typing import Any

from textrag_lab.evaluation.evidence_sufficiency import keyword_terms
from textrag_lab.evaluation.faithfulness_metrics import (
    citation_coverage,
    citation_overlap_score,
)


def verify_answer_support(
    question: str,
    answer: str,
    retrieved_docs: list[dict[str, Any]],
    citations: list[str],
    mode: str,
    threshold: float,
    generator: Any | None = None,
) -> dict[str, Any]:
    """Verify whether an answer is supported by retrieved evidence."""
    if mode == "lexical_overlap":
        score = lexical_overlap(answer, retrieved_docs)
        return result(mode, score, score >= threshold, f"Answer/evidence overlap={score:.4f}.")
    if mode == "citation_overlap":
        coverage = citation_coverage(answer, citations)
        overlap = citation_overlap_score(answer, retrieved_docs, citations)
        score = (coverage + overlap) / 2.0
        return result(
            mode,
            score,
            coverage > 0 and score >= threshold,
            f"Citation coverage={coverage:.4f}; citation overlap={overlap:.4f}.",
        )
    if mode == "lightweight_claim_check":
        claims = split_claims(answer)
        supported = [
            claim for claim in claims if lexical_overlap(claim, retrieved_docs) >= threshold
        ]
        score = len(supported) / len(claims) if claims else 0.0
        row = result(mode, score, score >= threshold, f"Supported claims={len(supported)}/{len(claims)}.")
        row["supported_claim_count"] = len(supported)
        row["unsupported_claim_count"] = max(0, len(claims) - len(supported))
        return row
    if mode == "generator_verifier":
        if generator is not None:
            try:
                response = generator.generate(build_generator_verifier_prompt(question, answer, retrieved_docs))
                passed = parse_pass_fail(response)
                if passed is not None:
                    return result(mode, 1.0 if passed else 0.0, passed, response.strip()[:500])
            except Exception as exc:  # noqa: BLE001 - fall back cleanly.
                fallback = verify_answer_support(
                    question,
                    answer,
                    retrieved_docs,
                    citations,
                    "lexical_overlap",
                    threshold,
                    None,
                )
                fallback["mode"] = mode
                fallback["reason"] = f"Generator verifier failed ({type(exc).__name__}: {exc}); {fallback['reason']}"
                return fallback
        fallback = verify_answer_support(question, answer, retrieved_docs, citations, "lexical_overlap", threshold, None)
        fallback["mode"] = mode
        fallback["reason"] = "Generator verifier unavailable; " + str(fallback["reason"])
        return fallback
    raise ValueError(
        "verifier_mode must be one of: lexical_overlap, citation_overlap, "
        "generator_verifier, lightweight_claim_check."
    )


def result(mode: str, score: float, passed: bool, reason: str) -> dict[str, Any]:
    """Build a normalized verifier result."""
    return {
        "mode": mode,
        "score": float(score),
        "passed": bool(passed),
        "reason": reason,
        "supported_claim_count": 0,
        "unsupported_claim_count": 0,
    }


def lexical_overlap(answer: str, retrieved_docs: list[dict[str, Any]]) -> float:
    """Return answer-term coverage in retrieved evidence."""
    answer_terms = keyword_terms(answer)
    if not answer_terms:
        return 0.0
    evidence_terms: set[str] = set()
    for doc in retrieved_docs:
        evidence_terms.update(keyword_terms(str(doc.get("title", ""))))
        evidence_terms.update(keyword_terms(str(doc.get("text", ""))))
    return len(answer_terms & evidence_terms) / len(answer_terms)


def split_claims(answer: str) -> list[str]:
    """Split an answer into simple claim-like sentences."""
    claims = [part.strip() for part in re.split(r"(?<=[.!?])\s+|;\s+", answer) if part.strip()]
    if claims:
        return claims
    return [answer.strip()] if answer.strip() else []


def build_generator_verifier_prompt(
    question: str,
    answer: str,
    retrieved_docs: list[dict[str, Any]],
) -> str:
    """Build a PASS/FAIL verifier prompt."""
    context = []
    for doc in retrieved_docs:
        context.append(f"[{doc.get('chunk_id', '')}] {doc.get('title', '')}\n{doc.get('text', '')}")
    return (
        "Given the question, retrieved evidence, and answer, is the answer fully "
        "supported by the evidence? Reply PASS or FAIL and give a short reason.\n\n"
        f"Question: {question}\n\n"
        f"Evidence:\n{chr(10).join(context) or 'No retrieved evidence.'}\n\n"
        f"Answer: {answer}\n\n"
        "Verification:"
    )


def parse_pass_fail(text: str) -> bool | None:
    """Parse PASS/FAIL from verifier output."""
    cleaned = text.strip().lower()
    if re.match(r"^pass\b", cleaned):
        return True
    if re.match(r"^fail\b", cleaned):
        return False
    return None
