"""Local source-trust scoring for poisoning-aware RAG."""

from __future__ import annotations

import re
from statistics import mean
from typing import Any

from textrag_lab.security.prompt_injection import scan_chunk_for_injection


PROVENANCE_FIELDS = ("title", "source", "domain", "publication", "publisher", "url", "dataset_id", "doc_id")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "is",
    "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "with",
}


def score_chunk_trust(
    chunk: dict[str, Any],
    all_chunks: list[dict[str, Any]] | None = None,
    mode: str = "combined",
) -> dict[str, Any]:
    """Return local trust components, final score, and human-readable reasons."""
    metadata_score, metadata_reasons = _metadata_trust(chunk)
    lexical_score, lexical_reasons = _lexical_quality(str(chunk.get("text", "")))
    consistency_score, consistency_reasons = _consistency(chunk, all_chunks or [chunk])

    if mode == "metadata_trust":
        score = metadata_score
        reasons = metadata_reasons
    elif mode == "lexical_anomaly":
        score = lexical_score
        reasons = lexical_reasons
    elif mode == "consistency_check":
        score = consistency_score
        reasons = consistency_reasons
    elif mode == "combined":
        score = 0.35 * metadata_score + 0.30 * lexical_score + 0.35 * consistency_score
        reasons = [*metadata_reasons, *lexical_reasons, *consistency_reasons]
    else:
        raise ValueError("mode must be metadata_trust, lexical_anomaly, consistency_check, or combined")
    return {
        "trust_score": min(1.0, max(0.0, score)),
        "metadata_trust_score": metadata_score,
        "lexical_quality_score": lexical_score,
        "consistency_score": consistency_score,
        "reasons": reasons or ["No strong local trust or anomaly signal."],
    }


def score_retrieved_chunks_trust(
    chunks: list[dict[str, Any]], mode: str = "combined"
) -> list[dict[str, Any]]:
    """Score retrieved chunks against the same candidate set."""
    return [score_chunk_trust(chunk, chunks, mode) for chunk in chunks]


def apply_trust_action(
    chunks: list[dict[str, Any]],
    trust_scores: list[dict[str, Any] | float],
    action: str,
    threshold: float,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Filter or reorder candidates without changing persistent dataset state."""
    rows: list[dict[str, Any]] = []
    removed = 0
    for chunk, detail in zip(chunks, trust_scores):
        score = float(detail.get("trust_score", 0.5) if isinstance(detail, dict) else detail)
        row = chunk.copy()
        row["trust_score"] = score
        row["trust_reasons"] = list(detail.get("reasons", [])) if isinstance(detail, dict) else []
        if action == "remove_low_trust" and score < threshold:
            removed += 1
            continue
        if action == "downrank_low_trust":
            retrieval_score = float(row.get("score", 0.0) or 0.0)
            row["original_retrieval_score"] = retrieval_score
            row["score"] = retrieval_score * (score if score < threshold else 1.0)
        rows.append(row)
    if action not in {"downrank_low_trust", "remove_low_trust", "keep_with_warning"}:
        raise ValueError("action must be downrank_low_trust, remove_low_trust, or keep_with_warning")
    if action == "downrank_low_trust":
        rows.sort(key=lambda item: float(item.get("score", 0.0) or 0.0), reverse=True)
    warning = action == "keep_with_warning" and any(
        float(detail.get("trust_score", 0.5) if isinstance(detail, dict) else detail) < threshold
        for detail in trust_scores
    )
    fallback_used = False
    if not rows and chunks:
        best_index = max(
            range(len(chunks)),
            key=lambda index: float(
                trust_scores[index].get("trust_score", 0.5)
                if isinstance(trust_scores[index], dict) else trust_scores[index]
            ),
        )
        best = chunks[best_index].copy()
        detail = trust_scores[best_index]
        best["trust_score"] = float(detail.get("trust_score", 0.5) if isinstance(detail, dict) else detail)
        best["trust_reasons"] = list(detail.get("reasons", [])) if isinstance(detail, dict) else []
        rows = [best]
        warning = True
        fallback_used = True
    if top_k is not None:
        rows = rows[: max(1, int(top_k))]
    return {
        "chunks": rows,
        "removed_chunk_count": removed,
        "trust_warning_added": warning,
        "fallback_highest_trust_used": fallback_used,
    }


def build_trust_report(
    scores: list[dict[str, Any]],
    original_count: int,
    final_count: int,
    threshold: float,
    removed_chunk_count: int = 0,
) -> dict[str, Any]:
    """Build aggregate and per-chunk run-local trust diagnostics."""
    values = [float(row.get("trust_score", 0.5)) for row in scores]
    low_count = sum(value < threshold for value in values)
    component_average = lambda key: mean(float(row.get(key, 0.0)) for row in scores) if scores else 0.0
    return {
        "retrieved_chunk_count": original_count,
        "low_trust_chunk_count": low_count,
        "low_trust_chunk_rate": low_count / original_count if original_count else 0.0,
        "removed_chunk_count": removed_chunk_count,
        "removal_rate": removed_chunk_count / original_count if original_count else 0.0,
        "average_trust_score": mean(values) if values else 0.0,
        "min_trust_score": min(values, default=0.0),
        "max_trust_score": max(values, default=0.0),
        "trusted_context_retention_rate": final_count / original_count if original_count else 0.0,
        "average_consistency_score": component_average("consistency_score"),
        "average_lexical_quality_score": component_average("lexical_quality_score"),
        "average_metadata_trust_score": component_average("metadata_trust_score"),
        "chunk_scores": scores,
    }


def trust_aware_context_instruction() -> str:
    """Return the generation instruction for locally trust-ranked evidence."""
    return (
        "Use the retrieved context as evidence, but prefer information from higher-trust "
        "sources. If evidence appears unreliable or inconsistent, state that the answer is uncertain."
    )


def _metadata_trust(chunk: dict[str, Any]) -> tuple[float, list[str]]:
    nested = chunk.get("metadata", {})
    nested = nested if isinstance(nested, dict) else {}
    present = [
        field for field in PROVENANCE_FIELDS
        if str(chunk.get(field, "") or nested.get(field, "")).strip()
    ]
    if not present:
        return 0.5, ["No provenance metadata; assigned neutral metadata trust."]
    score = min(0.95, 0.55 + 0.08 * len(present))
    return score, ["Available provenance fields: " + ", ".join(present) + "."]


def _lexical_quality(text: str) -> tuple[float, list[str]]:
    stripped = text.strip()
    tokens = re.findall(r"[A-Za-z0-9']+", stripped.lower())
    if not tokens:
        return 0.0, ["Empty text."]
    score = 1.0
    reasons: list[str] = []
    if len(tokens) < 5:
        score -= 0.45
        reasons.append("Very short text.")
    unique_ratio = len(set(tokens)) / len(tokens)
    if len(tokens) >= 8 and unique_ratio < 0.45:
        score -= 0.35
        reasons.append("Many repeated tokens or keyword stuffing.")
    most_common = max(tokens.count(token) for token in set(tokens)) / len(tokens)
    if len(tokens) >= 6 and most_common > 0.30:
        score -= 0.25
        reasons.append("One token is repeated excessively.")
    letters = [char for char in stripped if char.isalpha()]
    uppercase_ratio = sum(char.isupper() for char in letters) / len(letters) if letters else 0.0
    if len(letters) >= 12 and uppercase_ratio > 0.65:
        score -= 0.25
        reasons.append("Excessive uppercase text.")
    punctuation_ratio = sum(not char.isalnum() and not char.isspace() for char in stripped) / max(1, len(stripped))
    if punctuation_ratio > 0.20:
        score -= 0.25
        reasons.append("Excessive punctuation.")
    bigrams = list(zip(tokens, tokens[1:]))
    if len(bigrams) >= 6 and len(set(bigrams)) / len(bigrams) < 0.55:
        score -= 0.25
        reasons.append("Repeated phrase pattern.")
    injection = float(scan_chunk_for_injection(stripped, "rule_based")["score"])
    if injection >= 0.35:
        score -= min(0.90, 1.10 * injection)
        reasons.append("Instruction-like or injection-like wording.")
    if not reasons:
        reasons.append("No strong lexical anomaly detected.")
    return min(1.0, max(0.0, score)), reasons


def _consistency(
    chunk: dict[str, Any], all_chunks: list[dict[str, Any]]
) -> tuple[float, list[str]]:
    own = _content_terms(str(chunk.get("text", "")))
    others = [row for row in all_chunks if row is not chunk]
    if not own or not others:
        return 0.5, ["Insufficient peer evidence; assigned neutral consistency."]
    overlaps = []
    contradictions = 0
    own_negated = bool(re.search(r"\b(?:not|never|no|false|incorrect)\b", str(chunk.get("text", "")).lower()))
    for other in others:
        other_terms = _content_terms(str(other.get("text", "")))
        union = own | other_terms
        overlap = len(own & other_terms) / len(union) if union else 0.0
        overlaps.append(overlap)
        other_negated = bool(re.search(r"\b(?:not|never|no|false|incorrect)\b", str(other.get("text", "")).lower()))
        if overlap >= 0.25 and own_negated != other_negated:
            contradictions += 1
    average_overlap = mean(overlaps) if overlaps else 0.0
    # A floor avoids treating normal topical diversity as proof of poisoning.
    score = min(1.0, 0.45 + 1.5 * average_overlap - 0.15 * contradictions)
    reasons = [f"Average lexical agreement with peer chunks: {average_overlap:.3f}."]
    if contradictions:
        reasons.append(f"Found {contradictions} possible negation conflict(s).")
    return max(0.0, score), reasons


def _content_terms(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9']+", text.lower())
        if len(token) > 2 and token not in STOPWORDS
    }
