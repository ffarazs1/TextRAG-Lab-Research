"""Answer quality metrics for TextRAG-Lab."""

from __future__ import annotations

import re
import string
from collections import Counter


def exact_match(prediction: str, reference: str) -> float:
    """Return 1.0 when normalized prediction exactly matches reference."""
    return float(normalize_answer(prediction) == normalize_answer(reference))


def contains_answer(prediction: str, reference: str) -> float:
    """Return 1.0 when normalized reference appears inside prediction."""
    normalized_prediction = normalize_answer(prediction)
    normalized_reference = normalize_answer(reference)
    if not normalized_reference:
        return 0.0

    return float(normalized_reference in normalized_prediction)


def token_f1(prediction: str, reference: str) -> float:
    """Compute token-level F1 between prediction and reference."""
    prediction_tokens = normalize_answer(prediction).split()
    reference_tokens = normalize_answer(reference).split()

    if not prediction_tokens or not reference_tokens:
        return float(prediction_tokens == reference_tokens)

    overlap = Counter(prediction_tokens) & Counter(reference_tokens)
    num_same = sum(overlap.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation/articles, and normalize whitespace."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())
