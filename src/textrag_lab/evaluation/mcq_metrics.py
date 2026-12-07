"""Multiple-choice answer parsing and metrics."""

from __future__ import annotations

import re
import string
from typing import Any


OPTION_PATTERN = re.compile(
    r"(?:^|\b)(?:answer\s*(?:is|:)?\s*)?[\(\[]?([A-Z])[\)\].:]?(?:\b|$)",
    re.IGNORECASE,
)


def parse_mcq_answer(answer: str, choices: dict[str, str] | list[Any]) -> str | None:
    """Extract an MCQ option label from a model answer or matching option text."""
    labels_to_text = normalize_choices(choices)
    if not answer.strip() or not labels_to_text:
        return None

    for match in OPTION_PATTERN.finditer(answer.strip()):
        label = match.group(1).upper()
        if label in labels_to_text:
            return label

    normalized_answer = normalize_text(answer)
    if not normalized_answer:
        return None

    for label, text in labels_to_text.items():
        normalized_text = normalize_text(text)
        if normalized_text and (
            normalized_answer == normalized_text
            or normalized_text in normalized_answer
        ):
            return label
    return None


def mcq_accuracy(
    prediction: str,
    correct_answer: str,
    choices: dict[str, str] | list[Any],
) -> float:
    """Return 1.0 if the parsed answer matches the correct option label."""
    parsed = parse_mcq_answer(prediction, choices)
    if parsed is None:
        return 0.0
    return float(parsed == normalize_label(correct_answer))


def invalid_response_rate(
    prediction: str,
    choices: dict[str, str] | list[Any],
) -> float:
    """Return 1.0 when an answer cannot be parsed as a valid option."""
    return float(parse_mcq_answer(prediction, choices) is None)


def normalize_choices(choices: dict[str, str] | list[Any]) -> dict[str, str]:
    """Return choices as normalized option-label to text mapping."""
    if isinstance(choices, dict):
        return {
            normalize_label(label): str(text)
            for label, text in choices.items()
            if normalize_label(label)
        }

    normalized: dict[str, str] = {}
    if isinstance(choices, list):
        for index, item in enumerate(choices):
            label = chr(ord("A") + index)
            if isinstance(item, dict):
                raw_label = item.get("label") or item.get("key") or label
                text = item.get("text") or item.get("value") or ""
                normalized[normalize_label(str(raw_label)) or label] = str(text)
            else:
                normalized[label] = str(item)
    return normalized


def normalize_label(value: str) -> str:
    """Normalize an option label such as 'a' or '(A)' to 'A'."""
    stripped = str(value).strip().upper()
    stripped = stripped.strip("()[]{}.:")
    if len(stripped) == 1 and stripped in string.ascii_uppercase:
        return stripped
    return stripped


def normalize_text(value: str) -> str:
    """Normalize answer text for option text matching."""
    lowered = value.lower()
    lowered = lowered.translate(str.maketrans("", "", string.punctuation))
    return " ".join(lowered.split())
