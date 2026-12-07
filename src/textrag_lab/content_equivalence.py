"""Deterministic text content-equivalence identifiers."""

from __future__ import annotations

import hashlib
import re
import unicodedata


CONTENT_EQUIVALENCE_POLICY = {
    "name": "sha256_normalized_document_text_v1",
    "description": (
        "Unicode-normalize text with NFKC, case-fold, strip leading/trailing "
        "space, collapse internal whitespace to one ASCII space, then SHA256 "
        "the normalized text. The policy is conservative: it performs no "
        "semantic paraphrase matching and does not delete punctuation."
    ),
    "unicode_normalization": "NFKC",
    "casefold": True,
    "whitespace": "collapse_to_single_ascii_space",
    "punctuation_deletion": False,
    "semantic_matching": False,
    "hash": "sha256",
    "version": 1,
}


def normalize_content_text(text: str) -> str:
    """Return conservative deterministic text used for content equivalence."""
    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = normalized.casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def content_id_for_text(text: str) -> str:
    """Return SHA256 content id for conservatively normalized document text."""
    normalized = normalize_content_text(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
