"""Dataset validity metadata helpers."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


DEFAULT_RANDOM_SEED = 20250806
VALIDITY_METADATA_FILENAME = "dataset_metadata.json"


def dataset_validity_metadata(
    *,
    evaluation_split: str,
    corpus_type: str,
    source_dataset: str,
    source_revision: str = "",
    sampling_method: str = "deterministic_seeded_sample",
    random_seed: int | None = DEFAULT_RANDOM_SEED,
    leakage_status: str,
    publication_valid: bool,
    benchmark_limitations: list[str] | None = None,
) -> dict[str, Any]:
    """Return normalized dataset validity metadata."""
    return {
        "evaluation_split": str(evaluation_split),
        "corpus_type": str(corpus_type),
        "source_dataset": str(source_dataset),
        "source_revision": str(source_revision),
        "sampling_method": str(sampling_method),
        "random_seed": random_seed,
        "leakage_status": str(leakage_status),
        "publication_valid": bool(publication_valid),
        "benchmark_limitations": list(benchmark_limitations or []),
    }


def apply_dataset_metadata(rows: list[dict[str, Any]], metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """Attach dataset validity metadata to row metadata without mutating callers."""
    enriched: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        row_metadata = item.get("metadata")
        if not isinstance(row_metadata, dict):
            row_metadata = {}
        else:
            row_metadata = dict(row_metadata)
        row_metadata["dataset_validity"] = deepcopy(metadata)
        item["metadata"] = row_metadata
        enriched.append(item)
    return enriched


def metadata_for_status(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return the compact metadata payload stored in status and run files."""
    return deepcopy(metadata)
