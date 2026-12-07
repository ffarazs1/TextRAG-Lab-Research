"""RAGTruth dataset adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.datasets.generic_hf_adapter import DEFAULT_SAMPLE_SIZE, prepare_generic_hf_dataset


DATASET_ID = "ragtruth"


def prepare_ragtruth(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    return prepare_generic_hf_dataset(
        datasets_dir=datasets_dir,
        dataset_id=DATASET_ID,
        display_name="RAGTruth",
        source_candidates=[("ParticleMedia/RAGTruth", None), ("wandb/RAGTruth-processed", None)],
        task_type="hallucination_detection",
        sample_size=sample_size,
        mode=mode,
    )
