"""MedQA dataset adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.datasets.generic_hf_adapter import DEFAULT_SAMPLE_SIZE, prepare_generic_hf_dataset


DATASET_ID = "medqa"


def prepare_medqa(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    return prepare_generic_hf_dataset(
        datasets_dir=datasets_dir,
        dataset_id=DATASET_ID,
        display_name="MedQA",
        source_candidates=[("bigbio/med_qa", "med_qa_en_source"), ("GBaker/MedQA-USMLE-4-options", None)],
        task_type="medical_multiple_choice_qa",
        sample_size=sample_size,
        mode=mode,
    )
