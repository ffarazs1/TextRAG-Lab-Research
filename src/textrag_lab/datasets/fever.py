"""FEVER dataset adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.datasets.generic_hf_adapter import DEFAULT_SAMPLE_SIZE, prepare_generic_hf_dataset


DATASET_ID = "fever"


def prepare_fever(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    return prepare_generic_hf_dataset(
        datasets_dir=datasets_dir,
        dataset_id=DATASET_ID,
        display_name="FEVER",
        source_candidates=[
            ("copenlu/fever_gold_evidence", None),
            ("maxzoech/fever", None),
            ("Dzeniks/fever_3way", None),
            ("lucadiliello/fever", None),
        ],
        task_type="fact_verification",
        sample_size=sample_size,
        mode=mode,
    )
