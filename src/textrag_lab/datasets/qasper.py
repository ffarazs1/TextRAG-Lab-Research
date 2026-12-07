"""QASPER dataset adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.datasets.generic_hf_adapter import DEFAULT_SAMPLE_SIZE, prepare_generic_hf_dataset


DATASET_ID = "qasper"


def prepare_qasper(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    return prepare_generic_hf_dataset(
        datasets_dir=datasets_dir,
        dataset_id=DATASET_ID,
        display_name="QASPER",
        source_candidates=[
            ("irenepap/qasper", None),
            ("urialon/converted_qasper", None),
            ("abertsch/converted_qasper", None),
        ],
        task_type="long_document_qa",
        sample_size=sample_size,
        mode=mode,
    )
