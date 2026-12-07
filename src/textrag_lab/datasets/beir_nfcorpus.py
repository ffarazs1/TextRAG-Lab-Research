"""BEIR NFCorpus dataset adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.datasets.beir_adapter import prepare_beir_dataset
from textrag_lab.datasets.generic_hf_adapter import DEFAULT_SAMPLE_SIZE


DATASET_ID = "beir_nfcorpus"


def prepare_beir_nfcorpus(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    return prepare_beir_dataset(
        datasets_dir=datasets_dir,
        dataset_id=DATASET_ID,
        display_name="BEIR-NFCorpus",
        beir_name="nfcorpus",
        sample_size=sample_size,
        mode=mode,
    )
