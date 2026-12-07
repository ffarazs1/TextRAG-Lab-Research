"""ARC-Challenge dataset entry point."""

from pathlib import Path
from typing import Any

from textrag_lab.datasets.arc_common import DEFAULT_SAMPLE_SIZE, prepare_arc_common

DATASET_ID = "arc_challenge"


def prepare_arc_challenge(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    return prepare_arc_common(datasets_dir, DATASET_ID, "ARC-Challenge", sample_size, mode=mode)
