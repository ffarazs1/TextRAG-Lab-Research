"""SQuAD dataset preparation via HuggingFace datasets."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from textrag_lab.datasets.status import (
    mode_for_sample_size,
    processed_paths_for_mode,
    update_dataset_status,
)
from textrag_lab.datasets.validity import (
    DEFAULT_RANDOM_SEED,
    apply_dataset_metadata,
    dataset_validity_metadata,
    metadata_for_status,
)


DATASET_ID = "squad"
PROCESSED_DIRNAME = "processed"
DEFAULT_SAMPLE_SIZE = 100
EVALUATION_SPLIT = "validation"


class DatasetPreparationError(Exception):
    """Raised when a dataset cannot be prepared."""


def prepare_squad(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    """Download and convert a small SQuAD sample into TextRAG-Lab format."""
    profile_mode = mode or mode_for_sample_size(sample_size)
    paths = get_squad_paths(datasets_dir, profile_mode)
    if all(path.exists() for path in paths.values()):
        current_size = count_jsonl(paths["queries"])
        if sample_size is not None and current_size == sample_size:
            update_dataset_status(
                datasets_dir,
                DATASET_ID,
                mode=profile_mode,
                downloaded=True,
                processed=True,
                dataset_validity=metadata_for_status(squad_validity_metadata()),
            )
            return {"paths": paths, "created": False, "sample_size": current_size}

    if sample_size is not None and sample_size <= 0:
        raise DatasetPreparationError("SQuAD sample size must be greater than 0.")

    dataset = load_hf_squad(sample_size)
    validity = squad_validity_metadata()
    documents, queries, qrels = convert_squad_rows(dataset, validity)

    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths["corpus"], documents)
    write_jsonl(paths["queries"], queries)
    write_qrels(paths["qrels"], qrels)

    update_dataset_status(
        datasets_dir,
        DATASET_ID,
        mode=profile_mode,
        downloaded=True,
        processed=True,
        dataset_validity=metadata_for_status(validity),
    )
    return {"paths": paths, "created": True, "sample_size": len(queries)}


def get_squad_paths(datasets_dir: Path, mode: str | None = None) -> dict[str, Path]:
    """Return expected SQuAD processed file paths."""
    return processed_paths_for_mode(datasets_dir, DATASET_ID, mode or "mini")


def load_hf_squad(sample_size: int | None) -> Any:
    """Load a bounded SQuAD sample from the official validation split."""
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError(
            "HuggingFace datasets is not installed. Run "
            "'pip install -r requirements.txt' first."
        ) from exc

    dataset = list(load_dataset("rajpurkar/squad", split=EVALUATION_SPLIT))
    return seeded_sample(dataset, sample_size)


def convert_squad_rows(dataset: Any, validity: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, int]]]:
    """Convert SQuAD rows to corpus, queries, and qrels."""
    corpus_by_context: dict[str, dict[str, str]] = {}
    queries: list[dict[str, str]] = []
    qrels: list[tuple[str, str, int]] = []

    for index, row in enumerate(dataset, start=1):
        context = str(row["context"])
        title = str(row.get("title") or "SQuAD")
        doc_id = context_doc_id(context)
        if doc_id not in corpus_by_context:
            corpus_by_context[doc_id] = {
                "id": doc_id,
                "title": title,
                "text": context,
                "metadata": {
                    "dataset_id": DATASET_ID,
                    "source_dataset": "rajpurkar/squad",
                    "source_split": EVALUATION_SPLIT,
                    "task_type": "extractive_qa",
                },
            }

        answers = row.get("answers") or {}
        answer_texts = answers.get("text") or []
        reference_answer = str(answer_texts[0]) if answer_texts else ""
        query_id = str(row.get("id") or f"squad_q_{index:04d}")

        queries.append(
            {
                "id": query_id,
                "query_id": query_id,
                "question": str(row["question"]),
                "reference_answer": reference_answer,
                "metadata": {
                    "dataset_id": DATASET_ID,
                    "source_dataset": "rajpurkar/squad",
                    "source_split": EVALUATION_SPLIT,
                    "source_id": query_id,
                    "task_type": "extractive_qa",
                },
            }
        )
        qrels.append((query_id, doc_id, 1))

    return apply_dataset_metadata(list(corpus_by_context.values()), validity), apply_dataset_metadata(queries, validity), qrels


def squad_validity_metadata() -> dict[str, Any]:
    return dataset_validity_metadata(
        evaluation_split=EVALUATION_SPLIT,
        corpus_type="official",
        source_dataset="rajpurkar/squad",
        source_revision="",
        sampling_method="deterministic_seeded_sample_without_split_mixing",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="official_context_contains_answer_spans_but_not_reference_answer_fields",
        publication_valid=True,
        benchmark_limitations=[
            "Prepared subsets are seeded samples of SQuAD validation, not full benchmark runs unless profile=full.",
        ],
    )


def context_doc_id(context: str) -> str:
    """Create a stable document id from context text."""
    digest = hashlib.sha1(context.encode("utf-8")).hexdigest()[:12]
    return f"squad_doc_{digest}"


def seeded_sample(rows: list[dict[str, Any]], sample_size: int | None) -> list[dict[str, Any]]:
    if sample_size is None or sample_size >= len(rows):
        return rows
    selected = list(rows)
    random.Random(DEFAULT_RANDOM_SEED).shuffle(selected)
    return selected[:sample_size]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL rows for previews."""
    if not path.exists():
        return []

    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def count_jsonl(path: Path) -> int:
    """Count non-empty JSONL rows."""
    with path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    """Write dictionaries to JSONL."""
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=True))
            file.write("\n")


def write_qrels(path: Path, rows: list[tuple[str, str, int]]) -> None:
    """Write qrels as TSV."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["query_id", "doc_id", "relevance"])
        writer.writerows(rows)
