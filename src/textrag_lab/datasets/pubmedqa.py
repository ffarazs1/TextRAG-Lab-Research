"""PubMedQA dataset preparation via HuggingFace datasets."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Any

from textrag_lab.datasets.squad import DatasetPreparationError
from textrag_lab.datasets.status import mode_for_sample_size, processed_paths_for_mode, update_dataset_status
from textrag_lab.datasets.validity import (
    DEFAULT_RANDOM_SEED,
    apply_dataset_metadata,
    dataset_validity_metadata,
    metadata_for_status,
)


DATASET_ID = "pubmedqa"
DEFAULT_SAMPLE_SIZE = 100
EVALUATION_SPLIT = "train"


def prepare_pubmedqa(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    """Download and convert a small PubMedQA sample."""
    profile_mode = mode or mode_for_sample_size(sample_size)
    paths = get_pubmedqa_paths(datasets_dir, profile_mode)
    if all(path.exists() for path in paths.values()):
        current_size = count_jsonl(paths["queries"])
        if sample_size is not None and current_size == sample_size:
            update_dataset_status(
                datasets_dir,
                DATASET_ID,
                mode=profile_mode,
                downloaded=True,
                processed=True,
                dataset_validity=metadata_for_status(pubmedqa_validity_metadata()),
            )
            return {"paths": paths, "created": False, "sample_size": current_size}

    if sample_size is not None and sample_size <= 0:
        raise DatasetPreparationError("PubMedQA sample size must be greater than 0.")

    dataset = load_hf_dataset("qiaojin/PubMedQA", "pqa_labeled", sample_size)
    validity = pubmedqa_validity_metadata()
    corpus, queries, qrels = convert_rows(dataset, validity)
    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths["corpus"], corpus)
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


def get_pubmedqa_paths(datasets_dir: Path, mode: str | None = None) -> dict[str, Path]:
    """Return expected processed file paths."""
    return processed_paths_for_mode(datasets_dir, DATASET_ID, mode or "mini")


def convert_rows(dataset: Any, validity: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, int]]]:
    """Convert PubMedQA rows to corpus, queries, and qrels."""
    corpus: list[dict[str, str]] = []
    queries: list[dict[str, str]] = []
    qrels: list[tuple[str, str, int]] = []

    for index, row in enumerate(dataset, start=1):
        pubid = str(row.get("pubid") or index)
        query_id = f"pubmedqa_q_{pubid}"
        queries.append(
            {
                "id": query_id,
                "query_id": query_id,
                "question": str(row["question"]),
                "reference_answer": str(row.get("long_answer") or row.get("final_decision") or ""),
                "metadata": {
                    "dataset_id": DATASET_ID,
                    "source_dataset": "qiaojin/PubMedQA/pqa_labeled",
                    "source_split": EVALUATION_SPLIT,
                    "source_id": query_id,
                    "task_type": "biomedical_qa",
                },
            }
        )

        contexts = row["context"].get("contexts") or []
        labels = row["context"].get("labels") or []
        for context_index, context in enumerate(contexts, start=1):
            label = labels[context_index - 1] if context_index - 1 < len(labels) else "CONTEXT"
            doc_id = f"pubmedqa_doc_{pubid}_{context_index}"
            corpus.append({
                "id": doc_id,
                "title": str(label),
                "text": str(context),
                "metadata": {
                    "dataset_id": DATASET_ID,
                    "source_dataset": "qiaojin/PubMedQA/pqa_labeled",
                    "source_split": EVALUATION_SPLIT,
                    "task_type": "biomedical_qa",
                },
            })
            qrels.append((query_id, doc_id, 1))

    return apply_dataset_metadata(corpus, validity), apply_dataset_metadata(queries, validity), qrels


def pubmedqa_validity_metadata() -> dict[str, Any]:
    return dataset_validity_metadata(
        evaluation_split=EVALUATION_SPLIT,
        corpus_type="derived",
        source_dataset="qiaojin/PubMedQA/pqa_labeled",
        source_revision="",
        sampling_method="deterministic_seeded_sample_without_split_mixing",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="row_context_documents_without_reference_answer_fields",
        publication_valid=False,
        benchmark_limitations=[
            "PubMedQA contexts are row-level derived retrieval documents and are not a standalone retrieval benchmark corpus.",
        ],
    )


def load_hf_dataset(path: str, config: str, sample_size: int | None) -> Any:
    """Load a bounded HuggingFace dataset split."""
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError(
            "HuggingFace datasets is not installed. Run 'pip install -r requirements.txt' first."
        ) from exc
    rows = list(load_dataset(path, config, split=EVALUATION_SPLIT))
    if sample_size is None or sample_size >= len(rows):
        return rows
    random.Random(DEFAULT_RANDOM_SEED).shuffle(rows)
    return rows[:sample_size]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSONL rows for previews."""
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def count_jsonl(path: Path) -> int:
    """Count non-empty JSONL rows."""
    with path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    """Write rows to JSONL."""
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=True))
            file.write("\n")


def write_qrels(path: Path, rows: list[tuple[str, str, int]]) -> None:
    """Write qrels TSV."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["query_id", "doc_id", "relevance"])
        writer.writerows(rows)
