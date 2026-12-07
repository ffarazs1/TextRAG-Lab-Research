"""SciFact dataset preparation via BEIR HuggingFace datasets."""

from __future__ import annotations

import csv
import json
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


DATASET_ID = "scifact"
DEFAULT_SAMPLE_SIZE = 100
EVALUATION_SPLIT = "test"


def prepare_scifact(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    """Download and convert a small SciFact sample."""
    profile_mode = mode or mode_for_sample_size(sample_size)
    paths = get_scifact_paths(datasets_dir, profile_mode)
    if all(path.exists() for path in paths.values()):
        current_size = count_jsonl(paths["queries"])
        if sample_size is not None and current_size == sample_size:
            update_dataset_status(
                datasets_dir,
                DATASET_ID,
                mode=profile_mode,
                downloaded=True,
                processed=True,
                dataset_validity=metadata_for_status(scifact_validity_metadata()),
            )
            return {"paths": paths, "created": False, "sample_size": current_size}

    if sample_size is not None and sample_size <= 0:
        raise DatasetPreparationError("SciFact sample size must be greater than 0.")

    corpus_ds, queries_ds, qrels_ds = load_beir_scifact()
    validity = scifact_validity_metadata()
    corpus, queries, qrels = convert_rows(corpus_ds, queries_ds, qrels_ds, sample_size, validity)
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


def get_scifact_paths(datasets_dir: Path, mode: str | None = None) -> dict[str, Path]:
    """Return expected processed file paths."""
    return processed_paths_for_mode(datasets_dir, DATASET_ID, mode or "mini")


def load_beir_scifact() -> tuple[Any, Any, Any]:
    """Load BEIR SciFact corpus, queries, and qrels."""
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError(
            "HuggingFace datasets is not installed. Run 'pip install -r requirements.txt' first."
        ) from exc
    corpus = load_dataset("BeIR/scifact", "corpus", split="corpus")
    queries = load_dataset("BeIR/scifact", "queries", split="queries")
    qrels = load_dataset("BeIR/scifact-qrels", split=EVALUATION_SPLIT)
    return corpus, queries, qrels


def convert_rows(corpus_ds: Any, queries_ds: Any, qrels_ds: Any, sample_size: int | None, validity: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, int]]]:
    """Convert BEIR SciFact rows to TextRAG-Lab format."""
    query_by_id = {str(row["_id"]): row for row in queries_ds}
    corpus_by_id = {str(row["_id"]): row for row in corpus_ds}

    selected_qrels: list[tuple[str, str, int]] = []
    selected_query_ids: list[str] = []
    selected_doc_ids: set[str] = set()
    for row in qrels_ds:
        query_id = str(row["query-id"])
        doc_id = str(row["corpus-id"])
        if query_id not in query_by_id or doc_id not in corpus_by_id:
            continue
        if query_id not in selected_query_ids:
            if sample_size is not None and len(selected_query_ids) >= sample_size:
                continue
            selected_query_ids.append(query_id)
        if query_id in selected_query_ids:
            selected_qrels.append((query_id, doc_id, int(row["score"])))
            selected_doc_ids.add(doc_id)

    queries = [
        {
            "id": query_id,
            "query_id": query_id,
            "question": str(query_by_id[query_id]["text"]),
            "reference_answer": "Supported by retrieved scientific evidence.",
            "metadata": {
                "dataset_id": DATASET_ID,
                "source_dataset": "BEIR/scifact",
                "source_split": EVALUATION_SPLIT,
                "source_id": query_id,
                "task_type": "retrieval",
            },
        }
        for query_id in selected_query_ids
    ]
    corpus = [
        {
            "id": doc_id,
            "title": str(corpus_by_id[doc_id].get("title") or "SciFact"),
            "text": str(corpus_by_id[doc_id]["text"]),
            "metadata": {
                "dataset_id": DATASET_ID,
                "source_dataset": "BEIR/scifact",
                "source_split": "corpus",
                "task_type": "retrieval",
            },
        }
        for doc_id in sorted(selected_doc_ids)
    ]
    return apply_dataset_metadata(corpus, validity), apply_dataset_metadata(queries, validity), selected_qrels


def scifact_validity_metadata() -> dict[str, Any]:
    return dataset_validity_metadata(
        evaluation_split=EVALUATION_SPLIT,
        corpus_type="official",
        source_dataset="BEIR/scifact",
        source_revision="",
        sampling_method="deterministic_qrels_order_sample_without_split_mixing",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="official_retrieval_corpus_and_qrels",
        publication_valid=True,
        benchmark_limitations=[
            "Demo/mini/small profiles are deterministic query subsets; use full for complete BEIR SciFact reporting.",
        ],
    )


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
