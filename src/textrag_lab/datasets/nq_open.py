"""NQ-Open dataset preparation via HuggingFace datasets."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from textrag_lab.datasets.squad import DatasetPreparationError
from textrag_lab.datasets.status import processed_paths_for_mode, update_dataset_status
from textrag_lab.datasets.validity import (
    DEFAULT_RANDOM_SEED,
    apply_dataset_metadata,
    dataset_validity_metadata,
    metadata_for_status,
)


DATASET_ID = "nq_open"
DEMO_SAMPLE_SIZE = 20
DEFAULT_SAMPLE_SIZE = 100
SMALL_SAMPLE_SIZE = 500
EVALUATION_SPLIT = "validation"


def prepare_nq_open(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    """Download and convert NQ-Open rows to TextRAG-Lab processed files."""
    profile_mode = mode or mode_for_sample_size(sample_size)
    paths = get_nq_open_paths(datasets_dir, profile_mode)
    if all(path.exists() for path in paths.values()):
        current_size = count_jsonl(paths["queries"])
        if sample_size is not None and current_size == sample_size:
            validate_nq_open_files(paths)
            update_dataset_status(
                datasets_dir,
                DATASET_ID,
                mode=profile_mode,
                downloaded=True,
                processed=True,
            )
            return {"paths": paths, "created": False, "sample_size": current_size}

    if sample_size is not None and sample_size <= 0:
        raise DatasetPreparationError("NQ-Open sample size must be greater than 0.")

    rows = load_nq_open_dataset(sample_size)
    validity = nq_open_validity_metadata()
    corpus, queries, qrels = convert_nq_open_rows(rows, validity)
    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths["corpus"], corpus)
    write_jsonl(paths["queries"], queries)
    write_qrels(paths["qrels"], qrels)
    validate_nq_open_files(paths)
    update_dataset_status(
        datasets_dir,
            DATASET_ID,
            mode=profile_mode,
            downloaded=True,
            processed=True,
            dataset_validity=metadata_for_status(validity),
        )
    return {"paths": paths, "created": True, "sample_size": len(queries)}


def get_nq_open_paths(datasets_dir: Path, mode: str | None = None) -> dict[str, Path]:
    return processed_paths_for_mode(datasets_dir, DATASET_ID, mode or "mini")


def load_nq_open_dataset(sample_size: int | None) -> list[dict[str, Any]]:
    """Load NQ-Open rows from one documented evaluation split."""
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError(
            "HuggingFace datasets is not installed. Run 'pip install -r requirements.txt' first."
        ) from exc

    errors: list[str] = []
    for dataset_id in ("google-research-datasets/nq_open", "nq_open"):
        try:
            dataset = load_dataset(dataset_id)
            break
        except Exception as exc:  # noqa: BLE001 - keep compatibility fallback details.
            errors.append(f"{dataset_id}: {type(exc).__name__}: {exc}")
    else:
        raise DatasetPreparationError(
            "No configured NQ-Open source could be loaded. Tried: " + " | ".join(errors)
        )
    split = dataset.get(EVALUATION_SPLIT)
    if split is None:
        raise DatasetPreparationError(f"NQ-Open source does not expose split '{EVALUATION_SPLIT}'.")

    rows: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    for source_row in split:
        row = dict(source_row)
        question = str(row.get("question") or "").strip()
        if not question or question in seen_questions:
            continue
        seen_questions.add(question)
        row["_source_split"] = EVALUATION_SPLIT
        rows.append(row)
    return seeded_sample(rows, sample_size)


def convert_nq_open_rows(
    rows: list[dict[str, Any]],
    validity: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, int]]]:
    """Convert NQ-Open rows into local corpus, queries, and qrels."""
    corpus: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    qrels: list[tuple[str, str, int]] = []

    for index, row in enumerate(rows, start=1):
        question = str(row.get("question") or "").strip()
        answers = normalize_answers(row.get("answer") or row.get("answers"))
        if not question or not answers:
            continue

        query_id = str(row.get("id") or stable_id("nq_open_q", question))
        reference_answer = answers[0]
        metadata = {
            "dataset_id": DATASET_ID,
            "source_dataset": "nq_open",
            "source_split": str(row.get("_source_split", "")),
            "source_id": query_id,
            "task_type": "open_domain_qa",
            "all_reference_answers": answers,
        }
        queries.append(
            {
                "id": query_id,
                "query_id": query_id,
                "question": question,
                "reference_answer": reference_answer,
                "metadata": metadata,
            }
        )

        doc_id = f"{query_id}_answer_context"
        corpus.append(
            {
                "id": doc_id,
                "title": f"NQ-Open synthetic placeholder {index}",
                "text": build_local_corpus_text(index),
                "metadata": metadata,
            }
        )
        qrels.append((query_id, doc_id, 1))

    if not queries:
        raise DatasetPreparationError("NQ-Open conversion produced no valid QA queries.")
    return apply_dataset_metadata(corpus, validity), apply_dataset_metadata(queries, validity), qrels


def nq_open_validity_metadata() -> dict[str, Any]:
    return dataset_validity_metadata(
        evaluation_split=EVALUATION_SPLIT,
        corpus_type="synthetic",
        source_dataset="google-research-datasets/nq_open",
        source_revision="",
        sampling_method="deterministic_seeded_sample_without_split_mixing",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="no_reference_answers_or_exact_questions_in_retrieval_documents",
        publication_valid=False,
        benchmark_limitations=[
            "NQ-Open does not provide an official retrieval corpus in this adapter.",
            "Retrieval metrics over the synthetic placeholder corpus are not standard NQ-Open benchmark reproductions.",
        ],
    )


def normalize_answers(raw: Any) -> list[str]:
    if isinstance(raw, list):
        values = raw
    elif isinstance(raw, tuple):
        values = list(raw)
    elif isinstance(raw, str):
        values = [raw]
    else:
        values = []
    answers: list[str] = []
    for value in values:
        text = str(value).strip()
        if text and text not in answers:
            answers.append(text)
    return answers


def build_local_corpus_text(index: int) -> str:
    return (
        "Synthetic placeholder retrieval document for NQ-Open item "
        f"{index}. This document intentionally excludes the exact evaluation "
        "question and reference answers."
    )


def seeded_sample(rows: list[dict[str, Any]], sample_size: int | None) -> list[dict[str, Any]]:
    if sample_size is None or sample_size >= len(rows):
        return rows
    selected = list(rows)
    random.Random(DEFAULT_RANDOM_SEED).shuffle(selected)
    return selected[:sample_size]


def validate_nq_open_files(paths: dict[str, Path]) -> None:
    corpus = load_jsonl(paths["corpus"])
    queries = load_jsonl(paths["queries"])
    if not corpus or not queries or not paths["qrels"].exists():
        raise DatasetPreparationError("NQ-Open conversion produced missing or empty processed files.")
    corpus_ids = {str(row.get("id")) for row in corpus}
    for query in queries:
        required = ("query_id", "question", "reference_answer", "metadata")
        if any(field not in query for field in required):
            raise DatasetPreparationError("NQ-Open queries.jsonl is missing required QA fields.")
    with paths["qrels"].open("r", encoding="utf-8", newline="") as file:
        qrels = list(csv.DictReader(file, delimiter="\t"))
    if not qrels or any(str(row.get("doc_id")) not in corpus_ids for row in qrels):
        raise DatasetPreparationError("NQ-Open qrels reference missing corpus documents.")


def stable_id(prefix: str, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def mode_for_sample_size(sample_size: int | None) -> str:
    if sample_size is None:
        return "full"
    if sample_size <= DEMO_SAMPLE_SIZE:
        return "demo"
    if sample_size <= DEFAULT_SAMPLE_SIZE:
        return "mini"
    if sample_size <= SMALL_SAMPLE_SIZE:
        return "small"
    return "full"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_qrels(path: Path, rows: list[tuple[str, str, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["query_id", "doc_id", "relevance"])
        writer.writerows(rows)
