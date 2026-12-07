"""Shared AI2 ARC Easy/Challenge conversion utilities."""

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


DEMO_SAMPLE_SIZE = 20
DEFAULT_SAMPLE_SIZE = 100
SMALL_SAMPLE_SIZE = 500
EVALUATION_SPLIT = "validation"


def prepare_arc_common(
    datasets_dir: Path,
    dataset_id: str,
    config_name: str,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    """Download and convert an ARC configuration to TextRAG-Lab files."""
    profile_mode = mode or mode_for_sample_size(sample_size)
    paths = get_arc_paths(datasets_dir, dataset_id, profile_mode)
    if all(path.exists() for path in paths.values()):
        current_size = count_jsonl(paths["queries"])
        if sample_size is not None and current_size == sample_size:
            validate_arc_files(paths)
            update_dataset_status(
                datasets_dir,
                dataset_id,
                mode=profile_mode,
                downloaded=True,
                processed=True,
                dataset_validity=metadata_for_status(arc_validity_metadata(config_name)),
            )
            return {"paths": paths, "created": False, "sample_size": current_size}
    if sample_size is not None and sample_size <= 0:
        raise DatasetPreparationError(f"{dataset_id} sample size must be greater than 0.")

    rows = load_arc_dataset(config_name, sample_size)
    validity = arc_validity_metadata(config_name)
    corpus, queries, qrels = convert_arc_rows(rows, dataset_id, config_name, validity)
    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths["corpus"], corpus)
    write_jsonl(paths["queries"], queries)
    write_qrels(paths["qrels"], qrels)
    validate_arc_files(paths)
    update_dataset_status(
        datasets_dir,
        dataset_id,
        mode=profile_mode,
        downloaded=True,
        processed=True,
        dataset_validity=metadata_for_status(validity),
    )
    return {"paths": paths, "created": True, "sample_size": len(queries)}


def get_arc_paths(datasets_dir: Path, dataset_id: str, mode: str | None = None) -> dict[str, Path]:
    return processed_paths_for_mode(datasets_dir, dataset_id, mode or "mini")


def load_arc_dataset(config_name: str, sample_size: int | None) -> list[dict[str, Any]]:
    """Load ARC rows from one documented evaluation split."""
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError(
            "HuggingFace datasets is not installed. Run 'pip install -r requirements.txt' first."
        ) from exc
    dataset = load_dataset("allenai/ai2_arc", config_name)
    split = dataset.get(EVALUATION_SPLIT)
    if split is None:
        raise DatasetPreparationError(f"ARC source does not expose split '{EVALUATION_SPLIT}'.")
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for source_row in split:
        row = dict(source_row)
        row_id = str(row.get("id") or f"{EVALUATION_SPLIT}_{len(rows) + 1}")
        if row_id in seen_ids:
            continue
        seen_ids.add(row_id)
        row["_source_split"] = EVALUATION_SPLIT
        rows.append(row)
    return seeded_sample(rows, sample_size)


def convert_arc_rows(
    rows: list[dict[str, Any]],
    dataset_id: str,
    config_name: str,
    validity: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, int]]]:
    """Convert ARC rows into a lightweight local corpus and MCQ queries."""
    corpus: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    qrels: list[tuple[str, str, int]] = []
    for index, row in enumerate(rows, start=1):
        query_id = str(row.get("id") or f"{dataset_id}_q_{index:05d}")
        question = str(row.get("question") or row.get("question_stem") or "").strip()
        labels, texts = normalize_choices(row.get("choices"))
        choices = {label: text for label, text in zip(labels, texts)}
        answer_key = normalize_answer_key(row.get("answerKey"), labels)
        if not question or not choices or not answer_key:
            continue
        reference_answer = choices[answer_key]
        metadata = {
            "dataset_id": dataset_id,
            "dataset_config": config_name,
            "source_split": str(row.get("_source_split", "")),
            "source_id": query_id,
            "task_type": "multiple_choice_qa",
        }
        queries.append({
            "id": query_id,
            "query_id": query_id,
            "question": question,
            "choices": choices,
            "correct_answer": answer_key,
            "reference_answer": reference_answer,
            "metadata": metadata,
        })
        doc_id = f"{query_id}_science_context"
        corpus.append({
            "id": doc_id,
            "title": f"ARC synthetic placeholder {query_id}",
            "text": build_local_corpus_text(index),
            "metadata": metadata,
        })
        qrels.append((query_id, doc_id, 1))
    if not queries:
        raise DatasetPreparationError(f"{dataset_id} conversion produced no valid MCQ queries.")
    return apply_dataset_metadata(corpus, validity), apply_dataset_metadata(queries, validity), qrels


def arc_validity_metadata(config_name: str) -> dict[str, Any]:
    return dataset_validity_metadata(
        evaluation_split=EVALUATION_SPLIT,
        corpus_type="synthetic",
        source_dataset=f"allenai/ai2_arc/{config_name}",
        source_revision="",
        sampling_method="deterministic_seeded_sample_without_split_mixing",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="no_question_text_choices_or_correct_answers_in_retrieval_documents",
        publication_valid=False,
        benchmark_limitations=[
            "ARC does not provide a standalone retrieval corpus in this adapter.",
            "The placeholder retrieval corpus is not evidence and must not be reported as a standard ARC retrieval benchmark reproduction.",
        ],
    )


def normalize_choices(raw: Any) -> tuple[list[str], list[str]]:
    if not isinstance(raw, dict):
        return [], []
    labels = [str(value).strip().upper() for value in list(raw.get("label") or [])]
    texts = [str(value).strip() for value in list(raw.get("text") or [])]
    pairs = [(label, text) for label, text in zip(labels, texts) if label and text]
    return [pair[0] for pair in pairs], [pair[1] for pair in pairs]


def normalize_answer_key(raw: Any, labels: list[str]) -> str:
    key = str(raw or "").strip().upper()
    if key in labels:
        return key
    # Some ARC variants encode answer positions as 1-based numbers.
    if key.isdigit() and 1 <= int(key) <= len(labels):
        return labels[int(key) - 1]
    return ""


def build_local_corpus_text(index: int) -> str:
    return (
        "Synthetic placeholder retrieval document for ARC item "
        f"{index}. This document intentionally excludes the exact evaluation "
        "question, answer choices, and correct answer."
    )


def seeded_sample(rows: list[dict[str, Any]], sample_size: int | None) -> list[dict[str, Any]]:
    if sample_size is None or sample_size >= len(rows):
        return rows
    selected = list(rows)
    random.Random(DEFAULT_RANDOM_SEED).shuffle(selected)
    return selected[:sample_size]


def validate_arc_files(paths: dict[str, Path]) -> None:
    corpus = load_jsonl(paths["corpus"])
    queries = load_jsonl(paths["queries"])
    if not corpus or not queries or not paths["qrels"].exists():
        raise DatasetPreparationError("ARC conversion produced missing or empty processed files.")
    corpus_ids = {str(row.get("id")) for row in corpus}
    for query in queries:
        required = ("query_id", "question", "choices", "correct_answer", "reference_answer", "metadata")
        if any(field not in query for field in required):
            raise DatasetPreparationError("ARC queries.jsonl is missing required MCQ fields.")
        if str(query["correct_answer"]) not in query["choices"]:
            raise DatasetPreparationError("ARC correct_answer does not match a choice label.")
    with paths["qrels"].open("r", encoding="utf-8", newline="") as file:
        qrels = list(csv.DictReader(file, delimiter="\t"))
    if not qrels or any(str(row.get("doc_id")) not in corpus_ids for row in qrels):
        raise DatasetPreparationError("ARC qrels reference missing corpus documents.")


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
