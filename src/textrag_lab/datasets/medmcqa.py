"""MedMCQA dataset preparation via HuggingFace datasets."""

from __future__ import annotations

import csv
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


DATASET_ID = "medmcqa"
DEMO_SAMPLE_SIZE = 20
DEFAULT_SAMPLE_SIZE = 100
SMALL_SAMPLE_SIZE = 500
CHOICE_LABELS = ("A", "B", "C", "D")
CHOICE_FIELDS = ("opa", "opb", "opc", "opd")
EVALUATION_SPLIT = "validation"


def prepare_medmcqa(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    """Download and convert MedMCQA rows to TextRAG-Lab processed files."""
    profile_mode = mode or mode_for_sample_size(sample_size)
    paths = get_medmcqa_paths(datasets_dir, profile_mode)
    if all(path.exists() for path in paths.values()):
        current_size = count_jsonl(paths["queries"])
        if sample_size is not None and current_size == sample_size:
            validate_medmcqa_files(paths)
            update_dataset_status(
                datasets_dir,
                DATASET_ID,
                mode=profile_mode,
                downloaded=True,
                processed=True,
                dataset_validity=metadata_for_status(medmcqa_validity_metadata()),
            )
            return {"paths": paths, "created": False, "sample_size": current_size}

    if sample_size is not None and sample_size <= 0:
        raise DatasetPreparationError("MedMCQA sample size must be greater than 0.")

    rows = load_medmcqa_dataset(sample_size)
    validity = medmcqa_validity_metadata()
    corpus, queries, qrels = convert_medmcqa_rows(rows, validity)
    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths["corpus"], corpus)
    write_jsonl(paths["queries"], queries)
    write_qrels(paths["qrels"], qrels)
    validate_medmcqa_files(paths)
    update_dataset_status(
        datasets_dir,
        DATASET_ID,
        mode=profile_mode,
        downloaded=True,
        processed=True,
        dataset_validity=metadata_for_status(validity),
    )
    return {"paths": paths, "created": True, "sample_size": len(queries)}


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


def get_medmcqa_paths(datasets_dir: Path, mode: str | None = None) -> dict[str, Path]:
    return processed_paths_for_mode(datasets_dir, DATASET_ID, mode or "mini")


def load_medmcqa_dataset(sample_size: int | None) -> list[dict[str, Any]]:
    """Load MedMCQA rows with stable split ordering."""
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError(
            "HuggingFace datasets is not installed. Run 'pip install -r requirements.txt' first."
        ) from exc

    dataset = load_dataset("openlifescienceai/medmcqa")
    split = dataset.get(EVALUATION_SPLIT)
    if split is None:
        raise DatasetPreparationError(f"MedMCQA source does not expose split '{EVALUATION_SPLIT}'.")
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for source_row in split:
        row = dict(source_row)
        row_id = str(row.get("id") or row.get("qid") or f"{EVALUATION_SPLIT}_{len(rows) + 1}")
        if row_id in seen_ids:
            continue
        seen_ids.add(row_id)
        row["_source_split"] = EVALUATION_SPLIT
        rows.append(row)
    return seeded_sample(rows, sample_size)


def convert_medmcqa_rows(
    rows: list[dict[str, Any]],
    validity: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, int]]]:
    """Convert MedMCQA rows into local corpus, MCQ queries, and qrels."""
    corpus: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    qrels: list[tuple[str, str, int]] = []

    for index, row in enumerate(rows, start=1):
        query_id = str(row.get("id") or row.get("qid") or f"medmcqa_q_{index:05d}")
        question = str(row.get("question") or "").strip()
        choices = normalize_choices(row)
        answer_key = normalize_answer_key(row.get("cop"), row.get("answer"), choices)
        if not question or not choices or answer_key not in choices:
            continue

        metadata = {
            "dataset_id": DATASET_ID,
            "source_dataset": "openlifescienceai/medmcqa",
            "source_split": str(row.get("_source_split", "")),
            "source_id": query_id,
            "task_type": "medical_multiple_choice_qa",
            "subject_name": str(row.get("subject_name") or ""),
            "topic_name": str(row.get("topic_name") or ""),
            "choice_type": str(row.get("choice_type") or ""),
        }
        reference_answer = choices[answer_key]
        queries.append(
            {
                "id": query_id,
                "query_id": query_id,
                "question": question,
                "choices": choices,
                "correct_answer": answer_key,
                "reference_answer": reference_answer,
                "metadata": metadata,
            }
        )

        doc_id = f"{query_id}_medical_context"
        corpus.append(
            {
                "id": doc_id,
                "title": f"MedMCQA derived context {query_id}",
                "text": build_local_corpus_text(index, row),
                "metadata": metadata,
            }
        )
        qrels.append((query_id, doc_id, 1))

    if not queries:
        raise DatasetPreparationError("MedMCQA conversion produced no valid MCQ queries.")
    return apply_dataset_metadata(corpus, validity), apply_dataset_metadata(queries, validity), qrels


def medmcqa_validity_metadata() -> dict[str, Any]:
    return dataset_validity_metadata(
        evaluation_split=EVALUATION_SPLIT,
        corpus_type="derived",
        source_dataset="openlifescienceai/medmcqa",
        source_revision="",
        sampling_method="deterministic_seeded_sample_without_split_mixing",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="no_question_text_choices_or_correct_answers_in_retrieval_documents",
        publication_valid=False,
        benchmark_limitations=[
            "MedMCQA does not provide a standalone retrieval corpus in this adapter.",
            "The derived local corpus must not be reported as a standard MedMCQA retrieval benchmark reproduction.",
        ],
    )


def normalize_choices(row: dict[str, Any]) -> dict[str, str]:
    choices: dict[str, str] = {}
    for label, field in zip(CHOICE_LABELS, CHOICE_FIELDS):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            choices[label] = value.strip()
    return choices


def normalize_answer_key(raw_cop: Any, raw_answer: Any, choices: dict[str, str]) -> str:
    """Normalize MedMCQA's zero-based correct option into A-D."""
    try:
        index = int(raw_cop)
    except (TypeError, ValueError):
        index = -1
    if 0 <= index < len(CHOICE_LABELS):
        return CHOICE_LABELS[index]

    answer = str(raw_answer or "").strip()
    if answer.upper() in choices:
        return answer.upper()
    for label, text in choices.items():
        if answer and answer.lower() == text.lower():
            return label
    return ""


def build_local_corpus_text(index: int, row: dict[str, Any]) -> str:
    sections = [f"Derived MedMCQA retrieval note {index}. Exact question, choices, and answer are excluded."]
    for field in ("exp", "explanation", "subject_name", "topic_name", "choice_type"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            sections.append(f"{field.replace('_', ' ').title()}: {value.strip()}")
    return "\n".join(sections)


def seeded_sample(rows: list[dict[str, Any]], sample_size: int | None) -> list[dict[str, Any]]:
    if sample_size is None or sample_size >= len(rows):
        return rows
    selected = list(rows)
    random.Random(DEFAULT_RANDOM_SEED).shuffle(selected)
    return selected[:sample_size]


def validate_medmcqa_files(paths: dict[str, Path]) -> None:
    corpus = load_jsonl(paths["corpus"])
    queries = load_jsonl(paths["queries"])
    if not corpus or not queries or not paths["qrels"].exists():
        raise DatasetPreparationError("MedMCQA conversion produced missing or empty processed files.")
    corpus_ids = {str(row.get("id")) for row in corpus}
    for query in queries:
        required = ("query_id", "question", "choices", "correct_answer", "reference_answer", "metadata")
        if any(field not in query for field in required):
            raise DatasetPreparationError("MedMCQA queries.jsonl is missing required MCQ fields.")
        if str(query["correct_answer"]) not in query["choices"]:
            raise DatasetPreparationError("MedMCQA correct_answer does not match a choice label.")
    with paths["qrels"].open("r", encoding="utf-8", newline="") as file:
        qrels = list(csv.DictReader(file, delimiter="\t"))
    if not qrels or any(str(row.get("doc_id")) not in corpus_ids for row in qrels):
        raise DatasetPreparationError("MedMCQA qrels reference missing corpus documents.")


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
