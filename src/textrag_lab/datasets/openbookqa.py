"""OpenBookQA dataset preparation via HuggingFace datasets."""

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


DATASET_ID = "openbookqa"
DEFAULT_SAMPLE_SIZE = 100
EVALUATION_SPLIT = "validation"


def prepare_openbookqa(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    """Download and convert a small OpenBookQA sample."""
    profile_mode = mode or mode_for_sample_size(sample_size)
    paths = get_openbookqa_paths(datasets_dir, profile_mode)
    if all(path.exists() for path in paths.values()):
        current_size = count_jsonl(paths["queries"])
        if not queries_have_mcq_fields(paths["queries"]) and migrate_existing_mcq_fields(paths):
            update_dataset_status(
                datasets_dir,
                DATASET_ID,
                mode=profile_mode,
                downloaded=True,
                processed=True,
                dataset_validity=metadata_for_status(openbookqa_validity_metadata()),
            )
            return {"paths": paths, "created": True, "sample_size": current_size}
        if (
            sample_size is not None
            and current_size == sample_size
            and queries_have_mcq_fields(paths["queries"])
            and not corpus_has_choice_documents(paths["corpus"])
        ):
            update_dataset_status(
                datasets_dir,
                DATASET_ID,
                mode=profile_mode,
                downloaded=True,
                processed=True,
                dataset_validity=metadata_for_status(openbookqa_validity_metadata()),
            )
            return {"paths": paths, "created": False, "sample_size": current_size}

    if sample_size is not None and sample_size <= 0:
        raise DatasetPreparationError("OpenBookQA sample size must be greater than 0.")

    dataset = load_hf_dataset("allenai/openbookqa", "main", sample_size)
    validity = openbookqa_validity_metadata()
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


def get_openbookqa_paths(datasets_dir: Path, mode: str | None = None) -> dict[str, Path]:
    """Return expected processed file paths."""
    return processed_paths_for_mode(datasets_dir, DATASET_ID, mode or "mini")


def convert_rows(dataset: Any, validity: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, int]]]:
    """Convert OpenBookQA rows to corpus, queries, and qrels."""
    corpus: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    qrels: list[tuple[str, str, int]] = []

    for index, row in enumerate(dataset, start=1):
        query_id = str(row.get("id") or f"openbookqa_q_{index:04d}")
        labels = list(row["choices"]["label"])
        texts = list(row["choices"]["text"])
        choices = {str(label): str(text) for label, text in zip(labels, texts)}
        answer_key = str(row["answerKey"]).strip().upper()
        answer_text = texts[labels.index(answer_key)] if answer_key in labels else ""
        metadata = {
            "dataset_id": DATASET_ID,
            "source_dataset": "allenai/openbookqa/main",
            "source_split": EVALUATION_SPLIT,
            "source_id": query_id,
            "task_type": "multiple_choice_qa",
        }
        queries.append(
            {
                "id": query_id,
                "query_id": query_id,
                "question": str(row["question_stem"]),
                "choices": choices,
                "correct_answer": answer_key,
                "reference_answer": answer_text,
                "metadata": metadata,
            }
        )

        doc_id = f"{query_id}_openbook_placeholder"
        corpus.append({
            "id": doc_id,
            "title": f"OpenBookQA synthetic placeholder {index}",
            "text": (
                "Synthetic placeholder retrieval document. Exact question, answer choices, "
                "and correct answer are excluded because this adapter has no standalone "
                "official retrieval corpus."
            ),
            "metadata": metadata,
        })
        qrels.append((query_id, doc_id, 1))

    return apply_dataset_metadata(corpus, validity), apply_dataset_metadata(queries, validity), qrels


def openbookqa_validity_metadata() -> dict[str, Any]:
    return dataset_validity_metadata(
        evaluation_split=EVALUATION_SPLIT,
        corpus_type="synthetic",
        source_dataset="allenai/openbookqa/main",
        source_revision="",
        sampling_method="deterministic_seeded_sample_without_split_mixing",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="no_question_text_choices_or_correct_answers_in_retrieval_documents",
        publication_valid=False,
        benchmark_limitations=[
            "OpenBookQA adapter has no standalone official retrieval corpus.",
            "Synthetic retrieval placeholders are not standard OpenBookQA benchmark evidence.",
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


def queries_have_mcq_fields(path: Path) -> bool:
    """Return whether an existing queries file already has MCQ fields."""
    rows = load_jsonl(path)
    if not rows:
        return False
    return all(
        isinstance(row.get("choices"), (dict, list))
        and isinstance(row.get("correct_answer"), str)
        and isinstance(row.get("reference_answer"), str)
        for row in rows
    )


def corpus_has_choice_documents(path: Path) -> bool:
    rows = load_jsonl(path)
    return any("_choice_" in str(row.get("id") or "") for row in rows)


def migrate_existing_mcq_fields(paths: dict[str, Path]) -> bool:
    """Add MCQ fields to old OpenBookQA files using local corpus and qrels."""
    queries = load_jsonl(paths["queries"])
    corpus = load_jsonl(paths["corpus"])
    if not queries or not corpus or not paths["qrels"].exists():
        return False

    choices_by_query: dict[str, dict[str, str]] = {}
    for document in corpus:
        doc_id = str(document.get("id", ""))
        if "_choice_" not in doc_id:
            continue
        query_id, label = doc_id.rsplit("_choice_", 1)
        choices_by_query.setdefault(query_id, {})[label] = str(document.get("text", ""))

    correct_by_query: dict[str, str] = {}
    with paths["qrels"].open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row in reader:
            if row.get("relevance") != "1":
                continue
            doc_id = str(row.get("doc_id", ""))
            if "_choice_" not in doc_id:
                continue
            query_id, label = doc_id.rsplit("_choice_", 1)
            correct_by_query[query_id] = label

    migrated = []
    for query in queries:
        query_id = str(query.get("id") or query.get("query_id") or "")
        choices = choices_by_query.get(query_id, {})
        correct_answer = correct_by_query.get(query_id, "")
        if not choices or not correct_answer:
            return False
        row = dict(query)
        row["id"] = query_id
        row["query_id"] = query_id
        row["choices"] = dict(sorted(choices.items()))
        row["correct_answer"] = correct_answer
        row["reference_answer"] = choices.get(correct_answer, str(row.get("reference_answer", "")))
        migrated.append(row)

    write_jsonl(paths["queries"], migrated)
    return True


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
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
