"""Generic HuggingFace dataset adapter for TextRAG-Lab mini/full profiles."""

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


DEMO_SAMPLE_SIZE = 20
DEFAULT_SAMPLE_SIZE = 100
SMALL_SAMPLE_SIZE = 500
MAX_CONTEXT_CHARS = 24_000


def prepare_generic_hf_dataset(
    *,
    datasets_dir: Path,
    dataset_id: str,
    display_name: str,
    source_candidates: list[tuple[str, str | None]],
    task_type: str,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    """Download a HuggingFace dataset and convert common QA/fact rows."""
    profile_mode = mode or mode_for_sample_size(sample_size)
    paths = processed_paths(datasets_dir, dataset_id, profile_mode)
    if all(path.exists() for path in paths.values()):
        current_size = count_jsonl(paths["queries"])
        if sample_size is not None and current_size == sample_size and not has_oversized_context(paths["corpus"]):
            validate_processed_files(paths, display_name)
            validity = generic_validity_metadata(
                display_name=display_name,
                source_dataset="unknown_existing_processed_files",
                evaluation_split="unknown",
                corpus_type="derived",
            )
            update_dataset_status(
                datasets_dir,
                dataset_id,
                mode=profile_mode,
                downloaded=True,
                processed=True,
                dataset_validity=metadata_for_status(validity),
            )
            return {"paths": paths, "created": False, "sample_size": current_size}

    if sample_size is not None and sample_size <= 0:
        raise DatasetPreparationError(f"{display_name} sample size must be greater than 0.")

    corpus, queries, qrels, validity = load_and_convert_first_available(
        source_candidates=source_candidates,
        sample_size=sample_size,
        dataset_id=dataset_id,
        display_name=display_name,
        task_type=task_type,
    )
    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths["corpus"], corpus)
    write_jsonl(paths["queries"], queries)
    write_qrels(paths["qrels"], qrels)
    validate_processed_files(paths, display_name)
    update_dataset_status(
        datasets_dir,
            dataset_id,
            mode=profile_mode,
            downloaded=True,
            processed=True,
            dataset_validity=metadata_for_status(validity),
        )
    return {"paths": paths, "created": True, "sample_size": len(queries)}


def processed_paths(datasets_dir: Path, dataset_id: str, mode: str | None = None) -> dict[str, Path]:
    return processed_paths_for_mode(datasets_dir, dataset_id, mode or "mini")


def load_first_available(
    source_candidates: list[tuple[str, str | None]],
    sample_size: int | None,
) -> tuple[list[dict[str, Any]], str, str]:
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError(
            "HuggingFace datasets is not installed. Run 'pip install -r requirements.txt' first."
        ) from exc

    errors: list[str] = []
    for path, config in source_candidates:
        try:
            dataset = load_dataset(path, config) if config else load_dataset(path)
            rows, split_name = collect_rows(dataset, sample_size)
            if rows:
                source_name = f"{path}/{config}" if config else path
                return rows, source_name, split_name
            errors.append(f"{path}: no usable rows")
        except Exception as exc:  # noqa: BLE001 - collect source fallback failures.
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
    raise DatasetPreparationError(
        "No configured source could be loaded. Tried: " + " | ".join(errors)
    )


def load_and_convert_first_available(
    *,
    source_candidates: list[tuple[str, str | None]],
    sample_size: int | None,
    dataset_id: str,
    display_name: str,
    task_type: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, int]], dict[str, Any]]:
    """Load candidates until one both downloads and converts into valid rows."""
    errors: list[str] = []
    for path, config in source_candidates:
        source_name = f"{path}/{config}" if config else path
        try:
            rows, _, split_name = load_first_available([(path, config)], sample_size)
            rows = expand_nested_qa_rows(rows)
            corpus, queries, qrels = convert_rows(rows, dataset_id, display_name, source_name, task_type)
            validity = generic_validity_metadata(
                display_name=display_name,
                source_dataset=source_name,
                evaluation_split=split_name,
                corpus_type="derived",
            )
            return apply_dataset_metadata(corpus, validity), apply_dataset_metadata(queries, validity), qrels, validity
        except Exception as exc:  # noqa: BLE001 - collect fallback diagnostics.
            errors.append(f"{source_name}: {type(exc).__name__}: {exc}")
    raise DatasetPreparationError(
        "No configured source could be loaded and converted. Tried: " + " | ".join(errors)
    )


def collect_rows(dataset: Any, sample_size: int | None) -> tuple[list[dict[str, Any]], str]:
    rows: list[dict[str, Any]] = []
    split_names = ("validation", "dev", "test", "train")
    if not hasattr(dataset, "get"):
        iterable = dataset
        for source_row in iterable:
            row = dict(source_row)
            row["_source_split"] = "dataset"
            rows.append(row)
        return seeded_sample(rows, sample_size), "dataset"

    for split_name in split_names:
        split = dataset.get(split_name)
        if split is None:
            continue
        for source_row in split:
            row = dict(source_row)
            row["_source_split"] = split_name
            rows.append(row)
        return seeded_sample(rows, sample_size), split_name
    return rows, "missing"


def expand_nested_qa_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten paper/document rows that store several QA pairs in one record."""
    expanded: list[dict[str, Any]] = []
    for row in rows:
        qa_rows = extract_nested_qa_rows(row)
        if not qa_rows:
            expanded.append(row)
            continue
        for qa_row in qa_rows:
            merged = dict(row)
            for key in ("qas", "qa_pairs", "questions"):
                merged.pop(key, None)
            merged.update(qa_row)
            expanded.append(merged)
    return expanded


def extract_nested_qa_rows(row: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("qas", "qa_pairs", "questions"):
        raw = row.get(key)
        if raw is None:
            continue
        if isinstance(raw, list):
            return [dict(item) for item in raw if isinstance(item, dict)]
        if isinstance(raw, dict):
            if all(isinstance(value, list) for value in raw.values()):
                length = max((len(value) for value in raw.values()), default=0)
                rows = []
                for index in range(length):
                    item = {}
                    for field, values in raw.items():
                        if index < len(values):
                            item[field] = values[index]
                    rows.append(item)
                return rows
            return [raw]
    return []


def convert_rows(
    rows: list[dict[str, Any]],
    dataset_id: str,
    display_name: str,
    source_name: str,
    task_type: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, int]]]:
    corpus: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    qrels: list[tuple[str, str, int]] = []
    seen_questions: set[str] = set()

    for index, row in enumerate(rows, start=1):
        question = first_text(
            row,
            (
                "question",
                "question_text",
                "query",
                "claim",
                "input",
                "prompt",
                "sentence1",
                "statement",
                "title",
                "hypothesis",
            ),
        )
        if not question and task_type == "long_document_summarization":
            question = f"Summarize document {index}."
        if not question or question in seen_questions:
            continue
        choices = extract_choices(row)
        correct_answer = extract_correct_answer(row, choices)
        answers = extract_answers(row)
        if correct_answer and choices and not answers:
            answers = [choices[correct_answer]]
        context = truncate_context(extract_context(row, question, answers))
        if choices:
            context = context + "\nChoices: " + "; ".join(f"{key}. {value}" for key, value in choices.items())
        if not answers and task_type not in {"fact_verification", "hallucination_detection"}:
            continue
        seen_questions.add(question)
        query_id = first_text(row, ("id", "qid", "question_id", "uid")) or stable_id(dataset_id, question)
        reference_answer = answers[0] if answers else first_text(row, ("label", "gold_label", "classification")) or ""
        metadata = {
            "dataset_id": dataset_id,
            "source_dataset": source_name,
            "source_split": str(row.get("_source_split", "")),
            "source_id": query_id,
            "task_type": task_type,
            "all_reference_answers": answers,
        }
        query_row = {
            "id": query_id,
            "query_id": query_id,
            "question": question,
            "reference_answer": reference_answer,
            "metadata": metadata,
        }
        if choices:
            query_row["choices"] = choices
            query_row["correct_answer"] = correct_answer or choice_label_for_answer(reference_answer, choices) or ""
        queries.append(query_row)
        doc_id = f"{query_id}_context"
        corpus.append(
            {
                "id": doc_id,
                "title": f"{display_name} context {index}",
                "text": context,
                "metadata": metadata,
            }
        )
        qrels.append((query_id, doc_id, 1))

    if not queries:
        raise DatasetPreparationError(f"{display_name} conversion produced no valid queries.")
    return corpus, queries, qrels


def generic_validity_metadata(
    *,
    display_name: str,
    source_dataset: str,
    evaluation_split: str,
    corpus_type: str,
) -> dict[str, Any]:
    return dataset_validity_metadata(
        evaluation_split=evaluation_split,
        corpus_type=corpus_type,
        source_dataset=source_dataset,
        source_revision="",
        sampling_method="deterministic_seeded_sample_without_split_mixing",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="derived_context_fields_used_when_available_no_synthetic_answer_fallback",
        publication_valid=False,
        benchmark_limitations=[
            f"{display_name} uses a TextRAG-Lab derived local corpus and is not a standard benchmark reproduction unless independently verified against the official task protocol.",
        ],
    )


def extract_answers(row: dict[str, Any]) -> list[str]:
    raw = None
    for key in (
        "answer",
        "answers",
        "answer_text",
        "answer_texts",
        "exact_answer",
        "ideal_answer",
        "references",
        "reference",
        "expected_output",
        "excepted_output",
        "free_form_answer",
        "extractive_spans",
        "yes_no",
        "target",
        "output",
        "summary",
        "highlights",
        "abstract",
        "label",
        "gold_label",
        "classification",
    ):
        if key in row:
            raw = row[key]
            break
    if isinstance(raw, dict):
        raw = (
            raw.get("text")
            or raw.get("texts")
            or raw.get("aliases")
            or raw.get("value")
            or raw.get("answer")
            or raw.get("free_form_answer")
            or raw.get("extractive_spans")
            or raw.get("yes_no")
        )
    values = flatten_text(parse_serialized_json(raw))
    return dedupe(values)


def extract_choices(row: dict[str, Any]) -> dict[str, str]:
    """Extract multiple-choice options from common HF dataset schemas."""
    raw = None
    for key in ("choices", "options", "endings"):
        if key in row:
            raw = row[key]
            break
    if raw is None:
        option_values = []
        for key in ("opa", "opb", "opc", "opd", "ope"):
            value = first_text(row, (key,))
            if value:
                option_values.append(value)
        if not option_values:
            for key in ("A", "B", "C", "D", "E"):
                value = first_text(row, (key,))
                if value:
                    option_values.append(value)
        return labels_for_values(option_values)

    if isinstance(raw, dict):
        if "label" in raw and "text" in raw:
            labels = flatten_text(raw.get("label"))
            texts = flatten_text(raw.get("text"))
            return {label.upper(): text for label, text in zip(labels, texts) if label and text}
        direct: dict[str, str] = {}
        for key, value in raw.items():
            text = " ".join(flatten_text(value)).strip()
            if text:
                direct[str(key).upper()] = text
        return direct
    return labels_for_values(flatten_text(raw))


def extract_correct_answer(row: dict[str, Any], choices: dict[str, str]) -> str:
    """Return the correct option label when source fields make it available."""
    for key in ("answer_idx", "answer_index", "correct_answer", "correct_option", "gold", "cop"):
        if key not in row:
            continue
        raw = row[key]
        if isinstance(raw, int):
            labels = list(choices)
            if key == "cop" and 1 <= raw <= len(labels):
                return labels[raw - 1]
            if 0 <= raw < len(labels):
                return labels[raw]
        text = first_text(row, (key,))
        if not text:
            continue
        normalized = text.strip().upper()
        if normalized in choices:
            return normalized
        matched = choice_label_for_answer(text, choices)
        if matched:
            return matched
    return ""


def choice_label_for_answer(answer: str, choices: dict[str, str]) -> str:
    answer_norm = answer.strip().lower()
    for label, text in choices.items():
        if text.strip().lower() == answer_norm:
            return label
    return ""


def labels_for_values(values: list[str]) -> dict[str, str]:
    labels = ("A", "B", "C", "D", "E", "F")
    return {label: value for label, value in zip(labels, dedupe(values)) if value}


def extract_context(row: dict[str, Any], question: str, answers: list[str]) -> str:
    sections = []
    for key in (
        "context",
        "document",
        "passage",
        "article",
        "report",
        "contract",
        "paper",
        "abstract",
        "full_text",
        "text",
        "evidence",
        "evidence_wiki_url",
        "evidence_sentence",
        "support",
        "snippets",
        "rationale",
        "explanation",
        "background",
        "premise",
    ):
        values = flatten_text(row.get(key))
        if values:
            sections.append(f"{key.replace('_', ' ').title()}: " + " ".join(values))
    if not sections:
        sections.append(
            "Synthetic placeholder retrieval document. This adapter found no source context field "
            "and intentionally excludes the exact evaluation question and reference answers."
        )
    return "\n".join(sections)


def seeded_sample(rows: list[dict[str, Any]], sample_size: int | None) -> list[dict[str, Any]]:
    if sample_size is None or sample_size >= len(rows):
        return rows
    selected = list(rows)
    random.Random(DEFAULT_RANDOM_SEED).shuffle(selected)
    return selected[:sample_size]


def truncate_context(context: str) -> str:
    if len(context) <= MAX_CONTEXT_CHARS:
        return context
    return context[:MAX_CONTEXT_CHARS].rstrip() + "\n[Context truncated for local indexing.]"


def flatten_text(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (int, float, bool)):
        return [str(value)]
    if isinstance(value, dict):
        values: list[str] = []
        for item in value.values():
            values.extend(flatten_text(item))
        return values
    if isinstance(value, (list, tuple)):
        values: list[str] = []
        for item in value:
            values.extend(flatten_text(item))
        return values
    return []


def parse_serialized_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "[{":
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def first_text(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        values = flatten_text(row.get(key))
        if values:
            return values[0]
    return ""


def dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    for value in values:
        text = value.strip()
        if text and text not in result:
            result.append(text)
    return result


def validate_processed_files(paths: dict[str, Path], display_name: str) -> None:
    corpus = load_jsonl(paths["corpus"])
    queries = load_jsonl(paths["queries"])
    if not corpus or not queries or not paths["qrels"].exists():
        raise DatasetPreparationError(f"{display_name} conversion produced missing or empty files.")
    corpus_ids = {str(row.get("id")) for row in corpus}
    with paths["qrels"].open("r", encoding="utf-8", newline="") as file:
        qrels = list(csv.DictReader(file, delimiter="\t"))
    if not qrels or any(str(row.get("doc_id")) not in corpus_ids for row in qrels):
        raise DatasetPreparationError(f"{display_name} qrels reference missing corpus documents.")


def stable_id(prefix: str, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_q_{digest}"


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


def has_oversized_context(path: Path) -> bool:
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            row = json.loads(line)
            if len(str(row.get("text") or "")) > MAX_CONTEXT_CHARS * 2:
                return True
    return False


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_qrels(path: Path, rows: list[tuple[str, str, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["query_id", "doc_id", "relevance"])
        writer.writerows(rows)
