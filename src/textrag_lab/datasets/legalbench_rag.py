"""LegalBench-RAG dataset adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.datasets.generic_hf_adapter import (
    DEFAULT_SAMPLE_SIZE,
    apply_dataset_metadata,
    convert_rows,
    count_jsonl,
    expand_nested_qa_rows,
    has_oversized_context,
    load_first_available,
    mode_for_sample_size,
    processed_paths,
    validate_processed_files,
    write_jsonl,
    write_qrels,
)
from textrag_lab.datasets.squad import DatasetPreparationError
from textrag_lab.datasets.status import update_dataset_status
from textrag_lab.datasets.validity import DEFAULT_RANDOM_SEED, dataset_validity_metadata, metadata_for_status


DATASET_ID = "legalbench_rag"
DISPLAY_NAME = "LegalBench-RAG"
TASK_TYPE = "legal_qa"
SOURCE_CANDIDATES: list[tuple[str, str | None]] = [
    ("orgrctera/legalbenchrag_cuad_qa", None),
    ("orgrctera/legalbenchrag_contractnli_qa", None),
]


def prepare_legalbench_rag(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    profile_mode = mode or mode_for_sample_size(sample_size)
    paths = processed_paths(datasets_dir, DATASET_ID, profile_mode)
    if all(path.exists() for path in paths.values()):
        current_size = count_jsonl(paths["queries"])
        if sample_size is not None and current_size == sample_size and not has_oversized_context(paths["corpus"]):
            validate_processed_files(paths, DISPLAY_NAME)
            update_dataset_status(
                datasets_dir,
                DATASET_ID,
                mode=profile_mode,
                downloaded=True,
                processed=True,
                dataset_validity=metadata_for_status(legalbench_validity_metadata("multiple_sources")),
            )
            return {"paths": paths, "created": False, "sample_size": current_size}

    if sample_size is not None and sample_size <= 0:
        raise DatasetPreparationError("LegalBench-RAG sample size must be greater than 0.")

    corpus, queries, qrels, validity = load_and_convert_legalbench_sources(sample_size)
    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths["corpus"], corpus)
    write_jsonl(paths["queries"], queries)
    write_qrels(paths["qrels"], qrels)
    validate_processed_files(paths, DISPLAY_NAME)
    update_dataset_status(
        datasets_dir,
        DATASET_ID,
        mode=profile_mode,
        downloaded=True,
        processed=True,
        dataset_validity=metadata_for_status(validity),
    )
    return {"paths": paths, "created": True, "sample_size": len(queries)}


def load_and_convert_legalbench_sources(
    sample_size: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, int]], dict[str, Any]]:
    corpus: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    qrels: list[tuple[str, str, int]] = []
    seen_questions: set[str] = set()
    errors: list[str] = []

    for path, config in SOURCE_CANDIDATES:
        remaining = None if sample_size is None else sample_size - len(queries)
        if remaining is not None and remaining <= 0:
            break
        source_name = f"{path}/{config}" if config else path
        try:
            rows, _, split_name = load_first_available([(path, config)], remaining)
            source_corpus, source_queries, source_qrels = convert_rows(
                expand_nested_qa_rows(rows),
                DATASET_ID,
                DISPLAY_NAME,
                source_name,
                TASK_TYPE,
            )
        except Exception as exc:  # noqa: BLE001 - keep source-level diagnostics.
            errors.append(f"{source_name}: {type(exc).__name__}: {exc}")
            continue

        query_id_map: dict[str, str] = {}
        source_docs_by_id = {str(row.get("id")): row for row in source_corpus}
        for query in source_queries:
            question = str(query.get("question") or "").strip()
            old_query_id = str(query.get("query_id") or query.get("id"))
            if not question or question in seen_questions:
                continue
            seen_questions.add(question)
            query_id_map[old_query_id] = old_query_id
            queries.append(query)

        kept_doc_ids = {
            doc_id
            for old_query_id in query_id_map
            for query_id, doc_id, _ in source_qrels
            if query_id == old_query_id
        }
        corpus.extend(row for doc_id, row in source_docs_by_id.items() if doc_id in kept_doc_ids)
        qrels.extend((query_id, doc_id, relevance) for query_id, doc_id, relevance in source_qrels if query_id in query_id_map)

    if not queries:
        detail = " | ".join(errors) if errors else "no source produced valid rows"
        raise DatasetPreparationError(f"{DISPLAY_NAME} conversion produced no valid queries. Tried: {detail}")
    validity = legalbench_validity_metadata("multiple_sources")
    return apply_dataset_metadata(corpus, validity), apply_dataset_metadata(queries, validity), qrels, validity


def legalbench_validity_metadata(evaluation_split: str) -> dict[str, Any]:
    return dataset_validity_metadata(
        evaluation_split=evaluation_split,
        corpus_type="derived",
        source_dataset=";".join(path for path, _ in SOURCE_CANDIDATES),
        source_revision="",
        sampling_method="deterministic_seeded_sample_without_split_mixing_per_source",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="derived_context_fields_used_when_available_no_synthetic_answer_fallback",
        publication_valid=False,
        benchmark_limitations=[
            "LegalBench-RAG combines multiple source datasets into a local derived corpus.",
            "Do not report this adapter as a standard single-dataset benchmark reproduction without a separate protocol.",
        ],
    )
