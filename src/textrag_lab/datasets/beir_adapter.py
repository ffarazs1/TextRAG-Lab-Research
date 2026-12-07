"""Generic BEIR retrieval dataset adapter."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from textrag_lab.datasets.generic_hf_adapter import DEFAULT_SAMPLE_SIZE, mode_for_sample_size
from textrag_lab.datasets.squad import DatasetPreparationError
from textrag_lab.datasets.status import processed_paths_for_mode, update_dataset_status
from textrag_lab.datasets.validity import (
    DEFAULT_RANDOM_SEED,
    apply_dataset_metadata,
    dataset_validity_metadata,
    metadata_for_status,
)


def prepare_beir_dataset(
    *,
    datasets_dir: Path,
    dataset_id: str,
    display_name: str,
    beir_name: str,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    """Download a BEIR dataset from HuggingFace and convert it to TextRAG-Lab files."""
    profile_mode = mode or mode_for_sample_size(sample_size)
    paths = processed_paths(datasets_dir, dataset_id, profile_mode)
    if all(path.exists() for path in paths.values()):
        current_size = count_jsonl(paths["queries"])
        if sample_size is None or current_size == sample_size:
            validate_processed_files(paths, display_name)
            validity = beir_validity_metadata(display_name, beir_name, "unknown_existing_processed_files")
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

    corpus_ds, queries_ds, qrels_ds, qrels_split = load_beir(beir_name)
    validity = beir_validity_metadata(display_name, beir_name, qrels_split)
    corpus, queries, qrels = convert_rows(
        corpus_ds=corpus_ds,
        queries_ds=queries_ds,
        qrels_ds=qrels_ds,
        display_name=display_name,
        sample_size=sample_size,
        validity=validity,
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


def load_beir(beir_name: str) -> tuple[Any, Any, Any, str]:
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError(
            "HuggingFace datasets is not installed. Run 'pip install -r requirements.txt' first."
        ) from exc

    errors: list[str] = []
    for prefix in ("BeIR", "mteb"):
        try:
            corpus = load_dataset(f"{prefix}/{beir_name}", "corpus", split="corpus")
            queries = load_dataset(f"{prefix}/{beir_name}", "queries", split="queries")
            qrels, qrels_split = load_qrels_dataset(load_dataset, prefix, beir_name)
            return corpus, queries, qrels, qrels_split
        except Exception as exc:  # noqa: BLE001 - preserve fallback errors for user-facing message.
            errors.append(f"{prefix}/{beir_name}: {type(exc).__name__}: {exc}")
    raise DatasetPreparationError("No BEIR source could be loaded. Tried: " + " | ".join(errors))


def load_qrels_dataset(load_dataset: Any, prefix: str, beir_name: str) -> tuple[Any, str]:
    for split in ("test", "validation", "dev", "train"):
        try:
            return load_dataset(f"{prefix}/{beir_name}-qrels", split=split), split
        except Exception:  # noqa: BLE001 - try next split/source style.
            pass
    qrels = load_dataset(f"{prefix}/{beir_name}-qrels")
    if hasattr(qrels, "get"):
        for split in ("test", "validation", "dev", "train"):
            if qrels.get(split) is not None:
                return qrels[split], split
    raise DatasetPreparationError(f"No qrels split found for BEIR/{beir_name}.")


def convert_rows(
    *,
    corpus_ds: Any,
    queries_ds: Any,
    qrels_ds: Any,
    display_name: str,
    sample_size: int | None,
    validity: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[str, str, int]]]:
    query_by_id = {str(row.get("_id") or row.get("id")): row for row in queries_ds}
    corpus_by_id = {str(row.get("_id") or row.get("id")): row for row in corpus_ds}
    selected_query_ids: list[str] = []
    selected_qrels: list[tuple[str, str, int]] = []
    selected_doc_ids: set[str] = set()

    for row in qrels_ds:
        query_id = str(row.get("query-id") or row.get("query_id") or row.get("qid"))
        doc_id = str(row.get("corpus-id") or row.get("corpus_id") or row.get("doc_id") or row.get("pid"))
        if query_id not in query_by_id or doc_id not in corpus_by_id:
            continue
        if query_id not in selected_query_ids:
            if sample_size is not None and len(selected_query_ids) >= sample_size:
                continue
            selected_query_ids.append(query_id)
        if query_id in selected_query_ids:
            selected_qrels.append((query_id, doc_id, int(row.get("score") or 1)))
            selected_doc_ids.add(doc_id)

    if not selected_query_ids or not selected_qrels:
        raise DatasetPreparationError(f"{display_name} conversion produced no usable qrels.")

    queries = [
        {
            "id": query_id,
            "query_id": query_id,
            "question": str(query_by_id[query_id].get("text") or query_by_id[query_id].get("query") or ""),
            "reference_answer": "",
            "metadata": {
                "dataset": display_name,
                "source_dataset": validity["source_dataset"],
                "source_split": validity["evaluation_split"],
                "task_type": "retrieval",
            },
        }
        for query_id in selected_query_ids
    ]
    corpus = [
        {
            "id": doc_id,
            "title": str(corpus_by_id[doc_id].get("title") or display_name),
            "text": str(corpus_by_id[doc_id].get("text") or corpus_by_id[doc_id].get("contents") or ""),
            "metadata": {
                "dataset": display_name,
                "source_dataset": validity["source_dataset"],
                "source_split": "corpus",
            },
        }
        for doc_id in sorted(selected_doc_ids)
    ]
    return apply_dataset_metadata(corpus, validity), apply_dataset_metadata(queries, validity), selected_qrels


def beir_validity_metadata(display_name: str, beir_name: str, qrels_split: str) -> dict[str, Any]:
    return dataset_validity_metadata(
        evaluation_split=qrels_split,
        corpus_type="official",
        source_dataset=f"BEIR/{beir_name}",
        source_revision="",
        sampling_method="deterministic_qrels_order_sample_without_split_mixing",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="official_retrieval_corpus_and_qrels",
        publication_valid=True,
        benchmark_limitations=[
            f"{display_name} profiles demo/mini/small are deterministic query subsets; use full for a complete benchmark-sized run.",
        ],
    )


def validate_processed_files(paths: dict[str, Path], display_name: str) -> None:
    corpus_ids = {str(row.get("id")) for row in load_jsonl(paths["corpus"])}
    query_ids = {str(row.get("id") or row.get("query_id")) for row in load_jsonl(paths["queries"])}
    qrels = load_qrels(paths["qrels"])
    if not corpus_ids or not query_ids or not qrels:
        raise DatasetPreparationError(f"{display_name} conversion produced empty files.")
    missing_docs = [doc_id for _, doc_id, _ in qrels if doc_id not in corpus_ids]
    missing_queries = [query_id for query_id, _, _ in qrels if query_id not in query_ids]
    if missing_docs or missing_queries:
        raise DatasetPreparationError(f"{display_name} qrels reference missing corpus/query ids.")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def load_qrels(path: Path) -> list[tuple[str, str, int]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        return [(str(row["query_id"]), str(row["doc_id"]), int(row.get("relevance") or 1)) for row in reader]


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
