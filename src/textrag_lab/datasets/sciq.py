"""SciQ dataset adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import random

from textrag_lab.datasets.generic_hf_adapter import (
    DEFAULT_SAMPLE_SIZE,
    mode_for_sample_size,
    processed_paths,
    write_jsonl,
    write_qrels,
)
from textrag_lab.datasets.squad import DatasetPreparationError
from textrag_lab.datasets.status import update_dataset_status
from textrag_lab.datasets.validity import (
    DEFAULT_RANDOM_SEED,
    apply_dataset_metadata,
    dataset_validity_metadata,
    metadata_for_status,
)


DATASET_ID = "sciq"
EVALUATION_SPLIT = "validation"


def prepare_sciq(
    datasets_dir: Path,
    sample_size: int | None = DEFAULT_SAMPLE_SIZE,
    mode: str | None = None,
) -> dict[str, Any]:
    from textrag_lab.datasets.medmcqa import count_jsonl

    profile_mode = mode or mode_for_sample_size(sample_size)
    paths = processed_paths(datasets_dir, DATASET_ID, profile_mode)
    if all(path.exists() for path in paths.values()) and sample_size is not None and count_jsonl(paths["queries"]) == sample_size:
        update_dataset_status(
            datasets_dir,
            DATASET_ID,
            mode=profile_mode,
            downloaded=True,
            processed=True,
            dataset_validity=metadata_for_status(sciq_validity_metadata()),
        )
        return {"paths": paths, "created": False, "sample_size": sample_size}
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise DatasetPreparationError("HuggingFace datasets is not installed.") from exc
    errors: list[str] = []
    for source_id in ("allenai/sciq", "sciq"):
        try:
            rows = list(load_dataset(source_id, split=EVALUATION_SPLIT))
            break
        except Exception as exc:  # noqa: BLE001 - preserve fallback diagnostics.
            errors.append(f"{source_id}: {type(exc).__name__}: {exc}")
    else:
        raise DatasetPreparationError(
            "No configured SciQ source could be loaded. Tried: " + " | ".join(errors)
        )
    if sample_size is not None and sample_size < len(rows):
        random.Random(DEFAULT_RANDOM_SEED).shuffle(rows)
        rows = rows[:sample_size]
    validity = sciq_validity_metadata()
    corpus, queries, qrels = [], [], []
    for index, row in enumerate(rows, start=1):
        qid = str(row.get("id") or f"sciq_q_{index:05d}")
        choices = {
            "A": str(row.get("correct_answer") or ""),
            "B": str(row.get("distractor1") or ""),
            "C": str(row.get("distractor2") or ""),
            "D": str(row.get("distractor3") or ""),
        }
        choices = {k: v for k, v in choices.items() if v}
        if not row.get("question") or "A" not in choices:
            continue
        metadata = {
            "dataset_id": DATASET_ID,
            "source_dataset": "allenai/sciq",
            "source_split": EVALUATION_SPLIT,
            "task_type": "multiple_choice_qa",
        }
        queries.append({"id": qid, "query_id": qid, "question": str(row["question"]), "choices": choices, "correct_answer": "A", "reference_answer": choices["A"], "metadata": metadata})
        doc_id = f"{qid}_science_context"
        support = str(row.get("support") or "")
        corpus.append({"id": doc_id, "title": f"SciQ support {index}", "text": f"Support: {support}", "metadata": metadata})
        qrels.append((qid, doc_id, 1))
    if not queries:
        raise DatasetPreparationError("SciQ conversion produced no valid rows.")
    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths["corpus"], apply_dataset_metadata(corpus, validity))
    write_jsonl(paths["queries"], apply_dataset_metadata(queries, validity))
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


def sciq_validity_metadata() -> dict[str, Any]:
    return dataset_validity_metadata(
        evaluation_split=EVALUATION_SPLIT,
        corpus_type="derived",
        source_dataset="allenai/sciq",
        source_revision="",
        sampling_method="deterministic_seeded_sample_without_split_mixing",
        random_seed=DEFAULT_RANDOM_SEED,
        leakage_status="support_only_no_question_text_or_explicit_answer_in_retrieval_documents",
        publication_valid=False,
        benchmark_limitations=[
            "SciQ support passages are row-level derived evidence, not a standalone retrieval benchmark corpus.",
        ],
    )
