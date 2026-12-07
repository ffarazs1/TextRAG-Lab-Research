from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from scripts import backfill_dataset_validity
from scripts.audit_dataset_validity import audit_dataset_profile
from textrag_lab.core.results import count_available_questions
from textrag_lab.datasets.status import (
    get_profile_status,
    load_dataset_status,
    processed_paths_for_mode,
    update_dataset_status,
)
from textrag_lab.datasets.validity import dataset_validity_metadata
from textrag_lab.evaluation.evaluator import select_evaluation_queries


def test_dataset_profile_isolation_keeps_prepared_modes_separate(tmp_path: Path) -> None:
    datasets_dir = tmp_path / "datasets"
    dataset_id = "fixture_dataset"

    demo_paths = processed_paths_for_mode(datasets_dir, dataset_id, "demo")
    mini_paths = processed_paths_for_mode(datasets_dir, dataset_id, "mini")
    write_dataset_profile(
        demo_paths,
        query_id="demo_q",
        question="Demo question?",
        answer="demo answer",
        split="validation",
    )
    write_dataset_profile(
        mini_paths,
        query_id="mini_q",
        question="Mini question?",
        answer="mini answer",
        split="test",
    )

    update_dataset_status(
        datasets_dir,
        dataset_id,
        mode="demo",
        processed=True,
        sample_size=1,
        corpus_rows=1,
        query_rows=1,
        qrels_rows=1,
        corpus_fingerprint="demo_fp",
        dataset_validity=dataset_validity_metadata(
            evaluation_split="validation",
            corpus_type="official",
            source_dataset="fixture",
            source_revision="local",
            sampling_method="first_n",
            leakage_status="checked_no_leakage",
            publication_valid=True,
        ),
    )
    update_dataset_status(
        datasets_dir,
        dataset_id,
        mode="mini",
        processed=True,
        sample_size=1,
        corpus_rows=1,
        query_rows=1,
        qrels_rows=1,
        corpus_fingerprint="mini_fp",
        dataset_validity=dataset_validity_metadata(
            evaluation_split="test",
            corpus_type="official",
            source_dataset="fixture",
            source_revision="local",
            sampling_method="first_n",
            leakage_status="checked_no_leakage",
            publication_valid=True,
        ),
    )

    status = load_dataset_status(datasets_dir, dataset_id)

    assert demo_paths["queries"] != mini_paths["queries"]
    assert json.loads(demo_paths["queries"].read_text(encoding="utf-8"))["id"] == "demo_q"
    assert json.loads(mini_paths["queries"].read_text(encoding="utf-8"))["id"] == "mini_q"
    assert get_profile_status(status, "demo")["corpus_fingerprint"] == "demo_fp"
    assert get_profile_status(status, "mini")["corpus_fingerprint"] == "mini_fp"
    assert count_available_questions(tmp_path, dataset_id, "demo") == 1
    assert count_available_questions(tmp_path, dataset_id, "mini") == 1


def test_dataset_validity_audit_flags_synthetic_leakage_split_mixing_and_invalid_qrels(tmp_path: Path) -> None:
    datasets_dir = tmp_path / "datasets"
    dataset_id = "leaky_dataset"
    paths = processed_paths_for_mode(datasets_dir, dataset_id, "demo")
    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(
        paths["corpus"],
        [
            {
                "id": "d1",
                "text": "Question: What gas do plants breathe in? Answer: carbon dioxide. Choices: oxygen nitrogen carbon dioxide",
                "metadata": {"source_split": "train"},
            },
            {"id": "d1", "text": "Duplicate document text", "metadata": {"source_split": "train"}},
        ],
    )
    write_jsonl(
        paths["queries"],
        [
            {
                "id": "q1",
                "question": "What gas do plants breathe in?",
                "reference_answer": "carbon dioxide",
                "choices": {"A": "oxygen", "B": "nitrogen", "C": "carbon dioxide"},
                "correct_answer": "C",
                "metadata": {"source_split": "validation"},
            }
        ],
    )
    write_qrels(paths["qrels"], [("q1", "d1", 1), ("missing_q", "missing_d", 0)])
    update_dataset_status(
        datasets_dir,
        dataset_id,
        mode="demo",
        processed=True,
        sample_size=1,
        corpus_rows=2,
        query_rows=1,
        qrels_rows=2,
        dataset_validity=dataset_validity_metadata(
            evaluation_split="validation",
            corpus_type="synthetic",
            source_dataset="fixture",
            source_revision="local",
            sampling_method="first_n",
            leakage_status="unchecked",
            publication_valid=True,
        ),
    )

    report = audit_dataset_profile(tmp_path, dataset_id, "demo")
    issues = report["issues"]

    assert not report["publication_valid"]
    assert report["errors"]
    assert any(issue.startswith("split_mixing:") for issue in issues)
    assert "answer_leakage:q1->d1" in issues
    assert "question_text_leakage:q1->d1" in issues
    assert "choice_text_leakage:q1->d1" in issues
    assert "invalid_qrel_missing_query:missing_q" in issues
    assert "invalid_qrel_missing_doc:missing_d" in issues
    assert "invalid_qrel_nonpositive_relevance:missing_q->missing_d" in issues


def test_official_relevant_answer_overlap_is_stat_not_error(tmp_path: Path) -> None:
    paths = prepared_validity_fixture(
        tmp_path,
        "official_answer_overlap",
        corpus_rows=[{"id": "d1", "text": "The answer is carbon dioxide.", "metadata": {"source_split": "validation"}}],
        query_rows=[{"id": "q1", "question": "What gas?", "reference_answer": "carbon dioxide", "metadata": {"source_split": "validation"}}],
        qrels=[("q1", "d1", 1)],
        corpus_type="official",
    )
    assert paths["corpus"].exists()

    report = audit_dataset_profile(tmp_path, "official_answer_overlap", "demo")

    assert report["errors"] == []
    assert report["statistics"]["relevant_evidence_answer_overlap"] == 1
    assert report["publication_valid"] is True


def test_official_unrelated_common_answer_overlap_is_not_error(tmp_path: Path) -> None:
    prepared_validity_fixture(
        tmp_path,
        "official_common_answer",
        corpus_rows=[
            {"id": "d1", "text": "Relevant page.", "metadata": {"source_split": "validation"}},
            {"id": "d2", "text": "A common answer yes appears here naturally.", "metadata": {"source_split": "validation"}},
        ],
        query_rows=[{"id": "q1", "question": "Was it accepted?", "reference_answer": "yes", "metadata": {"source_split": "validation"}}],
        qrels=[("q1", "d1", 1)],
        corpus_type="official",
    )

    report = audit_dataset_profile(tmp_path, "official_common_answer", "demo")

    assert report["errors"] == []
    assert report["statistics"]["unrelated_official_answer_overlap"] == 1
    assert "unrelated_official_answer_overlap:1" in report["warnings"]
    assert report["publication_valid"] is True


def test_official_repeated_question_text_with_different_qrels_is_warning(tmp_path: Path) -> None:
    prepared_validity_fixture(
        tmp_path,
        "official_repeated_question",
        corpus_rows=[
            {"id": "d1", "text": "First context.", "metadata": {"source_split": "validation"}},
            {"id": "d2", "text": "Second context.", "metadata": {"source_split": "validation"}},
        ],
        query_rows=[
            {"id": "q1", "question": "Who won?", "reference_answer": "A", "metadata": {"source_split": "validation", "source_id": "q1"}},
            {"id": "q2", "question": "Who won?", "reference_answer": "B", "metadata": {"source_split": "validation", "source_id": "q2"}},
        ],
        qrels=[("q1", "d1", 1), ("q2", "d2", 1)],
        corpus_type="official",
    )

    report = audit_dataset_profile(tmp_path, "official_repeated_question", "demo")

    assert report["errors"] == []
    assert any(issue.startswith("repeated_official_question_text:") for issue in report["warnings"])
    diagnostic = report["diagnostics"]["repeated_query_text_groups"][0]
    assert diagnostic["record_count"] == 2
    assert diagnostic["answers_differ"] is True
    assert diagnostic["relevant_qrels_differ"] is True
    assert diagnostic["relevant_content_qrels_differ"] is True
    assert diagnostic["full_records_identical"] is False
    assert report["publication_valid"] is True


def test_squad_style_repeated_wording_with_different_qrels_remains_valid(tmp_path: Path) -> None:
    prepared_validity_fixture(
        tmp_path,
        "squad_style_repeated_wording",
        corpus_rows=[
            {"id": "d1", "title": "Context 1", "text": "A first official context.", "metadata": {"source_split": "validation"}},
            {"id": "d2", "title": "Context 2", "text": "A second official context.", "metadata": {"source_split": "validation"}},
        ],
        query_rows=[
            {"id": "q1", "question": "What is named?", "reference_answer": "answer", "metadata": {"source_split": "validation", "source_id": "one"}},
            {"id": "q2", "question": "What is named?", "reference_answer": "answer", "metadata": {"source_split": "validation", "source_id": "two"}},
        ],
        qrels=[("q1", "d1", 1), ("q2", "d2", 1)],
        corpus_type="official",
    )

    report = audit_dataset_profile(tmp_path, "squad_style_repeated_wording", "demo")

    assert report["errors"] == []
    assert report["statistics"]["repeated_question_group_count"] == 1
    assert report["diagnostics"]["repeated_query_text_groups"][0]["relevant_content_qrels_differ"] is True
    assert report["publication_valid"] is True


def test_official_repeated_document_text_under_different_titles_is_warning(tmp_path: Path) -> None:
    prepared_validity_fixture(
        tmp_path,
        "official_repeated_document",
        corpus_rows=[
            {"id": "d1", "title": "Title A", "text": "Shared official text.", "metadata": {"source_split": "validation"}},
            {"id": "d2", "title": "Title B", "text": "Shared official text.", "metadata": {"source_split": "validation"}},
        ],
        query_rows=[{"id": "q1", "question": "Which page?", "reference_answer": "page", "metadata": {"source_split": "validation"}}],
        qrels=[("q1", "d1", 1)],
        corpus_type="official",
    )

    report = audit_dataset_profile(tmp_path, "official_repeated_document", "demo")

    assert report["errors"] == []
    assert any(issue.startswith("repeated_official_document_text:") for issue in report["warnings"])
    diagnostic = report["diagnostics"]["repeated_document_text_groups"][0]
    assert diagnostic["record_count"] == 2
    assert diagnostic["titles_differ"] is True
    assert diagnostic["full_records_identical"] is False
    assert report["publication_valid"] is True


def test_duplicate_query_and_document_ids_are_errors(tmp_path: Path) -> None:
    prepared_validity_fixture(
        tmp_path,
        "duplicate_ids",
        corpus_rows=[
            {"id": "d1", "text": "One.", "metadata": {"source_split": "validation"}},
            {"id": "d1", "text": "Two.", "metadata": {"source_split": "validation"}},
        ],
        query_rows=[
            {"id": "q1", "question": "One?", "reference_answer": "one", "metadata": {"source_split": "validation"}},
            {"id": "q1", "question": "Two?", "reference_answer": "two", "metadata": {"source_split": "validation"}},
        ],
        qrels=[("q1", "d1", 1)],
        corpus_type="official",
    )

    report = audit_dataset_profile(tmp_path, "duplicate_ids", "demo")

    assert "duplicate_query_id:q1" in report["errors"]
    assert "duplicate_document_id:d1" in report["errors"]
    assert report["publication_valid"] is False


def test_exact_duplicate_complete_evaluation_records_are_errors(tmp_path: Path) -> None:
    metadata = {"source_split": "validation"}
    prepared_validity_fixture(
        tmp_path,
        "duplicate_complete_records",
        corpus_rows=[
            {"id": "d1", "title": "T", "text": "Same document.", "metadata": metadata},
            {"id": "d2", "title": "T", "text": "Same document.", "metadata": metadata},
        ],
        query_rows=[
            {"id": "q1", "question": "Same?", "reference_answer": "same", "metadata": metadata},
            {"id": "q2", "question": "Same?", "reference_answer": "same", "metadata": metadata},
        ],
        qrels=[("q1", "d1", 1), ("q2", "d1", 1)],
        corpus_type="official",
    )

    report = audit_dataset_profile(tmp_path, "duplicate_complete_records", "demo")

    assert any(issue.startswith("duplicate_complete_query_record:") for issue in report["errors"])
    assert any(issue.startswith("duplicate_complete_document_record:") for issue in report["errors"])
    assert report["publication_valid"] is False


def test_duplicate_qrel_pairs_remain_errors(tmp_path: Path) -> None:
    prepared_validity_fixture(
        tmp_path,
        "duplicate_qrels",
        corpus_rows=[{"id": "d1", "text": "Evidence.", "metadata": {"source_split": "validation"}}],
        query_rows=[{"id": "q1", "question": "Question?", "reference_answer": "answer", "metadata": {"source_split": "validation"}}],
        qrels=[("q1", "d1", 1), ("q1", "d1", 1)],
        corpus_type="official",
    )

    report = audit_dataset_profile(tmp_path, "duplicate_qrels", "demo")

    assert "duplicate_qrel:q1->d1" in report["errors"]
    assert report["publication_valid"] is False


def test_synthetic_answer_and_question_copying_remains_error(tmp_path: Path) -> None:
    prepared_validity_fixture(
        tmp_path,
        "synthetic_copying",
        corpus_rows=[{"id": "d1", "text": "Question? The answer is copied.", "metadata": {"source_split": "validation"}}],
        query_rows=[{"id": "q1", "question": "Question?", "reference_answer": "copied", "metadata": {"source_split": "validation"}}],
        qrels=[("q1", "d1", 1)],
        corpus_type="synthetic",
    )

    report = audit_dataset_profile(tmp_path, "synthetic_copying", "demo")

    assert "question_text_leakage:q1->d1" in report["errors"]
    assert "answer_leakage:q1->d1" in report["errors"]
    assert report["publication_valid"] is False


def test_exact_equivalent_query_sampler_is_deterministic_and_records_exclusions() -> None:
    queries = [
        {"id": "q1", "question": " Who won? ", "reference_answer": "Alice"},
        {"id": "q2", "question": "who   won?", "reference_answer": "alice"},
        {"id": "q3", "question": "Who won?", "reference_answer": "Bob"},
    ]
    qrels = {"q1": {"d1"}, "q2": {"d2"}, "q3": {"d3"}}
    doc_content_ids = {"d1": "same-content", "d2": "same-content", "d3": "other-content"}

    selected_a, report_a = select_evaluation_queries(
        queries,
        3,
        qrels,
        doc_content_ids,
        deduplicate=True,
    )
    selected_b, report_b = select_evaluation_queries(
        queries,
        3,
        qrels,
        doc_content_ids,
        deduplicate=True,
    )

    assert [row["id"] for row in selected_a] == ["q1", "q3"]
    assert [row["id"] for row in selected_b] == ["q1", "q3"]
    assert report_a == report_b
    assert report_a["evaluation_queries_removed_as_exact_equivalents"] == 1
    assert report_a["removed_exact_equivalent_queries"] == [
        {"excluded_query_id": "q2", "retained_query_id": "q1"}
    ]


def test_disabling_query_deduplication_preserves_current_behavior() -> None:
    queries = [
        {"id": "q1", "question": "Same?", "reference_answer": "yes"},
        {"id": "q2", "question": "same?", "reference_answer": "YES"},
    ]
    qrels = {"q1": {"d1"}, "q2": {"d2"}}
    doc_content_ids = {"d1": "same-content", "d2": "same-content"}

    selected, report = select_evaluation_queries(
        queries,
        2,
        qrels,
        doc_content_ids,
        deduplicate=False,
    )

    assert [row["id"] for row in selected] == ["q1", "q2"]
    assert report["evaluation_queries_removed_as_exact_equivalents"] == 0


def test_derived_corpus_usage_is_warning_not_audit_error(tmp_path: Path) -> None:
    datasets_dir = tmp_path / "datasets"
    dataset_id = "derived_dataset"
    paths = processed_paths_for_mode(datasets_dir, dataset_id, "demo")
    write_dataset_profile(
        paths,
        query_id="q1",
        question="Which local fixture process is described?",
        answer="fixture process",
        split="validation",
    )
    update_dataset_status(
        datasets_dir,
        dataset_id,
        mode="demo",
        processed=True,
        sample_size=1,
        corpus_rows=1,
        query_rows=1,
        qrels_rows=1,
        dataset_validity=dataset_validity_metadata(
            evaluation_split="validation",
            corpus_type="derived",
            source_dataset="fixture",
            source_revision="local",
            sampling_method="static_fixture",
            leakage_status="checked_no_leakage",
            publication_valid=True,
        ),
    )

    report = audit_dataset_profile(tmp_path, dataset_id, "demo")

    assert report["errors"] == []
    assert report["warnings"] == ["derived_corpus_usage"]
    assert report["publication_valid"] is True


def test_backfill_marks_unaudited_legacy_metadata_unverified(tmp_path: Path, monkeypatch) -> None:
    datasets_dir = tmp_path / "datasets"
    dataset_id = "squad"
    update_dataset_status(
        datasets_dir,
        dataset_id,
        mode="unknown",
        processed=True,
        sample_size=1,
        corpus_rows=1,
        query_rows=1,
        qrels_rows=1,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "scripts/backfill_dataset_validity.py",
            "--project-root",
            str(tmp_path),
            "--datasets",
            dataset_id,
        ],
    )
    assert backfill_dataset_validity.main() == 0

    status = load_dataset_status(datasets_dir, dataset_id)
    metadata = get_profile_status(status, "unknown")["dataset_validity"]
    assert metadata["validation_status"] == "backfilled_unverified"
    assert metadata["provisional_metadata"] is True
    assert metadata["publication_valid"] is False
    assert metadata["original_publication_valid"] is True


def test_audit_does_not_promote_backfilled_unverified_metadata(tmp_path: Path) -> None:
    datasets_dir = tmp_path / "datasets"
    dataset_id = "backfilled_dataset"
    paths = processed_paths_for_mode(datasets_dir, dataset_id, "demo")
    write_dataset_profile(
        paths,
        query_id="q1",
        question="Which process is independently described?",
        answer="independent process",
        split="validation",
    )
    update_dataset_status(
        datasets_dir,
        dataset_id,
        mode="demo",
        processed=True,
        sample_size=1,
        corpus_rows=1,
        query_rows=1,
        qrels_rows=1,
        dataset_validity=dataset_validity_metadata(
            evaluation_split="validation",
            corpus_type="official",
            source_dataset="fixture",
            source_revision="local",
            sampling_method="static_fixture",
            leakage_status="checked_no_leakage",
            publication_valid=False,
        )
        | {
            "validation_status": "backfilled_unverified",
            "provisional_metadata": True,
            "original_publication_valid": True,
        },
    )

    report = audit_dataset_profile(tmp_path, dataset_id, "demo")

    assert report["errors"] == []
    assert "validation_status:backfilled_unverified" in report["warnings"]
    assert "publication_valid_false" in report["warnings"]
    assert report["publication_valid"] is False


def test_audit_rejects_publication_valid_claim_from_unverified_backfill(tmp_path: Path) -> None:
    datasets_dir = tmp_path / "datasets"
    dataset_id = "bad_backfill_claim"
    paths = processed_paths_for_mode(datasets_dir, dataset_id, "demo")
    write_dataset_profile(
        paths,
        query_id="q1",
        question="Which source is safe?",
        answer="safe source",
        split="validation",
    )
    update_dataset_status(
        datasets_dir,
        dataset_id,
        mode="demo",
        processed=True,
        sample_size=1,
        corpus_rows=1,
        query_rows=1,
        qrels_rows=1,
        dataset_validity=dataset_validity_metadata(
            evaluation_split="validation",
            corpus_type="official",
            source_dataset="fixture",
            source_revision="local",
            sampling_method="static_fixture",
            leakage_status="checked_no_leakage",
            publication_valid=True,
        )
        | {"validation_status": "backfilled_unverified", "provisional_metadata": True},
    )

    report = audit_dataset_profile(tmp_path, dataset_id, "demo")

    assert "publication_valid_true_with_unverified_backfill" in report["errors"]
    assert report["publication_valid"] is False


def prepared_validity_fixture(
    tmp_path: Path,
    dataset_id: str,
    *,
    corpus_rows: list[dict[str, object]],
    query_rows: list[dict[str, object]],
    qrels: list[tuple[str, str, int]],
    corpus_type: str,
) -> dict[str, Path]:
    datasets_dir = tmp_path / "datasets"
    paths = processed_paths_for_mode(datasets_dir, dataset_id, "demo")
    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths["corpus"], corpus_rows)
    write_jsonl(paths["queries"], query_rows)
    write_qrels(paths["qrels"], qrels)
    update_dataset_status(
        datasets_dir,
        dataset_id,
        mode="demo",
        processed=True,
        sample_size=len(query_rows),
        corpus_rows=len(corpus_rows),
        query_rows=len(query_rows),
        qrels_rows=len(qrels),
        dataset_validity=dataset_validity_metadata(
            evaluation_split="validation",
            corpus_type=corpus_type,
            source_dataset="fixture",
            source_revision="local",
            sampling_method="static_fixture",
            leakage_status="checked",
            publication_valid=True,
        ),
    )
    return paths


def write_dataset_profile(
    paths: dict[str, Path],
    *,
    query_id: str,
    question: str,
    answer: str,
    split: str,
) -> None:
    paths["corpus"].parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(paths["corpus"], [{"id": f"{query_id}_doc", "text": "Independent evidence.", "metadata": {"source_split": split}}])
    write_jsonl(paths["queries"], [{"id": query_id, "question": question, "reference_answer": answer, "metadata": {"source_split": split}}])
    write_qrels(paths["qrels"], [(query_id, f"{query_id}_doc", 1)])


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_qrels(path: Path, rows: list[tuple[str, str, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["query_id", "doc_id", "relevance"])
        writer.writerows(rows)
