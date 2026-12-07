from __future__ import annotations

import math
import sys
import types
import json
import csv
from pathlib import Path

import pytest

from textrag_lab.content_equivalence import content_id_for_text, normalize_content_text
from textrag_lab.evaluation.answer_metrics import contains_answer, exact_match, token_f1
from textrag_lab.evaluation.mcq_metrics import invalid_response_rate, mcq_accuracy, parse_mcq_answer
from textrag_lab.evaluation.retrieval_metrics import (
    average_precision,
    content_aware_metric_bundle,
    deduplicate_retrieved_content,
    hit_at_k,
    map_score,
    mrr,
    ndcg,
    precision_at_k,
    recall_at_k,
)
from textrag_lab.preprocessing.chunker import build_chunks
from textrag_lab.evaluation.evaluator import run_evaluation


def test_answer_quality_metrics_use_normalized_text() -> None:
    assert exact_match("The Carbon Dioxide!", "carbon dioxide") == 1.0
    assert contains_answer("Plants absorb carbon dioxide during photosynthesis.", "carbon dioxide") == 1.0
    assert token_f1("carbon dioxide gas", "carbon dioxide") == pytest.approx(0.8)
    assert token_f1("oxygen", "carbon dioxide") == 0.0


def test_mcq_metrics_parse_labels_and_choice_text() -> None:
    choices = {"A": "oxygen", "B": "nitrogen", "C": "carbon dioxide"}

    assert parse_mcq_answer("Answer: C", choices) == "C"
    assert parse_mcq_answer("The answer is carbon dioxide.", choices) == "C"
    assert mcq_accuracy("C", "C", choices) == 1.0
    assert mcq_accuracy("A", "C", choices) == 0.0
    assert invalid_response_rate("not enough information", choices) == 1.0


def test_retrieval_metrics_handle_rank_and_duplicate_documents() -> None:
    retrieved = ["d3", "d1", "d1", "d2"]
    relevant = {"d1", "d2"}

    assert recall_at_k(retrieved, relevant, 3) == pytest.approx(0.5)
    assert hit_at_k(retrieved, relevant, 1) == 0.0
    assert hit_at_k(retrieved, relevant, 2) == 1.0
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(1 / 3)
    assert mrr(retrieved, relevant) == pytest.approx(0.5)
    assert ndcg(retrieved, relevant, 4) == pytest.approx(0.6509209)
    assert average_precision(retrieved, relevant) == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert map_score(retrieved, relevant) == average_precision(retrieved, relevant)


def test_content_id_is_shared_for_identical_normalized_text() -> None:
    assert normalize_content_text(" Café\nAU   LAIT! ") == "café au lait!"
    assert content_id_for_text("The SAME\ttext.") == content_id_for_text("the same text.")


def test_different_titles_do_not_prevent_content_equivalence() -> None:
    docs = [
        {"id": "d1", "title": "First", "text": "Shared body text."},
        {"id": "d2", "title": "Second", "text": "shared body   text."},
    ]

    chunks = build_chunks(docs, chunk_size=100, overlap=0)

    assert chunks[0]["doc_id"] == "d1"
    assert chunks[1]["doc_id"] == "d2"
    assert chunks[0]["content_id"] == chunks[1]["content_id"]


def test_genuinely_different_text_has_different_content_id() -> None:
    assert content_id_for_text("Shared body text.") != content_id_for_text("Different body text.")


def test_content_equivalent_duplicate_counts_as_relevant_and_collapses_rank() -> None:
    doc_content_ids = {"d1": "content-a", "d2": "content-a", "d3": "content-b"}
    retrieved_docs = [
        {"doc_id": "d3", "chunk_id": "c3"},
        {"doc_id": "d2", "chunk_id": "c2"},
        {"doc_id": "d1", "chunk_id": "c1"},
    ]

    metrics = content_aware_metric_bundle(retrieved_docs, {"d1"}, 2, doc_content_ids)

    assert metrics["raw_recall_at_k"] == 0.0
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["map"] == pytest.approx(0.5)
    assert metrics["ndcg"] == pytest.approx(1.0 / math.log2(3))
    assert metrics["content_deduplicated_retrieval_count"] == 2
    assert metrics["duplicate_retrieved_content_count"] == 1
    assert [doc["doc_id"] for doc in metrics["content_deduplicated_docs"]] == ["d3", "d2"]
    assert metrics["content_deduplicated_docs"][1]["original_doc_id"] == "d2"


def test_content_deduplicated_ranking_drives_recall_mrr_map_and_ndcg() -> None:
    doc_content_ids = {"d1": "A", "d1b": "A", "d2": "B", "d3": "C"}
    retrieved_docs = [
        {"doc_id": "d1b", "chunk_id": "c1b"},
        {"doc_id": "d1", "chunk_id": "c1"},
        {"doc_id": "d3", "chunk_id": "c3"},
        {"doc_id": "d2", "chunk_id": "c2"},
    ]

    metrics = content_aware_metric_bundle(retrieved_docs, {"d1", "d2"}, 3, doc_content_ids)

    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["map"] == pytest.approx((1 / 1 + 2 / 3) / 2)
    expected_dcg = 1.0 + 1.0 / 2.0
    expected_idcg = 1.0 + 1.0 / math.log2(3)
    assert metrics["ndcg"] == pytest.approx(expected_dcg / expected_idcg)
    assert [doc["content_id"] for doc in deduplicate_retrieved_content(retrieved_docs, doc_content_ids)] == ["A", "C", "B"]


def test_evaluator_saves_original_ids_while_scoring_equivalent_content(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    corpus_path = tmp_path / "corpus.jsonl"
    queries_path = tmp_path / "queries.jsonl"
    qrels_path = tmp_path / "qrels.tsv"
    runs_dir = tmp_path / "runs"
    shared_content_id = content_id_for_text("Shared evidence text.")
    write_jsonl(
        corpus_path,
        [
            {"id": "official_relevant", "title": "Relevant", "text": "Shared evidence text."},
            {"id": "official_duplicate", "title": "Duplicate Title", "text": "shared   evidence text."},
        ],
    )
    write_jsonl(
        queries_path,
        [{"id": "q1", "question": "Question?", "reference_answer": "answer"}],
    )
    with qrels_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, delimiter="\t")
        writer.writerow(["query_id", "doc_id", "relevance"])
        writer.writerow(["q1", "official_relevant", 1])

    module = types.ModuleType("tests.dummy_equivalence_rag")

    def run_query(question: str, config: dict[str, object]) -> dict[str, object]:
        return {
            "answer": "answer",
            "retrieved_docs": [
                {
                    "doc_id": "official_duplicate",
                    "chunk_id": "official_duplicate_chunk_0001",
                    "content_id": shared_content_id,
                    "title": "Duplicate Title",
                    "text": "shared evidence text.",
                }
            ],
            "citations": ["official_duplicate_chunk_0001"],
            "metadata": {},
        }

    module.run_query = run_query  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tests.dummy_equivalence_rag", module)
    monkeypatch.setitem(
        __import__("textrag_lab.evaluation.evaluator", fromlist=["TECHNIQUE_RUNNER_MODULES"]).TECHNIQUE_RUNNER_MODULES,
        "Dummy-Equivalence-RAG",
        "tests.dummy_equivalence_rag",
    )

    result = run_evaluation(
        "Dummy-Equivalence-RAG",
        "fixture",
        queries_path,
        qrels_path,
        runs_dir,
        {"corpus_path": corpus_path},
        num_questions=1,
        top_k=1,
    )

    metrics = result["metrics"]["per_query"][0]
    assert metrics["raw_recall_at_k"] == 0.0
    assert metrics["recall_at_k"] == 1.0
    context = json.loads((result["run_dir"] / "retrieved_contexts.jsonl").read_text(encoding="utf-8"))
    assert context["retrieved_docs"][0]["doc_id"] == "official_duplicate"
    assert context["content_deduplicated_retrieved_docs"][0]["original_doc_id"] == "official_duplicate"


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows), encoding="utf-8")
