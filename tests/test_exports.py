from __future__ import annotations

import json
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
import yaml
import pytest

from textrag_lab.core.results import discover_runs
import textrag_lab.reporting.paper_export as paper_export_module
from textrag_lab.reporting.paper_export import (
    create_artifact_zip,
    create_paper_export,
    create_single_run_export,
    multi_run_comparison_summary,
    paper_leaderboard,
    reproducibility_table,
)


def test_real_plots_preserve_persisted_technique_and_dataset_labels(tmp_path):
    pytest.importorskip("matplotlib")
    frame = pd.DataFrame([
        {"technique_id": "BM25-RAG", "dataset_id": "fixture_A", "token_f1": 0.5, "average_latency_seconds": 0.1},
        {"technique_id": "No-RAG", "dataset_id": "fixture_B", "token_f1": 0.2, "average_latency_seconds": 0.2},
    ])
    paths = paper_export_module.save_paper_plots(frame, tmp_path)
    assert paths and all(Path(path).is_file() for path in paths)
    technique_plot = (tmp_path / "technique_performance_bar_plot.svg").read_text()
    assert "BM25-RAG" in technique_plot and "No-RAG" in technique_plot
    dataset_plot = (tmp_path / "dataset_wise_performance_plot.svg").read_text()
    assert "fixture_A" in dataset_plot and "fixture_B" in dataset_plot


def test_single_run_leaderboard_comparison_and_paper_exports_include_reproducibility_metadata(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    runs_dir = tmp_path / "runs"
    run_a = write_fake_run(runs_dir, "run_20250101_000001", token_f1_values={"q1": 0.8, "q2": 0.6})
    run_b = write_fake_run(runs_dir, "run_20250101_000002", token_f1_values={"q1": 0.7, "q2": 0.4})

    runs = discover_runs(runs_dir)
    assert {run["run_id"] for run in runs} == {run_a, run_b}
    assert all(run["manifest_status"] == "complete" for run in runs)

    leaderboard_df = pd.DataFrame(runs)
    paper_table = paper_leaderboard(leaderboard_df)
    repro_table = reproducibility_table(leaderboard_df)
    assert "manifest_status" in paper_table.columns
    assert "random_seed" in repro_table.columns
    assert set(repro_table["manifest_status"]) == {"complete"}

    selected_run_ids = [run_a, run_b]
    comparison = multi_run_comparison_summary(runs, selected_run_ids, "token_f1", bootstrap_seed=11)
    assert comparison["status"] == "computed"
    assert comparison["best_run_id"] == run_a
    assert comparison["pairwise"][0]["paired_n"] == 2
    assert comparison["pairwise"][0]["bootstrap_seed"] == 11

    artifacts_zip = create_artifact_zip(runs, [run_a])
    with zipfile.ZipFile(BytesIO(artifacts_zip)) as archive:
        assert f"{run_a}/run_manifest.json" in archive.namelist()

    first_run = next(run for run in runs if run["run_id"] == run_a)
    config = yaml.safe_load(first_run["artifacts"]["config.yaml"].read_text(encoding="utf-8"))
    metrics_payload = json.loads(first_run["artifacts"]["metrics.json"].read_text(encoding="utf-8"))
    single_export = create_single_run_export(
        run=first_run,
        config=config,
        metrics_payload=metrics_payload,
        project_root=tmp_path,
    )
    assert (single_export["export_dir"] / "run_manifest.json").exists()
    assert (single_export["export_dir"] / "single_run_report.md").exists()
    assert single_export["zip_path"].exists()

    monkeypatch.setattr(paper_export_module, "save_paper_plots", lambda *args, **kwargs: [])
    paper_export = create_paper_export(
        runs=runs,
        leaderboard=leaderboard_df,
        project_root=tmp_path,
        selected_run_ids=selected_run_ids,
        comparison_metric="token_f1",
        bootstrap_seed=11,
    )
    assert (paper_export["export_dir"] / "leaderboard.csv").exists()
    assert (paper_export["export_dir"] / "reproducibility_metadata.csv").exists()
    assert (paper_export["export_dir"] / "comparison_pairwise.csv").exists()
    assert (paper_export["export_dir"] / "stats_summary.json").exists()
    assert paper_export["zip_path"].exists()
    stats = json.loads((paper_export["export_dir"] / "stats_summary.json").read_text(encoding="utf-8"))
    assert stats["bootstrap_seed"] == 11


def write_fake_run(runs_dir: Path, run_id: str, *, token_f1_values: dict[str, float]) -> str:
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    config = {
        "dataset_id": "toyrag_demo",
        "dataset_mode": "demo",
        "technique_id": "No-RAG",
        "benchmark_id": "QA Benchmark",
        "benchmark_ids": ["QA Benchmark"],
        "generator_mode": "mock",
        "generator_model": "mock",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "reranker": "none",
        "chunk_size": 300,
        "overlap": 50,
        "top_k": 5,
        "sample_size": len(token_f1_values),
        "random_seed": 20250806,
        "prompt_template_version": "test_prompt_v1",
    }
    metrics = {
        "dataset_id": "toyrag_demo",
        "dataset_mode": "demo",
        "technique": "No-RAG",
        "benchmark_ids": ["QA Benchmark"],
        "requested_num_questions": len(token_f1_values),
        "num_questions": len(token_f1_values),
        "prepared_query_rows": len(token_f1_values),
        "corpus_fingerprint": "corpus_fp",
        "queries_fingerprint": "queries_fp",
        "qrels_fingerprint": "qrels_fp",
        "top_k": 5,
        "metrics": {
            "exact_match": 0.0,
            "token_f1": sum(token_f1_values.values()) / len(token_f1_values),
            "contains_answer": 0.0,
            "average_latency_seconds": 0.01,
        },
        "benchmark_results": [
            {
                "benchmark_id": "QA Benchmark",
                "display_name": "QA Benchmark",
                "protocol": "qa",
                "status": "computed",
                "metrics": ["token_f1"],
                "message": "",
            }
        ],
        "latency": {"total_seconds": 0.02, "average_seconds": 0.01},
        "per_query": [
            {"query_id": query_id, "token_f1": value}
            for query_id, value in token_f1_values.items()
        ],
    }
    manifest = {
        "schema_version": 1,
        "random_seed": 20250806,
        "warnings": [],
        "manifest_complete": True,
        "git": {"commit_sha": "abc123", "dirty": False},
        "runtime": {"python_version": "3.x"},
        "query_selection": {"query_ids_fingerprint": "query_ids_fp"},
        "prompt": {"template_version": "test_prompt_v1"},
    }

    (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (run_dir / "metrics.json").write_text(json.dumps(metrics) + "\n", encoding="utf-8")
    (run_dir / "predictions.jsonl").write_text("", encoding="utf-8")
    (run_dir / "retrieved_contexts.jsonl").write_text("", encoding="utf-8")
    (run_dir / "rag_card.md").write_text("# RAG Card\n", encoding="utf-8")
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
    return run_id
