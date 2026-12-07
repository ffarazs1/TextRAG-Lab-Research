#!/usr/bin/env python3
"""Run a small real BM25/Mock replay and durable resume demonstration."""
from __future__ import annotations
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from textrag_lab.core.checkpoint import ExperimentPaused, load_run_checkpoint
from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.replay import compare_runs, load_rows, replay_manifest
from textrag_lab.core.runner import run_experiment, resume_experiment
from textrag_lab.datasets.toyrag_demo import prepare_toyrag_demo
from textrag_lab.preprocessing.chunker import create_chunks
from textrag_lab.retrieval.bm25_retriever import build_or_load_bm25_index


def prepare_workspace(root: Path, count: int = 5) -> ExperimentConfig:
    shutil.copytree(ROOT / "registry", root / "registry")
    paths = prepare_toyrag_demo(root / "datasets", sample_size=count, mode="demo")
    chunk = create_chunks(paths["corpus"], root / "chunks", root / "datasets", "toyrag_demo", 512, 64, mode="demo")
    build_or_load_bm25_index(chunk["path"], root / "indexes", root / "datasets", "toyrag_demo", mode="demo")
    return ExperimentConfig(dataset_id="toyrag_demo", dataset_mode="demo", technique_id="BM25-RAG",
        benchmark_id="QA Benchmark", benchmark_ids=["QA Benchmark", "Context precision"],
        chunk_size=512, overlap=64, top_k=5, generator_model="mock", generator_mode="mock",
        sample_size=count, temperature=0, max_tokens=256, random_seed=20260806)


def demonstrate(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    workspace = output / "workspace"
    workspace.mkdir()
    config = prepare_workspace(workspace)
    original = run_experiment(workspace, config, "mock")
    report = replay_manifest(original["manifest_path"], workspace, output / "replay", execute=True)
    try:
        run_experiment(workspace, config, "mock", control_callback=lambda: "pause")
    except ExperimentPaused as paused:
        paused_dir = paused.run_dir
    before = load_run_checkpoint(paused_dir)
    resume_experiment(workspace, paused_dir)
    after = load_run_checkpoint(paused_dir)
    ids = after["ordered_selected_query_ids"]
    resume_comparison = compare_runs(Path(original["run_dir"]), paused_dir, ids)
    counts = {name: len(load_rows(paused_dir / name)) for name in ("predictions.jsonl", "retrieved_contexts.jsonl", "per_query_metrics.jsonl")}
    summary = {"original_run_id": Path(original["run_dir"]).name, "replay_status": report["status"],
        "replay_report": str(output / "replay" / "reproducibility_report.json"),
        "paused_run_id": paused_dir.name, "completed_before_pause": before["completed_question_count"],
        "completed_after_resume": after["completed_question_count"], "resume_count": after["resume_count"],
        "unique_persisted_row_counts": counts, "resume_comparison": resume_comparison}
    # Export directly from persisted production records, including real plots.
    import pandas as pd
    from textrag_lab.core.results import discover_runs
    from textrag_lab.reporting.paper_export import create_paper_export
    runs = discover_runs(workspace / "runs")
    export = create_paper_export(runs=runs, leaderboard=pd.DataFrame(runs), project_root=workspace,
        selected_run_ids=[summary["original_run_id"], paused_dir.name], comparison_metric="token_f1", bootstrap_seed=20260806)
    summary["paper_export_dir"] = str(export["export_dir"])
    summary["paper_plot_paths"] = export["plots"]
    summary["paper_figures_verified"] = bool(export["plots"]) and all(Path(p).is_file() for p in export["plots"])
    summary["paper_tables_verified"] = all((export["export_dir"] / name).is_file() for name in ("leaderboard.csv", "comparison_pairwise.csv", "reproducibility_metadata.csv"))
    summary["acceptance_passed"] = report["status"] == "PASS" and all(resume_comparison["checks"].values()) and all(n == len(ids) for n in counts.values()) and summary["paper_figures_verified"] and summary["paper_tables_verified"]
    (output / "demonstration.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = demonstrate(args.output_dir.resolve())
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary["acceptance_passed"] else 1)
