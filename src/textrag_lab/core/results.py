"""Read saved experiment runs for the Results & Leaderboard page."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import yaml

from textrag_lab.datasets.status import processed_paths_for_mode


RUN_ARTIFACTS = (
    "config.yaml",
    "metrics.json",
    "predictions.jsonl",
    "retrieved_contexts.jsonl",
    "error_log.jsonl",
    "rag_card.md",
    "run_manifest.json",
)


def discover_runs(runs_dir: Path) -> list[dict[str, Any]]:
    """Read previous run folders and return leaderboard-ready rows."""
    if not runs_dir.exists():
        return []

    runs = []
    for run_dir in sorted(
        (path for path in runs_dir.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    ):
        config = load_yaml(run_dir / "config.yaml")
        metrics = load_json(run_dir / "metrics.json")
        manifest = load_json(run_dir / "run_manifest.json")
        checkpoint = load_json(run_dir / "checkpoint.json")
        if not config and not metrics:
            continue

        aggregate = metrics.get("metrics", {}) if isinstance(metrics, dict) else {}
        latency = metrics.get("latency", {}) if isinstance(metrics, dict) else {}
        run_datetime = infer_run_datetime(run_dir)
        dataset_id = config.get("dataset_id") or metrics.get("dataset_id")
        requested_questions = (
            metrics.get("requested_num_questions")
            or config.get("sample_size")
            or metrics.get("num_questions")
            or 0
        )
        evaluated_questions = metrics.get("num_questions") or 0
        dataset_mode = (
            config.get("dataset_mode")
            or config.get("mode")
            or config.get("profile")
            or metrics.get("dataset_mode")
            or metrics.get("mode")
            or ""
        )
        available_questions = (
            metrics.get("prepared_query_rows")
            or metrics.get("available_questions")
            or count_available_questions(run_dir.parent.parent, str(dataset_id or ""), str(dataset_mode or "mini"))
        )
        run_status = str(
            checkpoint.get("run_status")
            or metrics.get("run_status")
            or run_completion_status(
                requested_questions,
                evaluated_questions,
                bool(metrics),
            )
        )
        benchmark_ids = selected_benchmark_ids(config, metrics)
        benchmark_results = metrics.get("benchmark_results", [])
        benchmark_summary = summarize_benchmark_results(benchmark_ids, benchmark_results)
        row = {
            "run_id": run_dir.name,
            "run_dir": run_dir,
            "dataset_id": dataset_id,
            "dataset_mode": dataset_mode,
            "prepared_corpus_path": metrics.get("prepared_corpus_path") or "",
            "prepared_queries_path": metrics.get("prepared_queries_path") or "",
            "prepared_qrels_path": metrics.get("prepared_qrels_path") or "",
            "corpus_fingerprint": metrics.get("corpus_fingerprint") or "",
            "queries_fingerprint": metrics.get("queries_fingerprint") or "",
            "qrels_fingerprint": metrics.get("qrels_fingerprint") or "",
            "prepared_corpus_rows": metrics.get("prepared_corpus_rows") or "",
            "prepared_query_rows": metrics.get("prepared_query_rows") or "",
            "prepared_qrels_rows": metrics.get("prepared_qrels_rows") or "",
            "corpus_type": metrics.get("corpus_type") or "",
            "evaluation_split": metrics.get("evaluation_split") or "",
            "leakage_status": metrics.get("leakage_status") or "",
            "publication_valid": metrics.get("publication_valid") if "publication_valid" in metrics else "",
            "source_dataset": metrics.get("source_dataset") or "",
            "source_revision": metrics.get("source_revision") or "",
            "manifest_status": manifest_status(manifest),
            "manifest_missing_fields": ", ".join(str(item) for item in manifest.get("warnings", [])),
            "manifest_missing_field_count": len(manifest.get("warnings", [])) if isinstance(manifest.get("warnings"), list) else 0,
            "random_seed": manifest.get("random_seed") or metrics.get("random_seed") or config.get("random_seed") or "",
            "git_commit_sha": (manifest.get("git") or {}).get("commit_sha", ""),
            "source_fingerprint": (manifest.get("execution") or {}).get("source_sha256", ""),
            "registry_fingerprint": stable_fingerprint(manifest["registries"]) if manifest.get("registries") else "",
            "content_equivalence_policy": metrics.get("content_equivalence_policy") or (manifest.get("execution") or {}).get("content_equivalence_policy", ""),
            "deduplicate_evaluation_queries": bool(config.get("deduplicate_evaluation_queries", False)),
            "git_dirty": (manifest.get("git") or {}).get("dirty", ""),
            "python_version": (manifest.get("runtime") or {}).get("python_version", ""),
            "query_ids_fingerprint": (manifest.get("query_selection") or {}).get("query_ids_fingerprint", ""),
            "checkpoint_status": checkpoint.get("run_status", ""),
            "checkpoint_completed_questions": checkpoint.get("completed_question_count", ""),
            "checkpoint_total_questions": checkpoint.get("total_selected_query_count", ""),
            "prompt_template_version": (manifest.get("prompt") or {}).get("template_version", metrics.get("prompt_template_version", "")),
            "generator_revision": (manifest.get("generator") or {}).get("revision", ""),
            "generator_digest": (manifest.get("generator") or {}).get("digest", ""),
            "hardware_fingerprint": stable_fingerprint(manifest.get("device") or {}),
            "technique_id": config.get("technique_id") or metrics.get("technique"),
            "benchmark_id": ", ".join(benchmark_ids),
            "benchmark_count": benchmark_summary["benchmark_count"],
            "computed_benchmark_count": benchmark_summary["computed_benchmark_count"],
            "benchmark_status": benchmark_summary["benchmark_status"],
            "computed_benchmarks": benchmark_summary["computed_benchmarks"],
            "benchmark_metrics": benchmark_summary["benchmark_metrics"],
            "generator_provider": (manifest.get("generator") or {}).get("provider", config.get("generator_mode", "")),
            "generator_mode": config.get("generator_mode", ""),
            "generator_model": config.get("generator_model", ""),
            "temperature": config.get("temperature", ""),
            "max_tokens": config.get("max_tokens", ""),
            "generator_base_url": (manifest.get("generator") or {}).get("base_url", config.get("generator_base_url", "")),
            "generator_api_style": (manifest.get("generator") or {}).get("api_style", config.get("generator_api_style", "")),
            "generator": format_generator(config),
            "embedding_model": config.get("embedding_model", ""),
            "reranker_model": config.get("reranker_model") or config.get("reranker") or "",
            "simulation_batch_id": config.get("simulation_batch_id") or "",
            "simulation_batch_name": config.get("simulation_batch_name") or "",
            "simulation_name": config.get("simulation_name") or "",
            "run_datetime": run_datetime.isoformat(timespec="seconds") if run_datetime else "",
            "run_status": run_status,
            "requested_questions": requested_questions,
            "evaluated_questions": evaluated_questions,
            "available_questions": available_questions,
            "full_experiment": full_experiment_label(
                evaluated_questions,
                available_questions,
                run_status,
            ),
            "coverage_pct": coverage_percent(evaluated_questions, available_questions),
            "sample_size": requested_questions,
            "top_k": config.get("top_k") or metrics.get("top_k") or 0,
            "chunk_size": config.get("chunk_size") or 0,
            "overlap": config.get("overlap") or 0,
            "exact_match": aggregate.get("exact_match"),
            "token_f1": aggregate.get("token_f1"),
            "contains_answer": aggregate.get("contains_answer"),
            "recall_at_k": aggregate.get("recall_at_k"),
            "hit_at_k": aggregate.get("hit_at_k"),
            "precision_at_k": aggregate.get("precision_at_k"),
            "mrr": aggregate.get("mrr"),
            "ndcg": aggregate.get("ndcg"),
            "map": aggregate.get("map"),
            "mcq_accuracy": aggregate.get("mcq_accuracy"),
            "invalid_response_rate": aggregate.get("invalid_response_rate"),
            "citation_coverage": aggregate.get("citation_coverage"),
            "citation_overlap_score": aggregate.get("citation_overlap_score"),
            "unsupported_answer_flag": aggregate.get("unsupported_answer_flag"),
            "original_context_tokens": aggregate.get("original_context_tokens"),
            "compressed_context_tokens": aggregate.get("compressed_context_tokens"),
            "compression_ratio": aggregate.get("compression_ratio"),
            "actual_iterations": aggregate.get("actual_iterations"),
            "number_of_subquestions": aggregate.get("number_of_subquestions"),
            "unique_chunks_retrieved": aggregate.get("unique_chunks_retrieved"),
            "duplicate_chunk_count": aggregate.get("duplicate_chunk_count"),
            "total_retrieved_chunks": aggregate.get("total_retrieved_chunks"),
            "correction_rate": aggregate.get("correction_rate"),
            "abstention_rate": aggregate.get("abstention_rate"),
            "evidence_sufficient_initial_rate": aggregate.get(
                "evidence_sufficient_initial_rate"
            ),
            "evidence_sufficient_final_rate": aggregate.get(
                "evidence_sufficient_final_rate"
            ),
            "average_correction_rounds": aggregate.get("average_correction_rounds"),
            "initial_verification_pass_rate": aggregate.get(
                "initial_verification_pass_rate"
            ),
            "final_verification_pass_rate": aggregate.get(
                "final_verification_pass_rate"
            ),
            "revision_rate": aggregate.get("revision_rate"),
            "average_initial_verification_score": aggregate.get(
                "average_initial_verification_score"
            ),
            "average_final_verification_score": aggregate.get(
                "average_final_verification_score"
            ),
            "retrieval_rate": aggregate.get("retrieval_rate"),
            "no_retrieval_rate": aggregate.get("no_retrieval_rate"),
            "warning_rate": aggregate.get("warning_rate"),
            "initial_critique_pass_rate": aggregate.get("initial_critique_pass_rate"),
            "final_critique_pass_rate": aggregate.get("final_critique_pass_rate"),
            "average_initial_support_score": aggregate.get(
                "average_initial_support_score"
            ),
            "average_final_support_score": aggregate.get(
                "average_final_support_score"
            ),
            "average_revision_rounds": aggregate.get("average_revision_rounds"),
            "average_confidence_score": aggregate.get("average_confidence_score"),
            "median_confidence_score": aggregate.get("median_confidence_score"),
            "answer_rate": aggregate.get("answer_rate"),
            "coverage_rate": aggregate.get("coverage_rate"),
            "selective_accuracy": aggregate.get("selective_accuracy"),
            "selective_risk": aggregate.get("selective_risk"),
            "accuracy_on_answered_only": aggregate.get("accuracy_on_answered_only"),
            "average_retrieval_score_confidence": aggregate.get(
                "average_retrieval_score_confidence"
            ),
            "average_evidence_overlap_confidence": aggregate.get(
                "average_evidence_overlap_confidence"
            ),
            "average_answer_support_confidence": aggregate.get(
                "average_answer_support_confidence"
            ),
            "average_seed_chunks": aggregate.get("average_seed_chunks"),
            "average_graph_expanded_chunks": aggregate.get(
                "average_graph_expanded_chunks"
            ),
            "average_final_context_chunks": aggregate.get(
                "average_final_context_chunks"
            ),
            "average_graph_expansion_depth": aggregate.get(
                "average_graph_expansion_depth"
            ),
            "graph_node_count": aggregate.get("graph_node_count"),
            "graph_edge_count": aggregate.get("graph_edge_count"),
            "average_selected_summary_nodes": aggregate.get(
                "average_selected_summary_nodes"
            ),
            "average_selected_leaf_chunks": aggregate.get(
                "average_selected_leaf_chunks"
            ),
            "average_final_evidence_count": aggregate.get(
                "average_final_evidence_count"
            ),
            "hierarchy_node_count": aggregate.get("hierarchy_node_count"),
            "hierarchy_edge_count": aggregate.get("hierarchy_edge_count"),
            "hierarchy_levels": aggregate.get("hierarchy_levels"),
            "average_agent_steps": aggregate.get("average_agent_steps"),
            "average_tool_calls": aggregate.get("average_tool_calls"),
            "retrieval_tool_call_rate": aggregate.get("retrieval_tool_call_rate"),
            "verification_tool_call_rate": aggregate.get("verification_tool_call_rate"),
            "compression_tool_call_rate": aggregate.get("compression_tool_call_rate"),
            "confidence_tool_call_rate": aggregate.get("confidence_tool_call_rate"),
            "average_unique_evidence_count": aggregate.get("average_unique_evidence_count"),
            "agent_failure_rate": aggregate.get("agent_failure_rate"),
            "total_latency_seconds": latency.get("total_seconds"),
            "average_latency_seconds": latency.get("average_seconds"),
            "artifacts": get_artifact_paths(run_dir),
        }
        runs.append(row)

    return runs


def count_available_questions(project_root: Path, dataset_id: str, mode: str = "mini") -> int:
    """Return prepared query count for a dataset, or 0 when unavailable."""
    if not dataset_id:
        return 0
    queries_path = processed_paths_for_mode(project_root / "datasets", dataset_id, mode)["queries"]
    if not queries_path.exists():
        return 0
    try:
        with queries_path.open("r", encoding="utf-8") as file:
            return sum(1 for line in file if line.strip())
    except OSError:
        return 0


def full_experiment_label(
    evaluated_questions: Any,
    available_questions: Any,
    run_status: str,
) -> str:
    """Return whether a completed run covered the full prepared query set."""
    evaluated = optional_int(evaluated_questions)
    available = optional_int(available_questions)
    if run_status not in {"complete", "completed"}:
        return "no"
    if available <= 0:
        return "unknown"
    return "yes" if evaluated >= available else "no"


def run_completion_status(
    requested_questions: Any,
    evaluated_questions: Any,
    has_metrics: bool,
) -> str:
    """Return completion status based on requested vs evaluated query count."""
    if not has_metrics:
        return "incomplete"
    requested = optional_int(requested_questions)
    evaluated = optional_int(evaluated_questions)
    return "completed" if requested > 0 and requested == evaluated else "incomplete"


def coverage_percent(evaluated_questions: Any, available_questions: Any) -> float | None:
    """Return evaluated/prepared query coverage as a percentage."""
    evaluated = optional_int(evaluated_questions)
    available = optional_int(available_questions)
    if available <= 0:
        return None
    return round((evaluated / available) * 100, 4)


def optional_int(value: Any) -> int:
    """Best-effort integer conversion for run metadata."""
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def infer_run_datetime(run_dir: Path) -> Any:
    """Infer a run datetime from the run id or directory mtime."""
    from datetime import datetime

    for pattern in ("%Y%m%dT%H%M%SZ", "%Y%m%d_%H%M%S"):
        token = run_dir.name.split("_")[0] if "T" in run_dir.name else "_".join(run_dir.name.split("_")[1:3])
        try:
            return datetime.strptime(token, pattern)
        except ValueError:
            continue
    try:
        return datetime.fromtimestamp(run_dir.stat().st_mtime)
    except OSError:
        return None


def format_generator(config: dict[str, Any]) -> str:
    """Return a compact generator label."""
    mode = str(config.get("generator_mode") or "").strip()
    model = str(config.get("generator_model") or "").strip()
    if mode and model:
        return f"{mode}:{model}"
    return mode or model


def get_artifact_paths(run_dir: Path) -> dict[str, Path]:
    """Return known artifact paths for a run."""
    return {name: run_dir / name for name in RUN_ARTIFACTS}


def manifest_status(manifest: dict[str, Any]) -> str:
    """Return a compact manifest status for old and new runs."""
    if not manifest:
        return "legacy_missing_manifest"
    warnings = manifest.get("warnings")
    if isinstance(warnings, list) and warnings:
        return "incomplete"
    return "complete"


def stable_fingerprint(value: Any) -> str:
    """Return a stable fingerprint for manifest subdocuments."""
    if value in (None, "", {}, []):
        return ""
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def selected_benchmark_ids(config: dict[str, Any], metrics: dict[str, Any]) -> list[str]:
    """Return selected benchmark ids from metrics, config, or old single-benchmark runs."""
    metrics_ids = metrics.get("benchmark_ids")
    if isinstance(metrics_ids, list) and metrics_ids:
        return [str(benchmark_id) for benchmark_id in metrics_ids]
    config_ids = config.get("benchmark_ids")
    if isinstance(config_ids, list) and config_ids:
        return [str(benchmark_id) for benchmark_id in config_ids]
    benchmark_id = config.get("benchmark_id") or metrics.get("benchmark_id")
    return [str(benchmark_id)] if benchmark_id else []


def summarize_benchmark_results(
    benchmark_ids: list[str],
    benchmark_results: Any,
) -> dict[str, Any]:
    """Return compact benchmark status fields for leaderboard rows."""
    results = [result for result in benchmark_results if isinstance(result, dict)]
    computed = [
        str(result.get("benchmark_id") or result.get("display_name") or "")
        for result in results
        if str(result.get("status") or "") == "computed"
    ]
    metric_names = sorted(
        {
            str(metric)
            for result in results
            for metric in result.get("metrics", [])
            if metric
        }
    )
    selected_count = len(benchmark_ids)
    computed_count = len([benchmark for benchmark in computed if benchmark])
    if not results and selected_count:
        status = "not run"
    elif selected_count and computed_count == selected_count:
        status = "all computed"
    elif computed_count:
        status = f"{computed_count}/{selected_count or len(results)} computed"
    else:
        status = "not computed"
    return {
        "benchmark_count": selected_count,
        "computed_benchmark_count": computed_count,
        "benchmark_status": status,
        "computed_benchmarks": ", ".join(benchmark for benchmark in computed if benchmark),
        "benchmark_metrics": ", ".join(metric_names),
    }


def format_benchmark_ids(config: dict[str, Any]) -> str:
    """Format old single-benchmark and new multi-benchmark configs."""
    benchmark_ids = config.get("benchmark_ids")
    if isinstance(benchmark_ids, list) and benchmark_ids:
        return ", ".join(str(benchmark_id) for benchmark_id in benchmark_ids)
    return str(config.get("benchmark_id", ""))


def load_yaml(path: Path) -> dict[str, Any]:
    """Load YAML from a path, returning an empty dict when missing."""
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_json(path: Path) -> dict[str, Any]:
    """Load JSON from a path, returning an empty dict when missing or invalid."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load JSONL rows from a path, optionally stopping after a limit."""
    if not path.exists():
        return []

    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows
