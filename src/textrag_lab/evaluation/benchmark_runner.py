"""Route benchmark protocols to implemented metric computations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.core.compatibility import get_registry_entry
from textrag_lab.core.registry import load_registries


from textrag_lab.core.registry import default_registry_dir

REGISTRY_DIR = default_registry_dir()

QA_METRICS = ("exact_match", "token_f1", "contains_answer")
RETRIEVAL_METRICS = (
    "recall_at_k",
    "hit_at_k",
    "precision_at_k",
    "mrr",
    "ndcg",
    "map",
    "content_recall_at_k",
    "content_hit_at_k",
    "content_precision_at_k",
    "content_mrr",
    "content_ndcg",
    "content_map",
    "raw_recall_at_k",
    "raw_hit_at_k",
    "raw_precision_at_k",
    "raw_mrr",
    "raw_ndcg",
    "raw_map",
    "raw_retrieval_count",
    "content_deduplicated_retrieval_count",
    "duplicate_retrieved_content_count",
)
EFFICIENCY_METRICS = ("total_latency_seconds", "average_latency_seconds")
MCQ_METRICS = ("mcq_accuracy", "invalid_response_rate")
FAITHFULNESS_METRICS = (
    "citation_coverage",
    "citation_overlap_score",
    "unsupported_answer_flag",
)
COMPRESSION_METRICS = (
    "original_context_tokens",
    "compressed_context_tokens",
    "compression_ratio",
)
FAITHFULNESS_NOTE = (
    "Lightweight lexical proxy only; this is not full entailment or NLI-based faithfulness."
)


def run_benchmarks(
    benchmark_ids: list[str],
    per_query_metrics: list[dict[str, Any]],
    total_latency_seconds: float,
    registry_dir: Path = REGISTRY_DIR,
) -> dict[str, Any]:
    """Compute implemented benchmark metrics and return clean protocol results."""
    registries = load_registries(registry_dir)
    selected = benchmark_ids or ["QA Benchmark"]
    aggregate_metrics: dict[str, float] = {}
    benchmark_results = []

    for benchmark_id in selected:
        benchmark = get_registry_entry(
            registries.get("benchmarks", {}),
            "benchmarks",
            benchmark_id,
        )
        display_name = str(
            benchmark.get("display_name")
            or benchmark.get("name")
            or benchmark.get("benchmark_id")
            or benchmark_id
        )
        status = str(benchmark.get("status") or "coming_soon")
        protocol = benchmark_protocol(benchmark_id, benchmark)

        if status == "coming_soon":
            benchmark_results.append(
                not_implemented_result(benchmark_id, display_name, status)
            )
            continue
        if protocol is None:
            benchmark_results.append(
                not_implemented_result(benchmark_id, display_name, status)
            )
            continue

        metrics = compute_protocol_metrics(
            protocol,
            benchmark_id,
            per_query_metrics,
            total_latency_seconds,
        )
        aggregate_metrics.update(metrics)
        benchmark_results.append(
            {
                "benchmark_id": benchmark_id,
                "display_name": display_name,
                "protocol": protocol,
                "status": "computed",
                "metrics": list(metrics),
                "message": benchmark_message(protocol),
            }
        )

    return {
        "metrics": aggregate_metrics,
        "benchmark_results": benchmark_results,
    }


def benchmark_protocol(
    benchmark_id: str,
    benchmark: dict[str, Any],
) -> str | None:
    """Map a registry benchmark entry to a supported protocol."""
    normalized_id = normalize_id(
        str(benchmark.get("benchmark_id") or benchmark.get("name") or benchmark_id)
    )
    category = normalize_id(str(benchmark.get("category") or ""))

    if normalized_id in {"qa-benchmark", "answer-accuracy"}:
        return "qa_benchmark"
    if normalized_id == "faithfulness":
        return "faithfulness_benchmark"
    if normalized_id in {"context-precision", "retrieval-recall"}:
        return "retrieval_benchmark"
    if normalized_id in {"latency", "efficiency"}:
        return "efficiency_benchmark"
    if normalized_id == "mcq-benchmark":
        return "mcq_benchmark"
    if normalized_id == "compression":
        return "compression_benchmark"

    if "qa-answer-benchmark" in category or category == "qa-answer-benchmark":
        return "qa_benchmark"
    if "retrieval-benchmark" in category:
        return "retrieval_benchmark"
    if "efficiency-benchmark" in category:
        return "efficiency_benchmark"
    if "mcq-benchmark" in category:
        return "mcq_benchmark"
    if "faithfulness-benchmark" in category:
        return "faithfulness_benchmark"
    if "compression-benchmark" in category:
        return "compression_benchmark"
    return None


def compute_protocol_metrics(
    protocol: str,
    benchmark_id: str,
    per_query_metrics: list[dict[str, Any]],
    total_latency_seconds: float,
) -> dict[str, float]:
    """Compute aggregate metrics for a supported benchmark protocol."""
    if protocol == "qa_benchmark":
        metric_names = list(QA_METRICS)
        if normalize_id(benchmark_id) == "qa-benchmark":
            metric_names.extend(RETRIEVAL_METRICS)
        return average_metrics(per_query_metrics, metric_names)
    if protocol == "retrieval_benchmark":
        return average_metrics(per_query_metrics, RETRIEVAL_METRICS)
    if protocol == "efficiency_benchmark":
        count = max(1, len(per_query_metrics))
        return {
            "total_latency_seconds": total_latency_seconds,
            "average_latency_seconds": total_latency_seconds / count,
        }
    if protocol == "mcq_benchmark":
        return average_metrics(per_query_metrics, MCQ_METRICS)
    if protocol == "faithfulness_benchmark":
        return average_metrics(per_query_metrics, FAITHFULNESS_METRICS)
    if protocol == "compression_benchmark":
        return average_metrics(per_query_metrics, COMPRESSION_METRICS)
    return {}


def benchmark_message(protocol: str) -> str:
    """Return a benchmark-specific result message."""
    if protocol == "faithfulness_benchmark":
        return f"Benchmark metrics computed. {FAITHFULNESS_NOTE}"
    return "Benchmark metrics computed."


def average_metrics(
    per_query_metrics: list[dict[str, Any]],
    metric_names: list[str] | tuple[str, ...],
) -> dict[str, float]:
    """Average selected per-query metrics."""
    if not per_query_metrics:
        return {metric: 0.0 for metric in metric_names}
    return {
        metric: sum(float(row.get(metric, 0.0)) for row in per_query_metrics)
        / len(per_query_metrics)
        for metric in metric_names
    }


def not_implemented_result(
    benchmark_id: str,
    display_name: str,
    status: str,
) -> dict[str, Any]:
    """Return a clean non-crashing result for unsupported protocols."""
    return {
        "benchmark_id": benchmark_id,
        "display_name": display_name,
        "protocol": None,
        "status": "not_implemented",
        "metrics": [],
        "message": (
            f"{display_name} is {status.replace('_', ' ')} and is not implemented yet."
        ),
    }


def normalize_id(value: str) -> str:
    """Normalize registry ids and display names for protocol matching."""
    return value.strip().lower().replace("_", "-").replace(" ", "-")
