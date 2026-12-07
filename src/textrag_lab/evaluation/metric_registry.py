"""Metric registry helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.core.registry import load_yaml_registry


IMPLEMENTED_METRIC_IDS = {
    "exact_match",
    "token_f1",
    "contains_answer",
    "recall_at_k",
    "hit_at_k",
    "precision_at_k",
    "mrr",
    "ndcg",
    "map",
    "mcq_accuracy",
    "invalid_response_rate",
    "citation_coverage",
    "citation_overlap_score",
    "unsupported_answer_flag",
    "original_context_tokens",
    "compressed_context_tokens",
    "compression_ratio",
    "actual_iterations",
    "unique_chunks_retrieved",
    "duplicate_chunk_count",
    "total_retrieved_chunks",
    "number_of_subquestions",
    "evidence_sufficient_initial_rate",
    "evidence_sufficient_final_rate",
    "correction_rate",
    "abstention_rate",
    "average_correction_rounds",
    "average_initial_sufficiency_score",
    "average_final_sufficiency_score",
    "initial_verification_pass_rate",
    "final_verification_pass_rate",
    "revision_rate",
    "average_initial_verification_score",
    "average_final_verification_score",
    "average_supported_claim_count",
    "average_unsupported_claim_count",
    "total_latency_seconds",
    "average_latency_seconds",
}


def load_metric_registry(registry_dir: Path) -> dict[str, Any]:
    """Load registry/metrics.yaml."""
    return load_yaml_registry(registry_dir / "metrics.yaml")


def metric_entries(metric_registry: dict[str, Any]) -> list[dict[str, Any]]:
    """Return metric entries from a loaded registry."""
    metrics = metric_registry.get("metrics", [])
    if not isinstance(metrics, list):
        return []
    return [metric for metric in metrics if isinstance(metric, dict)]


def metric_by_id(metric_registry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return metric_id to registry entry mapping."""
    return {
        str(metric["metric_id"]): metric
        for metric in metric_entries(metric_registry)
        if isinstance(metric.get("metric_id"), str)
    }


def implemented_metric_ids(metric_registry: dict[str, Any]) -> set[str]:
    """Return metric IDs marked implemented in the registry."""
    return {
        str(metric["metric_id"])
        for metric in metric_entries(metric_registry)
        if metric.get("status") == "implemented"
    }


def validate_metric_registry(metric_registry: dict[str, Any]) -> list[str]:
    """Return validation errors for metric registry entries."""
    required_fields = {
        "metric_id",
        "display_name",
        "category",
        "description",
        "input_required",
        "output_type",
        "higher_is_better",
        "status",
    }
    errors = []
    seen_ids: set[str] = set()
    for index, metric in enumerate(metric_entries(metric_registry), start=1):
        metric_id = metric.get("metric_id")
        missing = sorted(required_fields - set(metric))
        if missing:
            errors.append(f"Metric {index} is missing: {', '.join(missing)}")
        if not isinstance(metric_id, str) or not metric_id:
            errors.append(f"Metric {index} has an invalid metric_id.")
            continue
        if metric_id in seen_ids:
            errors.append(f"Duplicate metric_id: {metric_id}")
        seen_ids.add(metric_id)
        if metric.get("status") == "implemented" and not metric.get(
            "implementation_function"
        ):
            errors.append(f"Implemented metric lacks implementation_function: {metric_id}")
    return errors
