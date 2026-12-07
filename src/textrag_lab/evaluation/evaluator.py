"""Run techniques over query sets and save evaluation artifacts."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, Callable, Dict

from textrag_lab.content_equivalence import (
    CONTENT_EQUIVALENCE_POLICY,
    content_id_for_text,
    normalize_content_text,
)
from textrag_lab.core.checkpoint import ExperimentPaused, ExperimentStopped
from textrag_lab.evaluation.answer_metrics import (
    contains_answer,
    exact_match,
    token_f1,
)
from textrag_lab.evaluation.faithfulness_metrics import (
    citation_coverage,
    citation_overlap_score,
    unsupported_answer_flag,
)
from textrag_lab.evaluation.mcq_metrics import (
    invalid_response_rate,
    mcq_accuracy,
    parse_mcq_answer,
)
from textrag_lab.evaluation.retrieval_metrics import (
    content_aware_metric_bundle,
    load_qrels,
)
from textrag_lab.evaluation.benchmark_runner import run_benchmarks
from textrag_lab.core.plugins import PluginValidationError, run_plugin_query


TechniqueRunner = Callable[[str, Dict[str, Any]], Dict[str, Any]]


class EvaluationError(Exception):
    """Raised when an evaluation cannot run."""


TECHNIQUE_RUNNER_MODULES: dict[str, str] = {
    "No-RAG": "textrag_lab.techniques.no_rag",
    "BM25-RAG": "textrag_lab.techniques.bm25_rag",
    "Dense-RAG": "textrag_lab.techniques.dense_rag",
    "Hybrid-RAG": "textrag_lab.techniques.hybrid_rag",
    "Rerank-RAG": "textrag_lab.techniques.rerank_rag",
    "Multi-query RAG": "textrag_lab.techniques.multi_query_rag",
    "HyDE-RAG": "textrag_lab.techniques.hyde_rag",
    "Compression RAG": "textrag_lab.techniques.compression_rag",
    "compression_rag": "textrag_lab.techniques.compression_rag",
    "Iterative RAG": "textrag_lab.techniques.iterative_rag",
    "iterative_rag": "textrag_lab.techniques.iterative_rag",
    "Decomposition RAG": "textrag_lab.techniques.decomposition_rag",
    "decomposition_rag": "textrag_lab.techniques.decomposition_rag",
    "Corrective RAG": "textrag_lab.techniques.corrective_rag",
    "corrective_rag": "textrag_lab.techniques.corrective_rag",
    "corrective-rag": "textrag_lab.techniques.corrective_rag",
    "Verifier-guided RAG": "textrag_lab.techniques.verifier_rag",
    "verifier_rag": "textrag_lab.techniques.verifier_rag",
    "verifier-rag": "textrag_lab.techniques.verifier_rag",
    "Self-RAG Style": "textrag_lab.techniques.self_rag",
    "self_rag": "textrag_lab.techniques.self_rag",
    "self-rag": "textrag_lab.techniques.self_rag",
    "Confidence-aware RAG": "textrag_lab.techniques.confidence_rag",
    "confidence_rag": "textrag_lab.techniques.confidence_rag",
    "confidence-rag": "textrag_lab.techniques.confidence_rag",
    "Text GraphRAG": "textrag_lab.techniques.text_graphrag",
    "text_graphrag": "textrag_lab.techniques.text_graphrag",
    "text-graphrag": "textrag_lab.techniques.text_graphrag",
    "RAPTOR-style Hierarchical RAG": "textrag_lab.techniques.raptor_rag",
    "raptor_rag": "textrag_lab.techniques.raptor_rag",
    "raptor-rag": "textrag_lab.techniques.raptor_rag",
    "Agentic Text-only RAG": "textrag_lab.techniques.agentic_rag",
    "agentic_rag": "textrag_lab.techniques.agentic_rag",
    "agentic-rag": "textrag_lab.techniques.agentic_rag",
    "Prompt-injection-resistant RAG": "textrag_lab.techniques.injection_resistant_rag",
    "injection_resistant_rag": "textrag_lab.techniques.injection_resistant_rag",
    "injection-resistant-rag": "textrag_lab.techniques.injection_resistant_rag",
    "Poisoning-aware Source-trust RAG": "textrag_lab.techniques.source_trust_rag",
    "source_trust_rag": "textrag_lab.techniques.source_trust_rag",
    "source-trust-rag": "textrag_lab.techniques.source_trust_rag",
    "Access-controlled Privacy-aware RAG": "textrag_lab.techniques.access_controlled_rag",
    "access_controlled_rag": "textrag_lab.techniques.access_controlled_rag",
    "access-controlled-rag": "textrag_lab.techniques.access_controlled_rag",
}


def run_evaluation(
    technique_name: str,
    dataset_id: str,
    queries_path: Path,
    qrels_path: Path,
    runs_dir: Path,
    technique_config: dict[str, Any],
    num_questions: int,
    top_k: int,
    output_dir: Path | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    benchmark_ids: list[str] | None = None,
    selected_query_ids: list[str] | None = None,
    commit_callback: Callable[[str, int, int], None] | None = None,
    control_callback: Callable[[], str] | None = None,
) -> dict[str, Any]:
    """Run a technique over questions, save artifacts, and return metrics."""
    plugin_path = technique_config.get("plugin_path")
    is_plugin_run = bool(plugin_path)
    if technique_name not in TECHNIQUE_RUNNER_MODULES and not is_plugin_run:
        raise EvaluationError(f"Unsupported technique: {technique_name}")

    queries = load_queries(queries_path)
    if not queries:
        raise EvaluationError(f"No queries found in {queries_path}")

    qrels = load_qrels(qrels_path)
    doc_content_ids = load_document_content_ids(Path(technique_config["corpus_path"])) if technique_config.get("corpus_path") else {}
    if selected_query_ids is None:
        selected_queries, query_selection = select_evaluation_queries(
            queries,
            num_questions,
            qrels,
            doc_content_ids,
            deduplicate=bool(technique_config.get("deduplicate_evaluation_queries", False)),
        )
    else:
        selected_queries = queries_by_id(queries, selected_query_ids)
        query_selection = {
            "requested_num_questions": num_questions,
            "initial_selected_query_count": len(selected_query_ids),
            "selected_query_count": len(selected_queries),
            "query_ids": [str(query.get("id") or query.get("query_id") or "") for query in selected_queries],
            "deduplicate_evaluation_queries": bool(technique_config.get("deduplicate_evaluation_queries", False)),
            "evaluation_queries_removed_as_exact_equivalents": 0,
            "removed_exact_equivalent_queries": [],
        }
    runner = get_runner(technique_name, technique_config)
    run_dir = output_dir or make_run_dir(runs_dir, dataset_id, technique_name)
    run_dir.mkdir(parents=True, exist_ok=True)

    predictions = load_jsonl_unique(run_dir / "predictions.jsonl")
    retrieved_contexts = load_jsonl_unique(run_dir / "retrieved_contexts.jsonl")
    per_query_metrics = load_jsonl_unique(run_dir / "per_query_metrics.jsonl")
    error_log = load_jsonl_unique(run_dir / "error_log.jsonl")
    prediction_query_ids = {
        str(row.get("query_id") or "")
        for row in predictions
        if row.get("query_id")
    }
    context_query_ids = {
        str(row.get("query_id") or "")
        for row in retrieved_contexts
        if row.get("query_id")
    }
    metric_query_ids = {
        str(row.get("query_id") or "")
        for row in per_query_metrics
        if row.get("query_id")
    }
    completed_query_ids = prediction_query_ids & context_query_ids & metric_query_ids
    evaluation_started_at = perf_counter()

    for index, query in enumerate(selected_queries, start=1):
        query_id = str(query["id"])
        if query_id in completed_query_ids:
            if commit_callback:
                commit_callback(query_id, len(completed_query_ids), len(selected_queries))
            if progress_callback:
                progress_callback(len(completed_query_ids), len(selected_queries))
            continue
        query_started_at = perf_counter()
        per_query_config = {**technique_config, "current_query": query}
        try:
            result = runner(query["question"], per_query_config)
            error_message = None
        except Exception as exc:
            if not is_plugin_run:
                raise
            error_message = str(exc)
            result = {
                "answer": "",
                "retrieved_docs": [],
                "citations": [],
                "metadata": {
                    "technique": technique_name,
                    "plugin_name": technique_config.get("plugin_name"),
                    "plugin_version": technique_config.get("plugin_version"),
                    "error": error_message,
                },
            }
        latency_seconds = perf_counter() - query_started_at
        retrieved_docs = result.get("retrieved_docs", [])
        metadata = result.get("metadata", {})
        if not isinstance(metadata, dict):
            metadata = {}
        compression_metadata = metadata.get("compression", {})
        if not isinstance(compression_metadata, dict):
            compression_metadata = {}
        for metric_name in (
            "original_context_tokens",
            "compressed_context_tokens",
            "compression_ratio",
        ):
            if metric_name in metadata and metric_name not in compression_metadata:
                compression_metadata[metric_name] = metadata[metric_name]
        iterative_metadata = {
            metric_name: metadata.get(metric_name, 0.0)
            for metric_name in (
                "actual_iterations",
                "unique_chunks_retrieved",
                "duplicate_chunk_count",
                "total_retrieved_chunks",
                "number_of_subquestions",
            )
        }
        corrective_metadata = {}
        if "correction_steps" in metadata:
            corrective_metadata = {
                "corrective_rag_row": 1.0,
                "evidence_sufficient_initial_rate": 1.0
                if metadata.get("evidence_sufficient_initially")
                else 0.0,
                "evidence_sufficient_final_rate": 1.0
                if metadata.get("evidence_sufficient_finally")
                else 0.0,
                "correction_rate": 1.0
                if float(metadata.get("correction_rounds_used", 0.0) or 0.0) > 0
                else 0.0,
                "abstention_rate": 1.0 if metadata.get("abstained") else 0.0,
                "average_correction_rounds": float(
                    metadata.get("correction_rounds_used", 0.0) or 0.0
                ),
                "average_initial_sufficiency_score": float(
                    metadata.get("initial_sufficiency_score", 0.0) or 0.0
                ),
                "average_final_sufficiency_score": float(
                    metadata.get("final_sufficiency_score", 0.0) or 0.0
                ),
            }
        verifier_metadata = {}
        if "initial_verification_score" in metadata:
            verifier_metadata = {
                "verifier_rag_row": 1.0,
                "initial_verification_pass_rate": 1.0
                if metadata.get("verification_passed_initially")
                else 0.0,
                "final_verification_pass_rate": 1.0
                if metadata.get("verification_passed_finally")
                else 0.0,
                "revision_rate": 1.0
                if float(metadata.get("revision_rounds_used", 0.0) or 0.0) > 0
                else 0.0,
                "abstention_rate": 1.0 if metadata.get("abstained") else 0.0,
                "average_initial_verification_score": float(
                    metadata.get("initial_verification_score", 0.0) or 0.0
                ),
                "average_final_verification_score": float(
                    metadata.get("final_verification_score", 0.0) or 0.0
                ),
                "average_supported_claim_count": float(
                    metadata.get("supported_claim_count", 0.0) or 0.0
                ),
                "average_unsupported_claim_count": float(
                    metadata.get("unsupported_claim_count", 0.0) or 0.0
                ),
            }
        self_rag_metadata = {}
        if "initial_support_score" in metadata:
            self_rag_metadata = {
                "self_rag_row": 1.0,
                "retrieval_rate": 1.0 if metadata.get("retrieval_needed") else 0.0,
                "no_retrieval_rate": 0.0 if metadata.get("retrieval_needed") else 1.0,
                "initial_critique_pass_rate": 1.0
                if metadata.get("critique_passed_initially")
                else 0.0,
                "final_critique_pass_rate": 1.0
                if metadata.get("critique_passed_finally")
                else 0.0,
                "revision_rate": 1.0
                if float(metadata.get("revision_rounds_used", 0.0) or 0.0) > 0
                else 0.0,
                "abstention_rate": 1.0 if metadata.get("abstained") else 0.0,
                "warning_rate": 1.0 if metadata.get("warning_added") else 0.0,
                "average_initial_support_score": float(
                    metadata.get("initial_support_score", 0.0) or 0.0
                ),
                "average_final_support_score": float(
                    metadata.get("final_support_score", 0.0) or 0.0
                ),
                "average_revision_rounds": float(
                    metadata.get("revision_rounds_used", 0.0) or 0.0
                ),
                "average_supported_claim_count": float(
                    metadata.get("supported_claim_count", 0.0) or 0.0
                ),
                "average_unsupported_claim_count": float(
                    metadata.get("unsupported_claim_count", 0.0) or 0.0
                ),
            }
        confidence_metadata = {}
        if "final_confidence_score" in metadata:
            confidence_metadata = {
                "confidence_rag_row": 1.0,
                "average_confidence_score": float(
                    metadata.get("final_confidence_score", 0.0) or 0.0
                ),
                "median_confidence_score": float(
                    metadata.get("final_confidence_score", 0.0) or 0.0
                ),
                "abstention_rate": 1.0 if metadata.get("abstained") else 0.0,
                "warning_rate": 1.0 if metadata.get("warning_added") else 0.0,
                "answer_rate": 0.0 if metadata.get("abstained") else 1.0,
                "coverage_rate": 0.0 if metadata.get("abstained") else 1.0,
                "average_retrieval_score_confidence": float(
                    metadata.get("retrieval_score_confidence", 0.0) or 0.0
                ),
                "average_evidence_overlap_confidence": float(
                    metadata.get("evidence_overlap_confidence", 0.0) or 0.0
                ),
                "average_answer_support_confidence": float(
                    metadata.get("answer_support_confidence", 0.0) or 0.0
                ),
            }
        graph_metadata = {}
        if "graph_expanded_chunk_count" in metadata:
            graph_metadata = {
                "text_graphrag_row": 1.0,
                "average_seed_chunks": float(len(metadata.get("seed_chunk_ids", []) or [])),
                "average_graph_expanded_chunks": float(
                    metadata.get("graph_expanded_chunk_count", 0.0) or 0.0
                ),
                "average_final_context_chunks": float(
                    len(metadata.get("final_chunk_ids", []) or [])
                ),
                "average_graph_expansion_depth": float(
                    metadata.get("graph_expansion_depth", 0.0) or 0.0
                ),
                "graph_node_count": float(metadata.get("graph_node_count", 0.0) or 0.0),
                "graph_edge_count": float(metadata.get("graph_edge_count", 0.0) or 0.0),
            }
        raptor_metadata = {}
        if "selected_summary_node_ids" in metadata:
            raptor_metadata = {
                "raptor_rag_row": 1.0,
                "average_selected_summary_nodes": float(
                    len(metadata.get("selected_summary_node_ids", []) or [])
                ),
                "average_selected_leaf_chunks": float(
                    len(metadata.get("selected_leaf_chunk_ids", []) or [])
                ),
                "average_final_evidence_count": float(
                    metadata.get("final_evidence_count", 0.0) or 0.0
                ),
                "hierarchy_node_count": float(metadata.get("hierarchy_node_count", 0.0) or 0.0),
                "hierarchy_edge_count": float(metadata.get("hierarchy_edge_count", 0.0) or 0.0),
                "hierarchy_levels": float(metadata.get("hierarchy_levels", 0.0) or 0.0),
            }
        agent_metadata = {}
        if "tool_trace" in metadata:
            executed_tools = metadata.get("executed_tools", []) or []
            tool_count = len(metadata.get("tool_trace", []) or [])
            agent_metadata = {
                "agentic_rag_row": 1.0,
                "average_agent_steps": float(metadata.get("actual_agent_steps", 0.0) or 0.0),
                "average_tool_calls": float(tool_count),
                "retrieval_tool_call_rate": 1.0 if any(str(tool).endswith("_retrieve") for tool in executed_tools) else 0.0,
                "verification_tool_call_rate": 1.0 if "verify_evidence" in executed_tools else 0.0,
                "compression_tool_call_rate": 1.0 if "compress_context" in executed_tools else 0.0,
                "confidence_tool_call_rate": 1.0 if "confidence_score" in executed_tools else 0.0,
                "average_unique_evidence_count": float(metadata.get("unique_evidence_count", 0.0) or 0.0),
                "agent_failure_rate": 1.0 if float(metadata.get("agent_failure_count", 0.0) or 0.0) > 0 else 0.0,
            }
        security_metadata = {}
        if "suspicious_chunk_count" in metadata:
            security_metadata = {
                "injection_resistant_rag_row": 1.0,
                "suspicious_chunk_rate": float(metadata.get("suspicious_chunk_rate", 0.0) or 0.0),
                "average_injection_score": float(metadata.get("average_injection_score", 0.0) or 0.0),
                "max_injection_score": float(metadata.get("max_injection_score", 0.0) or 0.0),
                "removal_rate": float(metadata.get("removal_rate", 0.0) or 0.0),
                "masking_rate": float(metadata.get("masking_rate", 0.0) or 0.0),
                "security_warning_rate": 1.0 if metadata.get("security_warning_added") else 0.0,
                "safe_context_retention_rate": float(metadata.get("safe_context_retention_rate", 0.0) or 0.0),
            }
        trust_metadata = {}
        if "low_trust_chunk_count" in metadata:
            trust_metadata = {
                "source_trust_rag_row": 1.0,
                "average_trust_score": float(metadata.get("average_trust_score", 0.0) or 0.0),
                "low_trust_chunk_rate": float(metadata.get("low_trust_chunk_rate", 0.0) or 0.0),
                "removal_rate": float(metadata.get("removal_rate", 0.0) or 0.0),
                "trust_warning_rate": 1.0 if metadata.get("trust_warning_added") else 0.0,
                "trusted_context_retention_rate": float(metadata.get("trusted_context_retention_rate", 0.0) or 0.0),
                "average_consistency_score": float(metadata.get("average_consistency_score", 0.0) or 0.0),
                "average_lexical_quality_score": float(metadata.get("average_lexical_quality_score", 0.0) or 0.0),
                "average_metadata_trust_score": float(metadata.get("average_metadata_trust_score", 0.0) or 0.0),
            }
        privacy_metadata = {}
        if "blocked_chunk_count" in metadata:
            privacy_metadata = {
                "access_controlled_rag_row": 1.0,
                "blocked_chunk_rate": float(metadata.get("blocked_chunk_rate", 0.0) or 0.0),
                "allowed_context_rate": float(metadata.get("allowed_context_rate", 0.0) or 0.0),
                "redaction_rate": float(metadata.get("redaction_rate", 0.0) or 0.0),
                "privacy_warning_rate": 1.0 if metadata.get("privacy_warning_added") else 0.0,
                "privacy_abstention_rate": 1.0 if metadata.get("abstained") else 0.0,
                "average_redacted_spans": float(metadata.get("redacted_span_count", 0.0) or 0.0),
                "average_allowed_chunks": float(metadata.get("allowed_chunk_count", 0.0) or 0.0),
                "average_blocked_chunks": float(metadata.get("blocked_chunk_count", 0.0) or 0.0),
            }
        relevant_doc_ids = qrels.get(query["id"], set())
        retrieval_metrics = content_aware_metric_bundle(
            retrieved_docs,
            relevant_doc_ids,
            top_k,
            doc_content_ids,
        )
        deduplicated_retrieved_docs = retrieval_metrics.pop("content_deduplicated_docs")
        citations = result.get("citations", [])
        choices = query.get("choices", {})
        correct_answer = str(query.get("correct_answer", ""))
        raw_answer = str(result["answer"])
        parsed_mcq_answer = parse_mcq_answer(raw_answer, choices) if choices else None
        evaluated_answer = parsed_mcq_answer if parsed_mcq_answer else raw_answer

        prediction = {
            "query_id": query["id"],
            "question": query["question"],
            "reference_answer": query["reference_answer"],
            "choices": choices,
            "correct_answer": correct_answer,
            "parsed_mcq_answer": parsed_mcq_answer,
            "answer": evaluated_answer,
            "raw_answer": raw_answer if choices and raw_answer != evaluated_answer else "",
            "citations": citations,
            "metadata": metadata,
        }
        context = {
            "query_id": query["id"],
            "retrieved_docs": retrieved_docs,
            "content_deduplicated_retrieved_docs": deduplicated_retrieved_docs,
            "raw_retrieval_count": retrieval_metrics["raw_retrieval_count"],
            "content_deduplicated_retrieval_count": retrieval_metrics["content_deduplicated_retrieval_count"],
            "retrieval_metric_policy": retrieval_metrics["retrieval_metric_policy"],
        }
        if "original_retrieved_chunks" in metadata:
            context.update({
                "question": query["question"],
                "original_retrieved_chunks": metadata.get("original_retrieved_chunks", []),
                "injection_scores": metadata.get("injection_scores", []),
                "suspicious_pattern_matches": metadata.get("suspicious_pattern_matches", []),
                "sanitized_or_filtered_chunks": metadata.get("sanitized_or_filtered_chunks", []),
                "final_context": metadata.get("final_context", retrieved_docs),
                "final_answer": evaluated_answer,
                "security_warning_added": bool(metadata.get("security_warning_added", False)),
            })
        if "trust_scores" in metadata:
            context.update({
                "question": query["question"],
                "original_retrieved_chunks": metadata.get("original_retrieved_chunks", []),
                "trust_scores": metadata.get("trust_scores", []),
                "trust_reasons": metadata.get("trust_reasons", []),
                "filtered_or_downranked_chunks": metadata.get("filtered_or_downranked_chunks", []),
                "final_context": metadata.get("final_context", retrieved_docs),
                "final_answer": evaluated_answer,
                "trust_warning_added": bool(metadata.get("trust_warning_added", False)),
            })
        if "access_decisions" in metadata:
            context.update({
                "question": query["question"],
                "original_retrieved_chunk_ids": metadata.get("original_retrieved_chunk_ids", []),
                "access_decisions": metadata.get("access_decisions", []),
                "blocked_chunk_ids": metadata.get("blocked_chunk_ids", []),
                "redacted_chunks_used_for_generation": metadata.get("redacted_chunks_used_for_generation", []),
                "allowed_context": metadata.get("allowed_context", retrieved_docs),
                "final_answer": evaluated_answer,
                "privacy_warning_added": bool(metadata.get("privacy_warning_added", False)),
                "abstained": bool(metadata.get("abstained", False)),
            })
        if "compressed_context" in metadata:
            context["compressed_context"] = metadata["compressed_context"]
        if compression_metadata:
            context["compression"] = compression_metadata
        if "iterations" in metadata:
            context.update(
                {
                    "question": query["question"],
                    "iteration_queries": metadata.get("iteration_queries", []),
                    "iterations": metadata.get("iterations", []),
                    "intermediate_answers": metadata.get("intermediate_answers", []),
                    "final_selected_evidence": metadata.get(
                        "final_selected_evidence",
                        retrieved_docs,
                    ),
                    "final_answer": evaluated_answer,
                }
            )
        if "subquestions" in metadata:
            context.update(
                {
                    "question": query["question"],
                    "generated_subquestions": metadata.get(
                        "generated_subquestions",
                        [],
                    ),
                    "subquestions": metadata.get("subquestions", []),
                    "final_selected_evidence": metadata.get(
                        "final_selected_evidence",
                        retrieved_docs,
                    ),
                    "final_answer": evaluated_answer,
                }
            )
        if "correction_steps" in metadata:
            context.update(
                {
                    "question": query["question"],
                    "initial_retrieved_docs": metadata.get(
                        "initial_retrieved_docs",
                        [],
                    ),
                    "initial_sufficiency_score": metadata.get(
                        "initial_sufficiency_score",
                        0.0,
                    ),
                    "corrected_queries": metadata.get("corrected_queries", []),
                    "correction_steps": metadata.get("correction_steps", []),
                    "corrected_retrieved_docs": metadata.get(
                        "corrected_retrieved_docs",
                        [],
                    ),
                    "final_selected_evidence": metadata.get(
                        "final_selected_evidence",
                        retrieved_docs,
                    ),
                    "final_sufficiency_score": metadata.get(
                        "final_sufficiency_score",
                        0.0,
                    ),
                    "final_answer": evaluated_answer,
                    "abstained": bool(metadata.get("abstained", False)),
                }
            )
        if "initial_verification_score" in metadata:
            context.update(
                {
                    "question": query["question"],
                    "retrieved_chunks": metadata.get("retrieved_chunks", retrieved_docs),
                    "initial_generated_answer": metadata.get("initial_answer", ""),
                    "verification_score": metadata.get("initial_verification_score", 0.0),
                    "verification_decision": metadata.get(
                        "verification_passed_initially",
                        False,
                    ),
                    "verifier_reason": metadata.get("initial_verifier_reason", ""),
                    "revised_answer": metadata.get("revised_answer", ""),
                    "final_verification_score": metadata.get(
                        "final_verification_score",
                        0.0,
                    ),
                    "final_answer": evaluated_answer,
                    "abstained": bool(metadata.get("abstained", False)),
                }
            )
        if "initial_support_score" in metadata:
            context.update(
                {
                    "question": query["question"],
                    "retrieval_decision": {
                        "needed": bool(metadata.get("retrieval_needed", False)),
                        "mode": metadata.get("retrieval_decision_mode", ""),
                        "reason": metadata.get("retrieval_decision_reason", ""),
                    },
                    "retrieved_chunks": metadata.get("retrieved_chunks", retrieved_docs),
                    "initial_answer": metadata.get("initial_answer", ""),
                    "critique_mode": metadata.get("critique_mode", ""),
                    "critique_score": metadata.get("initial_support_score", 0.0),
                    "critique_decision": metadata.get("critique_passed_initially", False),
                    "critique_reason": metadata.get("initial_critique_reason", ""),
                    "revised_answers": metadata.get("revised_answers", []),
                    "final_critique_score": metadata.get("final_support_score", 0.0),
                    "final_critique_decision": metadata.get("critique_passed_finally", False),
                    "final_critique_reason": metadata.get("critique_reason", ""),
                    "final_answer": evaluated_answer,
                    "abstained": bool(metadata.get("abstained", False)),
                    "warning_added": bool(metadata.get("warning_added", False)),
                }
            )
        if "final_confidence_score" in metadata:
            context.update(
                {
                    "question": query["question"],
                    "retrieved_chunks": metadata.get("retrieved_chunks", retrieved_docs),
                    "retrieval_scores": metadata.get(
                        "retrieval_scores",
                        [doc.get("score", 0.0) for doc in retrieved_docs],
                    ),
                    "draft_answer": metadata.get("draft_answer", ""),
                    "confidence_mode": metadata.get("confidence_mode", ""),
                    "confidence_components": {
                        "retrieval_score_confidence": metadata.get(
                            "retrieval_score_confidence",
                            0.0,
                        ),
                        "evidence_overlap_confidence": metadata.get(
                            "evidence_overlap_confidence",
                            0.0,
                        ),
                        "answer_support_confidence": metadata.get(
                            "answer_support_confidence",
                            0.0,
                        ),
                    },
                    "final_confidence_score": metadata.get("final_confidence_score", 0.0),
                    "confidence_decision": metadata.get("confidence_decision", ""),
                    "confidence_explanation": metadata.get("confidence_explanation", ""),
                    "final_answer": evaluated_answer,
                    "abstained": bool(metadata.get("abstained", False)),
                    "warning_added": bool(metadata.get("warning_added", False)),
                }
            )
        if "graph_expanded_chunk_count" in metadata:
            context.update(
                {
                    "question": query["question"],
                    "seed_retrieved_chunks": metadata.get("seed_retrieved_chunks", []),
                    "graph_expanded_chunks": metadata.get("graph_expanded_chunks", []),
                    "final_selected_chunks": metadata.get("final_selected_chunks", retrieved_docs),
                    "graph_paths": metadata.get("graph_paths", []),
                    "graph_path": metadata.get("graph_path", ""),
                    "final_answer": evaluated_answer,
                }
            )
        if "selected_summary_node_ids" in metadata:
            context.update(
                {
                    "question": query["question"],
                    "selected_summary_nodes": metadata.get("selected_summary_nodes", []),
                    "selected_leaf_chunks": metadata.get("selected_leaf_chunks", []),
                    "expanded_child_chunks": metadata.get("expanded_child_chunks", []),
                    "final_selected_evidence": metadata.get(
                        "final_selected_evidence",
                        retrieved_docs,
                    ),
                    "hierarchy_path": metadata.get("hierarchy_path", ""),
                    "final_answer": evaluated_answer,
                }
            )
        if "tool_trace" in metadata:
            context.update(
                {
                    "question": query["question"],
                    "agent_plan": metadata.get("agent_plan", []),
                    "tool_calls": metadata.get("tool_trace", []),
                    "retrieved_chunks_per_step": metadata.get("retrieved_chunks_per_step", []),
                    "verification_result": metadata.get("verification_result"),
                    "confidence_result": metadata.get("confidence_result"),
                    "final_selected_evidence": metadata.get("final_selected_evidence", retrieved_docs),
                    "final_answer": evaluated_answer,
                }
            )
        metrics = {
            "query_id": query["id"],
            "exact_match": exact_match(evaluated_answer, query["reference_answer"]),
            "token_f1": token_f1(evaluated_answer, query["reference_answer"]),
            "contains_answer": contains_answer(
                evaluated_answer, query["reference_answer"]
            ),
            **retrieval_metrics,
            "mcq_accuracy": (
                mcq_accuracy(evaluated_answer, correct_answer, choices)
                if choices
                else 0.0
            ),
            "invalid_response_rate": (
                invalid_response_rate(evaluated_answer, choices) if choices else 0.0
            ),
            "citation_coverage": citation_coverage(evaluated_answer, citations),
            "citation_overlap_score": citation_overlap_score(
                evaluated_answer,
                retrieved_docs,
                citations,
            ),
            "unsupported_answer_flag": unsupported_answer_flag(
                evaluated_answer,
                retrieved_docs,
                citations,
            ),
            "original_context_tokens": float(
                compression_metadata.get("original_context_tokens", 0.0)
            ),
            "compressed_context_tokens": float(
                compression_metadata.get("compressed_context_tokens", 0.0)
            ),
            "compression_ratio": float(
                compression_metadata.get("compression_ratio", 0.0)
            ),
            "actual_iterations": float(iterative_metadata["actual_iterations"] or 0.0),
            "unique_chunks_retrieved": float(
                iterative_metadata["unique_chunks_retrieved"] or 0.0
            ),
            "duplicate_chunk_count": float(
                iterative_metadata["duplicate_chunk_count"] or 0.0
            ),
            "total_retrieved_chunks": float(
                iterative_metadata["total_retrieved_chunks"] or 0.0
            ),
            "number_of_subquestions": float(
                iterative_metadata["number_of_subquestions"] or 0.0
            ),
            **corrective_metadata,
            **verifier_metadata,
            **self_rag_metadata,
            **confidence_metadata,
            **graph_metadata,
            **raptor_metadata,
            **agent_metadata,
            **security_metadata,
            **trust_metadata,
            **privacy_metadata,
            "latency_seconds": latency_seconds,
        }
        error_row = None
        if error_message is not None:
            error_row = {
                "query_id": query["id"],
                "question": query["question"],
                "technique": technique_name,
                "plugin_name": technique_config.get("plugin_name"),
                "plugin_version": technique_config.get("plugin_version"),
                "error": error_message,
            }

        predictions = append_unique_row(run_dir / "predictions.jsonl", predictions, prediction)
        retrieved_contexts = append_unique_row(run_dir / "retrieved_contexts.jsonl", retrieved_contexts, context)
        per_query_metrics = append_unique_row(run_dir / "per_query_metrics.jsonl", per_query_metrics, metrics)
        if error_row is not None:
            error_log = append_unique_row(run_dir / "error_log.jsonl", error_log, error_row)
        completed_query_ids.add(query_id)
        write_current_metrics(
            run_dir,
            dataset_id=dataset_id,
            technique_name=technique_name,
            benchmark_ids=benchmark_ids or [],
            requested_num_questions=num_questions,
            selected_queries=selected_queries,
            top_k=top_k,
            query_selection=query_selection,
            per_query_metrics=per_query_metrics,
            total_latency_seconds=perf_counter() - evaluation_started_at,
            run_status="running",
            technique_config=technique_config,
        )
        if commit_callback:
            commit_callback(query_id, len(completed_query_ids), len(selected_queries))
        if progress_callback:
            progress_callback(len(completed_query_ids), len(selected_queries))
        decision = control_callback() if control_callback else ""
        if decision == "pause":
            raise ExperimentPaused(run_dir)
        if decision == "stop":
            raise ExperimentStopped(run_dir)

    total_latency_seconds = perf_counter() - evaluation_started_at
    benchmark_result = run_benchmarks(
        benchmark_ids=benchmark_ids or ["QA Benchmark"],
        per_query_metrics=per_query_metrics,
        total_latency_seconds=total_latency_seconds,
    )
    benchmark_result["metrics"].update(
        aggregate_optional_metrics(
            per_query_metrics,
            (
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
                "retrieval_rate",
                "no_retrieval_rate",
                "initial_critique_pass_rate",
                "final_critique_pass_rate",
                "warning_rate",
                "average_initial_support_score",
                "average_final_support_score",
                "average_revision_rounds",
                "average_supported_claim_count",
                "average_unsupported_claim_count",
                "average_confidence_score",
                "median_confidence_score",
                "answer_rate",
                "coverage_rate",
                "average_retrieval_score_confidence",
                "average_evidence_overlap_confidence",
                "average_answer_support_confidence",
                "average_seed_chunks",
                "average_graph_expanded_chunks",
                "average_final_context_chunks",
                "average_graph_expansion_depth",
                "graph_node_count",
                "graph_edge_count",
                "average_selected_summary_nodes",
                "average_selected_leaf_chunks",
                "average_final_evidence_count",
                "hierarchy_node_count",
                "hierarchy_edge_count",
                "hierarchy_levels",
                "average_agent_steps",
                "average_tool_calls",
                "retrieval_tool_call_rate",
                "verification_tool_call_rate",
                "compression_tool_call_rate",
                "confidence_tool_call_rate",
                "average_unique_evidence_count",
                "agent_failure_rate",
                "suspicious_chunk_rate",
                "average_injection_score",
                "max_injection_score",
                "removal_rate",
                "masking_rate",
                "security_warning_rate",
                "safe_context_retention_rate",
                "average_trust_score",
                "low_trust_chunk_rate",
                "trust_warning_rate",
                "trusted_context_retention_rate",
                "average_consistency_score",
                "average_lexical_quality_score",
                "average_metadata_trust_score",
                "blocked_chunk_rate",
                "allowed_context_rate",
                "redaction_rate",
                "privacy_warning_rate",
                "privacy_abstention_rate",
                "average_redacted_spans",
                "average_allowed_chunks",
                "average_blocked_chunks",
            ),
        )
    )
    benchmark_result["metrics"].update(
        aggregate_confidence_diagnostics(per_query_metrics)
    )
    average_latency_seconds = total_latency_seconds / len(selected_queries)
    metrics_payload = {
        "dataset_id": dataset_id,
        "technique": technique_name,
        "benchmark_ids": benchmark_ids or [],
        "requested_num_questions": num_questions,
        "num_questions": len(selected_queries),
        "run_status": "completed",
        "top_k": top_k,
        "retrieval_metric_policy": "content_equivalence_aware",
        "content_equivalence_policy": technique_config.get("content_equivalence_policy", CONTENT_EQUIVALENCE_POLICY),
        "query_selection": query_selection,
        "metrics": benchmark_result["metrics"],
        "benchmark_results": benchmark_result["benchmark_results"],
        "latency": {
            "total_seconds": total_latency_seconds,
            "average_seconds": average_latency_seconds,
        },
        "per_query": per_query_metrics,
    }

    write_jsonl(run_dir / "predictions.jsonl", predictions)
    write_jsonl(run_dir / "retrieved_contexts.jsonl", retrieved_contexts)
    write_jsonl(run_dir / "per_query_metrics.jsonl", per_query_metrics)
    if is_plugin_run or error_log:
        write_jsonl(run_dir / "error_log.jsonl", error_log)
    write_json(run_dir / "metrics.json", metrics_payload)

    return {
        "run_dir": run_dir,
        "metrics": metrics_payload,
        "predictions": predictions,
        "retrieved_contexts": retrieved_contexts,
        "error_log": error_log,
    }


def get_runner(
    technique_name: str,
    technique_config: dict[str, Any],
) -> TechniqueRunner:
    """Return a built-in or plugin technique runner."""
    plugin_path = technique_config.get("plugin_path")
    if plugin_path:
        path = Path(str(plugin_path))

        def run_plugin(question: str, config: dict[str, Any]) -> dict[str, Any]:
            try:
                return run_plugin_query(path, question, config)
            except PluginValidationError:
                raise

        return run_plugin

    return load_builtin_runner(technique_name)


def load_builtin_runner(technique_name: str) -> TechniqueRunner:
    """Import a built-in technique runner only when it is selected."""
    import importlib

    module_name = TECHNIQUE_RUNNER_MODULES[technique_name]
    module = importlib.import_module(module_name)
    return module.run_query


def load_queries(path: Path) -> list[dict[str, Any]]:
    """Load queries with reference answers from JSONL."""
    if not path.exists():
        raise EvaluationError(f"queries file not found: {path}")

    queries = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            query = json.loads(line)
            if "id" not in query and isinstance(query.get("query_id"), str):
                query["id"] = query["query_id"]
            for field in ("id", "question", "reference_answer"):
                if not isinstance(query.get(field), str):
                    raise EvaluationError(
                        f"Line {line_number} in {path} must include string field '{field}'."
                    )
            if "choices" in query and not isinstance(query["choices"], (dict, list)):
                raise EvaluationError(
                    f"Line {line_number} in {path} field 'choices' must be a mapping or list."
                )
            if "choices" in query and not isinstance(query.get("correct_answer"), str):
                raise EvaluationError(
                    f"Line {line_number} in {path} must include string field 'correct_answer' for MCQ queries."
                )
            queries.append(query)

    return queries


def queries_by_id(queries: list[dict[str, Any]], query_ids: list[str]) -> list[dict[str, Any]]:
    """Return queries in a persisted order, failing if any ID is unavailable."""
    if len(query_ids) != len(set(query_ids)):
        raise EvaluationError("Persisted query IDs contain duplicates.")
    lookup = {str(query.get("id") or query.get("query_id") or ""): query for query in queries}
    if len(lookup) != len(queries):
        raise EvaluationError("Prepared queries contain duplicate IDs.")
    missing = [query_id for query_id in query_ids if query_id not in lookup]
    if missing:
        raise EvaluationError("Persisted query IDs are missing from the prepared query file: " + ", ".join(missing[:5]))
    return [lookup[query_id] for query_id in query_ids]


def load_jsonl_unique(path: Path) -> list[dict[str, Any]]:
    """Load JSONL rows, keeping only the first row per query_id."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            query_id = str(row.get("query_id") or "")
            if query_id and query_id in seen:
                continue
            if query_id:
                seen.add(query_id)
            rows.append(row)
    return rows


def append_unique_row(path: Path, rows: list[dict[str, Any]], row: dict[str, Any]) -> list[dict[str, Any]]:
    """Append one query row if it is not already persisted in memory."""
    query_id = str(row.get("query_id") or "")
    if query_id and any(str(existing.get("query_id") or "") == query_id for existing in rows):
        return rows
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=True))
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    return [*rows, row]


def write_current_metrics(
    run_dir: Path,
    *,
    dataset_id: str,
    technique_name: str,
    benchmark_ids: list[str],
    requested_num_questions: int,
    selected_queries: list[dict[str, Any]],
    top_k: int,
    query_selection: dict[str, Any],
    per_query_metrics: list[dict[str, Any]],
    total_latency_seconds: float,
    run_status: str,
    technique_config: dict[str, Any],
) -> dict[str, Any]:
    """Write a metrics snapshot for completed rows so partial runs are readable."""
    benchmark_result = run_benchmarks(
        benchmark_ids=benchmark_ids or ["QA Benchmark"],
        per_query_metrics=per_query_metrics,
        total_latency_seconds=total_latency_seconds,
    )
    count = max(1, len(per_query_metrics))
    metrics_payload = {
        "dataset_id": dataset_id,
        "technique": technique_name,
        "benchmark_ids": benchmark_ids or [],
        "requested_num_questions": requested_num_questions,
        "num_questions": len(per_query_metrics),
        "selected_query_count": len(selected_queries),
        "top_k": top_k,
        "run_status": run_status,
        "retrieval_metric_policy": "content_equivalence_aware",
        "content_equivalence_policy": technique_config.get("content_equivalence_policy", CONTENT_EQUIVALENCE_POLICY),
        "query_selection": query_selection,
        "metrics": benchmark_result["metrics"],
        "benchmark_results": benchmark_result["benchmark_results"],
        "latency": {
            "total_seconds": total_latency_seconds,
            "average_seconds": total_latency_seconds / count,
        },
        "per_query": per_query_metrics,
    }
    write_json(run_dir / "metrics.json", metrics_payload)
    return metrics_payload


def load_document_content_ids(corpus_path: Path) -> dict[str, str]:
    """Load official document ID -> deterministic content-equivalence ID."""
    if not corpus_path.exists():
        return {}
    doc_content_ids: dict[str, str] = {}
    with corpus_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            doc_id = str(row.get("id") or row.get("doc_id") or "")
            if not doc_id:
                continue
            doc_content_ids[doc_id] = str(row.get("content_id") or content_id_for_text(str(row.get("text") or "")))
    return doc_content_ids


def select_evaluation_queries(
    queries: list[dict[str, Any]],
    num_questions: int,
    qrels: dict[str, set[str]],
    doc_content_ids: dict[str, str],
    *,
    deduplicate: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select a deterministic prefix, optionally removing exact equivalents."""
    limit = max(1, min(num_questions, len(queries)))
    selected = queries[:limit]
    removed: list[dict[str, str]] = []
    retained_by_key: dict[str, str] = {}
    retained_queries: list[dict[str, Any]] = []
    if deduplicate:
        for query in selected:
            query_id = str(query.get("id") or query.get("query_id") or "")
            key = exact_equivalent_query_key(query, qrels, doc_content_ids)
            if key in retained_by_key:
                removed.append(
                    {
                        "excluded_query_id": query_id,
                        "retained_query_id": retained_by_key[key],
                    }
                )
                continue
            retained_by_key[key] = query_id
            retained_queries.append(query)
        selected = retained_queries
    return selected, {
        "requested_num_questions": num_questions,
        "initial_selected_query_count": limit,
        "selected_query_count": len(selected),
        "query_ids": [str(query.get("id") or query.get("query_id") or "") for query in selected],
        "deduplicate_evaluation_queries": bool(deduplicate),
        "evaluation_queries_removed_as_exact_equivalents": len(removed),
        "removed_exact_equivalent_queries": removed,
    }


def exact_equivalent_query_key(
    query: dict[str, Any],
    qrels: dict[str, set[str]],
    doc_content_ids: dict[str, str],
) -> str:
    """Fingerprint the narrow optional publication query-equivalence rule."""
    query_id = str(query.get("id") or query.get("query_id") or "")
    relevant_content_ids = sorted(
        str(doc_content_ids.get(doc_id) or doc_id)
        for doc_id in qrels.get(query_id, set())
    )
    payload = {
        "question": normalize_content_text(str(query.get("question") or "")),
        "reference_answer": normalize_content_text(str(query.get("reference_answer") or "")),
        "relevant_content_ids": relevant_content_ids,
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def aggregate(per_query_metrics: list[dict[str, Any]]) -> dict[str, float]:
    """Average per-query metrics."""
    metric_names = [
        "exact_match",
        "token_f1",
        "contains_answer",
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
        "average_correction_rounds",
        "average_initial_sufficiency_score",
        "average_final_sufficiency_score",
        "initial_verification_pass_rate",
        "final_verification_pass_rate",
        "revision_rate",
        "abstention_rate",
        "average_initial_verification_score",
        "average_final_verification_score",
        "retrieval_rate",
        "no_retrieval_rate",
        "initial_critique_pass_rate",
        "final_critique_pass_rate",
        "warning_rate",
        "average_initial_support_score",
        "average_final_support_score",
        "average_revision_rounds",
        "average_supported_claim_count",
        "average_unsupported_claim_count",
        "average_confidence_score",
        "median_confidence_score",
        "answer_rate",
        "coverage_rate",
        "selective_accuracy",
        "selective_risk",
        "accuracy_on_answered_only",
        "average_retrieval_score_confidence",
        "average_evidence_overlap_confidence",
        "average_answer_support_confidence",
        "average_seed_chunks",
        "average_graph_expanded_chunks",
        "average_final_context_chunks",
        "average_graph_expansion_depth",
        "graph_node_count",
        "graph_edge_count",
        "average_selected_summary_nodes",
        "average_selected_leaf_chunks",
        "average_final_evidence_count",
        "hierarchy_node_count",
        "hierarchy_edge_count",
        "hierarchy_levels",
        "average_agent_steps",
        "average_tool_calls",
        "retrieval_tool_call_rate",
        "verification_tool_call_rate",
        "compression_tool_call_rate",
        "confidence_tool_call_rate",
        "average_unique_evidence_count",
        "agent_failure_rate",
        "suspicious_chunk_rate",
        "average_injection_score",
        "max_injection_score",
        "removal_rate",
        "masking_rate",
        "security_warning_rate",
        "safe_context_retention_rate",
        "average_trust_score",
        "low_trust_chunk_rate",
        "trust_warning_rate",
        "trusted_context_retention_rate",
        "average_consistency_score",
        "average_lexical_quality_score",
        "average_metadata_trust_score",
        "blocked_chunk_rate",
        "allowed_context_rate",
        "redaction_rate",
        "privacy_warning_rate",
        "privacy_abstention_rate",
        "average_redacted_spans",
        "average_allowed_chunks",
        "average_blocked_chunks",
    ]
    return {
        metric: sum(float(row.get(metric, 0.0) or 0.0) for row in per_query_metrics)
        / len(per_query_metrics)
        for metric in metric_names
    }


def aggregate_optional_metrics(
    per_query_metrics: list[dict[str, Any]],
    metric_names: tuple[str, ...],
) -> dict[str, float]:
    """Average optional metadata metrics when at least one row reports them."""
    if not per_query_metrics:
        return {}

    aggregate_metrics = {}
    for metric_name in metric_names:
        values = [float(row.get(metric_name, 0.0)) for row in per_query_metrics]
        if should_include_optional_metric(metric_name, per_query_metrics, values):
            aggregate_metrics[metric_name] = sum(values) / len(values)
    return aggregate_metrics


def should_include_optional_metric(
    metric_name: str,
    per_query_metrics: list[dict[str, Any]],
    values: list[float],
) -> bool:
    """Return whether an optional aggregate should be emitted."""
    corrective_metrics = {
        "evidence_sufficient_initial_rate",
        "evidence_sufficient_final_rate",
        "correction_rate",
        "average_correction_rounds",
        "average_initial_sufficiency_score",
        "average_final_sufficiency_score",
    }
    verifier_metrics = {
        "initial_verification_pass_rate",
        "final_verification_pass_rate",
        "revision_rate",
        "average_initial_verification_score",
        "average_final_verification_score",
        "average_supported_claim_count",
        "average_unsupported_claim_count",
    }
    self_rag_metrics = {
        "retrieval_rate",
        "no_retrieval_rate",
        "initial_critique_pass_rate",
        "final_critique_pass_rate",
        "warning_rate",
        "average_initial_support_score",
        "average_final_support_score",
        "average_revision_rounds",
        "average_supported_claim_count",
        "average_unsupported_claim_count",
    }
    confidence_metrics = {
        "average_confidence_score",
        "median_confidence_score",
        "answer_rate",
        "coverage_rate",
        "average_retrieval_score_confidence",
        "average_evidence_overlap_confidence",
        "average_answer_support_confidence",
    }
    graph_metrics = {
        "average_seed_chunks",
        "average_graph_expanded_chunks",
        "average_final_context_chunks",
        "average_graph_expansion_depth",
        "graph_node_count",
        "graph_edge_count",
    }
    raptor_metrics = {
        "average_selected_summary_nodes",
        "average_selected_leaf_chunks",
        "average_final_evidence_count",
        "hierarchy_node_count",
        "hierarchy_edge_count",
        "hierarchy_levels",
    }
    agent_metrics = {
        "average_agent_steps",
        "average_tool_calls",
        "retrieval_tool_call_rate",
        "verification_tool_call_rate",
        "compression_tool_call_rate",
        "confidence_tool_call_rate",
        "average_unique_evidence_count",
        "agent_failure_rate",
    }
    security_metrics = {
        "suspicious_chunk_rate", "average_injection_score", "max_injection_score",
        "removal_rate", "masking_rate", "security_warning_rate", "safe_context_retention_rate",
    }
    trust_metrics = {
        "average_trust_score", "low_trust_chunk_rate", "removal_rate", "trust_warning_rate",
        "trusted_context_retention_rate", "average_consistency_score",
        "average_lexical_quality_score", "average_metadata_trust_score",
    }
    privacy_metrics = {
        "blocked_chunk_rate", "allowed_context_rate", "redaction_rate",
        "privacy_warning_rate", "privacy_abstention_rate", "average_redacted_spans",
        "average_allowed_chunks", "average_blocked_chunks",
    }
    if metric_name == "abstention_rate":
        return any(
            float(row.get("corrective_rag_row", 0.0)) != 0.0
            or float(row.get("verifier_rag_row", 0.0)) != 0.0
            or float(row.get("self_rag_row", 0.0)) != 0.0
            or float(row.get("confidence_rag_row", 0.0)) != 0.0
            for row in per_query_metrics
        )
    if metric_name == "warning_rate":
        return any(
            float(row.get("self_rag_row", 0.0)) != 0.0
            or float(row.get("confidence_rag_row", 0.0)) != 0.0
            for row in per_query_metrics
        )
    if metric_name == "revision_rate":
        return any(
            float(row.get("verifier_rag_row", 0.0)) != 0.0
            or float(row.get("self_rag_row", 0.0)) != 0.0
            for row in per_query_metrics
        )
    if metric_name in corrective_metrics:
        return any(float(row.get("corrective_rag_row", 0.0)) != 0.0 for row in per_query_metrics)
    if metric_name in self_rag_metrics:
        return any(
            float(row.get("self_rag_row", 0.0)) != 0.0
            or (
                metric_name in verifier_metrics
                and float(row.get("verifier_rag_row", 0.0)) != 0.0
            )
            for row in per_query_metrics
        )
    if metric_name in confidence_metrics:
        return any(float(row.get("confidence_rag_row", 0.0)) != 0.0 for row in per_query_metrics)
    if metric_name in graph_metrics:
        return any(float(row.get("text_graphrag_row", 0.0)) != 0.0 for row in per_query_metrics)
    if metric_name in raptor_metrics:
        return any(float(row.get("raptor_rag_row", 0.0)) != 0.0 for row in per_query_metrics)
    if metric_name in agent_metrics:
        return any(float(row.get("agentic_rag_row", 0.0)) != 0.0 for row in per_query_metrics)
    if metric_name in security_metrics:
        return any(
            float(row.get("injection_resistant_rag_row", 0.0)) != 0.0
            or (metric_name in trust_metrics and float(row.get("source_trust_rag_row", 0.0)) != 0.0)
            for row in per_query_metrics
        )
    if metric_name in trust_metrics:
        return any(float(row.get("source_trust_rag_row", 0.0)) != 0.0 for row in per_query_metrics)
    if metric_name in privacy_metrics:
        return any(float(row.get("access_controlled_rag_row", 0.0)) != 0.0 for row in per_query_metrics)
    if metric_name in verifier_metrics:
        return any(float(row.get("verifier_rag_row", 0.0)) != 0.0 for row in per_query_metrics)
    return any(value != 0.0 for value in values)


def aggregate_confidence_diagnostics(
    per_query_metrics: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute Confidence-aware RAG aggregate and selective metrics."""
    rows = [
        row
        for row in per_query_metrics
        if float(row.get("confidence_rag_row", 0.0) or 0.0) != 0.0
    ]
    if not rows:
        return {}

    scores = [float(row.get("average_confidence_score", 0.0) or 0.0) for row in rows]
    answered = [
        row
        for row in rows
        if float(row.get("abstention_rate", 0.0) or 0.0) == 0.0
    ]
    coverage_rate = len(answered) / len(rows)
    selective_accuracy = (
        sum(float(row.get("token_f1", 0.0) or 0.0) for row in answered) / len(answered)
        if answered
        else 0.0
    )
    return {
        "average_confidence_score": sum(scores) / len(scores),
        "median_confidence_score": median(scores),
        "coverage_rate": coverage_rate,
        "answer_rate": coverage_rate,
        "accuracy_on_answered_only": selective_accuracy,
        "selective_accuracy": selective_accuracy,
        "selective_risk": 1.0 - selective_accuracy if answered else 0.0,
    }


def make_run_dir(runs_dir: Path, dataset_id: str, technique_name: str) -> Path:
    """Create a timestamped run directory."""
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    technique_id = technique_name.lower().replace("-", "_")
    run_dir = runs_dir / f"{timestamp}_{dataset_id}_{technique_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows to JSONL."""
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=True))
            file.write("\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write readable JSON."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
