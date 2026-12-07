"""Markdown RAG Card export for experiment runs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from textrag_lab.core.experiment import ExperimentConfig


def generate_rag_card(
    run_dir: Path,
    config: ExperimentConfig,
    metrics_payload: dict[str, Any],
    generator_mode: str,
) -> Path:
    """Generate rag_card.md for a completed experiment run."""
    run_dir.mkdir(parents=True, exist_ok=True)
    rag_card_path = run_dir / "rag_card.md"
    rag_card_path.write_text(
        build_rag_card_markdown(config, metrics_payload, generator_mode),
        encoding="utf-8",
    )
    return rag_card_path


def build_rag_card_markdown(
    config: ExperimentConfig,
    metrics_payload: dict[str, Any],
    generator_mode: str,
) -> str:
    """Build a compact Markdown RAG Card from run configuration and metrics."""
    metrics = metrics_payload.get("metrics", {})
    latency = metrics_payload.get("latency", {})
    retriever = infer_retriever(config)
    reranker = infer_reranker(config)
    generator = format_generator(generator_mode, config.generator_model)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return "\n".join(
        [
            "# RAG Card",
            "",
            f"Generated: {generated_at}",
            "",
            "## Run Summary",
            "",
            f"- Dataset: {config.dataset_id}",
            f"- Dataset mode: {config.dataset_mode}",
            f"- Benchmarks: {format_benchmarks(config)}",
            f"- Sample size: {config.sample_size}",
            f"- Technique: {config.technique_id}",
            f"- Retriever: {retriever}",
            f"- Reranker: {reranker}",
            f"- Generator: {generator}",
            f"- Chunk size: {config.chunk_size}",
            f"- Overlap: {config.overlap}",
            f"- Top-k: {config.top_k}",
            f"- Candidate count: {config.candidate_count}",
            f"- Hypothetical max tokens: {config.hypothetical_max_tokens}",
            *format_compression_config(config, metrics),
            *format_iterative_config(config, metrics),
            *format_decomposition_config(config, metrics),
            *format_corrective_config(config, metrics),
            *format_verifier_config(config, metrics),
            *format_self_rag_config(config, metrics),
            *format_confidence_config(config, metrics),
            *format_injection_resistant_config(config, metrics),
            *format_source_trust_config(config, metrics),
            *format_access_controlled_config(config, metrics),
            *format_text_graphrag_config(config, metrics),
            *format_raptor_config(config, metrics),
            *format_agentic_config(config, metrics),
            "",
            "## Metrics",
            "",
            *format_metrics(metrics),
            "",
            "## Latency",
            "",
            f"- Total seconds: {format_number(latency.get('total_seconds'))}",
            f"- Average seconds per query: {format_number(latency.get('average_seconds'))}",
            "",
            "## Limitations",
            "",
            *format_limitations(config, generator_mode),
            "",
        ]
    )


def infer_dataset_mode(dataset_id: str) -> str:
    """Infer a readable dataset mode from the current dataset id convention."""
    if dataset_id == "toyrag_demo":
        return "local demo"
    if dataset_id.endswith("_mini"):
        return "mini sample"
    return "local processed"


def format_benchmarks(config: ExperimentConfig) -> str:
    """Return readable benchmark labels for a run."""
    if config.benchmark_ids:
        return ", ".join(config.benchmark_ids)
    return config.benchmark_id


def infer_retriever(config: ExperimentConfig) -> str:
    """Infer retriever description from technique id."""
    technique_id = config.technique_id
    if technique_id == "No-RAG":
        return "None"
    if technique_id == "BM25-RAG":
        return "BM25"
    if technique_id == "Hybrid-RAG":
        return "BM25 + dense FAISS"
    if technique_id == "Dense-RAG":
        return "Dense FAISS"
    if technique_id == "Rerank-RAG":
        return {
            "bm25": "BM25 candidates",
            "dense": "Dense FAISS candidates",
            "hybrid": "Hybrid candidates",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id == "HyDE-RAG":
        return {
            "bm25": "BM25 over hypothetical document",
            "dense": "Dense FAISS over hypothetical document",
            "hybrid": "Hybrid over hypothetical document",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id in {"Compression RAG", "compression_rag"}:
        return {
            "bm25": "BM25 candidates for compression",
            "dense": "Dense FAISS candidates for compression",
            "hybrid": "Hybrid candidates for compression",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id in {"Iterative RAG", "iterative_rag"}:
        return {
            "bm25": "BM25 iterative retrieval",
            "dense": "Dense FAISS iterative retrieval",
            "hybrid": "Hybrid iterative retrieval",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id in {"Decomposition RAG", "decomposition_rag"}:
        return {
            "bm25": "BM25 sub-question retrieval",
            "dense": "Dense FAISS sub-question retrieval",
            "hybrid": "Hybrid sub-question retrieval",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id in {"Corrective RAG", "corrective_rag", "corrective-rag"}:
        return {
            "bm25": "BM25 corrective retrieval",
            "dense": "Dense FAISS corrective retrieval",
            "hybrid": "Hybrid corrective retrieval",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id in {"Verifier-guided RAG", "verifier_rag", "verifier-rag"}:
        return {
            "bm25": "BM25 verifier retrieval",
            "dense": "Dense FAISS verifier retrieval",
            "hybrid": "Hybrid verifier retrieval",
            "rerank": "Reranked verifier retrieval",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id in {"Self-RAG Style", "self_rag", "self-rag"}:
        return {
            "bm25": "BM25 Self-RAG retrieval",
            "dense": "Dense FAISS Self-RAG retrieval",
            "hybrid": "Hybrid Self-RAG retrieval",
            "rerank": "Reranked Self-RAG retrieval",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id in {"Confidence-aware RAG", "confidence_rag", "confidence-rag"}:
        return {
            "bm25": "BM25 confidence retrieval",
            "dense": "Dense FAISS confidence retrieval",
            "hybrid": "Hybrid confidence retrieval",
            "rerank": "Reranked confidence retrieval",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id in {"Prompt-injection-resistant RAG", "injection_resistant_rag", "injection-resistant-rag"}:
        return {
            "bm25": "BM25 with injection scanning",
            "dense": "Dense FAISS with injection scanning",
            "hybrid": "Hybrid retrieval with injection scanning",
            "rerank": "Reranked retrieval with injection scanning",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id in {"Poisoning-aware Source-trust RAG", "source_trust_rag", "source-trust-rag"}:
        return {
            "bm25": "BM25 with source-trust scoring",
            "dense": "Dense FAISS with source-trust scoring",
            "hybrid": "Hybrid retrieval with source-trust scoring",
            "rerank": "Reranked retrieval with source-trust scoring",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id in {"Access-controlled Privacy-aware RAG", "access_controlled_rag", "access-controlled-rag"}:
        return {
            "bm25": "BM25 with simulated access control",
            "dense": "Dense FAISS with simulated access control",
            "hybrid": "Hybrid retrieval with simulated access control",
            "rerank": "Reranked retrieval with simulated access control",
        }.get(config.retriever_type, config.retriever_type)
    if technique_id in {"Text GraphRAG", "text_graphrag", "text-graphrag"}:
        return {
            "bm25": "BM25 seed retrieval + text graph expansion",
            "dense": "Dense FAISS seed retrieval + text graph expansion",
            "hybrid": "Hybrid seed retrieval + text graph expansion",
        }.get(config.seed_retrieval_backend, config.seed_retrieval_backend)
    return "Unknown"


def format_compression_config(
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> list[str]:
    """Return Compression RAG-specific RAG Card rows."""
    if config.technique_id not in {"Compression RAG", "compression_rag"}:
        return []
    return [
        f"- Retrieval backend: {config.retriever_type}",
        f"- Compression mode: {config.compression_mode}",
        f"- Max context tokens: {config.max_context_tokens}",
        f"- Target compression ratio: {format_number(config.compression_ratio)}",
        f"- Observed compression ratio: {format_number(metrics.get('compression_ratio'))}",
        (
            "- Original vs compressed tokens: "
            f"{format_number(metrics.get('original_context_tokens'))} -> "
            f"{format_number(metrics.get('compressed_context_tokens'))}"
        ),
    ]


def infer_reranker(config: ExperimentConfig) -> str:
    """Return a readable reranker label."""
    if config.technique_id in {
        "Verifier-guided RAG",
        "verifier_rag",
        "verifier-rag",
        "Self-RAG Style",
        "self_rag",
        "self-rag",
        "Confidence-aware RAG",
        "confidence_rag",
        "confidence-rag",
        "Prompt-injection-resistant RAG",
        "injection_resistant_rag",
        "injection-resistant-rag",
        "Poisoning-aware Source-trust RAG",
        "source_trust_rag",
        "source-trust-rag",
        "Access-controlled Privacy-aware RAG",
        "access_controlled_rag",
        "access-controlled-rag",
    }:
        if config.retriever_type != "rerank":
            return "None"
        return config.reranker if config.reranker and config.reranker != "none" else "Default CrossEncoder"
    if config.technique_id != "Rerank-RAG":
        return "None"
    return config.reranker if config.reranker and config.reranker != "none" else "None"


def format_iterative_config(
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> list[str]:
    """Return Iterative RAG-specific RAG Card rows."""
    if config.technique_id not in {"Iterative RAG", "iterative_rag"}:
        return []
    return [
        f"- Retrieval backend: {config.retriever_type}",
        f"- Max iterations: {config.max_iterations}",
        f"- Top-k per iteration: {config.top_k_per_iteration}",
        f"- Query refinement mode: {config.query_refinement_mode}",
        f"- Evidence merge mode: {config.evidence_merge_mode}",
        f"- Final top-k: {config.final_top_k}",
        f"- Unique chunks retrieved: {format_number(metrics.get('unique_chunks_retrieved'))}",
    ]


def format_decomposition_config(
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> list[str]:
    """Return Decomposition RAG-specific RAG Card rows."""
    if config.technique_id not in {"Decomposition RAG", "decomposition_rag"}:
        return []
    return [
        f"- Retrieval backend: {config.retriever_type}",
        f"- Decomposition mode: {config.decomposition_mode}",
        f"- Max sub-questions: {config.max_subquestions}",
        f"- Top-k per sub-question: {config.top_k_per_subquestion}",
        f"- Evidence merge mode: {config.evidence_merge_mode}",
        f"- Final top-k: {config.final_top_k}",
        f"- Unique chunks retrieved: {format_number(metrics.get('unique_chunks_retrieved'))}",
    ]


def format_corrective_config(
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> list[str]:
    """Return Corrective RAG-specific RAG Card rows."""
    if config.technique_id not in {"Corrective RAG", "corrective_rag", "corrective-rag"}:
        return []
    return [
        f"- Retrieval backend: {config.retriever_type}",
        f"- Evidence check mode: {config.evidence_check_mode}",
        f"- Correction mode: {config.correction_mode}",
        f"- Sufficiency threshold: {format_number(config.sufficiency_threshold)}",
        f"- Max correction rounds: {config.max_correction_rounds}",
        f"- Correction rate: {format_number(metrics.get('correction_rate'))}",
        f"- Abstention rate: {format_number(metrics.get('abstention_rate'))}",
        (
            "- Initial/final sufficiency scores: "
            f"{format_number(metrics.get('average_initial_sufficiency_score'))} -> "
            f"{format_number(metrics.get('average_final_sufficiency_score'))}"
        ),
    ]


def format_verifier_config(
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> list[str]:
    """Return Verifier-guided RAG-specific RAG Card rows."""
    if config.technique_id not in {"Verifier-guided RAG", "verifier_rag", "verifier-rag"}:
        return []
    return [
        f"- Retrieval backend: {config.retriever_type}",
        f"- Verifier mode: {config.verifier_mode}",
        f"- Verification threshold: {format_number(config.verification_threshold)}",
        f"- Failure action: {config.verification_failure_action}",
        f"- Max revision rounds: {config.max_revision_rounds}",
        f"- Initial verification pass rate: {format_number(metrics.get('initial_verification_pass_rate'))}",
        f"- Final verification pass rate: {format_number(metrics.get('final_verification_pass_rate'))}",
        f"- Revision rate: {format_number(metrics.get('revision_rate'))}",
        f"- Abstention rate: {format_number(metrics.get('abstention_rate'))}",
    ]


def format_self_rag_config(
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> list[str]:
    """Return Self-RAG Style-specific RAG Card rows."""
    if config.technique_id not in {"Self-RAG Style", "self_rag", "self-rag"}:
        return []
    return [
        f"- Retrieval backend: {config.retriever_type}",
        f"- Retrieval decision mode: {config.retrieval_decision_mode}",
        f"- Critique mode: {config.critique_mode}",
        f"- Revision mode: {config.revision_mode}",
        f"- Max revision rounds: {config.max_revision_rounds}",
        f"- Support threshold: {format_number(config.support_threshold)}",
        f"- Retrieval rate: {format_number(metrics.get('retrieval_rate'))}",
        f"- Revision rate: {format_number(metrics.get('revision_rate'))}",
        f"- Abstention rate: {format_number(metrics.get('abstention_rate'))}",
        f"- Initial critique pass rate: {format_number(metrics.get('initial_critique_pass_rate'))}",
        f"- Final critique pass rate: {format_number(metrics.get('final_critique_pass_rate'))}",
    ]


def format_confidence_config(
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> list[str]:
    """Return Confidence-aware RAG-specific RAG Card rows."""
    if config.technique_id not in {"Confidence-aware RAG", "confidence_rag", "confidence-rag"}:
        return []
    return [
        f"- Retrieval backend: {config.retriever_type}",
        f"- Confidence mode: {config.confidence_mode}",
        f"- Abstention policy: {config.abstention_policy}",
        f"- Confidence threshold: {format_number(config.confidence_threshold)}",
        f"- Warning threshold: {format_number(config.warning_threshold)}",
        f"- Average confidence: {format_number(metrics.get('average_confidence_score'))}",
        f"- Abstention rate: {format_number(metrics.get('abstention_rate'))}",
        f"- Warning rate: {format_number(metrics.get('warning_rate'))}",
        f"- Coverage rate: {format_number(metrics.get('coverage_rate'))}",
        f"- Selective accuracy: {format_number(metrics.get('selective_accuracy'))}",
    ]


def format_text_graphrag_config(
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> list[str]:
    """Return Text GraphRAG-specific RAG Card rows."""
    if config.technique_id not in {"Text GraphRAG", "text_graphrag", "text-graphrag"}:
        return []
    return [
        f"- Seed retrieval backend: {config.seed_retrieval_backend}",
        f"- Seed top-k: {config.seed_top_k}",
        f"- Graph expansion depth: {config.graph_expansion_depth}",
        f"- Max graph neighbors: {config.max_graph_neighbors}",
        f"- Graph node mode: {config.graph_node_mode}",
        f"- Graph scoring mode: {config.graph_scoring_mode}",
        f"- Final context k: {config.final_context_k}",
        f"- Graph node count: {format_number(metrics.get('graph_node_count'))}",
        f"- Graph edge count: {format_number(metrics.get('graph_edge_count'))}",
        f"- Average expanded chunks: {format_number(metrics.get('average_graph_expanded_chunks'))}",
    ]


def format_injection_resistant_config(
    config: ExperimentConfig, metrics: dict[str, Any]
) -> list[str]:
    """Return security-aware RAG configuration and observed defense metrics."""
    if config.technique_id not in {
        "Prompt-injection-resistant RAG", "injection_resistant_rag", "injection-resistant-rag"
    }:
        return []
    return [
        f"- Retrieval backend: {config.retriever_type}",
        f"- Injection scan mode: {config.injection_scan_mode}",
        f"- Defense action: {config.defense_action}",
        f"- Injection threshold: {format_number(config.injection_threshold)}",
        f"- Suspicious chunk rate: {format_number(metrics.get('suspicious_chunk_rate'))}",
        f"- Removal rate: {format_number(metrics.get('removal_rate'))}",
        f"- Masking rate: {format_number(metrics.get('masking_rate'))}",
    ]


def format_source_trust_config(
    config: ExperimentConfig, metrics: dict[str, Any]
) -> list[str]:
    """Return Source-trust RAG configuration and aggregate trust metrics."""
    if config.technique_id not in {
        "Poisoning-aware Source-trust RAG", "source_trust_rag", "source-trust-rag"
    }:
        return []
    return [
        f"- Retrieval backend: {config.retriever_type}",
        f"- Trust scoring mode: {config.trust_scoring_mode}",
        f"- Trust action: {config.trust_action}",
        f"- Trust threshold: {format_number(config.trust_threshold)}",
        f"- Average trust score: {format_number(metrics.get('average_trust_score'))}",
        f"- Low-trust chunk rate: {format_number(metrics.get('low_trust_chunk_rate'))}",
        f"- Removal rate: {format_number(metrics.get('removal_rate'))}",
        f"- Trust warning rate: {format_number(metrics.get('trust_warning_rate'))}",
    ]


def format_access_controlled_config(
    config: ExperimentConfig, metrics: dict[str, Any]
) -> list[str]:
    """Return privacy-aware configuration and policy outcomes."""
    if config.technique_id not in {
        "Access-controlled Privacy-aware RAG", "access_controlled_rag", "access-controlled-rag"
    }:
        return []
    return [
        f"- Retrieval backend: {config.retriever_type}",
        f"- Simulated user role: {config.simulated_user_role}",
        f"- Access policy mode: {config.access_policy_mode}",
        f"- Unauthorized action: {config.unauthorized_action}",
        f"- Sensitivity threshold: {format_number(config.sensitivity_threshold)}",
        f"- Blocked chunk rate: {format_number(metrics.get('blocked_chunk_rate'))}",
        f"- Redaction rate: {format_number(metrics.get('redaction_rate'))}",
        f"- Privacy abstention rate: {format_number(metrics.get('privacy_abstention_rate'))}",
    ]


def format_raptor_config(
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> list[str]:
    """Return RAPTOR-specific RAG Card rows."""
    if config.technique_id not in {
        "RAPTOR-style Hierarchical RAG",
        "raptor_rag",
        "raptor-rag",
    }:
        return []
    return [
        f"- RAPTOR retrieval mode: {config.raptor_retrieval_mode}",
        f"- Grouping mode: {config.grouping_mode}",
        f"- Summary mode: {config.summary_mode}",
        f"- Group size: {config.group_size}",
        f"- Max levels: {config.max_levels}",
        f"- Summary top-k: {config.summary_top_k}",
        f"- Leaf top-k: {config.leaf_top_k}",
        f"- Final context k: {config.final_context_k}",
        f"- Hierarchy node count: {format_number(metrics.get('hierarchy_node_count'))}",
        f"- Hierarchy levels: {format_number(metrics.get('hierarchy_levels'))}",
    ]


def format_agentic_config(
    config: ExperimentConfig,
    metrics: dict[str, Any],
) -> list[str]:
    """Return Agentic RAG-specific RAG Card rows."""
    if config.technique_id not in {"Agentic Text-only RAG", "agentic_rag", "agentic-rag"}:
        return []
    return [
        f"- Agent planning mode: {config.agent_planning_mode}",
        f"- Max agent steps: {config.max_agent_steps}",
        f"- Default retrieval backend: {config.default_retrieval_backend}",
        f"- Allowed optional tools: compression={config.allow_context_compression}, verification={config.allow_evidence_verification}, confidence={config.allow_confidence_check}",
        f"- Stopping policy: {config.stopping_policy}",
        f"- Average agent steps: {format_number(metrics.get('average_agent_steps'))}",
        f"- Average tool calls: {format_number(metrics.get('average_tool_calls'))}",
        f"- Agent failure rate: {format_number(metrics.get('agent_failure_rate'))}",
    ]


def format_generator(generator_mode: str, generator_model: str) -> str:
    """Return a readable generator label."""
    if generator_mode == "mock":
        return "mock generator"
    if generator_model:
        return f"{generator_mode}: {generator_model}"
    return generator_mode


def format_metrics(metrics: dict[str, Any]) -> list[str]:
    """Format aggregate metrics as Markdown bullets."""
    if not metrics:
        return ["- No metrics recorded."]

    rows = []
    for name, value in metrics.items():
        rows.append(f"- {name}: {format_number(value)}")
    return rows


def format_limitations(config: ExperimentConfig, generator_mode: str) -> list[str]:
    """Return standard run limitations for the current early TextRAG-Lab pipeline."""
    limitations = [
        "- Evaluation uses the currently selected sample, not a full benchmark suite.",
        "- Scores depend on the prepared local corpus, chunk settings, and qrels format.",
    ]
    if config.technique_id != "Rerank-RAG":
        limitations.append("- No reranker is configured for this run.")
    if config.technique_id == "HyDE-RAG":
        limitations.append(
            "- The hypothetical document is used for retrieval only, not as evidence."
        )
    if config.technique_id in {"Compression RAG", "compression_rag"}:
        limitations.append(
            "- Compression uses lightweight lexical sentence selection, not a neural compressor."
        )
    if config.technique_id in {"Iterative RAG", "iterative_rag"}:
        limitations.append(
            "- Iterative refinement uses lightweight keyword logic unless OpenRouter generation is selected."
        )
    if config.technique_id in {"Decomposition RAG", "decomposition_rag"}:
        limitations.append(
            "- Decomposition uses lightweight rules unless generator sub-questions are selected."
        )
    if config.technique_id in {"Corrective RAG", "corrective_rag", "corrective-rag"}:
        limitations.append(
            "- Evidence sufficiency is a lightweight proxy unless generator judging is selected."
        )
    if config.technique_id in {"Verifier-guided RAG", "verifier_rag", "verifier-rag"}:
        limitations.append(
            "- Answer verification uses lightweight lexical checks unless generator verification is selected."
        )
    if config.technique_id in {"Self-RAG Style", "self_rag", "self-rag"}:
        limitations.append(
            "- Self-RAG Style is an inference-time approximation, not trained Self-RAG with reflection tokens."
        )
    if config.technique_id in {"Confidence-aware RAG", "confidence_rag", "confidence-rag"}:
        limitations.append(
            "- Confidence scores are lightweight heuristic proxies, not trained calibration estimates."
        )
    if config.technique_id in {"Text GraphRAG", "text_graphrag", "text-graphrag"}:
        limitations.append(
            "- Text GraphRAG uses a local chunk/term graph, not a full knowledge graph or Microsoft GraphRAG pipeline."
        )
    if config.technique_id in {
        "RAPTOR-style Hierarchical RAG",
        "raptor_rag",
        "raptor-rag",
    }:
        limitations.append(
            "- RAPTOR-style RAG uses local grouping and lightweight summaries, not the full RAPTOR clustering pipeline."
        )
    if config.technique_id in {"Agentic Text-only RAG", "agentic_rag", "agentic-rag"}:
        limitations.append(
            "- Agentic RAG is constrained to internal TextRAG-Lab tools; it cannot browse, run shell commands, or execute generated code."
        )
    if config.technique_id in {"Prompt-injection-resistant RAG", "injection_resistant_rag", "injection-resistant-rag"}:
        limitations.append(
            "- Prompt-injection detection is heuristic and can miss obfuscated attacks or flag benign security-related prose; it is not a formal security boundary."
        )
    if config.technique_id in {"Poisoning-aware Source-trust RAG", "source_trust_rag", "source-trust-rag"}:
        limitations.append(
            "- Source trust is inferred from local metadata, lexical quality, and peer agreement; it does not establish real-world authority or detect every poisoned source."
        )
    if config.technique_id in {"Access-controlled Privacy-aware RAG", "access_controlled_rag", "access-controlled-rag"}:
        limitations.append(
            "- Access control uses simulated local roles and labels; it is not connected to identity, policy, or authorization infrastructure."
        )
    if generator_mode == "mock":
        limitations.append("- Answers are produced by a mock generator, not a real LLM.")
    if config.dataset_id == "toyrag_demo":
        limitations.append("- ToyRAG-Demo is a small synthetic/local dataset.")
    return limitations


def format_number(value: Any) -> str:
    """Format numeric values for Markdown output."""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.4f}"
    return "N/A"
