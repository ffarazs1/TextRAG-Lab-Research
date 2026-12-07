"""Experiment configuration models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from textrag_lab.core.manifest import DEFAULT_RANDOM_SEED, PROMPT_TEMPLATE_VERSION
from textrag_lab.datasets.status import canonical_dataset_id
from textrag_lab.generation.providers import canonical_provider_id, sanitize_base_url


@dataclass
class ExperimentConfig:
    """Serializable configuration for one TextRAG-Lab run."""

    dataset_id: str
    technique_id: str
    benchmark_id: str
    chunk_size: int
    overlap: int
    top_k: int
    generator_model: str
    sample_size: int
    temperature: float
    max_tokens: int
    dataset_mode: str = "mini"
    random_seed: int = DEFAULT_RANDOM_SEED
    prompt_template_version: str = PROMPT_TEMPLATE_VERSION
    candidate_count: int = 20
    hypothetical_max_tokens: int = 256
    compression_mode: str = "extractive_sentence"
    max_context_tokens: int = 160
    compression_ratio: float = 0.5
    max_iterations: int = 2
    top_k_per_iteration: int = 5
    query_refinement_mode: str = "keyword_refine"
    evidence_merge_mode: str = "deduplicate"
    final_top_k: int = 5
    decomposition_mode: str = "rule_based"
    max_subquestions: int = 3
    top_k_per_subquestion: int = 3
    evidence_check_mode: str = "lexical_overlap"
    correction_mode: str = "rewrite_query"
    max_correction_rounds: int = 1
    sufficiency_threshold: float = 0.20
    top_k_initial: int = 5
    top_k_corrected: int = 5
    verifier_mode: str = "lexical_overlap"
    verification_threshold: float = 0.25
    max_revision_rounds: int = 1
    verification_failure_action: str = "revise_answer"
    retrieval_decision_mode: str = "always_retrieve"
    critique_mode: str = "lexical_overlap"
    revision_mode: str = "revise_once"
    support_threshold: float = 0.25
    confidence_mode: str = "combined"
    abstention_policy: str = "abstain_below_threshold"
    confidence_threshold: float = 0.35
    warning_threshold: float = 0.50
    include_confidence_in_answer: bool = False
    injection_scan_mode: str = "rule_based"
    defense_action: str = "remove_suspicious_chunks"
    injection_threshold: float = 0.35
    include_security_report: bool = True
    trust_scoring_mode: str = "combined"
    trust_action: str = "downrank_low_trust"
    trust_threshold: float = 0.40
    include_trust_report: bool = True
    simulated_user_role: str = "public"
    access_policy_mode: str = "combined"
    unauthorized_action: str = "remove_unauthorized_chunks"
    sensitivity_threshold: float = 0.50
    include_privacy_report: bool = True
    seed_retrieval_backend: str = "bm25"
    seed_top_k: int = 5
    graph_expansion_depth: int = 1
    max_graph_neighbors: int = 5
    graph_node_mode: str = "combined"
    graph_scoring_mode: str = "combined"
    final_context_k: int = 8
    max_terms_per_chunk: int = 20
    max_chunk_edges: int = 10
    raptor_retrieval_mode: str = "combined"
    grouping_mode: str = "sequential_grouping"
    summary_mode: str = "extractive"
    group_size: int = 5
    max_levels: int = 2
    summary_top_k: int = 3
    leaf_top_k: int = 5
    agent_planning_mode: str = "rule_based_plan"
    max_agent_steps: int = 3
    default_retrieval_backend: str = "bm25"
    allow_query_rewrite: bool = True
    allow_context_compression: bool = False
    allow_evidence_verification: bool = False
    allow_confidence_check: bool = False
    stopping_policy: str = "stop_after_max_steps"
    top_k_per_step: int = 5
    retriever_type: str = "bm25"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker: str = "none"
    generator_mode: str = "mock"
    generator_base_url: str | None = None
    generator_api_style: str | None = None
    benchmark_ids: list[str] | None = None
    bm25_weight: float = 0.5
    dense_weight: float = 0.5
    plugin_name: str | None = None
    plugin_version: str | None = None
    plugin_path: str | None = None
    simulation_batch_id: str | None = None
    simulation_batch_name: str | None = None
    simulation_name: str | None = None
    deduplicate_evaluation_queries: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary suitable for YAML serialization."""
        data = asdict(self)
        data["dataset_id"] = canonical_dataset_id(str(data["dataset_id"]))
        data["generator_mode"] = canonical_provider_id(data["generator_mode"])
        if data.get("generator_base_url"):
            data["generator_base_url"] = sanitize_base_url(str(data["generator_base_url"]))
        if self.benchmark_ids is None:
            data["benchmark_ids"] = [self.benchmark_id]
        return data
