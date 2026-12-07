"""Clean experiment runner orchestration."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Callable

import yaml

from textrag_lab.content_equivalence import CONTENT_EQUIVALENCE_POLICY
from textrag_lab.core.checkpoint import (
    ExperimentPaused,
    ExperimentStopped,
    checkpoint_metadata,
    commit_completed_query,
    load_run_checkpoint,
    mark_run_status,
    prepare_resume_checkpoint,
    validate_resume_compatibility,
)
from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.manifest import (
    create_run_manifest,
    seed_everything,
    utc_now,
    write_run_manifest,
)
from textrag_lab.core.readiness import check_experiment_readiness
from textrag_lab.datasets.status import (
    canonical_dataset_id,
    get_profile_status,
    load_dataset_status,
    processed_paths_for_mode,
)
from textrag_lab.evaluation.evaluator import (
    load_document_content_ids,
    load_queries,
    load_qrels,
    run_evaluation,
    select_evaluation_queries,
)
from textrag_lab.fingerprints import file_fingerprint
from textrag_lab.generation.providers import canonical_provider_id
from textrag_lab.reporting.rag_card import generate_rag_card


ProgressCallback = Callable[[int, int], None]
ControlCallback = Callable[[], str]


def create_run_dir(runs_dir: Path) -> Path:
    """Create a standard run directory."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for suffix in range(1000):
        run_name = f"run_{timestamp}" if suffix == 0 else f"run_{timestamp}_{suffix:03d}"
        run_dir = runs_dir / run_name
        if not run_dir.exists():
            run_dir.mkdir()
            return run_dir

    raise FileExistsError("Could not create a unique run directory.")


def save_config(run_dir: Path, config: ExperimentConfig) -> Path:
    """Save experiment config.yaml in a run folder."""
    config_path = run_dir / "config.yaml"
    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config.to_dict(), file, sort_keys=False)
    return config_path


def run_experiment(
    project_root: Path,
    config: ExperimentConfig,
    generator_mode: str,
    api_key: str | None = None,
    progress_callback: ProgressCallback | None = None,
    control_callback: ControlCallback | None = None,
    run_dir: Path | None = None,
    resume_checkpoint: dict[str, object] | None = None,
    ordered_query_ids: list[str] | None = None,
) -> dict[str, object]:
    """Run an experiment and save all outputs in one run folder."""
    started_at = utc_now()
    seed_state = seed_everything(int(config.random_seed))
    config.dataset_id = canonical_dataset_id(config.dataset_id)
    config.generator_mode = canonical_provider_id(config.generator_mode or generator_mode)
    generator_mode = config.generator_mode
    # Freeze the endpoint actually used by the factory, including environment
    # defaults. Otherwise the same saved config could contact a different host.
    if generator_mode == "ollama" and not config.generator_base_url and not resume_checkpoint:
        from textrag_lab.generation.openrouter_generator import load_env_file
        from textrag_lab.generation.ollama_generator import DEFAULT_OLLAMA_URL
        from textrag_lab.generation.providers import sanitize_base_url
        load_env_file()
        config.generator_base_url = sanitize_base_url(os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL))
    readiness = check_experiment_readiness(project_root, config, api_key=api_key)
    if not readiness["ready"]:
        raise ValueError(format_readiness_error(readiness))

    paths = readiness["paths"]
    chunk_path = paths["chunk"]
    index_path = paths["bm25"]
    dense_paths = {
        "index": paths["faiss_index"],
        "metadata": paths["faiss_metadata"],
    }
    dataset_paths = {
        "corpus": paths["corpus"],
        "queries": paths["queries"],
        "qrels": paths["qrels"],
    }
    dataset_snapshot = dataset_artifact_snapshot(
        project_root,
        config.dataset_id,
        config.dataset_mode,
        dataset_paths,
    )

    run_dir = run_dir or create_run_dir(project_root / "runs")
    save_config(run_dir, config)
    technique_config = {
        "dataset_id": config.dataset_id,
        "dataset_mode": config.dataset_mode,
        "corpus_path": dataset_paths["corpus"],
        "queries_path": dataset_paths["queries"],
        "qrels_path": dataset_paths["qrels"],
        "random_seed": config.random_seed,
        "prompt_template_version": config.prompt_template_version,
        "generator": generator_mode,
        "model": config.generator_model,
        "api_key": api_key,
        "generator_base_url": config.generator_base_url,
        "generator_api_style": config.generator_api_style,
        "index_path": index_path,
        "dense_index_path": dense_paths["index"],
        "dense_metadata_path": dense_paths["metadata"],
        "graph_path": paths["graph"],
        "raptor_hierarchy_path": paths["raptor_hierarchy"],
        "chunk_size": config.chunk_size,
        "overlap": config.overlap,
        "top_k": config.top_k,
        "candidate_count": config.candidate_count,
        "hypothetical_max_tokens": config.hypothetical_max_tokens,
        "compression_mode": config.compression_mode,
        "max_context_tokens": config.max_context_tokens,
        "compression_ratio": config.compression_ratio,
        "max_iterations": config.max_iterations,
        "top_k_per_iteration": config.top_k_per_iteration,
        "query_refinement_mode": config.query_refinement_mode,
        "evidence_merge_mode": config.evidence_merge_mode,
        "final_top_k": config.final_top_k,
        "decomposition_mode": config.decomposition_mode,
        "max_subquestions": config.max_subquestions,
        "top_k_per_subquestion": config.top_k_per_subquestion,
        "evidence_check_mode": config.evidence_check_mode,
        "correction_mode": config.correction_mode,
        "max_correction_rounds": config.max_correction_rounds,
        "sufficiency_threshold": config.sufficiency_threshold,
        "top_k_initial": config.top_k_initial,
        "top_k_corrected": config.top_k_corrected,
        "verifier_mode": config.verifier_mode,
        "verification_threshold": config.verification_threshold,
        "max_revision_rounds": config.max_revision_rounds,
        "verification_failure_action": config.verification_failure_action,
        "retrieval_backend": config.retriever_type,
        "retrieval_decision_mode": config.retrieval_decision_mode,
        "critique_mode": config.critique_mode,
        "revision_mode": config.revision_mode,
        "support_threshold": config.support_threshold,
        "confidence_mode": config.confidence_mode,
        "abstention_policy": config.abstention_policy,
        "confidence_threshold": config.confidence_threshold,
        "warning_threshold": config.warning_threshold,
        "include_confidence_in_answer": config.include_confidence_in_answer,
        "injection_scan_mode": config.injection_scan_mode,
        "defense_action": config.defense_action,
        "injection_threshold": config.injection_threshold,
        "include_security_report": config.include_security_report,
        "trust_scoring_mode": config.trust_scoring_mode,
        "trust_action": config.trust_action,
        "trust_threshold": config.trust_threshold,
        "include_trust_report": config.include_trust_report,
        "simulated_user_role": config.simulated_user_role,
        "access_policy_mode": config.access_policy_mode,
        "unauthorized_action": config.unauthorized_action,
        "sensitivity_threshold": config.sensitivity_threshold,
        "include_privacy_report": config.include_privacy_report,
        "seed_retrieval_backend": config.seed_retrieval_backend,
        "seed_top_k": config.seed_top_k,
        "graph_expansion_depth": config.graph_expansion_depth,
        "max_graph_neighbors": config.max_graph_neighbors,
        "graph_node_mode": config.graph_node_mode,
        "graph_scoring_mode": config.graph_scoring_mode,
        "final_context_k": config.final_context_k,
        "max_terms_per_chunk": config.max_terms_per_chunk,
        "max_chunk_edges": config.max_chunk_edges,
        "raptor_retrieval_mode": config.raptor_retrieval_mode,
        "grouping_mode": config.grouping_mode,
        "summary_mode": config.summary_mode,
        "group_size": config.group_size,
        "max_levels": config.max_levels,
        "summary_top_k": config.summary_top_k,
        "leaf_top_k": config.leaf_top_k,
        "agent_planning_mode": config.agent_planning_mode,
        "max_agent_steps": config.max_agent_steps,
        "default_retrieval_backend": config.default_retrieval_backend,
        "allow_query_rewrite": config.allow_query_rewrite,
        "allow_context_compression": config.allow_context_compression,
        "allow_evidence_verification": config.allow_evidence_verification,
        "allow_confidence_check": config.allow_confidence_check,
        "stopping_policy": config.stopping_policy,
        "top_k_per_step": config.top_k_per_step,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "retriever_type": config.retriever_type,
        "embedding_model": config.embedding_model,
        "reranker": config.reranker,
        "bm25_weight": config.bm25_weight,
        "dense_weight": config.dense_weight,
        "plugin_name": config.plugin_name,
        "plugin_version": config.plugin_version,
        "plugin_path": config.plugin_path,
        "deduplicate_evaluation_queries": config.deduplicate_evaluation_queries,
        "content_equivalence_policy": CONTENT_EQUIVALENCE_POLICY,
    }

    selected_query_ids = ordered_query_ids if ordered_query_ids is not None else persisted_or_selected_query_ids(
        dataset_paths=dataset_paths,
        config=config,
        checkpoint=resume_checkpoint,
    )
    started_for_checkpoint = str((resume_checkpoint or {}).get("started_at") or started_at)
    if resume_checkpoint:
        validate_resume_compatibility(project_root, resume_checkpoint, paths, config)
        checkpoint = prepare_resume_checkpoint(run_dir)
    else:
        checkpoint = checkpoint_metadata(
            project_root=project_root,
            run_dir=run_dir,
            config=config,
            dataset_snapshot=dataset_snapshot,
            readiness_paths=paths,
            selected_query_ids=selected_query_ids,
            started_at=started_for_checkpoint,
        )
        from textrag_lab.core.checkpoint import write_run_checkpoint

        write_run_checkpoint(run_dir, checkpoint)

    def commit_query(query_id: str, done: int, total: int) -> None:
        commit_completed_query(run_dir, query_id, total)

    try:
        evaluation = run_evaluation(
            technique_name=config.technique_id,
            dataset_id=config.dataset_id,
            queries_path=dataset_paths["queries"],
            qrels_path=dataset_paths["qrels"],
            runs_dir=project_root / "runs",
            technique_config=technique_config,
            num_questions=config.sample_size,
            top_k=config.top_k,
            output_dir=run_dir,
            progress_callback=progress_callback,
            benchmark_ids=config.benchmark_ids or [config.benchmark_id],
            selected_query_ids=selected_query_ids,
            commit_callback=commit_query,
            control_callback=control_callback,
        )
    except ExperimentPaused:
        mark_run_status(run_dir, "paused")
        update_metrics_status(run_dir, "paused")
        raise
    except ExperimentStopped:
        mark_run_status(run_dir, "stopped")
        update_metrics_status(run_dir, "stopped")
        raise
    except Exception as exc:
        mark_run_status(run_dir, "failed", error={"type": type(exc).__name__, "message": str(exc)})
        update_metrics_status(run_dir, "failed")
        raise
    evaluation["metrics"].update(dataset_snapshot)
    evaluation["metrics"]["random_seed"] = int(config.random_seed)
    evaluation["metrics"]["prompt_template_version"] = config.prompt_template_version
    evaluation["metrics"]["content_equivalence_policy"] = CONTENT_EQUIVALENCE_POLICY
    evaluation["metrics"]["deduplicate_evaluation_queries"] = bool(config.deduplicate_evaluation_queries)
    write_metrics(run_dir / "metrics.json", evaluation["metrics"])
    evaluation["config_path"] = run_dir / "config.yaml"
    evaluation["rag_card_path"] = generate_rag_card(
        run_dir=run_dir,
        config=config,
        metrics_payload=evaluation["metrics"],
        generator_mode=generator_mode,
    )
    ended_at = utc_now()
    final_checkpoint = mark_run_status(run_dir, "completed")
    update_metrics_status(run_dir, "completed")
    manifest = create_run_manifest(
        project_root=project_root,
        run_dir=run_dir,
        config=config,
        generator_mode=generator_mode,
        dataset_paths=dataset_paths,
        readiness_paths=paths,
        dataset_snapshot=dataset_snapshot,
        seed_state=seed_state,
        started_at=started_at,
        ended_at=ended_at,
        query_selection=evaluation["metrics"].get("query_selection", {}),
        resume_metadata=final_checkpoint,
    )
    write_run_manifest(run_dir / "run_manifest.json", manifest)
    evaluation["manifest_path"] = run_dir / "run_manifest.json"
    evaluation["manifest"] = manifest
    return evaluation


def resume_experiment(
    project_root: Path,
    run_dir: Path,
    api_key: str | None = None,
    progress_callback: ProgressCallback | None = None,
    control_callback: ControlCallback | None = None,
) -> dict[str, object]:
    """Resume an existing checkpointed run in the same run directory."""
    checkpoint = load_run_checkpoint(run_dir)
    if not checkpoint:
        raise ValueError(f"No checkpoint found for {run_dir}.")
    if str(checkpoint.get("run_status")) in {"completed", "stopped"}:
        raise ValueError(f"Run {run_dir.name} is {checkpoint.get('run_status')} and is not resumable.")
    config = ExperimentConfig(**{key: value for key, value in dict(checkpoint.get("config") or {}).items() if key in ExperimentConfig.__dataclass_fields__})
    return run_experiment(
        project_root=project_root,
        config=config,
        generator_mode=config.generator_mode,
        api_key=api_key,
        progress_callback=progress_callback,
        control_callback=control_callback,
        run_dir=run_dir,
        resume_checkpoint=checkpoint,
    )


def persisted_or_selected_query_ids(
    *,
    dataset_paths: dict[str, Path],
    config: ExperimentConfig,
    checkpoint: dict[str, object] | None,
) -> list[str]:
    """Return exact persisted query IDs or select them once for a new run."""
    if checkpoint:
        query_ids = [str(query_id) for query_id in checkpoint.get("ordered_selected_query_ids", [])]
        if query_ids:
            return query_ids
        raise ValueError("Legacy incomplete run does not contain persisted query IDs and cannot be resumed safely.")
    queries = load_queries(dataset_paths["queries"])
    qrels = load_qrels(dataset_paths["qrels"])
    doc_content_ids = load_document_content_ids(dataset_paths["corpus"])
    selected, _selection = select_evaluation_queries(
        queries,
        int(config.sample_size),
        qrels,
        doc_content_ids,
        deduplicate=bool(config.deduplicate_evaluation_queries),
    )
    return [str(query.get("id") or query.get("query_id") or "") for query in selected]


def update_metrics_status(run_dir: Path, status: str) -> None:
    """Update partial metrics status without disturbing metric payloads."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(payload, dict):
        return
    payload["run_status"] = status
    write_metrics(metrics_path, payload)


def dataset_artifact_snapshot(project_root: Path, dataset_id: str, mode: str, paths: dict[str, Path]) -> dict[str, object]:
    """Return immutable dataset metadata saved with one run."""
    validity = {}
    try:
        status = load_dataset_status(project_root / "datasets", dataset_id)
        validity = get_profile_status(status, mode).get("dataset_validity") or {}
    except Exception:
        validity = {}
    return {
        "dataset_mode": mode,
        "prepared_corpus_path": str(paths["corpus"]),
        "prepared_queries_path": str(paths["queries"]),
        "prepared_qrels_path": str(paths["qrels"]),
        "corpus_fingerprint": file_fingerprint(paths["corpus"]) if paths["corpus"].exists() else "",
        "queries_fingerprint": file_fingerprint(paths["queries"]) if paths["queries"].exists() else "",
        "qrels_fingerprint": file_fingerprint(paths["qrels"]) if paths["qrels"].exists() else "",
        "prepared_corpus_rows": count_jsonl(paths["corpus"]),
        "prepared_query_rows": count_jsonl(paths["queries"]),
        "prepared_qrels_rows": count_qrels(paths["qrels"]),
        "dataset_validity": validity,
        "evaluation_split": validity.get("evaluation_split", ""),
        "corpus_type": validity.get("corpus_type", ""),
        "source_dataset": validity.get("source_dataset", ""),
        "source_revision": validity.get("source_revision", ""),
        "sampling_method": validity.get("sampling_method", ""),
        "random_seed": validity.get("random_seed", ""),
        "leakage_status": validity.get("leakage_status", ""),
        "publication_valid": validity.get("publication_valid", ""),
    }


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def count_qrels(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as file:
        return max(0, sum(1 for line in file if line.strip()) - 1)


def write_metrics(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def format_readiness_error(readiness: dict[str, object]) -> str:
    """Return a compact error from missing readiness checks."""
    checks = readiness.get("checks", [])
    missing = [
        f"{check['name']}: {check['message']} Suggested action: {check['suggested_action']}"
        for check in checks
        if isinstance(check, dict) and check.get("status") == "missing"
    ]
    if not missing:
        return "Experiment configuration is not ready."
    return "Experiment configuration is not ready. " + " ".join(missing)


def get_dataset_paths(project_root: Path, dataset_id: str, mode: str | None = None) -> dict[str, Path]:
    """Return standard processed dataset paths for a dataset id/profile."""
    dataset_id = canonical_dataset_id(dataset_id)
    return processed_paths_for_mode(project_root / "datasets", dataset_id, mode or "mini")
