"""Strict manifest replay using the production runner, without asset preparation.

Reports distinguish a rejected/unavailable replay from a completed execution
whose outputs disagree. Historical schema 1 manifests remain readable.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.manifest import execution_identity, query_ids_fingerprint, utc_now
from textrag_lab.core.readiness import check_experiment_readiness
from textrag_lab.core.runner import run_experiment
from textrag_lab.core.registry import default_registry_dir
from textrag_lab.evaluation.evaluator import load_queries, queries_by_id
from textrag_lab.fingerprints import file_fingerprint

OUTPUTS = ("predictions.jsonl", "retrieved_contexts.jsonl", "per_query_metrics.jsonl", "metrics.json")
ARTIFACT_KEYS = {"chunks": "chunk", "bm25_index": "bm25", "faiss_index": "faiss_index",
                 "faiss_metadata": "faiss_metadata", "text_graph": "graph", "raptor_hierarchy": "raptor_hierarchy"}
TIMING_KEYS = {"latency_seconds", "average_latency_seconds", "total_latency_seconds", "latency"}
# Simulation labels describe provenance rather than inference, but all saved
# fields are restored, including these labels.
REQUIRED_CONFIG = set(ExperimentConfig.__dataclass_fields__) - {
    "simulation_batch_id", "simulation_batch_name", "simulation_name", "plugin_name", "plugin_version", "plugin_path"}


class ReplayValidationError(ValueError):
    """Manifest or saved artifacts cannot support a safe replay."""


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ReplayValidationError(f"Expected JSON mapping: {path}")
    return value


def restore_config(manifest: dict[str, Any]) -> ExperimentConfig:
    """Reject missing settings rather than filling comparison-critical defaults."""
    if manifest.get("schema_version") not in (1, 2):
        raise ReplayValidationError("Unsupported manifest schema_version")
    data = manifest.get("config")
    if not isinstance(data, dict):
        raise ReplayValidationError("Missing config")
    missing = REQUIRED_CONFIG - data.keys()
    unknown = data.keys() - ExperimentConfig.__dataclass_fields__.keys()
    if missing or unknown:
        raise ReplayValidationError(f"Configuration fields missing={sorted(missing)}, unknown={sorted(unknown)}")
    config = ExperimentConfig(**data)
    for field in ("chunk_size", "top_k", "sample_size", "max_tokens", "candidate_count"):
        value = getattr(config, field)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ReplayValidationError(f"Invalid positive integer setting: {field}")
    if not isinstance(config.overlap, int) or not 0 <= config.overlap < config.chunk_size:
        raise ReplayValidationError("Invalid chunk overlap")
    if not isinstance(config.temperature, (int, float)) or not math.isfinite(config.temperature) or config.temperature < 0:
        raise ReplayValidationError("Invalid generation temperature")
    if config.generator_mode == "ollama" and not config.generator_base_url:
        raise ReplayValidationError("Saved Ollama endpoint is unresolved; an explicit provenance supplement is required")
    checks = {"generator": {"provider": config.generator_mode, "model": config.generator_model,
                              "temperature": config.temperature, "max_tokens": config.max_tokens,
                              "base_url": config.generator_base_url or "", "api_style": config.generator_api_style or ""},
              "embedding": {"model": config.embedding_model}, "reranker": {"model": config.reranker},
              "prompt": {"template_version": config.prompt_template_version},
              "dataset": {"dataset_id": config.dataset_id, "dataset_mode": config.dataset_mode}}
    for section, fields in checks.items():
        for field, expected in fields.items():
            if manifest.get("schema_version") == 1 and field not in manifest.get(section, {}):
                # Schema 1 did not duplicate every setting into the summary
                # sections. The saved full config is authoritative for these
                # redundant fields; an absent summary is not a contradiction.
                continue
            if manifest.get(section, {}).get(field) != expected:
                raise ReplayValidationError(f"Inconsistent {section}.{field}")
    if manifest.get("random_seed") != config.random_seed:
        raise ReplayValidationError("Inconsistent random_seed")
    return config


def validate_manifest(project_root: Path, manifest: dict[str, Any], original_dir: Path,
                      api_key: str | None = None) -> tuple[ExperimentConfig, list[str], dict[str, Any]]:
    config = restore_config(manifest)
    if manifest.get("schema_version") == 2 and (not manifest.get("execution", {}).get("source_sha256") or not manifest.get("registries")):
        raise ReplayValidationError("Schema 2 requires executable source and registry fingerprints")
    if manifest.get("schema_version") == 2:
        if not manifest.get("dependencies") or not all(manifest.get("runtime", {}).get(k) for k in ("python_version", "platform")):
            raise ReplayValidationError("Schema 2 requires runtime and dependency metadata")
        if manifest["execution"] != execution_identity():
            raise ReplayValidationError("Executable source fingerprint or source/protocol metadata differs")
    if not manifest.get("run_id"):
        raise ReplayValidationError("Missing original run_id")
    if config.plugin_path:
        raise ReplayValidationError("Plugin source identity is not pinned; automatic replay is unavailable")
    selection = manifest.get("query_selection", {})
    ids = selection.get("query_ids")
    if not isinstance(ids, list) or not ids or any(not isinstance(q, str) or not q for q in ids):
        raise ReplayValidationError("Missing ordered query IDs")
    if len(set(ids)) != len(ids) or len(ids) != selection.get("selected_query_count"):
        raise ReplayValidationError("Duplicate query IDs or inconsistent selected_query_count")
    if query_ids_fingerprint(ids) != selection.get("query_ids_fingerprint"):
        raise ReplayValidationError("Ordered query fingerprint mismatch")
    if selection.get("requested_num_questions") != config.sample_size or len(ids) > config.sample_size:
        raise ReplayValidationError("Query count does not match saved configuration")
    readiness = check_experiment_readiness(project_root, config, api_key=api_key)
    paths = readiness["paths"]
    verified: dict[str, str] = {}
    for key in ("corpus", "queries", "qrels"):
        expected = manifest.get("dataset", {}).get(key + "_fingerprint")
        verify_file(paths[key], expected, key)
        verified[key] = expected
    queries_by_id(load_queries(paths["queries"]), ids)
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or set(ARTIFACT_KEYS) - artifacts.keys():
        raise ReplayValidationError("Missing retrieval artifact metadata")
    for name, key in ARTIFACT_KEYS.items():
        entry = artifacts[name]
        if entry.get("exists"):
            verify_file(paths[key], entry.get("fingerprint"), name)
            verified[name] = entry["fingerprint"]
        elif paths[key].exists():
            raise ReplayValidationError(f"Unrecorded artifact now exists: {name}")
    if artifacts["faiss_metadata"].get("exists"):
        if read_json(paths["faiss_metadata"]).get("model_name") != config.embedding_model:
            raise ReplayValidationError("Dense metadata embedding model differs from saved configuration")
    # Check required assets too: a manifest cannot omit the identity of an
    # asset that readiness would subsequently allow the runner to use.
    requirements = readiness["requirements"]
    for requirement, name in (("chunks", "chunks"), ("bm25_index", "bm25_index"), ("faiss_index", "faiss_index")):
        if requirements.get(requirement) and not artifacts[name].get("exists"):
            raise ReplayValidationError(f"Missing required artifact identity: {name}")
    for name in OUTPUTS:
        path = original_dir / name
        legacy_embedded = manifest.get("schema_version") == 1 and name == "per_query_metrics.jsonl" and not path.is_file()
        if not path.is_file() and not legacy_embedded:
            raise ReplayValidationError(f"Original output unavailable: {path}")
        if manifest.get("schema_version") == 2:
            verify_file(path, manifest.get("outputs", {}).get(name, {}).get("fingerprint"), name)
        if name.endswith(".jsonl") and [row["query_id"] for row in load_rows(path)] != ids:
            raise ReplayValidationError(f"Original output query order/count mismatch: {name}")
    warnings = []
    if manifest.get("schema_version") == 1:
        missing_summaries = [name for name in ("temperature", "max_tokens", "api_style") if name not in manifest.get("generator", {})]
        if missing_summaries:
            warnings.append("Legacy redundant generator summaries absent; restored from saved config: " + ", ".join(missing_summaries))
    if manifest.get("execution"):
        if manifest["execution"].get("source_sha256") != execution_identity()["source_sha256"]:
            raise ReplayValidationError("Executable source fingerprint differs; use the original release/source")
        for name, digest in manifest.get("registries", {}).items():
            if name not in {p.name for p in default_registry_dir().glob("*.yaml")}:
                raise ReplayValidationError(f"Unknown registry: {name}")
            verify_file(default_registry_dir() / name, digest, name)
        if manifest.get("schema_version") == 2 and set(manifest["registries"]) != {p.name for p in default_registry_dir().glob("*.yaml")}:
            raise ReplayValidationError("Incomplete registry identity")
    else:
        warnings.append("Historical manifest has no executable/prompt source fingerprint or output checksums")
        if not (original_dir / "per_query_metrics.jsonl").is_file():
            warnings.append("Legacy per-query metrics read from existing metrics.json per_query records; no original sidecar byte comparison")
    if config.generator_mode != "mock":
        warnings.append("Model weights/provider revision are not pinned by this manifest; identity is a model label only")
    if config.generator_mode == "ollama" and manifest.get("generator", {}).get("digest"):
        from textrag_lab.generation.ollama_generator import verify_ollama_model_digest
        verify_ollama_model_digest(config.generator_base_url, config.generator_model, manifest["generator"]["digest"])
        warnings = [w for w in warnings if not w.startswith("Model weights/provider revision")]
        warnings.append("Recorded serving model digest verified; this does not guarantee deterministic inference")
    from textrag_lab.core.manifest import dependency_versions, runtime_state
    current_dependencies = dependency_versions()
    environment_differences = {name: {"original": version, "current": current_dependencies.get(name)}
                              for name, version in manifest.get("dependencies", {}).items() if version != current_dependencies.get(name)}
    if environment_differences:
        warnings.append("Dependency versions differ; deterministic equivalence is contingent on these changes")
    if not readiness["ready"]:
        missing = [f"{c['name']}: {c['message']}" for c in readiness["checks"] if c["status"] == "missing"]
        raise ReplayValidationError("Assets/provider unavailable: " + "; ".join(missing))
    return config, ids, {"verified_fingerprints": verified, "warnings": warnings,
                        "dependency_differences": environment_differences, "current_runtime": runtime_state(),
                        "original_runtime": manifest.get("runtime", {})}


def verify_file(path: Path, expected: str, label: str) -> None:
    if not expected:
        raise ReplayValidationError(f"Missing fingerprint: {label}")
    if not path.is_file():
        raise ReplayValidationError(f"Artifact unavailable: {label}: {path}")
    if file_fingerprint(path) != expected:
        raise ReplayValidationError(f"Artifact fingerprint mismatch: {label}: {path}")


def stable_metrics(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: stable_metrics(v) for k, v in value.items() if k not in TIMING_KEYS}
    if isinstance(value, list):
        return [stable_metrics(v) for v in value]
    return value


def equivalent(left: Any, right: Any, tolerance: float) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equivalent(left[k], right[k], tolerance) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equivalent(a, b, tolerance) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isfinite(left) and math.isfinite(right) and math.isclose(left, right, abs_tol=tolerance, rel_tol=0)
    return left == right


def load_rows(path: Path) -> list[dict[str, Any]]:
    if path.name == "per_query_metrics.jsonl" and not path.exists():
        rows = read_json(path.parent / "metrics.json").get("per_query")
        if not isinstance(rows, list) or not rows:
            raise ReplayValidationError(f"Legacy embedded per-query metrics unavailable: {path.parent}")
    else:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = [r["query_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ReplayValidationError(f"Duplicate output query IDs: {path}")
    return rows


def compare_runs(original: Path, replay: Path, ids: list[str], *, tolerance: float = 1e-12) -> dict[str, Any]:
    """Compare semantic results independently from raw byte equality and timing."""
    rows = {name: (load_rows(original / name), load_rows(replay / name)) for name in OUTPUTS[:3]}
    order = all([r["query_id"] for r in side] == ids for pair in rows.values() for side in pair)
    predictions = rows["predictions.jsonl"]
    prediction_fields = ("query_id", "question", "reference_answer", "answer", "raw_answer", "citations", "parsed_mcq_answer", "choices", "correct_answer")
    normalized = [[{k: row.get(k) for k in prediction_fields} for row in side] for side in predictions]
    agreed = sum(a == b for a, b in zip(*normalized))
    contexts = rows["retrieved_contexts.jsonl"]
    rankings = [[[doc.get("chunk_id") or doc.get("id") for doc in row["retrieved_docs"]] for row in side] for side in contexts]
    metrics = rows["per_query_metrics.jsonl"]
    payloads = [read_json(folder / "metrics.json") for folder in (original, replay)]
    original_metrics, replay_metrics = [p["metrics"] for p in payloads]
    persisted_consistent = all(
        p.get("num_questions") == len(ids)
        and [row.get("query_id") for row in p.get("per_query", [])] == ids
        and equivalent(stable_metrics(p.get("per_query")), stable_metrics(sidecar), tolerance)
        for p, sidecar in zip(payloads, metrics)
    )
    keys = original_metrics.keys() | replay_metrics.keys()
    deltas = {k: replay_metrics[k] - original_metrics[k] for k in keys
              if k not in TIMING_KEYS and isinstance(original_metrics.get(k), (int, float)) and isinstance(replay_metrics.get(k), (int, float))}
    # Use the existing paired compatibility and inference implementation.
    from textrag_lab.core.results import discover_runs
    from textrag_lab.reporting.paper_export import statistical_summary
    runs = [r for folder in (original, replay) for r in discover_runs(folder.parent) if Path(r["run_dir"]) == folder]
    stats = statistical_summary(runs, [original.name, replay.name], "token_f1")
    checks = {"ordered_query_ids_equal": order, "query_set_equal": all(set(r["query_id"] for r in side) == set(ids) for pair in rows.values() for side in pair),
              "persisted_metric_records_consistent": persisted_consistent,
              "retrieval_rankings_equal": rankings[0] == rankings[1],
              "retrieval_evidence_equal": equivalent(contexts[0], contexts[1], tolerance),
              "per_query_outputs_equal": normalized[0] == normalized[1],
              "per_query_metrics_equal": equivalent(stable_metrics(metrics[0]), stable_metrics(metrics[1]), tolerance),
              "aggregate_metrics_equal": equivalent(stable_metrics(original_metrics), stable_metrics(replay_metrics), tolerance)}
    return {"checks": checks, "absolute_numeric_tolerance": tolerance, "relative_numeric_tolerance": 0,
            "excluded_metric_keys": sorted(TIMING_KEYS), "per_query_agreement_count": agreed,
            "per_query_count": len(ids), "aggregate_differences_replay_minus_original": deltas,
            "byte_equal": {name: file_fingerprint(original / name) == file_fingerprint(replay / name) if (original / name).is_file() else None for name in OUTPUTS},
            "paired_token_f1_statistics": stats,
            "statistical_consistency": "NOT TESTED: one replay is insufficient to establish stochastic equivalence; non-significance is not equivalence"}


def replay_manifest(manifest_path: Path, project_root: Path, output_dir: Path, *,
                    execute: bool = False, api_key: str | None = None, tolerance: float = 1e-12) -> dict[str, Any]:
    """Validate by default; execution must be explicitly requested by the caller."""
    manifest_path, project_root, output_dir = manifest_path.resolve(), project_root.resolve(), output_dir.resolve()
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    original = manifest_path.parent
    if output_dir == original or original in output_dir.parents:
        raise ValueError("Replay output must be separate from the original run")
    output_dir.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {"schema_version": 1, "created_at": utc_now(), "status": "NOT_PERFORMED",
        "original_manifest": str(manifest_path), "original_run_id": None, "replay_run_id": None,
        "manifest_sha256": None, "executed": False, "reason": "", "comparison": {}}
    try:
        manifest = read_json(manifest_path)
        report.update(original_run_id=manifest.get("run_id"), manifest_sha256=file_fingerprint(manifest_path))
        config, ids, validation = validate_manifest(project_root, manifest, original, api_key)
        report["validation"] = validation
        report["resolved_config"] = config.to_dict()
        report["ordered_query_ids"] = ids
        report["status"] = "VALIDATED"
        if execute:
            replay_dir = output_dir / ("replay_" + output_dir.name)
            replay_dir.mkdir()
            report["replay_run_id"] = replay_dir.name
            report["replay_run_dir"] = str(replay_dir)
            try:
                result = run_experiment(project_root, config, config.generator_mode, api_key=api_key,
                                        run_dir=replay_dir, ordered_query_ids=ids)
            except Exception as exc:
                report.update(status="EXECUTION_FAILED", reason=f"{type(exc).__name__}: {exc}")
            else:
                report["executed"] = True
                report["comparison"] = compare_runs(original, replay_dir, ids, tolerance=tolerance)
                report["comparison"]["checks"]["resolved_configuration_equal"] = result["manifest"]["config"] == manifest["config"]
                report["comparison"]["checks"]["ordered_query_fingerprint_equal"] = result["manifest"]["query_selection"]["query_ids_fingerprint"] == manifest["query_selection"]["query_ids_fingerprint"]
                # Detect inputs changing during inference as a completed replay
                # failure, rather than certifying only the preflight snapshot.
                validate_manifest(project_root, manifest, original, api_key)
                report["comparison"]["checks"]["input_fingerprints_verified_after_execution"] = True
                passed = all(report["comparison"]["checks"].values())
                report["status"] = ("PASS" if passed else "FAIL") if config.generator_mode == "mock" else ("OBSERVED_AGREEMENT" if passed else "OBSERVED_DIFFERENCES")
    except Exception as exc:
        report.update(status="FAIL" if report["executed"] else "NOT_PERFORMED", reason=f"{type(exc).__name__}: {exc}")
    write_report(output_dir, report)
    return report


def write_report(output_dir: Path, report: dict[str, Any]) -> None:
    (output_dir / "reproducibility_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# Manifest replay report", "", f"Status: **{report['status']}**", "",
             f"Original run: `{report['original_run_id']}`", f"Replay run: `{report['replay_run_id']}`", "",
             f"Execution completed: {report['executed']}", "", report["reason"], "",
             "## Checks", "", "| Property | Outcome |", "|---|---|"]
    lines += [f"| {key} | {'PASS' if value else 'FAIL'} |" for key, value in report.get("comparison", {}).get("checks", {}).items()]
    lines += ["", "Timing is excluded from metric equality. Byte equality is reported separately in JSON.",
              "One replay does not establish stochastic statistical equivalence."]
    lines += ["", *report.get("validation", {}).get("warnings", [])]
    (output_dir / "reproducibility_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
