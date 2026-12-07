#!/usr/bin/env python3
"""Execute an explicitly authorized frozen study plan with durable checkpoints."""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from textrag_lab.core.checkpoint import (create_batch_checkpoint, load_batch_checkpoint, load_run_checkpoint,
    mark_batch_status, update_batch_simulation, write_batch_checkpoint, batch_checkpoint_path)
from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.manifest import execution_identity, query_ids_fingerprint
from textrag_lab.core.manifest import write_run_manifest, utc_now
from textrag_lab.core.replay import read_json, validate_manifest, verify_file
from textrag_lab.core.runner import create_run_dir, run_experiment, resume_experiment
from textrag_lab.fingerprints import file_fingerprint
from scripts.prepare_study_reproduction import supplement_endpoint


def record_serving_check(root: Path, batch_id: str, run_id: str, stage: str, identity: dict) -> dict:
    row = {"run_id": run_id, "stage": stage, "observed_at": utc_now(), **identity}
    path = batch_checkpoint_path(root, batch_id).parent / "model-identity-checks.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n"); f.flush(); os.fsync(f.fileno())
    return row


def validate_plan(plan_path: Path, root: Path) -> tuple[dict, list]:
    plan = read_json(plan_path)
    if plan.get("status") not in {"READY", "PREPARED"} or len(plan.get("simulations", [])) != 10:
        raise ValueError("A READY (legacy PREPARED) ten-simulation plan is required")
    if plan["execution"]["source_sha256"] != execution_identity()["source_sha256"]:
        raise ValueError("Source changed after study plan preparation")
    from scripts.research_release_prereqs import study_implementation_identity
    if plan.get("study_implementation") != study_implementation_identity():
        raise ValueError("Study implementation/configuration/registry changed after plan preparation")
    prospective = plan.get("mode") == "prospective_controlled"
    if prospective:
        from scripts.research_release_prereqs import check_prerequisites
        from textrag_lab.generation.ollama_generator import verify_ollama_model_digest
        endpoint = plan["operator_supplements"]["prospective_ollama_base_url"]
        verify_file(Path(plan["environment_file"]), plan["environment_file_sha256"], "environment freeze")
        prerequisites = check_prerequisites(plan["model_assets"], Path(plan["environment_file"]), endpoint,
            plan["release_prerequisites"]["release_tag"])
        if prerequisites["status"] != "READY":
            raise ValueError(f"Prospective study prerequisites not ready: {prerequisites['blockers']}")
        if prerequisites["current_ollama_metadata"]["version"] != plan["release_prerequisites"]["current_ollama_metadata"]["version"]:
            raise ValueError("Ollama runtime version changed after plan preparation")
        if plan.get("software_release"):
            from textrag_lab.core.manifest import git_state
            state = git_state(ROOT)
            if state["commit_sha"] != plan["software_release"]["commit_sha"] or state["dirty"]:
                raise ValueError("Frozen release commit/clean source provenance differs")
    # Validate every input before starting the expensive batch.
    configs = []
    for item in plan["simulations"]:
        path = Path(item["original_manifest"])
        verify_file(path, item["original_manifest_sha256"], "original_manifest")
        supplied_endpoint = plan.get("operator_supplements", {}).get("prospective_ollama_base_url" if prospective else "historical_ollama_base_url")
        manifest = supplement_endpoint(read_json(path), supplied_endpoint)
        if plan.get("prospective_indexes"):
            from scripts.study_index_policy import apply_index_policy
            manifest = apply_index_policy(manifest, root, plan["prospective_indexes"], plan["model_assets"])
        if item["artifacts"] != manifest["artifacts"]:
            raise ValueError("Frozen plan retrieval artifact identity differs")
        validate_manifest(root, manifest, path.parent)
        if item["config"] != manifest["config"] or item["ordered_query_ids"] != manifest["query_selection"]["query_ids"]:
            raise ValueError("Frozen plan differs from original manifest")
        if query_ids_fingerprint(item["ordered_query_ids"]) != item["query_ids_fingerprint"]:
            raise ValueError("Frozen plan query fingerprint mismatch")
        config = ExperimentConfig(**item["config"])
        configs.append(config)
    return plan, configs


def run_plan(plan_path: Path, root: Path, batch_id: str, *, execute: bool = False, validate_only: bool = False) -> dict:
    if not execute and not validate_only:
        raise ValueError("Inference requires --execute-study after explicit approval")
    if execute and validate_only:
        raise ValueError("Validation and inference are separate modes")
    plan, configs = validate_plan(plan_path, root)
    if validate_only:
        return {"status": "VALIDATED", "inference_performed": False, "simulations": len(configs)}
    if Path(batch_id).name != batch_id or batch_id in {"", ".", ".."}:
        raise ValueError("Batch ID must be a single directory name")
    prospective = plan.get("mode") == "prospective_controlled"
    if prospective:
        from textrag_lab.generation.ollama_generator import verify_ollama_model_digest
        endpoint = plan["operator_supplements"]["prospective_ollama_base_url"]
    for config, item in zip(configs, plan["simulations"]):
        config.simulation_batch_id = batch_id
        config.simulation_batch_name = "Frozen IET study reproduction"
        config.simulation_name = item["name"]
    checkpoint = load_batch_checkpoint(root, batch_id)
    plan_sha256 = file_fingerprint(plan_path)
    if checkpoint and checkpoint.get("frozen_plan_sha256") != plan_sha256:
        raise ValueError("Batch checkpoint is bound to a different or unrecorded frozen plan")
    if not checkpoint:
        checkpoint = create_batch_checkpoint(root, batch_id=batch_id, batch_name="Frozen IET study reproduction",
            simulations=[{"name": item["name"], "config": config} for item, config in zip(plan["simulations"], configs)])
        checkpoint["frozen_plan_sha256"] = plan_sha256
        write_batch_checkpoint(root, batch_id, checkpoint)
    if [s["config"] for s in checkpoint["simulations"]] != [c.to_dict() for c in configs]:
        raise ValueError("Batch checkpoint does not match frozen plan")
    for index, (item, config) in enumerate(zip(plan["simulations"], configs)):
        saved = load_batch_checkpoint(root, batch_id)["simulations"][index]
        if saved["status"] == "completed":
            continue
        directory = root / "runs" / saved["run_id"] if saved["run_id"] else create_run_dir(root / "runs")
        update_batch_simulation(root, batch_id, index, run_id=directory.name, status="running")
        run_checkpoint = load_run_checkpoint(directory)
        if run_checkpoint.get("run_status") == "completed":
            manifest = read_json(directory / "run_manifest.json")
            if prospective and (manifest.get("generator", {}).get("digest") != plan["model_assets"]["ollama"]["manifest_sha256"]
                    or manifest.get("provenance", {}).get("frozen_plan_sha256") != plan_sha256):
                raise ValueError("Completed run lacks persisted post-run model/plan verification; manual review required before accepting recovery")
            update_batch_simulation(root, batch_id, index, run_id=directory.name, status="completed")
            continue
        try:
            if prospective:
                identity = verify_ollama_model_digest(endpoint, config.generator_model, plan["model_assets"]["ollama"]["manifest_sha256"])
                if identity["runtime_version"] != plan["release_prerequisites"]["current_ollama_metadata"]["version"]["version"]:
                    raise ValueError("Ollama runtime version differs from frozen plan")
                before_identity = record_serving_check(root, batch_id, directory.name, "before_run_or_resume", identity)
            if run_checkpoint:
                resume_experiment(root, directory)
            else:
                if not directory.is_dir() or any(directory.iterdir()):
                    raise ValueError("Saved run lacks checkpoint; refusing replacement")
                run_experiment(root, config, config.generator_mode, run_dir=directory, ordered_query_ids=item["ordered_query_ids"])
            if prospective:
                identity = verify_ollama_model_digest(endpoint, config.generator_model, plan["model_assets"]["ollama"]["manifest_sha256"])
                if identity["runtime_version"] != plan["release_prerequisites"]["current_ollama_metadata"]["version"]["version"]:
                    raise ValueError("Ollama runtime version changed during run")
                after_identity = record_serving_check(root, batch_id, directory.name, "after_run", identity)
                completed_manifest = read_json(directory / "run_manifest.json")
                completed_manifest["generator"].update(identity)
                completed_manifest["provenance"] = {"mode": "prospective_controlled", "historical_endpoint": "UNKNOWN", "frozen_plan": str(plan_path)}
                completed_manifest["provenance"]["study_implementation"] = plan["study_implementation"]
                completed_manifest["provenance"]["frozen_plan_sha256"] = plan_sha256
                completed_manifest["provenance"]["release_tag"] = plan.get("software_release", {}).get("tag")
                completed_manifest["provenance"]["index_policy"] = plan.get("index_policy")
                completed_manifest["provenance"]["serving_identity_checks"] = [before_identity, after_identity]
                write_run_manifest(directory / "run_manifest.json", completed_manifest)
        except Exception:
            update_batch_simulation(root, batch_id, index, status="failed")
            mark_batch_status(root, batch_id, "failed")
            raise
        update_batch_simulation(root, batch_id, index, run_id=directory.name, status="completed")
    mark_batch_status(root, batch_id, "completed")
    import pandas as pd
    from textrag_lab.core.results import discover_runs
    from textrag_lab.reporting.paper_export import create_paper_export
    ids = [s["run_id"] for s in load_batch_checkpoint(root, batch_id)["simulations"]]
    runs = [r for r in discover_runs(root / "runs") if r["run_id"] in ids]
    result = create_paper_export(runs=runs, leaderboard=pd.DataFrame(runs), project_root=root,
        selected_run_ids=ids, comparison_metric="token_f1", bootstrap_seed=20260806)
    from scripts.recompute_manuscript_statistics import recompute
    recompute(root, result["export_dir"] / "manuscript-five-comparison-statistics",
        ROOT / "configs/iet_manuscript_statistics.yaml", selected_run_ids=ids)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--batch-id", default="iet_clean_release_reproduction")
    parser.add_argument("--execute-study", action="store_true")
    parser.add_argument("--validate-only", action="store_true", help="Check all frozen prerequisites without creating checkpoints or invoking inference")
    args = parser.parse_args()
    result = run_plan(args.plan, args.project_root.resolve(), args.batch_id, execute=args.execute_study, validate_only=args.validate_only)
    print(json.dumps(result, default=str))
