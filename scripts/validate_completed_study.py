#!/usr/bin/env python3
"""Validate a completed frozen batch from persisted records without inference."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from textrag_lab.core.checkpoint import load_batch_checkpoint
from textrag_lab.core.replay import OUTPUTS, compare_runs, load_rows, read_json, stable_metrics, verify_file
from textrag_lab.fingerprints import file_fingerprint
from textrag_lab.core.manifest import query_ids_fingerprint


def validate(plan_path: Path, project_root: Path, batch_id: str, *, compare_historical: bool = False) -> dict:
    plan = read_json(plan_path)
    batch = load_batch_checkpoint(project_root, batch_id)
    errors, runs = [], []
    if plan.get("status") not in {"READY", "PREPARED"}:
        errors.append("Frozen plan was NOT_READY")
    if batch.get("frozen_plan_sha256") != file_fingerprint(plan_path):
        errors.append("Batch frozen-plan identity mismatch")
    if batch.get("batch_status") != "completed" or len(batch.get("simulations", [])) != 10:
        errors.append("Expected a completed ten-simulation batch")
    run_ids = [s.get("run_id") for s in batch.get("simulations", [])]
    if len(set(run_ids)) != 10 or any(not rid or Path(rid).name != rid for rid in run_ids):
        errors.append("Ten unique valid run IDs required")
    for item, saved in zip(plan["simulations"], batch.get("simulations", [])):
        directory = project_root / "runs" / saved["run_id"]
        try:
            if saved.get("status") != "completed" or saved.get("name") != item["name"]:
                raise ValueError("Batch simulation identity/status mismatch")
            manifest = read_json(directory / "run_manifest.json")
            checkpoint = read_json(directory / "checkpoint.json")
            if checkpoint.get("run_status") != "completed":
                raise ValueError("Incomplete checkpoint")
            if manifest["execution"]["source_sha256"] != plan["execution"]["source_sha256"]:
                raise ValueError("Source identity mismatch")
            if plan.get("software_release") and (manifest["git"]["commit_sha"] != plan["software_release"]["commit_sha"] or manifest["git"]["dirty"]):
                raise ValueError("Frozen release commit/clean source provenance mismatch")
            for field, expected in item["config"].items():
                if field not in {"simulation_batch_id", "simulation_batch_name", "simulation_name"} and manifest["config"].get(field) != expected:
                    raise ValueError(f"Frozen configuration mismatch: {field}")
            for field in ("corpus_fingerprint", "queries_fingerprint", "qrels_fingerprint"):
                if manifest["dataset"].get(field) != item["dataset"].get(field):
                    raise ValueError(f"Frozen dataset identity mismatch: {field}")
            if manifest["query_selection"]["query_ids"] != item["ordered_query_ids"]:
                raise ValueError("Ordered query identities differ from plan")
            ids = item["ordered_query_ids"]
            if len(ids) != 3000 or len(set(ids)) != 3000 or query_ids_fingerprint(ids) != item["query_ids_fingerprint"]:
                raise ValueError("Expected exact 3000 unique queries and fingerprint")
            for name, expected in item["artifacts"].items():
                if expected.get("exists") and manifest["artifacts"].get(name, {}).get("fingerprint") != expected["fingerprint"]:
                    raise ValueError(f"Frozen retrieval artifact mismatch: {name}")
            for name in OUTPUTS:
                verify_file(directory / name, manifest["outputs"][name]["fingerprint"], name)
            for name in OUTPUTS[:3]:
                if [r["query_id"] for r in load_rows(directory / name)] != item["ordered_query_ids"]:
                    raise ValueError(f"Missing/duplicate/reordered output queries: {name}")
            metrics = read_json(directory / "metrics.json")
            if stable_metrics(metrics["per_query"]) != stable_metrics(load_rows(directory / "per_query_metrics.jsonl")):
                raise ValueError("Embedded and sidecar per-query metrics differ")
            if plan.get("mode") == "prospective_controlled" and manifest["generator"]["digest"] != plan["model_assets"]["ollama"]["manifest_sha256"]:
                raise ValueError("Serving model identity missing/mismatched")
            if plan.get("mode") == "prospective_controlled":
                if manifest["provenance"].get("study_implementation") != plan["study_implementation"] or manifest["provenance"].get("frozen_plan_sha256") != file_fingerprint(plan_path):
                    raise ValueError("Completed study implementation/plan identity mismatch")
                if manifest["generator"].get("runtime_version") != plan["release_prerequisites"]["current_ollama_metadata"]["version"]["version"]:
                    raise ValueError("Completed serving runtime version mismatch")
                checks = manifest["provenance"].get("serving_identity_checks", [])
                if len(checks) != 2 or [c.get("stage") for c in checks] != ["before_run_or_resume", "after_run"] or any(c.get("digest") != manifest["generator"]["digest"] or c.get("runtime_version") != manifest["generator"]["runtime_version"] for c in checks):
                    raise ValueError("Missing/mismatched pre/post serving identity evidence")
            row = {"run_id": directory.name, "status": "PASS", "query_count": len(item["ordered_query_ids"])}
            if compare_historical:
                original = Path(item["original_manifest"])
                verify_file(original, item["original_manifest_sha256"], "historical manifest")
                row["historical_semantic_comparison"] = compare_runs(original.parent, directory, item["ordered_query_ids"])
                row["interpretation"] = "Historical versus prospective observation; not an assertion of identical model/source/environment"
            runs.append(row)
        except Exception as exc:
            errors.append(f"{directory.name}: {type(exc).__name__}: {exc}")
    return {"status": "PASS" if not errors else "FAIL", "runs": runs, "errors": errors, "inference_performed": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-historical", action="store_true")
    args = parser.parse_args()
    result = validate(args.plan, args.project_root, args.batch_id, compare_historical=args.compare_historical)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
    print(result["status"])
    raise SystemExit(0 if result["status"] == "PASS" else 1)
