#!/usr/bin/env python3
"""Freeze the ten historical study configurations and exact ordered queries.

Default action is read-only preflight plus a new plan/report directory. This
script performs no model inference. Execute a validated plan separately with
run_frozen_study.py only after approval of the expensive study rerun.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import yaml
import copy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from textrag_lab.core.manifest import execution_identity, utc_now
from textrag_lab.core.replay import ARTIFACT_KEYS, OUTPUTS, load_rows, replay_manifest, validate_manifest, verify_file, write_report
from textrag_lab.core.readiness import get_readiness_paths
from textrag_lab.fingerprints import file_fingerprint


def supplement_endpoint(manifest: dict, endpoint: str | None) -> dict:
    """Explicit operator supplement; never change the stored historical run."""
    result = copy.deepcopy(manifest)
    config = result["config"]
    if endpoint and config.get("generator_mode") == "ollama":
        from textrag_lab.generation.providers import sanitize_base_url
        if "generator_base_url" not in config or config["generator_base_url"] is None:
            config["generator_base_url"] = sanitize_base_url(endpoint, required=True)
            result["generator"]["base_url"] = config["generator_base_url"]
        if "generator_api_style" not in config:
            config["generator_api_style"] = None
            result["generator"]["api_style"] = ""
    return result


def audit_historical_artifacts(root: Path, path: Path, manifest: dict) -> dict:
    """Verify data/output identity independently of missing provider provenance."""
    result = {"verified_input_fingerprints": {}, "current_output_sha256": {}, "output_query_counts": {}, "errors": [],
              "scope": "Output hashes measured now; schema 1 did not preserve historical output hashes"}
    paths = get_readiness_paths(root, manifest["config"])
    for key in ("corpus", "queries", "qrels"):
        digest = manifest["dataset"].get(key + "_fingerprint")
        try:
            verify_file(paths[key], digest, key)
            result["verified_input_fingerprints"][key] = digest
        except Exception as exc:
            result["errors"].append(str(exc))
    for name, key in ARTIFACT_KEYS.items():
        entry = manifest.get("artifacts", {}).get(name, {})
        if entry.get("exists"):
            try:
                verify_file(paths[key], entry.get("fingerprint"), name)
                result["verified_input_fingerprints"][name] = entry["fingerprint"]
            except Exception as exc:
                result["errors"].append(str(exc))
    ids = manifest.get("query_selection", {}).get("query_ids", [])
    for name in OUTPUTS:
        try:
            if name == "per_query_metrics.jsonl" and not (path.parent / name).is_file() and manifest.get("schema_version") == 1:
                result["current_output_sha256"][name] = None
                result["legacy_embedded_metrics_used"] = True
            else:
                result["current_output_sha256"][name] = file_fingerprint(path.parent / name)
            if name.endswith(".jsonl"):
                rows = load_rows(path.parent / name)
                result["output_query_counts"][name] = len(rows)
                if [r["query_id"] for r in rows] != ids:
                    result["errors"].append(f"Output query order/count mismatch: {name}")
        except Exception as exc:
            result["errors"].append(str(exc))
    return result


def prepare(root: Path, output: Path, historical_ollama_base_url: str | None = None, *, prospective_ollama_base_url: str | None = None,
            model_assets_path: Path | None = None, environment_file: Path | None = None, release_tag: str | None = None,
            historical_root: Path | None = None, prospective_indexes_path: Path | None = None) -> dict:
    if historical_ollama_base_url and prospective_ollama_base_url:
        raise ValueError("Historical supplement and prospective endpoint are different modes")
    endpoint = prospective_ollama_base_url or historical_ollama_base_url
    historical_root = historical_root or root
    if prospective_indexes_path is not None and not prospective_ollama_base_url:
        raise ValueError("Rebuilt indexes require explicitly prospective mode")
    index_inventory = json.loads(prospective_indexes_path.read_text()) if prospective_indexes_path else None
    model_assets = json.loads(model_assets_path.read_text()) if model_assets_path else None
    output.mkdir(parents=True, exist_ok=False)
    template = root / "configs/iet_software_streamlit_full_batch.yaml"
    specifications = yaml.safe_load(template.read_text())["simulations"]
    historical = []
    for path in sorted((historical_root / "runs").glob("*/run_manifest.json")):
        manifest = json.loads(path.read_text())
        if manifest.get("config", {}).get("sample_size") == 3000:
            historical.append((path, manifest))
    plan = {"schema_version": 1, "prepared_at": utc_now(), "status": "PREPARED", "blockers": [],
            "execution": execution_identity(), "specification_sha256": file_fingerprint(template), "simulations": [],
            "operator_supplements": {"historical_ollama_base_url": historical_ollama_base_url},
            "mode": "prospective_controlled" if prospective_ollama_base_url else "historical_reexecution",
            "historical_endpoint": "UNKNOWN",
            "limitations": ["Historical schema 1 manifests have no source/output checksums.",
                            "Provider/model weight revisions are not pinned; real inference is Level C."]}
    from scripts.research_release_prereqs import study_implementation_identity
    plan["study_implementation"] = study_implementation_identity()
    from textrag_lab.core.manifest import git_state
    plan["software_release"] = {**git_state(ROOT), "tag": release_tag}
    plan["registries"] = {p.name: file_fingerprint(p) for p in sorted((ROOT / "registry").glob("*.yaml"))}
    if index_inventory is not None:
        plan["prospective_indexes"] = index_inventory
        plan["prospective_indexes_sha256"] = file_fingerprint(prospective_indexes_path)
    per_dataset_ids = {}
    fixed_fields = ("dataset_id", "dataset_mode", "technique_id", "sample_size", "generator_mode", "generator_model",
        "temperature", "max_tokens", "chunk_size", "overlap", "top_k", "candidate_count", "random_seed",
        "prompt_template_version", "embedding_model", "retriever_type", "reranker", "bm25_weight", "dense_weight")
    for spec in specifications:
        expected = spec["config"]
        matches = [(p, m) for p, m in historical if all(m["config"].get(k) == expected[k] for k in ("dataset_id", "technique_id"))]
        if len(matches) != 1:
            plan["blockers"].append(f"{spec['name']}: expected one historical manifest, found {len(matches)}")
            continue
        path, manifest = matches[0]
        artifact_audit = audit_historical_artifacts(historical_root, path, manifest)
        plan["blockers"].extend(f"{spec['name']}: {error}" for error in artifact_audit["errors"])
        mismatches = [k for k in fixed_fields if manifest["config"].get(k) != expected[k]]
        if manifest["config"].get("deduplicate_evaluation_queries", False):
            mismatches.append("deduplicate_evaluation_queries")
        if mismatches:
            plan["blockers"].append(f"{spec['name']}: historical settings differ: {mismatches}")
        resolved_manifest = supplement_endpoint(manifest, endpoint)
        if index_inventory is not None:
            from scripts.study_index_policy import apply_index_policy
            try:
                resolved_manifest = apply_index_policy(resolved_manifest, root, index_inventory, model_assets)
            except (ValueError, KeyError) as exc:
                plan["blockers"].append(f"{spec['name']}: prospective index validation failed: {exc}")
        if endpoint:
            report_dir = output / spec["name"]
            report_dir.mkdir()
            report = {"status": "NOT_PERFORMED", "original_run_id": manifest["run_id"], "replay_run_id": None,
                "executed": False, "reason": "", "operator_supplements": plan["operator_supplements"], "original_manifest": str(path)}
            try:
                _, _, report["validation"] = validate_manifest(root, resolved_manifest, path.parent)
                report["status"] = "VALIDATED"
                report["validation"]["warnings"].append("Prospective endpoint choice; historical endpoint UNKNOWN" if prospective_ollama_base_url else "Endpoint explicitly supplied by operator; this is reconstructed provenance, not historical evidence")
            except Exception as exc:
                report["reason"] = f"{type(exc).__name__}: {exc}"
            write_report(report_dir, report)
        else:
            report = replay_manifest(path, root, output / spec["name"])
        if report["status"] != "VALIDATED":
            plan["blockers"].append(f"{spec['name']}: {report['reason']}")
        ids = manifest.get("query_selection", {}).get("query_ids", [])
        dataset = expected["dataset_id"]
        if len(ids) != 3000 or len(set(ids)) != 3000:
            plan["blockers"].append(f"{spec['name']}: requires exactly 3000 unique ordered IDs")
        if dataset in per_dataset_ids and per_dataset_ids[dataset] != ids:
            plan["blockers"].append(f"{dataset}: historical runs used different ordered query IDs")
        per_dataset_ids[dataset] = ids
        plan["simulations"].append({"name": spec["name"], "original_manifest": str(path.resolve()),
            "original_manifest_sha256": file_fingerprint(path), "original_run_id": manifest["run_id"],
            "config": resolved_manifest["config"], "ordered_query_ids": ids,
            "query_ids_fingerprint": manifest.get("query_selection", {}).get("query_ids_fingerprint"),
            "dataset": manifest.get("dataset"), "artifacts": resolved_manifest.get("artifacts"),
            "historical_artifacts": manifest.get("artifacts")})
        plan["simulations"][-1]["historical_artifact_verification"] = artifact_audit
    if len(specifications) != 10 or len(plan["simulations"]) != 10:
        plan["blockers"].append("Exactly ten matched simulations required")
    if prospective_ollama_base_url:
        plan["operator_supplements"]["prospective_ollama_base_url"] = prospective_ollama_base_url
        plan["comparison_protocol"] = yaml.safe_load((ROOT / "configs/iet_manuscript_statistics.yaml").read_text())
        if model_assets_path is None or environment_file is None:
            plan["blockers"].append("Prospective plan requires frozen model asset inventory and full environment")
        else:
            from scripts.research_release_prereqs import check_prerequisites
            assets = model_assets
            plan["model_assets"] = assets
            plan["environment_file"] = str(environment_file.resolve())
            plan["environment_file_sha256"] = file_fingerprint(environment_file)
            plan["release_prerequisites"] = check_prerequisites(assets, environment_file, prospective_ollama_base_url, release_tag)
            plan["blockers"].extend(plan["release_prerequisites"]["blockers"])
        plan["output_policy"] = {"batch_id": "iet_clean_release_reproduction", "run_root": str((root / "runs").resolve()),
            "separate_new_run_ids": True, "resume": "Same batch ID resumes persisted query order; completed queries are not repeated"}
        plan["limitations"].append("Frozen current model snapshots do not retrospectively identify historical weights. Existing FAISS bytes are preserved; their original encoder revision was not recorded.")
        plan["index_policy"] = {"choice": "preserve_verified_historical_bytes", "historical_encoder_revision": "UNKNOWN",
            "interpretation": "Controlled re-execution with preserved prepared retrieval artifacts and current frozen query encoder; not proof of historical encoder compatibility. Original artifacts must never be overwritten."}
        if index_inventory is not None:
            plan["index_policy"] = {"choice": index_inventory["policy"], "embedding_revision": index_inventory["embedding_revision"],
                "historical_encoder_revision": "UNKNOWN", "approval_record_sha256": index_inventory["approval_record_sha256"],
                "interpretation": index_inventory["scientific_interpretation"]}
            plan["limitations"][-1] = "Current frozen query/document encoders are paired by the approved rebuilt indexes. Historical encoder identity remains UNKNOWN; ranking changes are a prospective intervention."
    if plan["blockers"]:
        plan["status"] = "NOT_READY"
    elif prospective_ollama_base_url:
        plan["status"] = "READY"
    (output / "frozen-study-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (output / "preflight.md").write_text("# Historical study reproduction preflight\n\nStatus: **" + plan["status"] + "**\n\n" +
        "\n".join("- " + b for b in plan["blockers"]) + "\n\nNo inference performed. Individual reports preserve original run IDs and rejection reasons.\n")
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--historical-ollama-base-url", help="Explicit provenance supplement for old missing/null endpoint metadata")
    parser.add_argument("--prospective-ollama-base-url", help="New controlled run endpoint; never treated as historical provenance")
    parser.add_argument("--model-assets-json", type=Path)
    parser.add_argument("--environment-freeze", type=Path)
    parser.add_argument("--release-tag")
    parser.add_argument("--historical-project-root", type=Path, help="Read-only original artifacts/runs; prospective workspace may have different approved FAISS bytes")
    parser.add_argument("--prospective-index-inventory", type=Path, help="Approved isolated index preparation inventory")
    args = parser.parse_args()
    plan = prepare(args.project_root.resolve(), args.output_dir.resolve(), args.historical_ollama_base_url,
        prospective_ollama_base_url=args.prospective_ollama_base_url, model_assets_path=args.model_assets_json,
        environment_file=args.environment_freeze, release_tag=args.release_tag,
        historical_root=args.historical_project_root, prospective_indexes_path=args.prospective_index_inventory)
    print(json.dumps({k: plan[k] for k in ("status", "blockers")}))
    raise SystemExit(0 if plan["status"] in {"READY", "PREPARED"} else 1)
