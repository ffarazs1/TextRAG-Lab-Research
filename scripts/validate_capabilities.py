#!/usr/bin/env python3
"""Inventory every registry row and execute bounded offline production smokes.

Imports, measured coverage, preparation validity, and execution are separate
fields. No datasets or model weights are downloaded and no API is contacted.
"""
from __future__ import annotations
import argparse
import csv
import importlib
import importlib.util
import json
import os
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from textrag_lab.core.registry import load_registries
from textrag_lab.core.readiness import check_experiment_readiness
from textrag_lab.core.runner import run_experiment
from textrag_lab.evaluation.evaluator import TECHNIQUE_RUNNER_MODULES
from textrag_lab.evaluation.benchmark_runner import benchmark_protocol, run_benchmarks
from textrag_lab.graph.text_graph_builder import build_text_graph
from textrag_lab.hierarchy.raptor_builder import build_raptor_hierarchy
from scripts.reproducibility_demo import prepare_workspace
from scripts.audit_dataset_validity import audit_dataset_profile

EXTERNAL_TECHNIQUES = {"Dense-RAG", "Hybrid-RAG", "Rerank-RAG"}


def implementation(category: str, entry: dict) -> tuple[str, str]:
    if category == "datasets":
        return "textrag_lab.datasets." + entry["dataset_id"], "prepare_" + entry["dataset_id"]
    if category == "techniques":
        return entry.get("implementation_module", ""), "run_query"
    if category == "metrics":
        target = entry.get("implementation_function", "")
        return tuple(target.rsplit(".", 1)) if "." in target else ("", "")
    if category == "benchmarks":
        return ("textrag_lab.evaluation.benchmark_runner", "run_benchmarks") if benchmark_protocol(entry.get("name", ""), entry) else ("", "")
    if category == "embeddings":
        return "textrag_lab.retrieval.dense_retriever", "load_sentence_transformer"
    if category == "rerankers":
        return ("textrag_lab.reranking.cross_encoder_reranker", "CrossEncoderReranker") if entry["id"] != "none" else ("", "")
    if category == "models":
        return "textrag_lab.generation.factory", "make_configured_generator"
    return "", ""


def smoke_technique(workspace: Path, name: str) -> dict:
    from dataclasses import replace
    from textrag_lab.core.experiment import ExperimentConfig
    base = json.loads((workspace / "base_config.json").read_text())
    config = replace(ExperimentConfig(**base), technique_id=name)
    if name in EXTERNAL_TECHNIQUES:
        config.retriever_type = "dense" if name == "Dense-RAG" else "hybrid"
        if name == "Rerank-RAG":
            config.reranker = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    ready = check_experiment_readiness(workspace, config)
    if not ready["ready"]:
        return {"status": "FAIL", "reason": [c for c in ready["checks"] if c["status"] == "missing"]}
    result = run_experiment(workspace, config, "mock")
    run_dir = Path(result["run_dir"])
    predictions = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text().splitlines()]
    contexts = [json.loads(line) for line in (run_dir / "retrieved_contexts.jsonl").read_text().splitlines()]
    if len(predictions) != 2 or len({r["query_id"] for r in predictions}) != 2:
        raise AssertionError("Expected two unique committed results")
    if name != "No-RAG" and not any(row["retrieved_docs"] for row in contexts):
        raise AssertionError("Retrieval smoke returned no evidence")
    return {"status": "PASS", "run_id": run_dir.name, "query_count": 2,
            "manifest_schema": result["manifest"]["schema_version"],
            "scope": f"ToyRAG-Demo, Mock, {config.retriever_type} backend; default bounded modes only"}


def prepare_smoke_workspace(workspace: Path, include_neural: bool = False):
    config = prepare_workspace(workspace, 2)
    (workspace / "base_config.json").write_text(json.dumps(config.to_dict()))
    build_text_graph("toyrag_demo", 512, 64, project_root=workspace, mode="demo")
    build_raptor_hierarchy("toyrag_demo", 512, 64, project_root=workspace, mode="demo")
    if include_neural:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        from textrag_lab.core.readiness import get_readiness_paths
        from textrag_lab.retrieval.dense_retriever import build_or_load_faiss_index
        paths = get_readiness_paths(workspace, config.to_dict())
        build_or_load_faiss_index(paths["chunk"], workspace / "indexes", workspace / "datasets", "toyrag_demo", mode="demo")


def generate(root: Path, coverage_path: Path | None = None, *, include_neural: bool = False, workspace_dir: Path | None = None) -> list[dict]:
    registries = load_registries(root / "registry")
    coverage = json.loads(coverage_path.read_text()).get("files", {}) if coverage_path else {}
    rows = []
    if workspace_dir is not None:
        workspace_dir.mkdir(parents=True, exist_ok=False)
    with (nullcontext(str(workspace_dir)) if workspace_dir else tempfile.TemporaryDirectory(prefix="textrag-capabilities-")) as tmp:
        workspace = Path(tmp)
        prepare_smoke_workspace(workspace, include_neural=include_neural)
        for category, registry in registries.items():
            for entry in registry[category]:
                name = entry.get("name") or entry.get("display_name") or entry.get("metric_id") or entry.get("id")
                status = entry.get("status", "unspecified")
                module_name, symbol = implementation(category, entry)
                catalogue = status in {"coming_soon", "plugin_required"} or not module_name and not (category == "rerankers" and entry.get("id") == "none")
                row = {"category": category, "name": name, "registry_id": entry.get("dataset_id") or entry.get("technique_id") or entry.get("benchmark_id") or entry.get("metric_id") or entry.get("id"),
                    "registry_status": status, "implementation_module": module_name, "implementation_symbol": symbol,
                    "module_exists": "NOT TESTED", "import_load": "NOT TESTED", "configuration_validation": "NOT TESTED",
                    "automated_test_coverage": "NOT TESTED", "smoke_status": "CATALOGUE ONLY" if catalogue else "NOT TESTED",
                    "preparation_validity": "NOT TESTED", "publication_valid": "NOT TESTED",
                    "study_usage": "NOT USED", "limitations": entry.get("notes", "")}
                if module_name:
                    try:
                        row["module_exists"] = "PASS" if importlib.util.find_spec(module_name) else "FAIL"
                        module = importlib.import_module(module_name)
                        row["import_load"] = "PASS" if callable(getattr(module, symbol, None)) else "FAIL"
                        rel = Path(module.__file__).resolve().relative_to(ROOT).as_posix()
                        details = coverage.get(rel) or coverage.get(str(Path(module.__file__).resolve()))
                        if details:
                            row["automated_test_coverage"] = details["summary"]
                    except Exception as exc:
                        row.update(import_load="FAIL", limitations=row["limitations"] + f"; {type(exc).__name__}: {exc}")
                if category == "datasets":
                    row["configuration_validation"] = "PASS" if entry.get("modes") and entry.get("default_mode") in entry["modes"] and row["import_load"] == "PASS" else "FAIL"
                    audit_root = workspace if entry["dataset_id"] == "toyrag_demo" else root
                    audit = audit_dataset_profile(audit_root, entry["dataset_id"], "demo" if audit_root == workspace else entry["default_mode"], max_leakage_docs=100, max_leakage_queries=100)
                    row["preparation_validity"] = "NOT TESTED" if not audit["prepared"] else "FAIL" if audit["errors"] else "PASS"
                    row["preparation_audit"] = audit
                    row["publication_valid"] = audit.get("publication_valid", False) if audit["prepared"] else "NOT TESTED"
                    row["smoke_status"] = "PASS" if entry["dataset_id"] == "toyrag_demo" else "EXTERNAL DEPENDENCY REQUIRED"
                    if entry["dataset_id"] != "toyrag_demo":
                        row["limitations"] += "; Fresh preparation NOT TESTED: requires external dataset source; local artifact audit does not test converter downloads"
                    if entry["dataset_id"] in {"squad", "hotpotqa"}:
                        row["study_usage"] = "SQuAD/HotpotQA study configuration"
                elif category == "techniques" and not catalogue:
                    row["configuration_validation"] = "PASS" if TECHNIQUE_RUNNER_MODULES.get(name) == module_name and isinstance(entry.get("requirements"), dict) else "FAIL"
                    if name in EXTERNAL_TECHNIQUES and not include_neural:
                        row["smoke_status"] = "EXTERNAL DEPENDENCY REQUIRED"
                        row["limitations"] += "; Neural embedding/reranker weights not loaded by offline smoke"
                    else:
                        try:
                            row["smoke_evidence"] = smoke_technique(workspace, name)
                            row["smoke_status"] = row["smoke_evidence"]["status"]
                        except Exception as exc:
                            row["smoke_status"] = "FAIL"
                            row["limitations"] += f"; {type(exc).__name__}: {exc}"
                    if name in {"No-RAG", "BM25-RAG", *EXTERNAL_TECHNIQUES}:
                        row["study_usage"] = "SQuAD/HotpotQA study configuration"
                elif category == "benchmarks" and not catalogue:
                    result = run_benchmarks([name], [{"query_id": "fixture", "exact_match": 1, "token_f1": 1}], 0.1, root / "registry")
                    row["configuration_validation"] = "PASS" if result["benchmark_results"][0]["status"] == "computed" else "FAIL"
                    row["smoke_status"] = row["configuration_validation"]
                    row["limitations"] += "; Routing/aggregation smoke only; missing fixture metrics default to zero, correctness tested separately"
                elif category in {"models", "embeddings", "rerankers"} and not catalogue:
                    row["smoke_status"] = "EXTERNAL DEPENDENCY REQUIRED"
                    row["limitations"] += "; Configuration catalogue: model availability/weights not tested"
                    if entry.get("id") == "none":
                        row["smoke_status"] = "SKIPPED"
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--coverage-json", type=Path)
    parser.add_argument("--include-cached-neural", action="store_true", help="Exercise two-query neural paths with offline cached weights; no generation APIs")
    parser.add_argument("--workspace-dir", type=Path, help="New directory in which to preserve smoke run artifacts")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = generate(args.project_root, args.coverage_json, include_neural=args.include_cached_neural, workspace_dir=args.workspace_dir)
    (args.output_dir / "capability-matrix.json").write_text(json.dumps({"scope": "Offline bounded smoke, not publication validation. Coverage includes imports and is module-wide.", "rows": rows}, indent=2, default=str) + "\n")
    columns = ["category", "name", "registry_status", "implementation_module", "module_exists", "import_load", "configuration_validation", "automated_test_coverage", "smoke_status", "preparation_validity", "publication_valid", "study_usage", "limitations"]
    with (args.output_dir / "capability-matrix.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Capability validation matrix", "", "Every registry row is included. PASS is limited to the stated operation; imports and module coverage do not establish full technique correctness. External preparation, model inference, and publication validity are separate.", "", "| Category | Component | Registry | Import | Configuration | Smoke | Preparation |", "|---|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(str(r[k]).replace("|", "/") for k in ("category", "name", "registry_status", "import_load", "configuration_validation", "smoke_status", "preparation_validity")) + " |" for r in rows]
    (args.output_dir / "capability-matrix.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"entries": len(rows), "smoke_failures": [r["name"] for r in rows if r["smoke_status"] == "FAIL"]}))
    return int(any(r["smoke_status"] == "FAIL" or r["import_load"] == "FAIL" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
