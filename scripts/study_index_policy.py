#!/usr/bin/env python3
"""Prepare and verify explicitly approved isolated prospective dense indexes.

Uses the existing FAISS builder and a private cache containing only the frozen
HF snapshots. Does not download models or invoke a generator. Historical bytes
are read only. The resulting inventory is separate from original manifests.
"""
from __future__ import annotations
import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))
from textrag_lab.fingerprints import file_fingerprint
from textrag_lab.core.readiness import get_readiness_paths
from textrag_lab.core.replay import ARTIFACT_KEYS, verify_file


def verify_geometry(index_path: Path, metadata_path: Path, chunk_path: Path) -> dict:
    # On the validated macOS environment, importing FAISS before Torch causes
    # an OpenMP SIGSEGV in subsequent Torch operations. Match the runner's
    # seed/model initialization order; never disable native runtime checks.
    import torch
    import faiss
    import numpy as np
    from textrag_lab.retrieval.bm25_retriever import load_chunks
    metadata = json.loads(metadata_path.read_text())
    chunks = load_chunks(chunk_path)
    if metadata.get("chunk_fingerprint") != file_fingerprint(chunk_path) or metadata.get("chunks") != chunks:
        raise ValueError("Prospective index metadata/chunk mapping mismatch")
    index = faiss.read_index(str(index_path))
    if not isinstance(index, faiss.IndexFlatIP) or index.metric_type != faiss.METRIC_INNER_PRODUCT or index.d != 384 or index.ntotal != len(chunks):
        raise ValueError("Expected 384-dimensional IndexFlatIP with one vector per chunk")
    vectors = index.reconstruct_n(0, index.ntotal)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.isfinite(vectors).all() or not np.allclose(norms, 1.0, rtol=0, atol=1e-5):
        raise ValueError("Dense vectors must be finite and L2 normalized")
    return {"status": "PASS", "dimension": index.d, "vector_count": index.ntotal,
            "chunk_mapping_equal": True, "metric": "inner_product", "normalization": "L2",
            "minimum_norm": float(norms.min()), "maximum_norm": float(norms.max())}


def apply_index_policy(manifest: dict, root: Path, inventory: dict | None, assets: dict | None = None) -> dict:
    """Apply only verified, approved FAISS replacements to an in-memory copy."""
    result = copy.deepcopy(manifest)
    if inventory is None:
        return result
    if inventory.get("policy") != "rebuild_frozen_embedding" or not inventory.get("approval_record_sha256"):
        raise ValueError("Approved prospective index inventory required")
    if assets is not None and inventory["embedding_revision"] != assets["embedding"]["revision"]:
        raise ValueError("Prospective index encoder differs from frozen model assets")
    config = result["config"]; dataset = config["dataset_id"]
    record = inventory["datasets"][dataset]
    paths = get_readiness_paths(root, config)
    for key in ("corpus", "queries", "qrels"):
        if record["historical"][key] != manifest["dataset"][key + "_fingerprint"]:
            raise ValueError("Prospective policy historical dataset mismatch")
        verify_file(paths[key], record["historical"][key], key)
    for name in ("chunks", "bm25_index"):
        if record["historical"][name] != manifest["artifacts"][name]["fingerprint"]:
            raise ValueError("Prospective policy historical retrieval mismatch")
        verify_file(paths[ARTIFACT_KEYS[name]], record["historical"][name], name)
    for name in ("faiss_index", "faiss_metadata"):
        if record["historical"][name] != manifest["artifacts"][name]["fingerprint"]:
            raise ValueError("Prospective policy historical FAISS mismatch")
        expected = record["prospective"][name]
        verify_file(paths[ARTIFACT_KEYS[name]], expected["fingerprint"], name)
        result["artifacts"][name] = dict(expected, path=str(paths[ARTIFACT_KEYS[name]]))
    metadata = json.loads(paths["faiss_metadata"].read_text())
    if metadata.get("embedding_revision") != inventory["embedding_revision"] or metadata.get("model_name") != config["embedding_model"]:
        raise ValueError("Prospective metadata encoder identity mismatch")
    verify_geometry(paths["faiss_index"], paths["faiss_metadata"], paths["chunk"])
    return result


def prepare_indexes(historical: Path, workspace: Path, assets_file: Path, approval: Path, output: Path) -> dict:
    if historical.resolve() == workspace.resolve() or workspace.exists():
        raise ValueError("A new isolated workspace is required; never rebuild in historical directories")
    approvals = json.loads(approval.read_text())
    if approvals.get("index_policy") != "Approve isolated index rebuild":
        raise ValueError("Explicit author index-rebuild approval required")
    assets = json.loads(assets_file.read_text()); workspace.mkdir(parents=True)
    # Materialize only immutable HF snapshots, preserving original cache names
    # and main refs. No other revisions are exposed to the prospective loaders.
    cache = workspace / "models/huggingface"
    for category in ("embedding", "reranker"):
        item = assets[category]; original = Path(item["snapshot_path"])
        target = cache / original.parents[1].name / "snapshots" / item["revision"]
        shutil.copytree(original, target)
        ref = target.parents[1] / "refs/main"; ref.parent.mkdir(parents=True); ref.write_text(item["revision"] + "\n")
        for file in item["files"]: verify_file(target / file["path"], file["sha256"], category)
    os.environ.update(HF_HUB_CACHE=str(cache), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    from textrag_lab.retrieval.dense_retriever import build_or_load_faiss_index, load_dense_retriever
    from textrag_lab.core.manifest import dependency_versions, execution_identity
    from scripts.research_release_prereqs import study_implementation_identity
    shutil.copytree(historical / "registry", workspace / "registry")
    manifests = {}
    for path in (historical / "runs").glob("*/run_manifest.json"):
        m = json.loads(path.read_text()); c = m.get("config", {})
        if c.get("sample_size") == 3000 and c.get("technique_id") == "Dense-RAG" and c.get("dataset_id") in {"squad", "hotpotqa"}:
            if c["dataset_id"] in manifests: raise ValueError("Ambiguous historical Dense condition")
            manifests[c["dataset_id"]] = m
    if set(manifests) != {"squad", "hotpotqa"}: raise ValueError("Both historical datasets required")
    inventory = {"policy": "rebuild_frozen_embedding", "approval_record_sha256": file_fingerprint(approval),
        "embedding_model": assets["embedding"]["model"], "embedding_revision": assets["embedding"]["revision"],
        "dependencies": dependency_versions(), "execution": execution_identity(), "preparation_implementation": study_implementation_identity(),
        "historical_encoder_revision": "UNKNOWN", "datasets": {}, "generator_invoked": False,
        "scientific_interpretation": "Prospective controlled intervention: known current document/query encoder pairing. New index bytes may change rankings/results; not exact historical reproduction."}
    for dataset, m in manifests.items():
        old = get_readiness_paths(historical, m["config"]); new = get_readiness_paths(workspace, m["config"])
        for key in ("corpus", "queries", "qrels"):
            verify_file(old[key], m["dataset"][key + "_fingerprint"], key)
        for name, key in ARTIFACT_KEYS.items():
            entry = m["artifacts"][name]
            if entry.get("exists"):
                verify_file(old[key], entry["fingerprint"], name)
        for key, source in old.items():
            if source.is_file() and key not in {"faiss_index", "faiss_metadata"}:
                new[key].parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, new[key])
        # Preserve readiness status and BM25 metadata without touching originals.
        for source in [historical / "datasets" / dataset / "status.json", old["bm25"].with_name(old["bm25"].stem + "_metadata.json"),
                       old["chunk"].with_name(old["chunk"].stem + "_metadata.json")]:
            if source.exists():
                target = workspace / source.relative_to(historical); target.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(source, target)
        result = build_or_load_faiss_index(new["chunk"], workspace / "indexes", workspace / "datasets", dataset,
                                          model_name=m["config"]["embedding_model"], batch_size=32, mode="full")
        if not result["created"]: raise ValueError("Rebuild must create a new index")
        metadata = json.loads(new["faiss_metadata"].read_text()); metadata["embedding_revision"] = inventory["embedding_revision"]
        new["faiss_metadata"].write_text(json.dumps(metadata, indent=2) + "\n")
        geometry = verify_geometry(new["faiss_index"], new["faiss_metadata"], new["chunk"])
        retriever = load_dense_retriever(new["faiss_index"], new["faiss_metadata"])
        first = json.loads(new["queries"].open().readline())
        probe = retriever.search(first["question"], 5)
        if len(probe) != 5 or not all(p.get("chunk_id") for p in probe): raise ValueError("Dense retrieval compatibility probe failed")
        record = {"historical": {key: file_fingerprint(old[key]) for key in ("corpus", "queries", "qrels")},
            "prospective": {name: {"exists": True, "fingerprint": file_fingerprint(new[ARTIFACT_KEYS[name]]), "bytes": new[ARTIFACT_KEYS[name]].stat().st_size} for name in ("faiss_index", "faiss_metadata")},
            "validation": geometry, "compatibility_probe_chunk_ids": [r["chunk_id"] for r in probe]}
        record["historical"].update({name: m["artifacts"][name]["fingerprint"] for name in ("chunks", "bm25_index", "faiss_index", "faiss_metadata")})
        inventory["datasets"][dataset] = record
        apply_index_policy(m, workspace, inventory, assets)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f: json.dump(inventory, f, indent=2)
    return inventory


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--historical-project-root",type=Path,required=True); p.add_argument("--workspace-root",type=Path,required=True); p.add_argument("--model-assets-json",type=Path,required=True); p.add_argument("--approval-record",type=Path,required=True); p.add_argument("--output-json",type=Path,required=True); a=p.parse_args()
    result=prepare_indexes(a.historical_project_root.resolve(),a.workspace_root.resolve(),a.model_assets_json.resolve(),a.approval_record.resolve(),a.output_json.resolve())
    print(json.dumps({d:r["validation"] for d,r in result["datasets"].items()}))
