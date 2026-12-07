#!/usr/bin/env python3
"""Hash available local model snapshots without loading weights or inference."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from textrag_lab.fingerprints import file_fingerprint


def huggingface_snapshot(cache: Path, model: str) -> dict:
    directory = cache / ("models--" + model.replace("/", "--"))
    ref = directory / "refs/main"
    result = {"model": model, "historical_identity": "UNKNOWN", "status": "MISSING", "files": []}
    if not ref.is_file():
        return result
    revision = ref.read_text().strip()
    snapshot = directory / "snapshots" / revision
    result.update(revision=revision, snapshot_path=str(snapshot))
    for path in sorted(snapshot.rglob("*")):
        if path.is_file():
            result["files"].append({"path": path.relative_to(snapshot).as_posix(), "bytes": path.stat().st_size,
                "sha256": file_fingerprint(path)})
        elif path.is_symlink():
            result.setdefault("errors", []).append(f"Broken model file: {path.relative_to(snapshot)}")
    weights = [f for f in result["files"] if f["path"].endswith((".safetensors", ".bin", ".onnx"))]
    result["status"] = "VERIFIED_LOCAL_SNAPSHOT" if weights and not result.get("errors") else "INCOMPLETE"
    result["inventory_sha256"] = hashlib.sha256(json.dumps(result["files"], sort_keys=True).encode()).hexdigest()
    return result


def ollama_snapshot(models: Path) -> dict:
    manifest = models / "manifests/registry.ollama.ai/library/llama3.1/8b"
    result = {"model": "llama3.1:8b", "historical_identity": "UNKNOWN", "status": "MISSING", "blobs": []}
    if not manifest.is_file():
        return result
    data = json.loads(manifest.read_text())
    result.update(manifest_sha256=file_fingerprint(manifest), manifest=data, manifest_path=str(manifest))
    for entry in [data["config"], *data["layers"]]:
        digest = entry["digest"]
        path = models / "blobs" / digest.replace(":", "-")
        actual = file_fingerprint(path) if path.is_file() else None
        result["blobs"].append({"digest": digest, "media_type": entry["mediaType"], "expected_bytes": entry["size"],
            "path": str(path), "actual_sha256": actual, "verified": actual == digest.split(":", 1)[1] and path.stat().st_size == entry["size"]})
    result["status"] = "VERIFIED_LOCAL_SNAPSHOT" if all(b["verified"] for b in result["blobs"]) else "INCOMPLETE"
    return result


def snapshot(output: Path, hf_cache: Path, ollama_models: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    result = {"scope": "Current local bytes only; not proof these weights were used historically. No inference or weight loading.",
        "ollama": ollama_snapshot(ollama_models),
        "embedding": huggingface_snapshot(hf_cache, "sentence-transformers/all-MiniLM-L6-v2"),
        "reranker": huggingface_snapshot(hf_cache, "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        "redistribution": "Only inventories/manifests are included. Obtain model weights under their applicable licenses; no model-weight redistribution is performed."}
    (output / "model-assets.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hf-cache", type=Path, default=Path.home() / ".cache/huggingface/hub")
    parser.add_argument("--ollama-models", type=Path, default=Path.home() / ".ollama/models")
    args = parser.parse_args()
    result = snapshot(args.output_dir, args.hf_cache, args.ollama_models)
    print(json.dumps({k: result[k]["status"] for k in ("ollama", "embedding", "reranker")}))
