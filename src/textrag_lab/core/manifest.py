"""Publication-grade run manifest helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from textrag_lab.fingerprints import file_fingerprint
from textrag_lab.content_equivalence import CONTENT_EQUIVALENCE_POLICY
from textrag_lab.core.registry import default_registry_dir

if TYPE_CHECKING:
    from textrag_lab.core.experiment import ExperimentConfig

from textrag_lab.generation.providers import sanitize_base_url


MANIFEST_SCHEMA_VERSION = 2
DEFAULT_RANDOM_SEED = 20250806
PROMPT_TEMPLATE_VERSION = "textrag_lab_prompt_v1"
DEPENDENCY_NAMES = (
    "streamlit",
    "pandas",
    "matplotlib",
    "pyyaml",
    "rank-bm25",
    "sentence-transformers",
    "faiss-cpu",
    "datasets",
    "pdfplumber",
    "scipy",
    "numpy",
    "torch",
)
REQUIRED_MANIFEST_PATHS = (
    ("run_id",),
    ("random_seed",),
    ("git", "commit_sha"),
    ("git", "dirty"),
    ("runtime", "python_version"),
    ("runtime", "platform"),
    ("dependencies",),
    ("device",),
    ("dataset", "source_dataset"),
    ("dataset", "evaluation_split"),
    ("dataset", "queries_fingerprint"),
    ("dataset", "corpus_fingerprint"),
    ("dataset", "qrels_fingerprint"),
    ("query_selection", "query_ids"),
    ("query_selection", "query_ids_fingerprint"),
    ("generator", "provider"),
    ("generator", "model"),
    ("embedding", "model"),
    ("reranker", "model"),
    ("prompt", "template_version"),
    ("config",),
    ("timestamps", "started_at"),
    ("timestamps", "ended_at"),
)


def seed_everything(seed: int) -> dict[str, Any]:
    """Seed Python, NumPy, and supported optional libraries."""
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    # Setting this variable cannot change the running interpreter's hash seed.
    seeded = {"python_random": True, "python_hash_seed": str(seed), "hash_seed_effective_for_current_process": False}
    try:
        import numpy as np

        np.random.seed(seed)
        seeded["numpy"] = True
    except Exception as exc:  # noqa: BLE001 - optional dependency state belongs in manifest.
        seeded["numpy"] = False
        seeded["numpy_error"] = str(exc)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        seeded["torch"] = True
    except Exception as exc:  # noqa: BLE001 - torch is optional.
        seeded["torch"] = False
        seeded["torch_error"] = str(exc)
    return seeded


def create_run_manifest(
    *,
    project_root: Path,
    run_dir: Path,
    config: "ExperimentConfig",
    generator_mode: str,
    dataset_paths: dict[str, Path],
    readiness_paths: dict[str, Path],
    dataset_snapshot: dict[str, Any],
    seed_state: dict[str, Any],
    started_at: str,
    ended_at: str,
    query_selection: dict[str, Any] | None = None,
    resume_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a run manifest from immutable run inputs and artifact paths."""
    config_dict = config.to_dict()
    query_selection = query_selection or {}
    query_ids = list(query_selection.get("query_ids") or selected_query_ids(dataset_paths["queries"], int(config.sample_size)))
    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_dir.name,
        "random_seed": int(config.random_seed),
        "seed_state": seed_state,
        "git": git_state(project_root),
        "runtime": runtime_state(),
        "dependencies": dependency_versions(),
        "device": device_details(),
        "dataset": {
            "dataset_id": config.dataset_id,
            "dataset_mode": config.dataset_mode,
            "source_dataset": dataset_snapshot.get("source_dataset", ""),
            "source_revision": dataset_snapshot.get("source_revision", ""),
            "evaluation_split": dataset_snapshot.get("evaluation_split", ""),
            "corpus_type": dataset_snapshot.get("corpus_type", ""),
            "publication_valid": dataset_snapshot.get("publication_valid", ""),
            "corpus_path": str(dataset_paths["corpus"]),
            "queries_path": str(dataset_paths["queries"]),
            "qrels_path": str(dataset_paths["qrels"]),
            "corpus_fingerprint": dataset_snapshot.get("corpus_fingerprint", ""),
            "queries_fingerprint": dataset_snapshot.get("queries_fingerprint", ""),
            "qrels_fingerprint": dataset_snapshot.get("qrels_fingerprint", ""),
            "prepared_corpus_rows": dataset_snapshot.get("prepared_corpus_rows", ""),
            "prepared_query_rows": dataset_snapshot.get("prepared_query_rows", ""),
            "prepared_qrels_rows": dataset_snapshot.get("prepared_qrels_rows", ""),
            "dataset_validity": dataset_snapshot.get("dataset_validity", {}),
        },
        "query_selection": {
            "requested_num_questions": int(config.sample_size),
            "initial_selected_query_count": query_selection.get("initial_selected_query_count", len(query_ids)),
            "selected_query_count": len(query_ids),
            "query_ids": query_ids,
            "query_ids_fingerprint": query_ids_fingerprint(query_ids),
            "deduplicate_evaluation_queries": bool(query_selection.get("deduplicate_evaluation_queries", False)),
            "evaluation_queries_removed_as_exact_equivalents": int(query_selection.get("evaluation_queries_removed_as_exact_equivalents", 0) or 0),
            "removed_exact_equivalent_queries": query_selection.get("removed_exact_equivalent_queries", []),
        },
        "artifacts": artifact_fingerprints(readiness_paths),
        "generator": {
            "provider": generator_mode,
            "mode": config.generator_mode,
            "model": config.generator_model,
            "base_url": sanitize_base_url(config.generator_base_url) if config.generator_base_url else "",
            "api_style": config.generator_api_style or "",
            "temperature": float(config.temperature),
            "max_tokens": int(config.max_tokens),
            "revision": "",
            "digest": "",
        },
        "embedding": {
            "model": config.embedding_model,
            "package_versions": package_subset(("sentence-transformers", "torch")),
        },
        "reranker": {
            "model": config.reranker,
            "package_versions": package_subset(("sentence-transformers", "torch")),
        },
        "prompt": {
            "template_version": config.prompt_template_version or PROMPT_TEMPLATE_VERSION,
        },
        "config": config_dict,
        "execution": execution_identity(),
        "registries": {p.name: file_fingerprint(p) for p in sorted(default_registry_dir().glob("*.yaml"))},
        "outputs": {
            name: artifact_entry(run_dir / name)
            for name in ("predictions.jsonl", "retrieved_contexts.jsonl", "per_query_metrics.jsonl", "metrics.json")
        },
        "timestamps": {
            "started_at": (resume_metadata or {}).get("initial_started_at") or started_at,
            "latest_started_at": started_at,
            "ended_at": ended_at,
            "completed_at": (resume_metadata or {}).get("completed_at") or ended_at,
        },
        "resume": {
            "was_resumed": bool((resume_metadata or {}).get("was_resumed", False)),
            "resume_count": int((resume_metadata or {}).get("resume_count", 0) or 0),
            "resume_timestamps": list((resume_metadata or {}).get("resume_timestamps", []) or []),
            "initial_started_at": (resume_metadata or {}).get("initial_started_at") or started_at,
        },
    }
    manifest["warnings"] = manifest_warnings(manifest)
    manifest["manifest_complete"] = not manifest["warnings"]
    return manifest


def execution_identity() -> dict[str, Any]:
    """Fingerprint executable package source, including prompt builders and metrics.

    This also works for a wheel install. It is independent of checkout paths and
    catches dirty source changes that a Git commit identifier alone misses.
    """
    package = Path(__file__).resolve().parents[1]
    files = {p.relative_to(package).as_posix(): file_fingerprint(p) for p in sorted(package.rglob("*.py"))}
    encoded = json.dumps(files, sort_keys=True).encode("utf-8")
    return {"source_sha256": hashlib.sha256(encoded).hexdigest(), "source_files": files,
            "content_equivalence_policy": CONTENT_EQUIVALENCE_POLICY}


def write_run_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def selected_query_ids(queries_path: Path, sample_size: int) -> list[str]:
    rows = []
    if not queries_path.exists():
        return rows
    limit = max(1, sample_size)
    with queries_path.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                query_id = str(row.get("query_id") or row.get("id") or "")
                if query_id:
                    rows.append(query_id)
            if len(rows) >= limit:
                break
    return rows


def query_ids_fingerprint(query_ids: list[str]) -> str:
    digest = hashlib.sha256()
    for query_id in query_ids:
        digest.update(query_id.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def artifact_fingerprints(paths: dict[str, Path]) -> dict[str, Any]:
    return {
        "chunks": artifact_entry(paths.get("chunk")),
        "bm25_index": artifact_entry(paths.get("bm25")),
        "faiss_index": artifact_entry(paths.get("faiss_index")),
        "faiss_metadata": artifact_entry(paths.get("faiss_metadata")),
        "text_graph": artifact_entry(paths.get("graph")),
        "raptor_hierarchy": artifact_entry(paths.get("raptor_hierarchy")),
    }


def artifact_entry(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"path": "", "exists": False, "fingerprint": ""}
    exists = path.exists()
    return {
        "path": str(path),
        "exists": exists,
        "fingerprint": file_fingerprint(path) if exists and path.is_file() else "",
    }


def git_state(project_root: Path) -> dict[str, Any]:
    sha = run_git(project_root, ["rev-parse", "HEAD"])
    status = run_git(project_root, ["status", "--porcelain"])
    return {
        "commit_sha": sha,
        "dirty": bool(status.strip()) if status is not None else "",
        "status_porcelain": status or "",
        "available": bool(sha),
    }


def run_git(project_root: Path, args: list[str]) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip()


def runtime_state() -> dict[str, Any]:
    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "system": platform.system(),
        "release": platform.release(),
    }


def dependency_versions() -> dict[str, str]:
    return {name: package_version(name) for name in DEPENDENCY_NAMES}


def package_subset(names: tuple[str, ...]) -> dict[str, str]:
    return {name: package_version(name) for name in names}


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


def device_details() -> dict[str, Any]:
    details: dict[str, Any] = {
        "cpu_count": os.cpu_count(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "gpu": [],
    }
    try:
        import torch

        details["torch_available"] = True
        details["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            details["gpu"] = [
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                }
                for index in range(torch.cuda.device_count())
            ]
    except Exception as exc:  # noqa: BLE001 - optional dependency state belongs in manifest.
        details["torch_available"] = False
        details["torch_error"] = str(exc)
    return details


def manifest_warnings(manifest: dict[str, Any]) -> list[str]:
    warnings = []
    for path in REQUIRED_MANIFEST_PATHS:
        value: Any = manifest
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if value in (None, "", []):
            warnings.append("missing:" + ".".join(path))
    return warnings
