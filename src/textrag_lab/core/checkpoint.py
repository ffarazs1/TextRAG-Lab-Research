"""Durable experiment and batch checkpoints."""

from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from textrag_lab.core.experiment import ExperimentConfig
from textrag_lab.core.manifest import execution_identity, git_state, query_ids_fingerprint, utc_now
from textrag_lab.fingerprints import file_fingerprint


CHECKPOINT_SCHEMA_VERSION = 1
BATCH_CHECKPOINT_SCHEMA_VERSION = 1
STALE_RUNNING_SECONDS = 300
RESUMABLE_STATUSES = {"paused", "interrupted", "running", "pause_requested", "failed"}
ACTIVE_STATUSES = {"running", "pause_requested"}
TERMINAL_STATUSES = {"completed", "stopped"}


class ResumeCompatibilityError(Exception):
    """Raised when persisted run state no longer matches current assets."""


class ExperimentPaused(Exception):
    """Raised after a query is safely committed and the run is paused."""

    def __init__(self, run_dir: Path) -> None:
        super().__init__("Experiment paused. It can be resumed later from Resume experiment.")
        self.run_dir = run_dir


class ExperimentStopped(Exception):
    """Raised after a query is safely committed and the run is stopped."""

    def __init__(self, run_dir: Path) -> None:
        super().__init__("Experiment stopped after the current question. Partial results were preserved.")
        self.run_dir = run_dir


@dataclass
class ControlDecision:
    """Control action requested after the current query has been committed."""

    action: str = ""
    reason: str = ""


def checkpoint_path(run_dir: Path) -> Path:
    return run_dir / "checkpoint.json"


def batches_dir(project_root: Path) -> Path:
    return project_root / "runs" / "batches"


def batch_checkpoint_path(project_root: Path, batch_id: str) -> Path:
    return batches_dir(project_root) / batch_id / "batch_checkpoint.json"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON by fsyncing a temporary file then replacing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=True)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(tmp_path, path)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def canonical_fingerprint(value: Any) -> str:
    import hashlib

    encoded = json.dumps(value, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def checkpoint_metadata(
    *,
    project_root: Path,
    run_dir: Path,
    config: ExperimentConfig,
    dataset_snapshot: dict[str, Any],
    readiness_paths: dict[str, Path],
    selected_query_ids: list[str],
    started_at: str,
    resume_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a complete initial run checkpoint payload."""
    config_dict = config.to_dict()
    artifacts = artifact_fingerprints(readiness_paths)
    now = utc_now()
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "run_status": "running",
        "dataset_id": config.dataset_id,
        "dataset_mode": config.dataset_mode,
        "technique_id": config.technique_id,
        "simulation_batch_id": config.simulation_batch_id,
        "simulation_batch_name": config.simulation_batch_name,
        "simulation_name": config.simulation_name,
        "config": config_dict,
        "config_fingerprint": canonical_fingerprint(config_dict),
        "dataset_fingerprints": {
            "dataset": dataset_snapshot.get("dataset_fingerprint", ""),
            "query": dataset_snapshot.get("queries_fingerprint", ""),
            "queries": dataset_snapshot.get("queries_fingerprint", ""),
            "corpus": dataset_snapshot.get("corpus_fingerprint", ""),
            "qrels": dataset_snapshot.get("qrels_fingerprint", ""),
        },
        "artifact_fingerprints": artifacts,
        "generator_mode": config.generator_mode,
        "generator_model": config.generator_model,
        "generator_base_url": config.generator_base_url,
        "generator_api_style": config.generator_api_style,
        "embedding_model": config.embedding_model,
        "reranker": config.reranker,
        "random_seed": int(config.random_seed),
        "prompt_template_version": config.prompt_template_version,
        "total_selected_query_count": len(selected_query_ids),
        "ordered_selected_query_ids": selected_query_ids,
        "query_ids_fingerprint": query_ids_fingerprint(selected_query_ids),
        "execution": execution_identity(),
        "completed_query_ids": [],
        "next_query_position": 0,
        "completed_question_count": 0,
        "started_at": started_at,
        "initial_started_at": (resume_metadata or {}).get("initial_started_at") or started_at,
        "updated_at": now,
        "paused_at": "",
        "error": {},
        "repository": git_state(project_root),
        "process": process_identity(),
        "heartbeat_at": now,
        "was_resumed": bool((resume_metadata or {}).get("was_resumed", False)),
        "resume_count": int((resume_metadata or {}).get("resume_count", 0) or 0),
        "resume_timestamps": list((resume_metadata or {}).get("resume_timestamps", []) or []),
        "completed_at": "",
    }


def artifact_fingerprints(paths: dict[str, Path]) -> dict[str, str]:
    result = {}
    for key in (
        "chunk",
        "bm25",
        "faiss_index",
        "faiss_metadata",
        "graph",
        "raptor_hierarchy",
    ):
        path = paths.get(key)
        result[key] = file_fingerprint(path) if isinstance(path, Path) and path.exists() else ""
    return result


def process_identity() -> dict[str, Any]:
    return {
        "pid": os.getpid(),
        "hostname": socket.gethostname(),
        "started_monotonic": time.monotonic(),
    }


def write_run_checkpoint(run_dir: Path, checkpoint: dict[str, Any]) -> None:
    checkpoint["updated_at"] = utc_now()
    checkpoint["heartbeat_at"] = checkpoint["updated_at"]
    checkpoint["process"] = process_identity()
    atomic_write_json(checkpoint_path(run_dir), checkpoint)


def load_run_checkpoint(run_dir: Path) -> dict[str, Any]:
    return load_json(checkpoint_path(run_dir))


def commit_completed_query(run_dir: Path, query_id: str, total: int) -> dict[str, Any]:
    checkpoint = load_run_checkpoint(run_dir)
    completed = list(dict.fromkeys([*checkpoint.get("completed_query_ids", []), query_id]))
    checkpoint["completed_query_ids"] = completed
    checkpoint["completed_question_count"] = len(completed)
    checkpoint["next_query_position"] = len(completed)
    checkpoint["total_selected_query_count"] = int(checkpoint.get("total_selected_query_count") or total)
    checkpoint["run_status"] = "running"
    write_run_checkpoint(run_dir, checkpoint)
    return checkpoint


def mark_run_status(
    run_dir: Path,
    status: str,
    *,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checkpoint = load_run_checkpoint(run_dir)
    checkpoint["run_status"] = status
    checkpoint["updated_at"] = utc_now()
    if status == "paused":
        checkpoint["paused_at"] = checkpoint["updated_at"]
    if status == "completed":
        checkpoint["completed_at"] = checkpoint["updated_at"]
    if error is not None:
        checkpoint["error"] = error
    write_run_checkpoint(run_dir, checkpoint)
    return checkpoint


def prepare_resume_checkpoint(run_dir: Path) -> dict[str, Any]:
    checkpoint = load_run_checkpoint(run_dir)
    checkpoint["run_status"] = "running"
    checkpoint["was_resumed"] = True
    checkpoint["resume_count"] = int(checkpoint.get("resume_count", 0) or 0) + 1
    checkpoint.setdefault("resume_timestamps", []).append(utc_now())
    checkpoint["paused_at"] = ""
    write_run_checkpoint(run_dir, checkpoint)
    return checkpoint


def validate_resume_compatibility(
    project_root: Path,
    checkpoint: dict[str, Any],
    readiness_paths: dict[str, Path],
    config: ExperimentConfig,
) -> None:
    """Block resume if critical assets or frozen configuration changed."""
    expected_config_fp = str(checkpoint.get("config_fingerprint") or "")
    current_config_fp = canonical_fingerprint(config.to_dict())
    if expected_config_fp and expected_config_fp != current_config_fp:
        raise ResumeCompatibilityError("Cannot safely resume this experiment because the frozen experiment configuration has changed.")
    if checkpoint.get("query_ids_fingerprint") and checkpoint["query_ids_fingerprint"] != query_ids_fingerprint(checkpoint.get("ordered_selected_query_ids", [])):
        raise ResumeCompatibilityError("Persisted ordered query IDs have changed since the checkpoint was created.")
    if checkpoint.get("execution") and checkpoint["execution"].get("source_sha256") != execution_identity()["source_sha256"]:
        raise ResumeCompatibilityError("Executable source has changed since the checkpoint was created.")

    dataset_fp = checkpoint.get("dataset_fingerprints") or {}
    comparisons = {
        "corpus": file_fingerprint(readiness_paths["corpus"]) if readiness_paths["corpus"].exists() else "",
        "queries": file_fingerprint(readiness_paths["queries"]) if readiness_paths["queries"].exists() else "",
        "qrels": file_fingerprint(readiness_paths["qrels"]) if readiness_paths["qrels"].exists() else "",
    }
    labels = {"corpus": "prepared corpus", "queries": "prepared query", "qrels": "prepared qrels"}
    for key, current in comparisons.items():
        expected = str(dataset_fp.get(key) or dataset_fp.get("query" if key == "queries" else key) or "")
        if expected and expected != current:
            raise ResumeCompatibilityError(
                f"Cannot safely resume this experiment because the {labels[key]} artifact has changed since the checkpoint was created."
            )

    artifact_fp = checkpoint.get("artifact_fingerprints") or {}
    for key, label in (
        ("chunk", "prepared chunk"),
        ("bm25", "BM25 index"),
        ("faiss_index", "FAISS index"),
        ("faiss_metadata", "FAISS metadata"),
        ("graph", "text graph"),
        ("raptor_hierarchy", "RAPTOR hierarchy"),
    ):
        expected = str(artifact_fp.get(key) or "")
        if not expected:
            continue
        current = file_fingerprint(readiness_paths[key]) if readiness_paths[key].exists() else ""
        if expected != current:
            raise ResumeCompatibilityError(
                f"Cannot safely resume this experiment because the {label} artifact has changed since the checkpoint was created."
            )


def discover_resumable_runs(project_root: Path, *, include_stopped: bool = False) -> list[dict[str, Any]]:
    """Return selectable run checkpoints under runs/."""
    runs_dir = project_root / "runs"
    if not runs_dir.exists():
        return []
    choices = []
    for checkpoint_file in runs_dir.glob("*/checkpoint.json"):
        checkpoint = load_json(checkpoint_file)
        if not checkpoint:
            continue
        checkpoint = normalize_stale_checkpoint(checkpoint_file.parent, checkpoint)
        status = str(checkpoint.get("run_status") or "")
        if status in TERMINAL_STATUSES and not (include_stopped and status == "stopped"):
            continue
        if status not in RESUMABLE_STATUSES and not (include_stopped and status == "stopped"):
            continue
        choices.append(resume_choice(checkpoint_file.parent, checkpoint))
    return sorted(choices, key=lambda item: str(item.get("updated_at") or ""), reverse=True)


def normalize_stale_checkpoint(run_dir: Path, checkpoint: dict[str, Any]) -> dict[str, Any]:
    status = str(checkpoint.get("run_status") or "")
    if status not in ACTIVE_STATUSES:
        return checkpoint
    heartbeat = parse_timestamp_seconds(str(checkpoint.get("heartbeat_at") or ""))
    if heartbeat and time.time() - heartbeat < STALE_RUNNING_SECONDS:
        return checkpoint
    checkpoint["run_status"] = "interrupted"
    checkpoint["error"] = {
        "type": "stale_running_checkpoint",
        "message": "The previous process ended before marking the run complete.",
    }
    write_run_checkpoint(run_dir, checkpoint)
    return checkpoint


def parse_timestamp_seconds(value: str) -> float:
    from datetime import datetime, timezone

    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return 0.0


def resume_choice(run_dir: Path, checkpoint: dict[str, Any]) -> dict[str, Any]:
    completed = int(checkpoint.get("completed_question_count") or len(checkpoint.get("completed_query_ids", [])))
    total = int(checkpoint.get("total_selected_query_count") or 0)
    simulation = str(checkpoint.get("simulation_name") or "")
    batch = str(checkpoint.get("simulation_batch_name") or "")
    label_parts = [
        batch or run_dir.name,
        simulation,
        f"{checkpoint.get('dataset_id', '')} / {checkpoint.get('technique_id', '')}",
        f"{completed} / {total} questions",
        str(checkpoint.get("run_status") or ""),
        f"Updated {checkpoint.get('updated_at', '')}",
    ]
    return {
        "type": "run",
        "run_id": run_dir.name,
        "run_dir": run_dir,
        "checkpoint": checkpoint,
        "label": " | ".join(part for part in label_parts if part),
        "status": checkpoint.get("run_status", ""),
        "completed": completed,
        "total": total,
        "updated_at": checkpoint.get("updated_at", ""),
    }


def create_batch_checkpoint(
    project_root: Path,
    *,
    batch_id: str,
    batch_name: str,
    simulations: list[dict[str, Any]],
) -> dict[str, Any]:
    now = utc_now()
    checkpoint = {
        "schema_version": BATCH_CHECKPOINT_SCHEMA_VERSION,
        "batch_id": batch_id,
        "batch_name": batch_name,
        "batch_status": "running",
        "simulations": [
            {
                "name": str(item["name"]),
                "config": item["config"].to_dict() if hasattr(item.get("config"), "to_dict") else item.get("config", {}),
                "run_id": "",
                "status": "pending",
            }
            for item in simulations
        ],
        "total_simulation_count": len(simulations),
        "current_simulation_index": 0,
        "completed_simulation_names": [],
        "current_run_id": "",
        "started_at": now,
        "updated_at": now,
    }
    write_batch_checkpoint(project_root, batch_id, checkpoint)
    return checkpoint


def write_batch_checkpoint(project_root: Path, batch_id: str, checkpoint: dict[str, Any]) -> None:
    checkpoint["updated_at"] = utc_now()
    atomic_write_json(batch_checkpoint_path(project_root, batch_id), checkpoint)


def load_batch_checkpoint(project_root: Path, batch_id: str) -> dict[str, Any]:
    return load_json(batch_checkpoint_path(project_root, batch_id))


def update_batch_simulation(
    project_root: Path,
    batch_id: str,
    index: int,
    *,
    run_id: str = "",
    status: str = "",
) -> dict[str, Any]:
    checkpoint = load_batch_checkpoint(project_root, batch_id)
    simulations = checkpoint.get("simulations") or []
    if 0 <= index < len(simulations):
        if run_id:
            simulations[index]["run_id"] = run_id
            checkpoint["current_run_id"] = run_id
        if status:
            simulations[index]["status"] = status
            if status == "completed":
                name = str(simulations[index].get("name") or "")
                completed = list(checkpoint.get("completed_simulation_names") or [])
                if name and name not in completed:
                    completed.append(name)
                checkpoint["completed_simulation_names"] = completed
        checkpoint["current_simulation_index"] = index
    write_batch_checkpoint(project_root, batch_id, checkpoint)
    return checkpoint


def mark_batch_status(project_root: Path, batch_id: str, status: str) -> dict[str, Any]:
    checkpoint = load_batch_checkpoint(project_root, batch_id)
    checkpoint["batch_status"] = status
    write_batch_checkpoint(project_root, batch_id, checkpoint)
    return checkpoint


def discover_resumable_batches(project_root: Path, *, include_stopped: bool = False) -> list[dict[str, Any]]:
    choices = []
    root = batches_dir(project_root)
    if not root.exists():
        return []
    for path in root.glob("*/batch_checkpoint.json"):
        checkpoint = load_json(path)
        if not checkpoint:
            continue
        status = str(checkpoint.get("batch_status") or "")
        if status in TERMINAL_STATUSES and not (include_stopped and status == "stopped"):
            continue
        choices.append(batch_resume_choice(checkpoint))
    return sorted(choices, key=lambda item: str(item.get("updated_at") or ""), reverse=True)


def batch_resume_choice(checkpoint: dict[str, Any]) -> dict[str, Any]:
    simulations = checkpoint.get("simulations") or []
    completed = len(checkpoint.get("completed_simulation_names") or [])
    total = int(checkpoint.get("total_simulation_count") or len(simulations))
    current_index = int(checkpoint.get("current_simulation_index") or 0)
    current = simulations[current_index] if 0 <= current_index < len(simulations) else {}
    label_parts = [
        str(checkpoint.get("batch_name") or checkpoint.get("batch_id") or ""),
        f"Simulation {min(current_index + 1, total)} / {total}",
        str(current.get("name") or ""),
        f"{completed} / {total} simulations complete",
        str(checkpoint.get("batch_status") or ""),
        f"Updated {checkpoint.get('updated_at', '')}",
    ]
    return {
        "type": "batch",
        "batch_id": checkpoint.get("batch_id", ""),
        "checkpoint": checkpoint,
        "label": " | ".join(part for part in label_parts if part),
        "status": checkpoint.get("batch_status", ""),
        "completed": completed,
        "total": total,
        "updated_at": checkpoint.get("updated_at", ""),
    }
