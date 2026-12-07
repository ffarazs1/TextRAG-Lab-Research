"""Dataset status file management."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STATUS_FILENAME = "status.json"
PROFILE_MODES = ("demo", "mini", "small", "full")
LEGACY_PROFILE = "unknown"
PROCESSED_FILENAMES = {
    "corpus": "corpus.jsonl",
    "queries": "queries.jsonl",
    "qrels": "qrels.tsv",
}
BOOLEAN_FIELDS = (
    "downloaded",
    "processed",
    "chunks_created",
    "bm25_index_created",
    "faiss_index_created",
)
LEGACY_DATASET_ID_ALIASES = {
    "squad_mini": "squad",
    "hotpotqa_mini": "hotpotqa",
    "nq_open_mini": "nq_open",
    "triviaqa_mini": "triviaqa",
    "kilt_mini": "kilt",
    "twowiki_mini": "twowiki",
    "musique_mini": "musique",
    "openbookqa_mini": "openbookqa",
    "arc_easy_mini": "arc_easy",
    "arc_challenge_mini": "arc_challenge",
    "medmcqa_mini": "medmcqa",
    "bioasq_mini": "bioasq",
    "medqa_mini": "medqa",
    "sciq_mini": "sciq",
    "scifact_mini": "scifact",
    "fever_mini": "fever",
    "ragtruth_mini": "ragtruth",
    "legalbench_rag_mini": "legalbench_rag",
    "pubmedqa_mini": "pubmedqa",
    "beir_scifact_mini": "beir_scifact",
}


class DatasetStatusError(Exception):
    """Raised when a dataset status file cannot be loaded."""


def dataset_id_from_name(name: str) -> str:
    """Create a stable filesystem-safe dataset id from a display name."""
    if name == "ToyRAG-Demo":
        return "toyrag_demo"
    if name in {"SQuAD", "SQuAD-mini"}:
        return "squad"
    if name in {"NQ-Open", "NQ-Open-mini"}:
        return "nq_open"
    if name in {"TriviaQA", "TriviaQA-mini"}:
        return "triviaqa"
    if name in {"KILT", "KILT-mini"}:
        return "kilt"
    if name in {"HotpotQA", "HotpotQA-mini"}:
        return "hotpotqa"
    if name in {"2WikiMultiHopQA", "2WikiMultiHopQA-mini"}:
        return "twowiki"
    if name in {"MuSiQue", "MuSiQue-mini"}:
        return "musique"
    if name in {"OpenBookQA", "OpenBookQA-mini"}:
        return "openbookqa"
    if name in {"SciFact", "SciFact-mini"}:
        return "scifact"
    if name in {"PubMedQA", "PubMedQA-mini"}:
        return "pubmedqa"
    if name in {"BEIR-SciFact", "BEIR-SciFact Mini"}:
        return "beir_scifact"
    if name in {"ARC-Easy", "ARC-Easy-mini"}:
        return "arc_easy"
    if name in {"ARC-Challenge", "ARC-Challenge-mini"}:
        return "arc_challenge"
    if name in {"MedMCQA", "MedMCQA-mini"}:
        return "medmcqa"
    if name in {"BioASQ", "BioASQ-mini"}:
        return "bioasq"
    if name in {"MedQA", "MedQA-mini"}:
        return "medqa"
    if name in {"SciQ", "SciQ-mini"}:
        return "sciq"
    if name in {"FEVER", "FEVER-mini"}:
        return "fever"
    if name in {"RAGTruth", "RAGTruth-mini"}:
        return "ragtruth"
    if name in {"LegalBench-RAG", "LegalBench-RAG-mini"}:
        return "legalbench_rag"
    if name in {"CUAD", "CUAD-mini"}:
        return "cuad"
    if name in {"ContractNLI", "ContractNLI-mini"}:
        return "contractnli"
    if name in {"QASPER", "QASPER-mini"}:
        return "qasper"
    if name in {"NarrativeQA", "NarrativeQA-mini"}:
        return "narrativeqa"
    if name in {"GovReport", "GovReport-mini"}:
        return "govreport"
    if name in {"BEIR-NFCorpus", "BEIR-NFCorpus Mini"}:
        return "beir_nfcorpus"
    if name in {"BEIR-FiQA", "BEIR-FiQA Mini"}:
        return "beir_fiqa"
    if name in {"BEIR-ArguAna", "BEIR-ArguAna Mini"}:
        return "beir_arguana"
    if name in {"BEIR-TREC-COVID", "BEIR-TREC-COVID Mini"}:
        return "beir_trec_covid"

    dataset_id = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return dataset_id or "dataset"


def get_status_path(datasets_dir: Path, dataset_id: str) -> Path:
    """Return the status file path for a dataset id."""
    return datasets_dir / canonical_dataset_id(dataset_id) / STATUS_FILENAME


def processed_dir_for_mode(datasets_dir: Path, dataset_id: str, mode: str) -> Path:
    """Return the processed directory for one explicit dataset profile."""
    return datasets_dir / canonical_dataset_id(dataset_id) / str(mode) / "processed"


def processed_paths_for_mode(datasets_dir: Path, dataset_id: str, mode: str) -> dict[str, Path]:
    """Return corpus/query/qrels paths for one explicit dataset profile."""
    processed_dir = processed_dir_for_mode(datasets_dir, dataset_id, mode)
    return {key: processed_dir / filename for key, filename in PROCESSED_FILENAMES.items()}


def legacy_processed_dir(datasets_dir: Path, dataset_id: str) -> Path:
    """Return the pre-profile processed directory, if present."""
    return datasets_dir / canonical_dataset_id(dataset_id) / "processed"


def legacy_processed_paths(datasets_dir: Path, dataset_id: str) -> dict[str, Path]:
    """Return legacy shared processed paths without assigning them to a profile."""
    processed_dir = legacy_processed_dir(datasets_dir, dataset_id)
    return {key: processed_dir / filename for key, filename in PROCESSED_FILENAMES.items()}


def has_legacy_processed_files(datasets_dir: Path, dataset_id: str) -> bool:
    """Return whether old datasets/<id>/processed files are present."""
    return any(path.exists() for path in legacy_processed_paths(datasets_dir, dataset_id).values())


def mode_for_sample_size(sample_size: int | None) -> str:
    """Infer a profile only for legacy callers that did not pass mode."""
    if sample_size is None:
        return "full"
    if int(sample_size) <= 20:
        return "demo"
    if int(sample_size) >= 500:
        return "small"
    return "mini"


def canonical_dataset_id(dataset_id: str) -> str:
    """Return the current dataset id for a legacy or current id."""
    text = str(dataset_id).strip()
    return LEGACY_DATASET_ID_ALIASES.get(text, text)


def create_default_status(status_path: Path, dataset_id: str | None = None) -> dict[str, Any]:
    """Create a missing profile-based status file."""
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status = default_status(dataset_id or status_path.parent.name)
    save_dataset_status(status_path, status)
    return status


def default_status(dataset_id: str) -> dict[str, Any]:
    """Return an empty multi-profile status object."""
    return {
        "dataset_id": dataset_id,
        "profiles": {mode: default_profile(mode) for mode in PROFILE_MODES},
        "active_profile": "mini",
    }


def default_profile(mode: str) -> dict[str, Any]:
    """Return an empty status profile."""
    return {
        "mode": mode,
        "sample_size": None,
        "corpus_rows": None,
        "query_rows": None,
        "qrels_rows": None,
        "corpus_fingerprint": "",
        "processed_ready": False,
        "chunks": {},
        "bm25": {},
        "faiss": {},
        "graph": {},
        "raptor": {},
        "federated": {},
        "dataset_validity": {},
        "last_prepared_at": "",
    }


def load_dataset_status(datasets_dir: Path, dataset_id: str) -> dict[str, Any]:
    """Load one dataset status, creating a default file when it is missing."""
    dataset_id = canonical_dataset_id(dataset_id)
    status_path = get_status_path(datasets_dir, dataset_id)

    if not status_path.exists():
        return create_default_status(status_path, dataset_id)

    try:
        with status_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise DatasetStatusError(
            f"Invalid JSON in dataset status file {status_path}: {exc}"
        ) from exc

    return normalize_status(data, status_path, dataset_id)


def load_all_dataset_statuses(
    datasets_dir: Path, dataset_entries: list[Any]
) -> dict[str, dict[str, Any]]:
    """Load statuses for every registered dataset."""
    statuses: dict[str, dict[str, Any]] = {}

    for dataset_entry in dataset_entries:
        if isinstance(dataset_entry, dict):
            dataset_name = str(
                dataset_entry.get("name")
                or dataset_entry.get("display_name")
                or dataset_entry.get("dataset_id")
                or dataset_entry.get("id")
                or ""
            )
            dataset_id = str(
                dataset_entry.get("dataset_id")
                or dataset_entry.get("id")
                or dataset_id_from_name(dataset_name)
            )
        else:
            dataset_name = str(dataset_entry)
            dataset_id = dataset_id_from_name(dataset_name)

        canonical_id = canonical_dataset_id(dataset_id)
        statuses[canonical_id] = {
            "id": canonical_id,
            "name": dataset_name,
            "status": load_dataset_status(datasets_dir, canonical_id),
        }

    return statuses


def normalize_status(data: Any, status_path: Path, dataset_id: str | None = None) -> dict[str, Any]:
    """Validate status data and convert legacy flat files to profiles."""
    if not isinstance(data, dict):
        raise DatasetStatusError(
            f"Dataset status file {status_path} must contain a JSON object."
        )

    if isinstance(data.get("profiles"), dict):
        return normalize_profile_status(data, status_path, dataset_id or status_path.parent.name)
    return migrate_legacy_status(data, dataset_id or status_path.parent.name)


def normalize_profile_status(
    data: dict[str, Any], status_path: Path, dataset_id: str
) -> dict[str, Any]:
    """Normalize a profile-based status object."""
    status = default_status(canonical_dataset_id(str(data.get("dataset_id") or dataset_id)))
    profiles = data.get("profiles") or {}
    if not isinstance(profiles, dict):
        raise DatasetStatusError(f"Field 'profiles' in {status_path} must be an object.")

    for mode in PROFILE_MODES:
        status["profiles"][mode] = normalize_profile(profiles.get(mode), mode)

    for key, value in profiles.items():
        key_text = str(key)
        if key_text in status["profiles"]:
            continue
        status["profiles"][key_text] = normalize_profile(value, key_text)

    active = data.get("active_profile", "mini")
    status["active_profile"] = str(active) if str(active) in status["profiles"] else "mini"
    return status


def normalize_profile(value: Any, mode: str) -> dict[str, Any]:
    """Normalize one profile dict."""
    profile = default_profile(mode)
    if not isinstance(value, dict):
        return profile

    profile["mode"] = str(value.get("mode") or mode)
    for field in ("sample_size", "corpus_rows", "query_rows", "qrels_rows"):
        profile[field] = optional_int(value.get(field))
    profile["corpus_fingerprint"] = text(value.get("corpus_fingerprint"))
    profile["processed_ready"] = bool(value.get("processed_ready", value.get("processed", False)))
    for field in ("chunks", "bm25", "faiss", "graph", "raptor", "federated"):
        item = value.get(field, {})
        profile[field] = item if isinstance(item, dict) else {}
    validity = value.get("dataset_validity", {})
    profile["dataset_validity"] = validity if isinstance(validity, dict) else {}
    profile["last_prepared_at"] = text(
        value.get("last_prepared_at") or value.get("last_prepared") or value.get("prepared_at")
    )
    return profile


def migrate_legacy_status(data: dict[str, Any], dataset_id: str) -> dict[str, Any]:
    """Return a new status object with legacy flat fields under unknown/mode."""
    status = default_status(dataset_id)
    mode = str(data.get("mode") or data.get("prepared_mode") or LEGACY_PROFILE)
    if mode not in status["profiles"]:
        status["profiles"][mode] = default_profile(mode)
    profile = status["profiles"][mode]
    profile["sample_size"] = optional_int(data.get("sample_size"))
    profile["corpus_fingerprint"] = text(data.get("corpus_fingerprint"))
    profile["processed_ready"] = bool(data.get("processed", False))
    profile["last_prepared_at"] = text(data.get("last_prepared_at") or data.get("last_prepared"))
    chunk_count = optional_int(data.get("chunk_count"))
    chunk_fingerprint = text(data.get("chunk_fingerprint"))
    if bool(data.get("chunks_created", False)) or chunk_fingerprint:
        profile["chunks"]["legacy"] = {
            "chunk_size": optional_int(data.get("chunk_size")),
            "overlap": optional_int(data.get("overlap")),
            "chunk_count": chunk_count,
            "chunk_fingerprint": chunk_fingerprint,
            "corpus_fingerprint": profile["corpus_fingerprint"],
            "ready": bool(data.get("chunks_created", False)),
            "legacy": True,
        }
    if bool(data.get("bm25_index_created", False)) or chunk_fingerprint:
        profile["bm25"]["legacy"] = {
            "ready": bool(data.get("bm25_index_created", False)),
            "chunk_fingerprint": chunk_fingerprint,
            "legacy": True,
        }
    if bool(data.get("faiss_index_created", False)) or chunk_fingerprint:
        profile["faiss"]["legacy"] = {
            "ready": bool(data.get("faiss_index_created", False)),
            "chunk_fingerprint": chunk_fingerprint,
            "legacy": True,
        }
    status["active_profile"] = mode
    return status


def save_dataset_status(status_path: Path, status: dict[str, Any]) -> None:
    """Write a dataset status file as readable JSON."""
    with status_path.open("w", encoding="utf-8") as file:
        json.dump(status, file, indent=2)
        file.write("\n")


def update_dataset_status(
    datasets_dir: Path,
    dataset_id: str,
    *,
    mode: str | None = None,
    **updates: Any,
) -> dict[str, Any]:
    """Update selected status fields for one profile."""
    status = load_dataset_status(datasets_dir, dataset_id)
    profile_mode = mode or updates.pop("prepared_mode", None) or status.get("active_profile") or LEGACY_PROFILE
    profile_mode = str(profile_mode)
    profile = ensure_profile(status, profile_mode)
    status["active_profile"] = profile_mode

    if "downloaded" in updates:
        updates.pop("downloaded")
    if "processed" in updates:
        profile["processed_ready"] = bool(updates.pop("processed"))
    if "processed_ready" in updates:
        profile["processed_ready"] = bool(updates.pop("processed_ready"))

    for field in ("sample_size", "corpus_rows", "query_rows", "qrels_rows"):
        if field in updates:
            profile[field] = optional_int(updates.pop(field))
    if "corpus_fingerprint" in updates:
        profile["corpus_fingerprint"] = text(updates.pop("corpus_fingerprint"))
    if "dataset_validity" in updates:
        validity = updates.pop("dataset_validity")
        profile["dataset_validity"] = validity if isinstance(validity, dict) else {}
    if "last_prepared_at" in updates:
        profile["last_prepared_at"] = text(updates.pop("last_prepared_at"))
    elif "last_prepared" in updates:
        profile["last_prepared_at"] = text(updates.pop("last_prepared"))

    update_asset_profiles(profile, updates)

    unknown = sorted(set(updates) - set(BOOLEAN_FIELDS) - {"chunk_fingerprint", "chunk_count"})
    if unknown:
        raise DatasetStatusError(f"Unknown dataset status field(s): {', '.join(unknown)}")

    save_dataset_status(get_status_path(datasets_dir, dataset_id), status)
    return status


def ensure_profile(status: dict[str, Any], mode: str) -> dict[str, Any]:
    profiles = status.setdefault("profiles", {})
    if mode not in profiles or not isinstance(profiles[mode], dict):
        profiles[mode] = default_profile(mode)
    return profiles[mode]


def update_processed_profile(
    datasets_dir: Path,
    dataset_id: str,
    mode: str,
    *,
    sample_size: int | None = None,
    corpus_rows: int | None = None,
    query_rows: int | None = None,
    qrels_rows: int | None = None,
    corpus_fingerprint: str = "",
    last_prepared_at: str | None = None,
) -> dict[str, Any]:
    """Mark one dataset mode as processed."""
    return update_dataset_status(
        datasets_dir,
        dataset_id,
        mode=mode,
        processed=True,
        sample_size=sample_size,
        corpus_rows=corpus_rows,
        query_rows=query_rows,
        qrels_rows=qrels_rows,
        corpus_fingerprint=corpus_fingerprint,
        last_prepared_at=last_prepared_at or utc_now(),
    )


def update_chunk_profile(
    datasets_dir: Path,
    dataset_id: str,
    mode: str,
    *,
    chunk_size: int,
    overlap: int,
    chunk_count: int,
    corpus_fingerprint: str,
    chunk_fingerprint: str,
    ready: bool = True,
) -> dict[str, Any]:
    """Record one chunk profile."""
    return update_dataset_status(
        datasets_dir,
        dataset_id,
        mode=mode,
        chunks_created=ready,
        chunk_size=chunk_size,
        overlap=overlap,
        chunk_count=chunk_count,
        corpus_fingerprint=corpus_fingerprint,
        chunk_fingerprint=chunk_fingerprint,
    )


def update_bm25_profile(
    datasets_dir: Path,
    dataset_id: str,
    mode: str,
    *,
    chunk_size: int,
    overlap: int,
    chunk_fingerprint: str,
    ready: bool = True,
) -> dict[str, Any]:
    """Record one BM25 profile."""
    return update_dataset_status(
        datasets_dir,
        dataset_id,
        mode=mode,
        bm25_index_created=ready,
        chunk_size=chunk_size,
        overlap=overlap,
        chunk_fingerprint=chunk_fingerprint,
    )


def update_faiss_profile(
    datasets_dir: Path,
    dataset_id: str,
    mode: str,
    *,
    chunk_size: int,
    overlap: int,
    embedding_model: str,
    chunk_fingerprint: str,
    ready: bool = True,
) -> dict[str, Any]:
    """Record one FAISS profile."""
    return update_dataset_status(
        datasets_dir,
        dataset_id,
        mode=mode,
        faiss_index_created=ready,
        chunk_size=chunk_size,
        overlap=overlap,
        embedding_model=embedding_model,
        chunk_fingerprint=chunk_fingerprint,
    )


def update_asset_profiles(profile: dict[str, Any], updates: dict[str, Any]) -> None:
    """Apply legacy boolean updates to the appropriate profile maps."""
    chunk_size = optional_int(updates.pop("chunk_size", None))
    overlap = optional_int(updates.pop("overlap", None))
    chunk_fingerprint = text(updates.get("chunk_fingerprint"))
    chunk_count = optional_int(updates.get("chunk_count"))
    key = chunk_profile_key(chunk_size, overlap) if chunk_size is not None and overlap is not None else "legacy"

    if "chunks_created" in updates:
        ready = bool(updates.pop("chunks_created"))
        profile.setdefault("chunks", {})[key] = {
            "chunk_size": chunk_size,
            "overlap": overlap,
            "chunk_count": chunk_count,
            "corpus_fingerprint": profile.get("corpus_fingerprint", ""),
            "chunk_fingerprint": chunk_fingerprint,
            "ready": ready,
        }
    if "bm25_index_created" in updates:
        ready = bool(updates.pop("bm25_index_created"))
        profile.setdefault("bm25", {})[key] = {
            "ready": ready,
            "chunk_fingerprint": chunk_fingerprint,
        }
    if "faiss_index_created" in updates:
        ready = bool(updates.pop("faiss_index_created"))
        model = text(updates.pop("embedding_model", ""))
        faiss_key = faiss_profile_key(chunk_size, overlap, model) if model else key
        profile.setdefault("faiss", {})[faiss_key] = {
            "ready": ready,
            "embedding_model": model,
            "chunk_fingerprint": chunk_fingerprint,
        }


def get_profile_status(status: dict[str, Any], mode: str | None = None) -> dict[str, Any]:
    """Return a profile from normalized status."""
    selected = str(mode or status.get("active_profile") or "mini")
    return normalize_profile((status.get("profiles") or {}).get(selected), selected)


def chunk_profile_key(chunk_size: int | None, overlap: int | None) -> str:
    return f"{chunk_size}_{overlap}" if chunk_size is not None and overlap is not None else "legacy"


def faiss_profile_key(chunk_size: int | None, overlap: int | None, model_name: str) -> str:
    model_id = model_name.split("/")[-1] if model_name else ""
    return f"{chunk_profile_key(chunk_size, overlap)}__{model_id.lower()}"


def optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
