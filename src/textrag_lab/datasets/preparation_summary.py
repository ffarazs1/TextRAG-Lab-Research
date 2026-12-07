"""Backward-compatible Dataset Manager preparation summaries."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from textrag_lab.datasets.status import legacy_processed_dir, processed_dir_for_mode


CHUNK_PATTERN = re.compile(r"^chunk_(\d+)_overlap_(\d+)\.jsonl$")
BM25_PATTERN = re.compile(r"^bm25_chunk_(\d+)_overlap_(\d+)\.pkl$")
FAISS_PATTERN = re.compile(
    r"^faiss_chunk_(\d+)_overlap_(\d+)_(.+)\.index$"
)


def build_dataset_preparation_summary(
    project_root: Path, dataset_id: str, mode: str | None = None
) -> dict[str, Any]:
    """Return recorded preparation metadata with filesystem fallbacks."""
    dataset_dir = project_root / "datasets" / dataset_id
    status = load_json_object(dataset_dir / "status.json")
    selected_mode = mode or str(status.get("active_profile") or "mini")
    processed_dir = (
        legacy_processed_dir(project_root / "datasets", dataset_id)
        if selected_mode == "unknown"
        else processed_dir_for_mode(project_root / "datasets", dataset_id, selected_mode)
    )
    profile = get_profile(status, selected_mode)
    report = load_json_object(dataset_dir / f"build_report_{selected_mode}.json")
    if not report:
        report = load_json_object(dataset_dir / "build_report.json")

    corpus_path = processed_dir / "corpus.jsonl"
    queries_path = processed_dir / "queries.jsonl"
    qrels_path = processed_dir / "qrels.tsv"
    report_status = str(report.get("status", "")).lower()
    usable_report = report if not report_status or report_status in {"success", "complete", "completed"} else {}
    corpus_rows = recorded_int(profile, usable_report, "corpus_rows")
    query_rows = recorded_int(profile, usable_report, "query_rows")
    qrels_rows = recorded_int(profile, usable_report, "qrels_rows")
    if corpus_rows is None:
        corpus_rows = count_nonempty_lines(corpus_path)
    if query_rows is None:
        query_rows = count_nonempty_lines(queries_path)
    if qrels_rows is None:
        qrels_rows = count_qrels_rows(qrels_path)

    chunk_dir = project_root / "chunks" / dataset_id / selected_mode
    index_dir = project_root / "indexes" / dataset_id / selected_mode
    legacy_chunk_dir = project_root / "chunks" / dataset_id
    legacy_index_dir = project_root / "indexes" / dataset_id
    chunk_files = sorted_existing_files(chunk_dir, "chunk_*.jsonl")
    bm25_files = sorted_existing_files(index_dir, "bm25_chunk_*.pkl")
    faiss_files = sorted_existing_files(index_dir, "faiss_chunk_*.index")
    if selected_mode == "unknown":
        chunk_files.extend(sorted_existing_files(legacy_chunk_dir, "chunk_*.jsonl"))
        bm25_files.extend(sorted_existing_files(legacy_index_dir, "bm25_chunk_*.pkl"))
        faiss_files.extend(sorted_existing_files(legacy_index_dir, "faiss_chunk_*.index"))
    chunk_count = profile_chunk_count(profile) or recorded_int(profile, usable_report, "chunk_count")
    if chunk_count is None:
        chunk_count = count_nonempty_lines(latest_file(chunk_files))

    mode_text = first_text(profile, ("mode",)) or first_text(
        usable_report, ("prepared_mode", "mode")
    ) or selected_mode
    last_prepared = first_text(profile, ("last_prepared_at", "last_prepared", "prepared_at")) or first_text(
        usable_report, ("build_end_time", "last_prepared", "prepared_at")
    )
    if not last_prepared:
        candidates = [
            corpus_path,
            queries_path,
            qrels_path,
            *chunk_files,
            *bm25_files,
            *faiss_files,
        ]
        existing = [path for path in candidates if path and path.exists()]
        if existing:
            last_prepared = datetime.fromtimestamp(
                max(path.stat().st_mtime for path in existing)
            ).strftime("%Y-%m-%d %H:%M:%S")

    return {
        "dataset_id": dataset_id,
        "selected_profile": selected_mode,
        "prepared_mode": format_prepared_mode(mode_text, query_rows),
        "corpus_rows": display_count(corpus_rows),
        "query_rows": display_count(query_rows),
        "qrels_rows": display_count(qrels_rows),
        "chunk_count": display_count(chunk_count),
        "chunk_profile": format_recorded_profiles(profile.get("chunks"), chunk_files, CHUNK_PATTERN),
        "bm25_profile": format_recorded_profiles(profile.get("bm25"), bm25_files, BM25_PATTERN),
        "faiss_profile": format_recorded_profiles(profile.get("faiss"), faiss_files, FAISS_PATTERN, faiss=True),
        "last_prepared": last_prepared or "unknown",
    }


def get_profile(status: dict[str, Any], mode: str) -> dict[str, Any]:
    profiles = status.get("profiles")
    if isinstance(profiles, dict):
        profile = profiles.get(mode)
        return profile if isinstance(profile, dict) else {}
    if mode == str(status.get("mode") or "unknown"):
        return status
    return {}


def profile_chunk_count(profile: dict[str, Any]) -> int | None:
    chunks = profile.get("chunks")
    if not isinstance(chunks, dict):
        return None
    for value in chunks.values():
        if isinstance(value, dict) and value.get("ready"):
            count = recorded_int(value, {}, "chunk_count")
            if count is not None:
                return count
    return None


def format_recorded_profiles(
    recorded: Any,
    paths: list[Path],
    pattern: re.Pattern[str],
    *,
    faiss: bool = False,
) -> str:
    labels: list[str] = []
    if isinstance(recorded, dict):
        for key, value in recorded.items():
            if isinstance(value, dict) and value.get("ready"):
                label = str(key).replace("_", "/")
                if label == "legacy" and any(existing != "legacy" for existing in labels):
                    continue
                if faiss and value.get("embedding_model"):
                    label = f"{label} · {Path(str(value['embedding_model'])).name}"
                if label not in labels:
                    labels.append(label)
        if any(label != "legacy" for label in labels):
            labels = [label for label in labels if label != "legacy"]
    fallback = format_faiss_profiles(paths) if faiss else format_profiles(paths, pattern)
    if fallback != "Missing":
        for label in fallback.split(", "):
            if label not in labels:
                labels.append(label)
    return ", ".join(labels) if labels else "Missing"


def load_json_object(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def recorded_int(status: dict[str, Any], report: dict[str, Any], key: str) -> int | None:
    for source in (status, report):
        value = source.get(key)
        if isinstance(value, bool):
            continue
        try:
            if value is not None:
                return max(0, int(value))
        except (TypeError, ValueError):
            continue
    return None


def count_nonempty_lines(path: Path | None) -> int | None:
    if path is None or not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            return sum(1 for line in file if line.strip())
    except OSError:
        return None


def count_qrels_rows(path: Path) -> int | None:
    count = count_nonempty_lines(path)
    if count is None:
        return None
    return max(0, count - 1)


def sorted_existing_files(directory: Path, pattern: str) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        (path for path in directory.glob(pattern) if path.is_file()),
        key=lambda path: (path.stat().st_mtime, path.name),
        reverse=True,
    )


def latest_file(paths: list[Path]) -> Path | None:
    return paths[0] if paths else None


def format_profiles(paths: list[Path], pattern: re.Pattern[str]) -> str:
    profiles: list[str] = []
    for path in paths:
        match = pattern.match(path.name)
        if match:
            profile = f"{match.group(1)}/{match.group(2)}"
            if profile not in profiles:
                profiles.append(profile)
    return ", ".join(profiles) if profiles else "Missing"


def format_faiss_profiles(paths: list[Path]) -> str:
    profiles: list[str] = []
    for path in paths:
        match = FAISS_PATTERN.match(path.name)
        if match:
            profile = f"{match.group(1)}/{match.group(2)} · {match.group(3)}"
            if profile not in profiles:
                profiles.append(profile)
    return ", ".join(profiles) if profiles else "Missing"


def first_text(source: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = source.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def format_prepared_mode(mode: str, query_rows: int | None) -> str:
    normalized = mode.lower().strip()
    if normalized == "full":
        return "full"
    if normalized in {"demo", "mini", "small"}:
        if query_rows is None:
            return normalized
        return f"{normalized} ({query_rows} queries)"
    return "unknown"


def display_count(value: int | None) -> int | str:
    return value if value is not None else "Missing"
