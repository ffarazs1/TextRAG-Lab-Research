"""BM25 retrieval over chunk JSONL files."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

from textrag_lab.datasets.status import update_bm25_profile
from textrag_lab.retrieval.base import BaseRetriever
from textrag_lab.fingerprints import file_fingerprint


class RetrieverError(Exception):
    """Raised when retrieval indexes cannot be built or loaded."""


class BM25Retriever(BaseRetriever):
    """A small BM25 retriever backed by rank-bm25."""

    def __init__(self, bm25: Any, chunks: list[dict[str, Any]]) -> None:
        self.bm25 = bm25
        self.chunks = chunks

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Return the top-k chunks ranked by BM25 score."""
        if top_k <= 0:
            raise RetrieverError("Top-k must be greater than 0.")

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        ranked_indexes = sorted(
            range(len(scores)),
            key=lambda index: float(scores[index]),
            reverse=True,
        )

        results = []
        for index in ranked_indexes[:top_k]:
            chunk = self.chunks[index].copy()
            chunk["score"] = float(scores[index])
            results.append(chunk)

        return results


def build_or_load_bm25_index(
    chunk_path: Path,
    indexes_dir: Path,
    datasets_dir: Path,
    dataset_id: str,
    mode: str | None = None,
) -> dict[str, Any]:
    """Build a BM25 index from chunks or reuse the existing pickle."""
    chunk_path = resolve_chunk_path(chunk_path, dataset_id)
    if not chunk_path.exists():
        raise RetrieverError(f"Chunk file not found: {chunk_path}")

    profile_mode = mode or infer_mode_from_artifact_path(chunk_path) or "unknown"
    index_path = get_bm25_index_path(indexes_dir, dataset_id, chunk_path, profile_mode)
    metadata_path = get_bm25_metadata_path(index_path)
    chunk_fingerprint = file_fingerprint(chunk_path)
    metadata = load_index_metadata(metadata_path)
    if index_path.exists() and metadata.get("chunk_fingerprint") == chunk_fingerprint:
        update_bm25_profile(
            datasets_dir, dataset_id, profile_mode,
            chunk_size=extract_chunk_size(chunk_path),
            overlap=extract_overlap(chunk_path),
            chunk_fingerprint=chunk_fingerprint,
        )
        return {
            "path": index_path,
            "created": False,
            "chunk_count": len(load_bm25_retriever(index_path).chunks),
            "chunk_fingerprint": chunk_fingerprint,
        }

    chunks = load_chunks(chunk_path)
    tokenized_corpus = [tokenize(chunk["text"]) for chunk in chunks]
    bm25_class = get_bm25_class()
    retriever = BM25Retriever(bm25_class(tokenized_corpus), chunks)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("wb") as file:
        pickle.dump(retriever, file)
    write_index_metadata(metadata_path, {
        "chunk_path": str(chunk_path),
        "chunk_fingerprint": chunk_fingerprint,
        "chunk_count": len(chunks),
    })

    update_bm25_profile(
        datasets_dir, dataset_id, profile_mode,
        chunk_size=extract_chunk_size(chunk_path),
        overlap=extract_overlap(chunk_path),
        chunk_fingerprint=chunk_fingerprint,
    )
    return {
        "path": index_path, "created": True, "chunk_count": len(chunks),
        "chunk_fingerprint": chunk_fingerprint,
    }


def resolve_chunk_path(chunk_path: Path, dataset_id: str) -> Path:
    """Find a compatible chunk artifact when only a legacy/profileless copy exists."""
    if chunk_path.exists():
        return chunk_path
    if infer_mode_from_artifact_path(chunk_path):
        return chunk_path

    candidates = []
    if chunk_path.parent.name != dataset_id:
        candidates.append(chunk_path.parent.parent / "unknown" / chunk_path.name)
        candidates.append(chunk_path.parent.parent / chunk_path.name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return chunk_path


def load_bm25_retriever(index_path: Path) -> BM25Retriever:
    """Load a BM25 retriever pickle."""
    if not index_path.exists():
        raise RetrieverError(f"BM25 index file not found: {index_path}")

    try:
        with index_path.open("rb") as file:
            retriever = pickle.load(file)
    except ModuleNotFoundError as exc:
        raise RetrieverError(
            "Unable to load BM25 index. Install dependencies with "
            "'pip install -r requirements.txt'."
        ) from exc

    if not isinstance(retriever, BM25Retriever):
        raise RetrieverError(f"Unexpected BM25 index format: {index_path}")

    return retriever


def get_bm25_index_path(
    indexes_dir: Path, dataset_id: str, chunk_path: Path, mode: str | None = None
) -> Path:
    """Return the deterministic BM25 index path for a chunk file."""
    profile_mode = mode or infer_mode_from_artifact_path(chunk_path)
    if profile_mode:
        return indexes_dir / dataset_id / profile_mode / f"bm25_{chunk_path.stem}.pkl"
    return indexes_dir / dataset_id / f"bm25_{chunk_path.stem}.pkl"


def get_bm25_metadata_path(index_path: Path) -> Path:
    return index_path.with_name(f"{index_path.stem}_metadata.json")


def load_index_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def write_index_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def bm25_matches_chunks(index_path: Path, chunk_path: Path) -> bool:
    """Return whether BM25 metadata binds the index to current chunks."""
    if not index_path.exists() or not chunk_path.exists():
        return False
    metadata = load_index_metadata(get_bm25_metadata_path(index_path))
    return metadata.get("chunk_fingerprint") == file_fingerprint(chunk_path)


def infer_mode_from_artifact_path(path: Path) -> str | None:
    """Infer mode from chunks/<dataset>/<mode>/... style paths."""
    parent = path.parent.name
    return parent if parent in {"demo", "mini", "small", "full", "unknown"} else None


def extract_chunk_size(chunk_path: Path) -> int:
    match = re.match(r"^chunk_(\d+)_overlap_(\d+)$", chunk_path.stem)
    return int(match.group(1)) if match else 0


def extract_overlap(chunk_path: Path) -> int:
    match = re.match(r"^chunk_(\d+)_overlap_(\d+)$", chunk_path.stem)
    return int(match.group(2)) if match else 0


def load_chunks(chunk_path: Path) -> list[dict[str, Any]]:
    """Load chunk rows from JSONL."""
    chunks = []

    with chunk_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                chunk = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RetrieverError(
                    f"Invalid JSON in {chunk_path} on line {line_number}: {exc}"
                ) from exc

            validate_chunk(chunk, chunk_path, line_number)
            chunks.append(chunk)

    if not chunks:
        raise RetrieverError(f"Chunk file contains no chunks: {chunk_path}")

    return chunks


def validate_chunk(chunk: Any, chunk_path: Path, line_number: int) -> None:
    """Validate the minimum fields required for retrieval."""
    if not isinstance(chunk, dict):
        raise RetrieverError(f"Line {line_number} in {chunk_path} must be an object.")

    for field in ("chunk_id", "doc_id", "title", "text"):
        if not isinstance(chunk.get(field), str):
            raise RetrieverError(
                f"Line {line_number} in {chunk_path} must include string field '{field}'."
            )


def tokenize(text: str) -> list[str]:
    """Tokenize text for simple BM25 retrieval."""
    return re.findall(r"[a-z0-9]+", text.lower())


def get_bm25_class() -> Any:
    """Import rank-bm25 only when an index is actually built."""
    try:
        from rank_bm25 import BM25Okapi
    except ModuleNotFoundError as exc:
        raise RetrieverError(
            "rank-bm25 is not installed. Run 'pip install -r requirements.txt' first."
        ) from exc

    return BM25Okapi
