"""Character-based text chunking for processed corpora."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from textrag_lab.content_equivalence import content_id_for_text
from textrag_lab.datasets.status import update_chunk_profile, update_dataset_status
from textrag_lab.fingerprints import file_fingerprint


MAX_CHUNKS_PER_DATASET = 2_000_000


class ChunkingError(Exception):
    """Raised when chunks cannot be created."""


def get_chunk_path(
    chunks_dir: Path,
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    mode: str | None = None,
) -> Path:
    """Return the deterministic chunk output path for a dataset and settings."""
    filename = f"chunk_{chunk_size}_overlap_{overlap}.jsonl"
    if mode:
        return chunks_dir / dataset_id / mode / filename
    return chunks_dir / dataset_id / filename


def create_chunks(
    corpus_path: Path,
    chunks_dir: Path,
    datasets_dir: Path,
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    mode: str | None = None,
) -> dict[str, Any]:
    """Create or reuse chunks for a processed corpus JSONL file."""
    validate_chunk_settings(chunk_size, overlap)

    if not corpus_path.exists():
        raise ChunkingError(f"Corpus file not found: {corpus_path}")

    profile_mode = mode or "unknown"
    chunk_path = get_chunk_path(chunks_dir, dataset_id, chunk_size, overlap, profile_mode)
    metadata_path = get_chunk_metadata_path(chunk_path)
    corpus_fingerprint = file_fingerprint(corpus_path)
    metadata = load_chunk_metadata(metadata_path)
    if (
        chunk_path.exists()
        and metadata.get("corpus_fingerprint") == corpus_fingerprint
        and metadata.get("chunk_fingerprint") == file_fingerprint(chunk_path)
    ):
        chunk_fingerprint = str(metadata["chunk_fingerprint"])
        chunk_count = count_jsonl_rows(chunk_path)
        update_chunk_profile(
            datasets_dir, dataset_id, profile_mode,
            chunk_size=chunk_size,
            overlap=overlap,
            chunk_count=chunk_count,
            corpus_fingerprint=corpus_fingerprint,
            chunk_fingerprint=chunk_fingerprint,
        )
        return {
            "path": chunk_path,
            "created": False,
            "chunk_count": chunk_count,
            "corpus_fingerprint": corpus_fingerprint,
            "chunk_fingerprint": chunk_fingerprint,
        }

    documents = load_corpus(corpus_path)
    expected_chunks = estimate_chunk_count(documents, chunk_size, overlap)
    if expected_chunks > MAX_CHUNKS_PER_DATASET:
        raise ChunkingError(
            f"Refusing to create {expected_chunks:,} chunks for {dataset_id}. "
            f"This usually means the processed corpus contains oversized documents. "
            f"Regenerate the dataset or increase chunk size."
        )

    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_count = write_chunks_jsonl(chunk_path, documents, chunk_size, overlap)
    chunk_fingerprint = file_fingerprint(chunk_path)
    write_chunk_metadata(metadata_path, {
        "corpus_fingerprint": corpus_fingerprint,
        "chunk_fingerprint": chunk_fingerprint,
        "chunk_count": chunk_count,
        "chunk_size": chunk_size,
        "overlap": overlap,
    })
    update_chunk_profile(
        datasets_dir, dataset_id, profile_mode,
        chunk_size=chunk_size,
        overlap=overlap,
        chunk_count=chunk_count,
        corpus_fingerprint=corpus_fingerprint,
        chunk_fingerprint=chunk_fingerprint,
    )
    update_dataset_status(
        datasets_dir, dataset_id, mode=profile_mode,
        bm25_index_created=False, faiss_index_created=False,
        chunk_size=chunk_size, overlap=overlap,
        chunk_fingerprint=chunk_fingerprint,
    )

    return {
        "path": chunk_path, "created": True, "chunk_count": chunk_count,
        "corpus_fingerprint": corpus_fingerprint,
        "chunk_fingerprint": chunk_fingerprint,
    }


def get_chunk_metadata_path(chunk_path: Path) -> Path:
    """Return the sidecar containing corpus/chunk fingerprints."""
    return chunk_path.with_name(f"{chunk_path.stem}_metadata.json")


def load_chunk_metadata(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def write_chunk_metadata(path: Path, metadata: dict[str, Any]) -> None:
    path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def chunk_matches_corpus(chunk_path: Path, corpus_path: Path) -> bool:
    """Return whether a chunk artifact is fingerprinted for the current corpus."""
    if not chunk_path.exists() or not corpus_path.exists():
        return False
    metadata = load_chunk_metadata(get_chunk_metadata_path(chunk_path))
    return bool(metadata) and (
        metadata.get("corpus_fingerprint") == file_fingerprint(corpus_path)
        and metadata.get("chunk_fingerprint") == file_fingerprint(chunk_path)
    )


def validate_chunk_settings(chunk_size: int, overlap: int) -> None:
    """Validate chunk size and overlap values."""
    if chunk_size <= 0:
        raise ChunkingError("Chunk size must be greater than 0.")

    if overlap < 0:
        raise ChunkingError("Overlap must be 0 or greater.")

    if overlap >= chunk_size:
        raise ChunkingError("Overlap must be smaller than chunk size.")


def load_corpus(corpus_path: Path) -> list[dict[str, Any]]:
    """Load corpus rows from JSONL."""
    documents = []

    with corpus_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                document = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ChunkingError(
                    f"Invalid JSON in {corpus_path} on line {line_number}: {exc}"
                ) from exc

            validate_corpus_document(document, corpus_path, line_number)
            documents.append(document)

    return documents


def validate_corpus_document(
    document: Any, corpus_path: Path, line_number: int
) -> None:
    """Validate the minimum fields required to chunk a document."""
    if not isinstance(document, dict):
        raise ChunkingError(f"Line {line_number} in {corpus_path} must be an object.")

    for field in ("id", "title", "text"):
        if not isinstance(document.get(field), str):
            raise ChunkingError(
                f"Line {line_number} in {corpus_path} must include string field '{field}'."
            )


def build_chunks(
    documents: list[dict[str, Any]], chunk_size: int, overlap: int
) -> list[dict[str, Any]]:
    """Split document text into overlapping character chunks."""
    chunks = []
    step = chunk_size - overlap

    for document in documents:
        text = document["text"]
        if not text:
            continue

        chunk_index = 1
        for start_char in range(0, len(text), step):
            end_char = min(start_char + chunk_size, len(text))
            chunk_text = text[start_char:end_char]
            if not chunk_text:
                continue

            chunks.append(
                {
                    "chunk_id": f"{document['id']}_chunk_{chunk_index:04d}",
                    "doc_id": document["id"],
                    "content_id": str(document.get("content_id") or content_id_for_text(text)),
                    "title": document["title"],
                    "text": chunk_text,
                    "start_char": start_char,
                    "end_char": end_char,
                }
            )
            chunk_index += 1

            if end_char == len(text):
                break

    return chunks


def estimate_chunk_count(
    documents: list[dict[str, Any]], chunk_size: int, overlap: int
) -> int:
    step = chunk_size - overlap
    total = 0
    for document in documents:
        text_length = len(document["text"])
        if text_length <= 0:
            continue
        total += max(1, ((text_length - 1) // step) + 1)
    return total


def iter_chunks(
    documents: list[dict[str, Any]], chunk_size: int, overlap: int
) -> Any:
    step = chunk_size - overlap
    for document in documents:
        text = document["text"]
        if not text:
            continue
        content_id = str(document.get("content_id") or content_id_for_text(text))

        chunk_index = 1
        for start_char in range(0, len(text), step):
            end_char = min(start_char + chunk_size, len(text))
            chunk_text = text[start_char:end_char]
            if not chunk_text:
                continue
            yield {
                "chunk_id": f"{document['id']}_chunk_{chunk_index:04d}",
                "doc_id": document["id"],
                "content_id": content_id,
                "title": document["title"],
                "text": chunk_text,
                "start_char": start_char,
                "end_char": end_char,
            }
            chunk_index += 1
            if end_char == len(text):
                break


def write_chunks_jsonl(
    path: Path, documents: list[dict[str, Any]], chunk_size: int, overlap: int
) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as file:
        for row in iter_chunks(documents, chunk_size, overlap):
            file.write(json.dumps(row, ensure_ascii=True))
            file.write("\n")
            count += 1
    return count


def count_jsonl_rows(path: Path) -> int:
    """Count non-empty rows in a JSONL file."""
    with path.open("r", encoding="utf-8") as file:
        return sum(1 for line in file if line.strip())


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write chunk rows to JSONL."""
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=True))
            file.write("\n")
