"""Dense retrieval with sentence-transformers and FAISS."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from textrag_lab.datasets.status import update_faiss_profile
from textrag_lab.retrieval.base import BaseRetriever
from textrag_lab.retrieval.bm25_retriever import (
    RetrieverError,
    extract_chunk_size,
    extract_overlap,
    infer_mode_from_artifact_path,
    load_chunks,
    resolve_chunk_path,
)
from textrag_lab.fingerprints import file_fingerprint


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class DenseRetriever(BaseRetriever):
    """FAISS-backed dense retriever."""

    def __init__(self, index: Any, chunks: list[dict[str, Any]], model_name: str) -> None:
        self.index = index
        self.chunks = chunks
        self.model_name = model_name
        self.model = load_sentence_transformer(model_name)

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Return the top-k chunks by inner-product similarity."""
        if top_k <= 0:
            raise RetrieverError("Top-k must be greater than 0.")

        query_embedding = embed_texts(self.model, [query], batch_size=1)
        scores, indexes = self.index.search(query_embedding, top_k)

        results = []
        for score, index in zip(scores[0], indexes[0]):
            if index < 0:
                continue

            chunk = self.chunks[int(index)].copy()
            chunk["score"] = float(score)
            results.append(chunk)

        return results


def build_or_load_faiss_index(
    chunk_path: Path,
    indexes_dir: Path,
    datasets_dir: Path,
    dataset_id: str,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 32,
    mode: str | None = None,
) -> dict[str, Any]:
    """Build or reuse a FAISS dense index from chunk JSONL."""
    chunk_path = resolve_chunk_path(chunk_path, dataset_id)
    if not chunk_path.exists():
        raise RetrieverError(f"Chunk file not found: {chunk_path}")

    profile_mode = mode or infer_mode_from_artifact_path(chunk_path) or "unknown"
    paths = get_faiss_index_paths(indexes_dir, dataset_id, chunk_path, model_name, profile_mode)
    chunk_fingerprint = file_fingerprint(chunk_path)
    if paths["index"].exists() and paths["metadata"].exists():
        metadata = load_metadata(paths["metadata"])
        if metadata.get("chunk_fingerprint") == chunk_fingerprint:
            update_faiss_profile(
                datasets_dir, dataset_id, profile_mode,
                chunk_size=extract_chunk_size(chunk_path),
                overlap=extract_overlap(chunk_path),
                embedding_model=model_name,
                chunk_fingerprint=chunk_fingerprint,
            )
            return {
                "index_path": paths["index"],
                "metadata_path": paths["metadata"],
                "created": False,
                "chunk_count": len(metadata["chunks"]),
                "model_name": metadata["model_name"],
                "chunk_fingerprint": chunk_fingerprint,
            }

    chunks = load_chunks(chunk_path)
    model = load_sentence_transformer(model_name)
    texts = [format_chunk_text(chunk) for chunk in chunks]
    embeddings = embed_texts(model, texts, batch_size=batch_size)

    faiss = load_faiss()
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    paths["index"].parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(paths["index"]))
    write_metadata(
        paths["metadata"],
        {
            "model_name": model_name,
            "chunk_path": str(chunk_path),
            "chunk_fingerprint": chunk_fingerprint,
            "chunks": chunks,
        },
    )

    update_faiss_profile(
        datasets_dir, dataset_id, profile_mode,
        chunk_size=extract_chunk_size(chunk_path),
        overlap=extract_overlap(chunk_path),
        embedding_model=model_name,
        chunk_fingerprint=chunk_fingerprint,
    )
    return {
        "index_path": paths["index"],
        "metadata_path": paths["metadata"],
        "created": True,
        "chunk_count": len(chunks),
        "model_name": model_name,
        "chunk_fingerprint": chunk_fingerprint,
    }


def load_dense_retriever(index_path: Path, metadata_path: Path) -> DenseRetriever:
    """Load a FAISS index and its chunk metadata."""
    if not index_path.exists():
        raise RetrieverError(f"FAISS index file not found: {index_path}")
    if not metadata_path.exists():
        raise RetrieverError(f"FAISS metadata file not found: {metadata_path}")

    faiss = load_faiss()
    index = faiss.read_index(str(index_path))
    metadata = load_metadata(metadata_path)
    return DenseRetriever(index, metadata["chunks"], metadata["model_name"])


def get_faiss_index_paths(
    indexes_dir: Path,
    dataset_id: str,
    chunk_path: Path,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    mode: str | None = None,
) -> dict[str, Path]:
    """Return deterministic FAISS index and metadata paths."""
    model_id = safe_model_id(model_name)
    stem = f"faiss_{chunk_path.stem}_{model_id}"
    profile_mode = mode or infer_mode_from_artifact_path(chunk_path)
    index_dir = indexes_dir / dataset_id / profile_mode if profile_mode else indexes_dir / dataset_id
    return {
        "index": index_dir / f"{stem}.index",
        "metadata": index_dir / f"{stem}_metadata.json",
    }


def embed_texts(model: Any, texts: list[str], batch_size: int) -> Any:
    """Encode and L2-normalize texts for inner-product search."""
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.astype("float32")


def format_chunk_text(chunk: dict[str, Any]) -> str:
    """Create embedding text from title and chunk body."""
    return f"{chunk['title']}\n{chunk['text']}"


def load_metadata(path: Path) -> dict[str, Any]:
    """Load FAISS metadata JSON."""
    with path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if not isinstance(metadata.get("chunks"), list):
        raise RetrieverError(f"Invalid FAISS metadata file: {path}")
    if not isinstance(metadata.get("model_name"), str):
        raise RetrieverError(f"Invalid FAISS metadata model name: {path}")

    return metadata


def write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    """Write readable FAISS metadata JSON."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")


def faiss_matches_chunks(index_path: Path, metadata_path: Path, chunk_path: Path) -> bool:
    """Return whether FAISS metadata binds the index to current chunks."""
    if not index_path.exists() or not metadata_path.exists() or not chunk_path.exists():
        return False
    try:
        metadata = load_metadata(metadata_path)
    except (OSError, json.JSONDecodeError, RetrieverError):
        return False
    return metadata.get("chunk_fingerprint") == file_fingerprint(chunk_path)


def safe_model_id(model_name: str) -> str:
    """Convert a model name to a filesystem-safe id."""
    return (
        model_name.lower()
        .replace("/", "__")
        .replace(":", "_")
        .replace(" ", "_")
    )


def load_sentence_transformer(model_name: str) -> Any:
    """Import and load sentence-transformers only when needed."""
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as exc:
        if exc.name == "torchvision":
            raise RetrieverError(
                "Dense retrieval dependency 'torchvision' is missing in the Python "
                "environment running Streamlit. Start the app with "
                "'.\\.venv\\Scripts\\python.exe -m streamlit run app.py' or install "
                "dependencies into the active environment with "
                "'pip install -r requirements.txt'."
            ) from exc
        raise RetrieverError(
            "sentence-transformers is not installed. Run "
            "'pip install -r requirements.txt' first. If Streamlit was started from "
            "another Python environment, use "
            "'.\\.venv\\Scripts\\python.exe -m streamlit run app.py'."
        ) from exc

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except ModuleNotFoundError as exc:
        if exc.name == "torchvision":
            raise RetrieverError(
                "Dense retrieval dependency 'torchvision' is missing in the Python "
                "environment running Streamlit. Start the app with "
                "'.\\.venv\\Scripts\\python.exe -m streamlit run app.py' or install "
                "dependencies into the active environment with "
                "'pip install -r requirements.txt'."
            ) from exc
        raise
    except Exception as local_exc:
        try:
            return SentenceTransformer(model_name)
        except ModuleNotFoundError as exc:
            if exc.name == "torchvision":
                raise RetrieverError(
                    "Dense retrieval dependency 'torchvision' is missing in the Python "
                    "environment running Streamlit. Start the app with "
                    "'.\\.venv\\Scripts\\python.exe -m streamlit run app.py' or install "
                    "dependencies into the active environment with "
                    "'pip install -r requirements.txt'."
                ) from exc
            raise
        except Exception as exc:
            raise RetrieverError(
                f"Could not load embedding model '{model_name}'. The local cache "
                "was not usable and online model loading failed. Prepare the dense "
                "index once while online or use an embedding model already cached "
                f"locally. Local error: {local_exc}. Online error: {exc}"
            ) from exc


def load_faiss() -> Any:
    """Import FAISS only when needed."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    try:
        import faiss
    except ModuleNotFoundError as exc:
        raise RetrieverError(
            "faiss-cpu is not installed. Run 'pip install -r requirements.txt' first."
        ) from exc

    try:
        faiss.omp_set_num_threads(1)
    except AttributeError:
        pass
    return faiss
