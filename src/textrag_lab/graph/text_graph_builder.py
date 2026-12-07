"""Build a lightweight local text graph from existing chunk files.

This is a transparent text-derived GraphRAG baseline. It avoids external graph
databases and expensive LLM-based graph construction.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from textrag_lab.evaluation.evidence_sufficiency import STOPWORDS
from textrag_lab.preprocessing.chunker import get_chunk_path
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_chunks


def build_text_graph(
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    max_terms_per_chunk: int = 20,
    max_chunk_edges: int = 10,
    project_root: Path | str = Path("."),
    mode: str | None = None,
) -> dict[str, Any]:
    """Build and save a JSON text graph for one chunk file."""
    root = Path(project_root)
    chunk_path = get_chunk_path(root / "chunks", dataset_id, int(chunk_size), int(overlap), mode)
    if not chunk_path.exists():
        raise RetrieverError(f"Chunk file not found for graph build: {chunk_path}")

    chunks = load_chunks(chunk_path)
    graph = make_graph_payload(
        dataset_id=dataset_id,
        chunk_size=int(chunk_size),
        overlap=int(overlap),
        chunk_path=chunk_path,
        chunks=chunks,
        max_terms_per_chunk=int(max_terms_per_chunk),
        max_chunk_edges=int(max_chunk_edges),
    )
    path = get_graph_path(dataset_id, chunk_size, overlap, root, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return {
        "path": path,
        "created": True,
        "node_count": len(graph["nodes"]),
        "edge_count": len(graph["edges"]),
        "chunk_count": len(chunks),
    }


def make_graph_payload(
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    chunk_path: Path,
    chunks: list[dict[str, Any]],
    max_terms_per_chunk: int,
    max_chunk_edges: int,
) -> dict[str, Any]:
    """Create graph nodes and edges from chunks."""
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []
    chunk_terms: dict[str, set[str]] = {}

    for chunk in chunks:
        chunk_id = str(chunk["chunk_id"])
        chunk_node_id = chunk_node(chunk_id)
        nodes[chunk_node_id] = {
            "node_id": chunk_node_id,
            "node_type": "chunk",
            "chunk_id": chunk_id,
            "doc_id": chunk.get("doc_id", ""),
            "title": chunk.get("title", ""),
            "text": chunk.get("text", ""),
        }
        terms = extract_terms(
            f"{chunk.get('title', '')} {chunk.get('text', '')}",
            max_terms_per_chunk,
        )
        chunk_terms[chunk_id] = {term for term, _ in terms}
        for term, weight in terms:
            term_id = term_node(term)
            nodes.setdefault(
                term_id,
                {
                    "node_id": term_id,
                    "node_type": "keyword",
                    "term": term,
                },
            )
            edges.append(
                {
                    "source": chunk_node_id,
                    "target": term_id,
                    "edge_type": "chunk_to_keyword",
                    "weight": float(weight),
                    "shared_terms": [term],
                }
            )
        for phrase in extract_entity_like_terms(str(chunk.get("text", "")))[:max_terms_per_chunk]:
            entity_id = entity_node(phrase)
            nodes.setdefault(
                entity_id,
                {
                    "node_id": entity_id,
                    "node_type": "entity_like_term",
                    "term": phrase,
                },
            )
            edges.append(
                {
                    "source": chunk_node_id,
                    "target": entity_id,
                    "edge_type": "chunk_to_entity_like_term",
                    "weight": 1.0,
                    "shared_terms": [phrase],
                }
            )

    chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
    for index, left_id in enumerate(chunk_ids):
        weighted_neighbors = []
        left_terms = chunk_terms.get(left_id, set())
        for right_id in chunk_ids[index + 1 :]:
            shared = sorted(left_terms & chunk_terms.get(right_id, set()))
            if shared:
                weighted_neighbors.append((right_id, shared, len(shared)))
        for right_id, shared, weight in sorted(
            weighted_neighbors,
            key=lambda item: item[2],
            reverse=True,
        )[:max_chunk_edges]:
            edges.append(
                {
                    "source": chunk_node(left_id),
                    "target": chunk_node(right_id),
                    "edge_type": "chunk_to_chunk_shared_terms",
                    "weight": float(weight),
                    "shared_terms": shared[:20],
                }
            )

    return {
        "metadata": {
            "dataset_id": dataset_id,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "chunk_path": str(chunk_path),
            "built_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "max_terms_per_chunk": max_terms_per_chunk,
            "max_chunk_edges": max_chunk_edges,
            "node_count": len(nodes),
            "edge_count": len(edges),
        },
        "nodes": list(nodes.values()),
        "edges": edges,
    }


def load_text_graph(
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    project_root: Path | str = Path("."),
    mode: str | None = None,
) -> dict[str, Any]:
    """Load a saved text graph JSON."""
    path = get_graph_path(dataset_id, chunk_size, overlap, project_root, mode)
    if not path.exists():
        raise RetrieverError(f"Text graph index not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("nodes"), list) or not isinstance(data.get("edges"), list):
        raise RetrieverError(f"Invalid text graph index format: {path}")
    return data


def graph_exists(
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    project_root: Path | str = Path("."),
    mode: str | None = None,
) -> bool:
    """Return whether a saved graph index exists."""
    return get_graph_path(dataset_id, chunk_size, overlap, project_root, mode).exists()


def get_graph_path(
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    project_root: Path | str = Path("."),
    mode: str | None = None,
) -> Path:
    """Return the deterministic text graph path."""
    root = Path(project_root)
    if mode:
        return root / "indexes" / dataset_id / mode / f"graph_chunk_{int(chunk_size)}_overlap_{int(overlap)}.json"
    return root / "indexes" / dataset_id / f"graph_chunk_{int(chunk_size)}_overlap_{int(overlap)}.json"


def extract_terms(text: str, max_terms: int) -> list[tuple[str, float]]:
    """Extract top lowercase keyword terms from text."""
    tokens = [
        token
        for token in re.findall(r"[a-z]+", text.lower())
        if len(token) >= 3 and token not in STOPWORDS
    ]
    counts = Counter(tokens)
    if not counts:
        return []
    max_count = max(counts.values())
    return [
        (term, count / max_count)
        for term, count in counts.most_common(max(1, max_terms))
    ]


def extract_entity_like_terms(text: str) -> list[str]:
    """Extract simple capitalized single or multi-word phrases."""
    phrases = []
    for match in re.finditer(r"\b(?:[A-Z][a-zA-Z0-9-]{2,})(?:\s+[A-Z][a-zA-Z0-9-]{2,}){0,3}", text):
        phrase = " ".join(match.group(0).split())
        if phrase.lower() not in STOPWORDS and phrase not in phrases:
            phrases.append(phrase)
    return phrases


def chunk_node(chunk_id: str) -> str:
    """Return graph node id for a chunk."""
    return f"chunk::{chunk_id}"


def term_node(term: str) -> str:
    """Return graph node id for a keyword."""
    return f"keyword::{term}"


def entity_node(term: str) -> str:
    """Return graph node id for an entity-like term."""
    return f"entity::{term}"
