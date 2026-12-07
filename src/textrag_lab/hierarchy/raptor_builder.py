"""Build lightweight RAPTOR-style hierarchies over local text chunks.

This is a transparent RAPTOR-style baseline. It uses local chunk grouping and
extractive or placeholder summaries rather than the full RAPTOR clustering and
recursive LLM summarization pipeline.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from textrag_lab.evaluation.evidence_sufficiency import STOPWORDS
from textrag_lab.preprocessing.chunker import get_chunk_path
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_chunks, tokenize


def build_raptor_hierarchy(
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    grouping_mode: str = "sequential_grouping",
    summary_mode: str = "extractive",
    group_size: int = 5,
    max_levels: int = 2,
    project_root: Path | str = Path("."),
    generator: Any | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Build and save a RAPTOR-style hierarchy JSON for one chunk file."""
    root = Path(project_root)
    chunk_path = get_chunk_path(root / "chunks", dataset_id, int(chunk_size), int(overlap), mode)
    if not chunk_path.exists():
        raise RetrieverError(f"Chunk file not found for RAPTOR hierarchy build: {chunk_path}")

    chunks = load_chunks(chunk_path)
    hierarchy = make_hierarchy_payload(
        dataset_id=dataset_id,
        chunk_size=int(chunk_size),
        overlap=int(overlap),
        chunk_path=chunk_path,
        chunks=chunks,
        grouping_mode=grouping_mode,
        summary_mode=summary_mode,
        group_size=max(2, int(group_size)),
        max_levels=max(1, min(4, int(max_levels))),
        generator=generator,
    )
    path = get_raptor_hierarchy_path(dataset_id, chunk_size, overlap, root, mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(hierarchy, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    metadata = hierarchy["metadata"]
    return {
        "path": path,
        "created": True,
        "node_count": int(metadata["node_count"]),
        "edge_count": int(metadata["edge_count"]),
        "hierarchy_levels": int(metadata["hierarchy_levels"]),
        "chunk_count": len(chunks),
    }


def make_hierarchy_payload(
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    chunk_path: Path,
    chunks: list[dict[str, Any]],
    grouping_mode: str,
    summary_mode: str,
    group_size: int,
    max_levels: int,
    generator: Any | None = None,
) -> dict[str, Any]:
    """Create hierarchy nodes and parent-child edges from chunks."""
    if grouping_mode not in {"sequential_grouping", "embedding_grouping"}:
        raise RetrieverError("grouping_mode must be sequential_grouping or embedding_grouping.")
    if summary_mode not in {"extractive", "mock_summary", "generator_summary"}:
        raise RetrieverError("summary_mode must be extractive, mock_summary, or generator_summary.")

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    current_level_nodes: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        node_id = leaf_node_id(str(chunk["chunk_id"]))
        node = {
            "node_id": node_id,
            "node_type": "leaf_chunk",
            "text": str(chunk.get("text", "")),
            "children": [],
            "level": 0,
            "metadata": {
                "chunk_id": str(chunk.get("chunk_id", "")),
                "doc_id": str(chunk.get("doc_id", "")),
                "title": str(chunk.get("title", "")),
                "source_index": index,
            },
        }
        nodes.append(node)
        current_level_nodes.append(node)

    fallback_grouping = False
    effective_grouping = grouping_mode
    for level in range(1, max_levels + 1):
        if len(current_level_nodes) <= 1:
            break
        groups = group_nodes(current_level_nodes, group_size, grouping_mode)
        if grouping_mode == "embedding_grouping":
            fallback_grouping = True
            effective_grouping = "sequential_grouping"
        parent_nodes: list[dict[str, Any]] = []
        for group_index, group in enumerate(groups):
            if not group:
                continue
            node_type = "root_summary" if len(groups) == 1 or level == max_levels else "summary_node"
            node_id = f"raptor_l{level}_{group_index}"
            child_ids = [str(child["node_id"]) for child in group]
            summary_text = summarize_group(group, summary_mode, generator)
            parent = {
                "node_id": node_id,
                "node_type": node_type,
                "text": summary_text,
                "children": child_ids,
                "level": level,
                "metadata": {
                    "child_count": len(child_ids),
                    "summary_mode": summary_mode,
                    "grouping_mode": effective_grouping,
                },
            }
            nodes.append(parent)
            parent_nodes.append(parent)
            for child_id in child_ids:
                edges.append(
                    {
                        "source": node_id,
                        "target": child_id,
                        "edge_type": "parent_child",
                        "level": level,
                    }
                )
        current_level_nodes = parent_nodes

    hierarchy_levels = max((int(node["level"]) for node in nodes), default=0) + 1
    return {
        "metadata": {
            "dataset_id": dataset_id,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "chunk_path": str(chunk_path),
            "built_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "grouping_mode": effective_grouping,
            "requested_grouping_mode": grouping_mode,
            "embedding_grouping_fallback": fallback_grouping,
            "summary_mode": summary_mode,
            "group_size": group_size,
            "max_levels": max_levels,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "hierarchy_levels": hierarchy_levels,
        },
        "nodes": nodes,
        "edges": edges,
    }


def group_nodes(
    nodes: list[dict[str, Any]],
    group_size: int,
    grouping_mode: str,
) -> list[list[dict[str, Any]]]:
    """Group nodes for the next hierarchy level."""
    if grouping_mode == "embedding_grouping":
        # First version avoids mandatory heavy clustering dependencies. If a
        # future embedding utility is added here, keep the sequential fallback.
        return sequential_groups(nodes, group_size)
    return sequential_groups(nodes, group_size)


def sequential_groups(nodes: list[dict[str, Any]], group_size: int) -> list[list[dict[str, Any]]]:
    """Group nodes in existing order."""
    return [nodes[index : index + group_size] for index in range(0, len(nodes), group_size)]


def summarize_group(
    group: list[dict[str, Any]],
    summary_mode: str,
    generator: Any | None = None,
) -> str:
    """Summarize a group with deterministic fallbacks."""
    child_texts = [str(node.get("text", "")) for node in group]
    if summary_mode == "mock_summary":
        child_labels = ", ".join(str(node.get("node_id", "")) for node in group[:5])
        return f"Mock RAPTOR summary covering {len(group)} child nodes: {child_labels}."
    if summary_mode == "generator_summary" and generator is not None:
        try:
            return str(generator.generate(build_summary_prompt(child_texts))).strip()
        except Exception:
            pass
    return extractive_summary(child_texts)


def build_summary_prompt(child_texts: list[str]) -> str:
    """Build a compact summarization prompt for parent hierarchy nodes."""
    context = "\n\n".join(text[:1200] for text in child_texts[:8])
    return (
        "Summarize the following evidence chunks for retrieval. Keep key facts, "
        "entities, and relationships. Use 3 concise sentences or fewer.\n\n"
        f"Evidence:\n{context}\n\nSummary:"
    )


def extractive_summary(child_texts: list[str], max_sentences: int = 3) -> str:
    """Select important sentences from child text using lightweight term frequency."""
    sentences = []
    for text in child_texts:
        sentences.extend(split_sentences(text))
    if not sentences:
        return "No child text available."
    counts: dict[str, int] = {}
    for sentence in sentences:
        for token in tokenize(sentence):
            if token not in STOPWORDS and len(token) >= 3:
                counts[token] = counts.get(token, 0) + 1
    if not counts:
        return " ".join(sentences[:max_sentences])[:1200]
    ranked = sorted(
        enumerate(sentences),
        key=lambda row: sentence_score(row[1], counts),
        reverse=True,
    )
    chosen_indexes = sorted(index for index, _ in ranked[:max_sentences])
    return " ".join(sentences[index] for index in chosen_indexes)[:1200]


def sentence_score(sentence: str, counts: dict[str, int]) -> float:
    """Score a sentence by normalized useful token frequency."""
    tokens = [token for token in tokenize(sentence) if token not in STOPWORDS and len(token) >= 3]
    if not tokens:
        return 0.0
    return sum(counts.get(token, 0) for token in tokens) / len(tokens)


def split_sentences(text: str) -> list[str]:
    """Split text into short sentence-like units."""
    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def load_raptor_hierarchy(
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    project_root: Path | str = Path("."),
    mode: str | None = None,
) -> dict[str, Any]:
    """Load a saved RAPTOR hierarchy JSON."""
    path = get_raptor_hierarchy_path(dataset_id, chunk_size, overlap, project_root, mode)
    if not path.exists():
        raise RetrieverError(f"RAPTOR hierarchy not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data.get("nodes"), list) or not isinstance(data.get("edges"), list):
        raise RetrieverError(f"Invalid RAPTOR hierarchy format: {path}")
    return data


def raptor_hierarchy_exists(
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    project_root: Path | str = Path("."),
    mode: str | None = None,
) -> bool:
    """Return whether a saved RAPTOR hierarchy exists."""
    return get_raptor_hierarchy_path(dataset_id, chunk_size, overlap, project_root, mode).exists()


def get_raptor_hierarchy_path(
    dataset_id: str,
    chunk_size: int,
    overlap: int,
    project_root: Path | str = Path("."),
    mode: str | None = None,
) -> Path:
    """Return the deterministic RAPTOR hierarchy path."""
    root = Path(project_root)
    if mode:
        return root / "indexes" / dataset_id / mode / f"raptor_chunk_{int(chunk_size)}_overlap_{int(overlap)}.json"
    return root / "indexes" / dataset_id / f"raptor_chunk_{int(chunk_size)}_overlap_{int(overlap)}.json"


def leaf_node_id(chunk_id: str) -> str:
    """Return the hierarchy node id for a leaf chunk."""
    return f"leaf::{chunk_id}"
