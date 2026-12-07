"""Graph expansion over lightweight Text GraphRAG JSON indexes."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any

from textrag_lab.graph.text_graph_builder import chunk_node


def expand_graph_context(
    seed_docs: list[dict[str, Any]],
    graph: dict[str, Any],
    graph_expansion_depth: int,
    max_graph_neighbors: int,
    graph_node_mode: str,
    graph_scoring_mode: str,
    final_context_k: int,
) -> dict[str, Any]:
    """Expand seed chunks through graph neighbors and return final chunks."""
    nodes = {str(node["node_id"]): node for node in graph.get("nodes", [])}
    adjacency = build_adjacency(graph, graph_node_mode)
    seed_scores = {
        str(doc.get("chunk_id")): float(doc.get("score", 0.0) or 0.0)
        for doc in seed_docs
    }
    seed_chunk_ids = list(seed_scores)
    candidates: dict[str, dict[str, Any]] = {}
    graph_scores: defaultdict[str, float] = defaultdict(float)
    path_metadata: list[dict[str, Any]] = []

    for seed_id in seed_chunk_ids:
        seed_node = chunk_node(seed_id)
        if seed_node not in nodes:
            continue
        queue = deque([(seed_node, 0, 1.0, [seed_node])])
        visited = {seed_node}
        while queue:
            node_id, depth, score, path = queue.popleft()
            node = nodes.get(node_id, {})
            if node.get("node_type") == "chunk":
                chunk_id = str(node.get("chunk_id"))
                graph_scores[chunk_id] = max(graph_scores[chunk_id], score)
                candidates.setdefault(chunk_id, chunk_from_node(node))
                if chunk_id != seed_id:
                    path_metadata.append(
                        {
                            "seed_chunk_id": seed_id,
                            "expanded_chunk_id": chunk_id,
                            "distance": depth,
                            "path": path,
                            "graph_score": score,
                        }
                    )
            if depth >= graph_expansion_depth:
                continue
            for edge in sorted(adjacency.get(node_id, []), key=lambda row: row["weight"], reverse=True)[:max_graph_neighbors]:
                target = str(edge["target"])
                if target in visited:
                    continue
                visited.add(target)
                edge_weight = float(edge.get("weight", 0.0) or 0.0)
                next_score = score * (edge_weight / max(1.0, edge_weight)) * (1.0 / (depth + 2))
                queue.append((target, depth + 1, next_score, [*path, target]))

    for doc in seed_docs:
        chunk_id = str(doc.get("chunk_id"))
        row = doc.copy()
        candidates[chunk_id] = row
        graph_scores[chunk_id] = max(graph_scores[chunk_id], 1.0)

    ranked = []
    max_seed = max([abs(score) for score in seed_scores.values()] or [1.0])
    for chunk_id, doc in candidates.items():
        seed_component = max(0.0, seed_scores.get(chunk_id, 0.0)) / max_seed if max_seed else 0.0
        graph_component = float(graph_scores.get(chunk_id, 0.0) or 0.0)
        if graph_scoring_mode == "seed_score":
            score = seed_component if chunk_id in seed_scores else 0.25 * graph_component
        elif graph_scoring_mode == "graph_weight":
            score = graph_component
        elif graph_scoring_mode == "combined":
            score = 0.60 * seed_component + 0.40 * graph_component
        else:
            raise ValueError("graph_scoring_mode must be one of: seed_score, graph_weight, combined.")
        row = doc.copy()
        row["score"] = float(score)
        row["graph_score"] = graph_component
        row["seed_score"] = seed_scores.get(chunk_id, 0.0)
        row["graph_expanded"] = chunk_id not in seed_scores
        ranked.append(row)

    final_docs = sorted(ranked, key=lambda row: float(row.get("score", 0.0)), reverse=True)[:final_context_k]
    return {
        "seed_chunk_ids": seed_chunk_ids,
        "expanded_chunk_ids": [
            chunk_id for chunk_id in candidates if chunk_id not in seed_scores
        ],
        "final_docs": final_docs,
        "path_metadata": path_metadata,
    }


def build_adjacency(graph: dict[str, Any], graph_node_mode: str) -> dict[str, list[dict[str, Any]]]:
    """Build undirected adjacency filtered by node mode."""
    allowed_edges = edge_types_for_mode(graph_node_mode)
    adjacency: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in graph.get("edges", []):
        edge_type = str(edge.get("edge_type", ""))
        if edge_type not in allowed_edges:
            continue
        source = str(edge.get("source"))
        target = str(edge.get("target"))
        row = {
            "source": source,
            "target": target,
            "edge_type": edge_type,
            "weight": float(edge.get("weight", 0.0) or 0.0),
            "shared_terms": edge.get("shared_terms", []),
        }
        adjacency[source].append(row)
        reverse = row.copy()
        reverse["source"] = target
        reverse["target"] = source
        adjacency[target].append(reverse)
    return adjacency


def edge_types_for_mode(graph_node_mode: str) -> set[str]:
    """Return edge types enabled for a graph node mode."""
    if graph_node_mode == "chunk_only":
        return {"chunk_to_chunk_shared_terms"}
    if graph_node_mode == "chunk_keyword":
        return {"chunk_to_keyword", "chunk_to_chunk_shared_terms"}
    if graph_node_mode == "chunk_entity_like":
        return {"chunk_to_entity_like_term", "chunk_to_chunk_shared_terms"}
    if graph_node_mode == "combined":
        return {"chunk_to_keyword", "chunk_to_entity_like_term", "chunk_to_chunk_shared_terms"}
    raise ValueError("graph_node_mode must be one of: chunk_only, chunk_keyword, chunk_entity_like, combined.")


def chunk_from_node(node: dict[str, Any]) -> dict[str, Any]:
    """Convert a graph chunk node back to a retrieved-doc shape."""
    return {
        "chunk_id": node.get("chunk_id", ""),
        "doc_id": node.get("doc_id", ""),
        "title": node.get("title", ""),
        "text": node.get("text", ""),
        "score": 0.0,
    }
