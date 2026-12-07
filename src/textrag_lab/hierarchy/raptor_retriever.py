"""Retrieve evidence from lightweight RAPTOR-style hierarchy JSON files."""

from __future__ import annotations

from typing import Any

from textrag_lab.retrieval.bm25_retriever import tokenize


def retrieve_raptor_context(
    question: str,
    hierarchy: dict[str, Any],
    raptor_retrieval_mode: str,
    summary_top_k: int,
    leaf_top_k: int,
    final_context_k: int,
) -> dict[str, Any]:
    """Retrieve summary and leaf evidence from a RAPTOR hierarchy."""
    if raptor_retrieval_mode not in {"hierarchy_only", "leaf_first", "summary_first", "combined"}:
        raise ValueError(
            "raptor_retrieval_mode must be hierarchy_only, leaf_first, summary_first, or combined."
        )
    nodes = {str(node["node_id"]): node for node in hierarchy.get("nodes", [])}
    parent_by_child = build_parent_lookup(hierarchy)
    summary_nodes = [
        node for node in nodes.values() if node.get("node_type") in {"summary_node", "root_summary"}
    ]
    leaf_nodes = [node for node in nodes.values() if node.get("node_type") == "leaf_chunk"]

    selected_summaries: list[dict[str, Any]] = []
    selected_leaves: list[dict[str, Any]] = []
    expanded_children: list[dict[str, Any]] = []

    if raptor_retrieval_mode in {"hierarchy_only", "summary_first", "combined"}:
        selected_summaries = rank_nodes(question, summary_nodes, summary_top_k)
    if raptor_retrieval_mode in {"leaf_first", "combined"}:
        selected_leaves = rank_nodes(question, leaf_nodes, leaf_top_k)

    if raptor_retrieval_mode == "leaf_first":
        parent_ids = []
        for leaf in selected_leaves:
            parent_ids.extend(parent_by_child.get(str(leaf["node_id"]), []))
        selected_summaries = dedupe_nodes(
            [nodes[parent_id] for parent_id in parent_ids if parent_id in nodes],
            summary_top_k,
        )
    elif raptor_retrieval_mode == "summary_first":
        expanded_children = expand_summary_children(selected_summaries, nodes)
        selected_leaves = dedupe_nodes(
            [node for node in expanded_children if node.get("node_type") == "leaf_chunk"],
            leaf_top_k,
        )
    elif raptor_retrieval_mode == "combined":
        expanded_children = expand_summary_children(selected_summaries, nodes)
        selected_leaves = dedupe_nodes(
            [
                *selected_leaves,
                *[node for node in expanded_children if node.get("node_type") == "leaf_chunk"],
            ],
            leaf_top_k,
        )

    final_candidates = (
        selected_summaries if raptor_retrieval_mode == "hierarchy_only" else [*selected_summaries, *selected_leaves]
    )
    final_evidence = rank_evidence(question, dedupe_nodes(final_candidates), final_context_k)
    return {
        "selected_summary_nodes": [node_to_doc(node) for node in selected_summaries],
        "selected_leaf_chunks": [node_to_doc(node) for node in selected_leaves],
        "expanded_child_chunks": [
            node_to_doc(node) for node in expanded_children if node.get("node_type") == "leaf_chunk"
        ],
        "final_docs": [node_to_doc(node) for node in final_evidence],
    }


def build_parent_lookup(hierarchy: dict[str, Any]) -> dict[str, list[str]]:
    """Build child node id to parent node ids mapping."""
    lookup: dict[str, list[str]] = {}
    for edge in hierarchy.get("edges", []):
        if edge.get("edge_type") != "parent_child":
            continue
        lookup.setdefault(str(edge.get("target")), []).append(str(edge.get("source")))
    return lookup


def expand_summary_children(
    summaries: list[dict[str, Any]],
    nodes: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Recursively expand summary nodes to their descendant leaves."""
    expanded: list[dict[str, Any]] = []
    seen: set[str] = set()

    def visit(node: dict[str, Any]) -> None:
        for child_id in node.get("children", []):
            child = nodes.get(str(child_id))
            if not child or str(child["node_id"]) in seen:
                continue
            seen.add(str(child["node_id"]))
            expanded.append(child)
            if child.get("children"):
                visit(child)

    for summary in summaries:
        visit(summary)
    return expanded


def rank_nodes(question: str, nodes: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Rank hierarchy nodes by lexical overlap with the question."""
    return rank_evidence(question, nodes, top_k)


def rank_evidence(question: str, nodes: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    """Rank evidence nodes and attach scores."""
    ranked = []
    for node in nodes:
        row = node.copy()
        row["score"] = lexical_score(question, str(node.get("text", "")))
        ranked.append(row)
    return sorted(ranked, key=lambda node: float(node.get("score", 0.0)), reverse=True)[: max(1, top_k)]


def lexical_score(question: str, text: str) -> float:
    """Return simple token overlap score."""
    query_terms = set(tokenize(question))
    if not query_terms:
        return 0.0
    text_terms = set(tokenize(text))
    return len(query_terms & text_terms) / max(1, len(query_terms))


def dedupe_nodes(nodes: list[dict[str, Any]], limit: int | None = None) -> list[dict[str, Any]]:
    """Deduplicate nodes by node_id while preserving order."""
    seen = set()
    deduped = []
    for node in nodes:
        node_id = str(node.get("node_id", ""))
        if node_id in seen:
            continue
        seen.add(node_id)
        deduped.append(node)
        if limit is not None and len(deduped) >= limit:
            break
    return deduped


def node_to_doc(node: dict[str, Any]) -> dict[str, Any]:
    """Convert a hierarchy node to the retrieved-doc shape expected by evaluators."""
    metadata = node.get("metadata") if isinstance(node.get("metadata"), dict) else {}
    node_type = str(node.get("node_type", ""))
    chunk_id = str(metadata.get("chunk_id") or node.get("node_id", ""))
    return {
        "chunk_id": chunk_id,
        "doc_id": str(metadata.get("doc_id", "")),
        "title": str(metadata.get("title") or node_type.replace("_", " ").title()),
        "text": str(node.get("text", "")),
        "score": float(node.get("score", 0.0) or 0.0),
        "node_id": str(node.get("node_id", "")),
        "node_type": node_type,
        "level": int(node.get("level", 0) or 0),
        "children": list(node.get("children", [])),
    }
