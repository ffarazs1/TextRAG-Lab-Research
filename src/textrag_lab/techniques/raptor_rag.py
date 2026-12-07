"""Lightweight RAPTOR-style Hierarchical RAG technique."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from textrag_lab.generation.base import BaseGenerator
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.hierarchy.raptor_builder import load_raptor_hierarchy
from textrag_lab.hierarchy.raptor_retriever import retrieve_raptor_context
from textrag_lab.retrieval.bm25_retriever import RetrieverError
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt


MOCK_ANSWER = "Mock answer using RAPTOR-style hierarchical evidence"


class RaptorRAGTechnique(BaseTechnique):
    """Retrieve from a local chunk-summary hierarchy, then answer."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run RAPTOR-style RAG for one question."""
        hierarchy = load_hierarchy(config)
        raptor_retrieval_mode = str(config.get("raptor_retrieval_mode", "combined"))
        grouping_mode = str(config.get("grouping_mode", "sequential_grouping"))
        summary_mode = str(config.get("summary_mode", "extractive"))
        group_size = max(2, int(config.get("group_size", 5)))
        max_levels = max(1, min(4, int(config.get("max_levels", 2))))
        summary_top_k = max(1, int(config.get("summary_top_k", 3)))
        leaf_top_k = max(1, int(config.get("leaf_top_k", 5)))
        final_context_k = max(1, int(config.get("final_context_k", 8)))

        retrieval = retrieve_raptor_context(
            question=question,
            hierarchy=hierarchy,
            raptor_retrieval_mode=raptor_retrieval_mode,
            summary_top_k=summary_top_k,
            leaf_top_k=leaf_top_k,
            final_context_k=final_context_k,
        )
        final_docs = retrieval["final_docs"]
        citations = [str(doc.get("chunk_id", "")) for doc in final_docs]
        generator_name = str(config.get("generator", "mock"))
        generator = make_generator(config) if is_real_generator_mode(generator_name) else None
        answer = generate_answer(question, final_docs, config, generator)
        hierarchy_metadata = hierarchy.get("metadata", {})

        selected_summary_nodes = retrieval["selected_summary_nodes"]
        selected_leaf_chunks = retrieval["selected_leaf_chunks"]
        expanded_child_chunks = retrieval["expanded_child_chunks"]
        return make_result(
            answer=answer,
            retrieved_docs=final_docs,
            citations=citations,
            metadata={
                "technique": "RAPTOR-style Hierarchical RAG",
                "question": question,
                "generator": generator_name,
                "model": config.get("model"),
                "raptor_retrieval_mode": raptor_retrieval_mode,
                "grouping_mode": str(hierarchy_metadata.get("grouping_mode") or grouping_mode),
                "summary_mode": str(hierarchy_metadata.get("summary_mode") or summary_mode),
                "group_size": group_size,
                "max_levels": max_levels,
                "summary_top_k": summary_top_k,
                "leaf_top_k": leaf_top_k,
                "final_context_k": final_context_k,
                "selected_summary_node_ids": [
                    str(doc.get("node_id", "")) for doc in selected_summary_nodes
                ],
                "selected_leaf_chunk_ids": [
                    str(doc.get("chunk_id", "")) for doc in selected_leaf_chunks
                ],
                "hierarchy_node_count": int(
                    hierarchy_metadata.get("node_count", len(hierarchy.get("nodes", [])))
                ),
                "hierarchy_edge_count": int(
                    hierarchy_metadata.get("edge_count", len(hierarchy.get("edges", [])))
                ),
                "hierarchy_levels": int(hierarchy_metadata.get("hierarchy_levels", 0) or 0),
                "final_evidence_count": len(final_docs),
                "selected_summary_nodes": selected_summary_nodes,
                "selected_leaf_chunks": selected_leaf_chunks,
                "expanded_child_chunks": expanded_child_chunks,
                "final_selected_evidence": final_docs,
                "hierarchy_path": str(config.get("raptor_hierarchy_path", "")),
                "final_answer": answer,
            },
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run RAPTOR-style RAG for one query."""
    return RaptorRAGTechnique().run_query(question, config)


def load_hierarchy(config: dict[str, Any]) -> dict[str, Any]:
    """Load hierarchy from explicit path or dataset/chunk config."""
    hierarchy_path = config.get("raptor_hierarchy_path")
    if hierarchy_path:
        path = Path(hierarchy_path)
        if not path.exists():
            raise RetrieverError(f"RAPTOR hierarchy not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data.get("nodes"), list) and isinstance(data.get("edges"), list):
            return data
        raise RetrieverError(f"Invalid RAPTOR hierarchy format: {path}")
    return load_raptor_hierarchy(
        str(config["dataset_id"]),
        int(config.get("chunk_size", 300)),
        int(config.get("overlap", 50)),
        mode=str(config.get("dataset_mode") or "mini"),
    )


def make_generator(config: dict[str, Any]) -> BaseGenerator:
    """Create a real generator from run config."""
    return make_configured_generator(config)


def generate_answer(
    question: str,
    final_docs: list[dict[str, Any]],
    config: dict[str, Any],
    generator: BaseGenerator | None,
) -> str:
    """Generate an answer from hierarchical evidence."""
    if generator is None:
        return MOCK_ANSWER
    return generator.generate(build_answer_prompt(question, final_docs, config))
