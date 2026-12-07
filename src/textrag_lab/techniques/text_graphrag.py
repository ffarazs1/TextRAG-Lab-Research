"""Lightweight local Text GraphRAG over chunk/term graphs.

This is a text-derived GraphRAG baseline, not a Microsoft GraphRAG
reproduction and not an LLM-built knowledge graph.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from textrag_lab.generation.base import BaseGenerator
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.graph.graph_retriever import expand_graph_context
from textrag_lab.graph.text_graph_builder import load_text_graph
from textrag_lab.retrieval.bm25_retriever import RetrieverError
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt
from textrag_lab.techniques.verifier_rag import make_openrouter_generator, retrieve_verifier_docs


MOCK_ANSWER = "Mock answer using text graph-expanded evidence"


class TextGraphRAGTechnique(BaseTechnique):
    """Retrieve seed chunks, expand through a text graph, then answer."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run Text GraphRAG for one question."""
        seed_backend = str(
            config.get("seed_retrieval_backend")
            or config.get("retrieval_backend")
            or config.get("retriever_type", "bm25")
        )
        seed_top_k = max(1, int(config.get("seed_top_k", config.get("top_k", 5))))
        graph_expansion_depth = clamp_int(config.get("graph_expansion_depth", 1), 0, 3)
        max_graph_neighbors = max(1, int(config.get("max_graph_neighbors", 5)))
        graph_node_mode = str(config.get("graph_node_mode", "combined"))
        graph_scoring_mode = str(config.get("graph_scoring_mode", "combined"))
        final_context_k = max(1, int(config.get("final_context_k", 8)))
        candidate_count = max(int(config.get("candidate_count", 20)), seed_top_k)
        graph = load_graph(config)

        seed_docs = retrieve_seed_docs(question, config, seed_backend, seed_top_k, candidate_count)
        expansion = expand_graph_context(
            seed_docs=seed_docs,
            graph=graph,
            graph_expansion_depth=graph_expansion_depth,
            max_graph_neighbors=max_graph_neighbors,
            graph_node_mode=graph_node_mode,
            graph_scoring_mode=graph_scoring_mode,
            final_context_k=final_context_k,
        )
        final_docs = expansion["final_docs"]
        citations = [doc["chunk_id"] for doc in final_docs]
        generator_name = str(config.get("generator", "mock"))
        generator = make_openrouter_generator(config) if is_real_generator_mode(generator_name) else None
        answer = generate_answer(question, final_docs, config, generator)
        metadata = graph.get("metadata", {})

        return make_result(
            answer=answer,
            retrieved_docs=final_docs,
            citations=citations,
            metadata={
                "technique": "Text GraphRAG",
                "question": question,
                "generator": generator_name,
                "model": config.get("model"),
                "seed_retrieval_backend": seed_backend,
                "retriever_type": seed_backend,
                "seed_top_k": seed_top_k,
                "graph_expansion_depth": graph_expansion_depth,
                "max_graph_neighbors": max_graph_neighbors,
                "graph_node_mode": graph_node_mode,
                "graph_scoring_mode": graph_scoring_mode,
                "final_context_k": final_context_k,
                "seed_chunk_ids": expansion["seed_chunk_ids"],
                "expanded_chunk_ids": expansion["expanded_chunk_ids"],
                "final_chunk_ids": citations,
                "graph_node_count": int(metadata.get("node_count", len(graph.get("nodes", [])))),
                "graph_edge_count": int(metadata.get("edge_count", len(graph.get("edges", [])))),
                "graph_expanded_chunk_count": len(expansion["expanded_chunk_ids"]),
                "seed_retrieved_chunks": seed_docs,
                "graph_expanded_chunks": [
                    doc for doc in final_docs if doc.get("graph_expanded")
                ],
                "final_selected_chunks": final_docs,
                "graph_paths": expansion["path_metadata"],
                "graph_path": str(config.get("graph_path", "")),
                "final_answer": answer,
            },
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Text GraphRAG for one query."""
    return TextGraphRAGTechnique().run_query(question, config)


def load_graph(config: dict[str, Any]) -> dict[str, Any]:
    """Load graph from explicit path or dataset/chunk config."""
    graph_path = config.get("graph_path")
    if graph_path:
        path = Path(graph_path)
        if not path.exists():
            raise RetrieverError(f"Text graph index not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data.get("nodes"), list) and isinstance(data.get("edges"), list):
            return data
        raise RetrieverError(f"Invalid text graph index format: {path}")
    return load_text_graph(
        str(config["dataset_id"]),
        int(config.get("chunk_size", 300)),
        int(config.get("overlap", 50)),
        mode=str(config.get("dataset_mode") or "mini"),
    )


def retrieve_seed_docs(
    question: str,
    config: dict[str, Any],
    seed_backend: str,
    seed_top_k: int,
    candidate_count: int,
) -> list[dict[str, Any]]:
    """Retrieve seed chunks with BM25, dense, or hybrid retrieval."""
    if seed_backend not in {"bm25", "dense", "hybrid"}:
        raise RetrieverError("Text GraphRAG seed retrieval backend must be one of: bm25, dense, hybrid.")
    docs = retrieve_verifier_docs(question, config, seed_backend, seed_top_k, candidate_count)
    for doc in docs:
        doc["text_graphrag_seed_backend"] = seed_backend
    return docs


def generate_answer(
    question: str,
    final_docs: list[dict[str, Any]],
    config: dict[str, Any],
    generator: BaseGenerator | None,
) -> str:
    """Generate an answer from graph-expanded evidence."""
    if generator is None:
        return MOCK_ANSWER
    return generator.generate(build_answer_prompt(question, final_docs, config))


def clamp_int(value: Any, minimum: int, maximum: int) -> int:
    """Clamp an integer setting."""
    return max(minimum, min(maximum, int(value)))
