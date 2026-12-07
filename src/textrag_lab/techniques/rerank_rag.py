"""Rerank-RAG technique using retrieved candidates and CrossEncoder reranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.reranking.cross_encoder_reranker import (
    DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
)
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_bm25_retriever
from textrag_lab.retrieval.dense_retriever import load_dense_retriever
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt
from textrag_lab.techniques.hybrid_rag import merge_results


MOCK_ANSWER = "Mock answer using reranked retrieved context"


class RerankRAGTechnique(BaseTechnique):
    """Retrieve candidate chunks, rerank them, then generate an answer."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run candidate retrieval plus CrossEncoder reranking for one question."""
        top_k = int(config.get("top_k", 5))
        candidate_count = max(int(config.get("candidate_count", 20)), top_k)
        candidate_source = str(config.get("retriever_type", "bm25"))
        reranker_model = str(config.get("reranker") or DEFAULT_RERANKER_MODEL)

        candidates = retrieve_candidates(
            question=question,
            config=config,
            candidate_count=candidate_count,
            candidate_source=candidate_source,
        )
        reranker = CrossEncoderReranker(reranker_model)
        retrieved_docs = reranker.rerank(question, candidates, top_k)
        citations = [doc["chunk_id"] for doc in retrieved_docs]
        generator_name = config.get("generator", "mock")
        answer = MOCK_ANSWER

        if is_real_generator_mode(generator_name):
            prompt = build_answer_prompt(question, retrieved_docs, config)
            generator = make_configured_generator(config)
            answer = generator.generate(prompt)

        return make_result(
            answer=answer,
            retrieved_docs=retrieved_docs,
            citations=citations,
            metadata={
                "technique": "Rerank-RAG",
                "question": question,
                "generator": generator_name,
                "model": config.get("model"),
                "top_k": top_k,
                "candidate_count": candidate_count,
                "candidate_source": candidate_source,
                "reranker": reranker_model,
                "index_path": str(config.get("index_path", "")),
                "dense_index_path": str(config.get("dense_index_path", "")),
                "dense_metadata_path": str(config.get("dense_metadata_path", "")),
            },
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Rerank-RAG for one question."""
    return RerankRAGTechnique().run_query(question, config)


def retrieve_candidates(
    question: str,
    config: dict[str, Any],
    candidate_count: int,
    candidate_source: str,
) -> list[dict[str, Any]]:
    """Retrieve candidate chunks from the selected candidate source."""
    if candidate_source == "bm25":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("Rerank-RAG with BM25 candidates requires config['index_path'].")
        return add_candidate_source(
            load_bm25_retriever(Path(index_path)).search(question, candidate_count),
            "bm25",
        )

    if candidate_source == "dense":
        dense_retriever = load_rerank_dense_retriever(config)
        return add_candidate_source(
            dense_retriever.search(question, candidate_count),
            "dense",
        )

    if candidate_source == "hybrid":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("Rerank-RAG with hybrid candidates requires config['index_path'].")
        bm25_results = load_bm25_retriever(Path(index_path)).search(
            question,
            candidate_count,
        )
        dense_results = load_rerank_dense_retriever(config).search(
            question,
            candidate_count,
        )
        return merge_results(
            bm25_results,
            dense_results,
            candidate_count,
            bm25_weight=float(config.get("bm25_weight", 0.5)),
            dense_weight=float(config.get("dense_weight", 0.5)),
        )

    raise RetrieverError(
        "Rerank-RAG candidate retriever must be one of: bm25, dense, hybrid."
    )


def load_rerank_dense_retriever(config: dict[str, Any]) -> Any:
    """Load the dense retriever needed for dense or hybrid candidate retrieval."""
    dense_index_path = config.get("dense_index_path")
    dense_metadata_path = config.get("dense_metadata_path")
    if not dense_index_path:
        raise RetrieverError(
            "Rerank-RAG with dense candidates requires config['dense_index_path']."
        )
    if not dense_metadata_path:
        raise RetrieverError(
            "Rerank-RAG with dense candidates requires config['dense_metadata_path']."
        )
    return load_dense_retriever(Path(dense_index_path), Path(dense_metadata_path))


def add_candidate_source(
    candidates: list[dict[str, Any]],
    source: str,
) -> list[dict[str, Any]]:
    """Annotate candidates with their retrieval source before reranking."""
    annotated = []
    for candidate in candidates:
        row = candidate.copy()
        row["candidate_source"] = source
        annotated.append(row)
    return annotated
