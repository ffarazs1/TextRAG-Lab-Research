"""HyDE-RAG technique using hypothetical text for retrieval only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.generation.base import BaseGenerator
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_bm25_retriever
from textrag_lab.retrieval.dense_retriever import load_dense_retriever
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt
from textrag_lab.techniques.hybrid_rag import merge_results


MOCK_FINAL_ANSWER = "Mock answer using HyDE retrieved context"


class HyDERAGTechnique(BaseTechnique):
    """Generate hypothetical text, retrieve with it, then answer from evidence."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run HyDE retrieval and return a mock or generated final answer."""
        top_k = int(config.get("top_k", 5))
        retriever_type = str(config.get("retriever_type", "bm25"))
        generator_name = str(config.get("generator", "mock"))
        hypothetical_document = generate_hypothetical_document(question, config)
        retrieved_docs = retrieve_with_hypothetical_document(
            hypothetical_document=hypothetical_document,
            config=config,
            retriever_type=retriever_type,
            top_k=top_k,
        )
        citations = [doc["chunk_id"] for doc in retrieved_docs]
        answer = MOCK_FINAL_ANSWER

        if is_real_generator_mode(generator_name):
            final_prompt = build_answer_prompt(question, retrieved_docs, config)
            generator = make_openrouter_generator(
                config,
                max_tokens=int(config.get("max_tokens", 512)),
            )
            answer = generator.generate(final_prompt)

        return make_result(
            answer=answer,
            retrieved_docs=retrieved_docs,
            citations=citations,
            metadata={
                "technique": "HyDE-RAG",
                "question": question,
                "generator": generator_name,
                "model": config.get("model"),
                "top_k": top_k,
                "retriever_type": retriever_type,
                "hypothetical_document": hypothetical_document,
                "hypothetical_max_tokens": int(
                    config.get("hypothetical_max_tokens", 256)
                ),
                "hypothetical_document_is_evidence": False,
                "index_path": str(config.get("index_path", "")),
                "dense_index_path": str(config.get("dense_index_path", "")),
                "dense_metadata_path": str(config.get("dense_metadata_path", "")),
            },
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run HyDE-RAG for one question."""
    return HyDERAGTechnique().run_query(question, config)


def generate_hypothetical_document(question: str, config: dict[str, Any]) -> str:
    """Generate hypothetical retrieval text from the original question."""
    generator_name = str(config.get("generator", "mock"))
    if generator_name == "mock":
        return build_mock_hypothetical_document(question)
    if is_real_generator_mode(generator_name):
        generator = make_openrouter_generator(
            config,
            max_tokens=int(config.get("hypothetical_max_tokens", 256)),
        )
        return generator.generate(build_hypothetical_prompt(question))
    raise RetrieverError(
        "HyDE-RAG generator must be one of: mock, openrouter, ollama."
    )


def retrieve_with_hypothetical_document(
    hypothetical_document: str,
    config: dict[str, Any],
    retriever_type: str,
    top_k: int,
) -> list[dict[str, Any]]:
    """Retrieve chunks using only the hypothetical document as the query."""
    if retriever_type == "bm25":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("HyDE-RAG with BM25 requires config['index_path'].")
        return annotate_retrieval_query(
            load_bm25_retriever(Path(index_path)).search(hypothetical_document, top_k),
            "bm25",
        )

    if retriever_type == "dense":
        return annotate_retrieval_query(
            load_hyde_dense_retriever(config).search(hypothetical_document, top_k),
            "dense",
        )

    if retriever_type == "hybrid":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("HyDE-RAG with hybrid requires config['index_path'].")
        bm25_results = load_bm25_retriever(Path(index_path)).search(
            hypothetical_document,
            top_k,
        )
        dense_results = load_hyde_dense_retriever(config).search(
            hypothetical_document,
            top_k,
        )
        return annotate_retrieval_query(
            merge_results(
                bm25_results,
                dense_results,
                top_k,
                bm25_weight=float(config.get("bm25_weight", 0.5)),
                dense_weight=float(config.get("dense_weight", 0.5)),
            ),
            "hybrid",
        )

    raise RetrieverError("HyDE-RAG retriever must be one of: bm25, dense, hybrid.")


def load_hyde_dense_retriever(config: dict[str, Any]) -> Any:
    """Load the dense retriever needed for dense or hybrid HyDE retrieval."""
    dense_index_path = config.get("dense_index_path")
    dense_metadata_path = config.get("dense_metadata_path")
    if not dense_index_path:
        raise RetrieverError("HyDE-RAG with dense requires config['dense_index_path'].")
    if not dense_metadata_path:
        raise RetrieverError(
            "HyDE-RAG with dense requires config['dense_metadata_path']."
        )
    return load_dense_retriever(Path(dense_index_path), Path(dense_metadata_path))


def annotate_retrieval_query(
    retrieved_docs: list[dict[str, Any]],
    retriever_type: str,
) -> list[dict[str, Any]]:
    """Annotate retrieved chunks with the backend that found them."""
    annotated = []
    for doc in retrieved_docs:
        row = doc.copy()
        row["hyde_retriever"] = retriever_type
        annotated.append(row)
    return annotated


def make_openrouter_generator(config: dict[str, Any], max_tokens: int) -> BaseGenerator:
    """Build the configured real generator backend."""
    return make_configured_generator(config, max_tokens=max_tokens)


def build_hypothetical_prompt(question: str) -> str:
    """Build the first-stage HyDE prompt."""
    return (
        "Write a concise hypothetical passage that would answer the question. "
        "This passage is only for retrieval and may be imperfect.\n\n"
        f"Question: {question}\n\n"
        "Hypothetical passage:"
    )


def build_mock_hypothetical_document(question: str) -> str:
    """Return deterministic mock HyDE text for local tests."""
    return (
        "Hypothetical passage for retrieval. "
        f"A relevant document would directly discuss: {question}"
    )
