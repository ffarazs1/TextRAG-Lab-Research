"""Dense-RAG technique using FAISS retrieval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.retrieval.bm25_retriever import RetrieverError
from textrag_lab.retrieval.dense_retriever import load_dense_retriever
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt


MOCK_ANSWER = "Mock answer using dense retrieved context"


class DenseRAGTechnique(BaseTechnique):
    """Retrieve context with a FAISS dense index before generating an answer."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run dense retrieval and return a mock or generated answer."""
        dense_index_path = config.get("dense_index_path")
        dense_metadata_path = config.get("dense_metadata_path")
        if not dense_index_path:
            raise RetrieverError("Dense-RAG requires config['dense_index_path'].")
        if not dense_metadata_path:
            raise RetrieverError("Dense-RAG requires config['dense_metadata_path'].")

        top_k = int(config.get("top_k", 5))
        retriever = load_dense_retriever(
            Path(dense_index_path),
            Path(dense_metadata_path),
        )
        retrieved_docs = retriever.search(question, top_k)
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
                "technique": "Dense-RAG",
                "question": question,
                "dataset_id": config.get("dataset_id"),
                "generator": generator_name,
                "model": config.get("model"),
                "top_k": top_k,
                "embedding_model": config.get("embedding_model"),
                "dense_index_path": str(dense_index_path),
                "dense_metadata_path": str(dense_metadata_path),
            },
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Dense-RAG for one question."""
    return DenseRAGTechnique().run_query(question, config)
