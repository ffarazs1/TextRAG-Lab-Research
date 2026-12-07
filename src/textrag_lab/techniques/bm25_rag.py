"""BM25-RAG technique with a mock generator fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.generation.mcq_prompt import build_mcq_prompt
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_bm25_retriever
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result


MOCK_ANSWER = "Mock answer using retrieved context"


class BM25RAGTechnique(BaseTechnique):
    """Retrieve context with BM25 before returning a mock answer."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run BM25 retrieval and return a mock grounded answer."""
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("BM25-RAG requires config['index_path'].")

        top_k = int(config.get("top_k", 5))
        retriever = load_bm25_retriever(Path(index_path))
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
                "technique": "BM25-RAG",
                "question": question,
                "generator": generator_name,
                "model": config.get("model"),
                "index_path": str(index_path),
                "top_k": top_k,
            },
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run BM25-RAG for one question."""
    return BM25RAGTechnique().run_query(question, config)


def build_bm25_prompt(question: str, retrieved_docs: list[dict[str, Any]]) -> str:
    """Build a compact grounded-answer prompt from retrieved chunks."""
    context_blocks = []
    for doc in retrieved_docs:
        context_blocks.append(
            f"[{doc['chunk_id']}] {doc['title']}\n{doc['text']}"
        )

    context = "\n\n".join(context_blocks) or "No retrieved context."
    return (
        "Answer the question using only the retrieved context. "
        "If the context is insufficient, say you do not know.\n\n"
        f"Question: {question}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Answer:"
    )


def build_answer_prompt(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    config: dict[str, Any],
) -> str:
    """Build the appropriate prompt for QA or MCQ query metadata."""
    query = config.get("current_query", {})
    choices = query.get("choices") if isinstance(query, dict) else None
    if choices:
        return build_mcq_prompt(question, choices, retrieved_docs)
    return build_bm25_prompt(question, retrieved_docs)
