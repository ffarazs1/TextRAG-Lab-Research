"""Inference-time Confidence-aware / Abstention-aware RAG.

This is a lightweight confidence method for TextRAG-Lab. It does not train or
load a calibrated confidence model.
"""

from __future__ import annotations

from typing import Any

from textrag_lab.evaluation.confidence_scoring import (
    apply_abstention_policy,
    score_confidence,
)
from textrag_lab.generation.base import BaseGenerator
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.bm25_rag import build_answer_prompt
from textrag_lab.techniques.verifier_rag import (
    make_openrouter_generator,
    retrieve_verifier_docs,
    supported_terms_from_docs,
)


MOCK_ANSWER = "Mock answer using confidence-aware retrieved evidence"


class ConfidenceRAGTechnique(BaseTechnique):
    """Retrieve evidence, estimate confidence, then answer, warn, or abstain."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run Confidence-aware RAG for one question."""
        retrieval_backend = str(config.get("retrieval_backend") or config.get("retriever_type", "bm25"))
        confidence_mode = str(config.get("confidence_mode", "combined"))
        abstention_policy = str(config.get("abstention_policy", "abstain_below_threshold"))
        confidence_threshold = float(config.get("confidence_threshold", 0.35))
        warning_threshold = float(config.get("warning_threshold", 0.50))
        include_confidence = bool(config.get("include_confidence_in_answer", False))
        top_k = max(1, int(config.get("top_k", 5)))
        candidate_count = max(int(config.get("candidate_count", 20)), top_k)
        generator_name = str(config.get("generator", "mock"))
        generator = make_openrouter_generator(config) if is_real_generator_mode(generator_name) else None

        retrieved_docs = retrieve_confidence_docs(
            question,
            config,
            retrieval_backend,
            top_k,
            candidate_count,
        )
        citations = [doc["chunk_id"] for doc in retrieved_docs]
        draft_answer = generate_draft_answer(question, retrieved_docs, config, generator)
        confidence = score_confidence(
            question,
            draft_answer,
            retrieved_docs,
            confidence_mode,
        )
        policy_result = apply_abstention_policy(
            draft_answer,
            float(confidence["final_confidence_score"]),
            str(confidence["confidence_explanation"]),
            abstention_policy,
            confidence_threshold,
            warning_threshold,
            include_confidence,
        )

        metadata = {
            "technique": "Confidence-aware RAG",
            "question": question,
            "generator": generator_name,
            "model": config.get("model"),
            "retrieval_backend": retrieval_backend,
            "retriever_type": retrieval_backend,
            "confidence_mode": confidence_mode,
            "abstention_policy": abstention_policy,
            "confidence_threshold": confidence_threshold,
            "warning_threshold": warning_threshold,
            "include_confidence_in_answer": include_confidence,
            "candidate_count": candidate_count,
            "draft_answer": draft_answer,
            "final_answer": policy_result["answer"],
            "final_confidence_score": float(confidence["final_confidence_score"]),
            "retrieval_score_confidence": float(confidence["retrieval_score_confidence"]),
            "evidence_overlap_confidence": float(confidence["evidence_overlap_confidence"]),
            "answer_support_confidence": float(confidence["answer_support_confidence"]),
            "confidence_decision": policy_result["confidence_decision"],
            "abstained": bool(policy_result["abstained"]),
            "warning_added": bool(policy_result["warning_added"]),
            "confidence_explanation": confidence["confidence_explanation"],
            "retrieved_chunks": retrieved_docs,
            "retrieval_scores": [float(doc.get("score", 0.0) or 0.0) for doc in retrieved_docs],
        }
        return make_result(
            answer=str(policy_result["answer"]),
            retrieved_docs=retrieved_docs,
            citations=citations,
            metadata=metadata,
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Confidence-aware RAG for one query."""
    return ConfidenceRAGTechnique().run_query(question, config)


def retrieve_confidence_docs(
    question: str,
    config: dict[str, Any],
    retrieval_backend: str,
    top_k: int,
    candidate_count: int,
) -> list[dict[str, Any]]:
    """Retrieve evidence using BM25, dense, hybrid, or rerank backend."""
    docs = retrieve_verifier_docs(question, config, retrieval_backend, top_k, candidate_count)
    annotated = []
    for doc in docs:
        row = doc.copy()
        row["confidence_retriever"] = retrieval_backend
        annotated.append(row)
    return annotated


def generate_draft_answer(
    question: str,
    retrieved_docs: list[dict[str, Any]],
    config: dict[str, Any],
    generator: BaseGenerator | None,
) -> str:
    """Generate a draft answer before confidence scoring."""
    if generator is None:
        suffix = supported_terms_from_docs(retrieved_docs)
        return f"{MOCK_ANSWER} {suffix}".strip()
    return generator.generate(build_answer_prompt(question, retrieved_docs, config))
