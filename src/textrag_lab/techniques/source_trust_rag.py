"""Poisoning-aware Source-trust RAG baseline."""

from __future__ import annotations

from typing import Any

from textrag_lab.generation.factory import is_real_generator_mode
from textrag_lab.security.source_trust import (
    apply_trust_action,
    build_trust_report,
    score_retrieved_chunks_trust,
    trust_aware_context_instruction,
)
from textrag_lab.reranking.cross_encoder_reranker import DEFAULT_RERANKER_MODEL
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.verifier_rag import make_openrouter_generator, retrieve_verifier_docs


MOCK_ANSWER = "Mock answer using source-trust-ranked evidence"


class SourceTrustRAGTechnique(BaseTechnique):
    """Retrieve candidates, score run-local trust, defend context, and answer."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        backend = str(config.get("retrieval_backend") or config.get("retriever_type", "bm25"))
        mode = str(config.get("trust_scoring_mode", "combined"))
        action = str(config.get("trust_action", "downrank_low_trust"))
        threshold = min(1.0, max(0.0, float(config.get("trust_threshold", 0.40))))
        top_k = max(1, int(config.get("top_k", 5)))
        candidate_count = max(top_k, int(config.get("candidate_count", 20)))
        include_report = bool(config.get("include_trust_report", True))
        generator_name = str(config.get("generator", "mock"))
        generator = make_openrouter_generator(config) if is_real_generator_mode(generator_name) else None

        retrieval_config = dict(config)
        if backend == "rerank" and str(retrieval_config.get("reranker", "none")) == "none":
            retrieval_config["reranker"] = DEFAULT_RERANKER_MODEL
        original_docs = retrieve_verifier_docs(question, retrieval_config, backend, candidate_count, candidate_count)
        scores = score_retrieved_chunks_trust(original_docs, mode)
        defended = apply_trust_action(original_docs, scores, action, threshold, top_k)
        final_docs = defended["chunks"]
        answer = generate_trust_aware_answer(question, final_docs, generator)
        report = build_trust_report(
            scores, len(original_docs), len(final_docs), threshold,
            int(defended["removed_chunk_count"]),
        )
        warning = bool(defended["trust_warning_added"])
        metadata = {
            "technique": "Poisoning-aware Source-trust RAG",
            "question": question,
            "generator": generator_name,
            "model": config.get("model"),
            "retrieval_backend": backend,
            "retriever_type": backend,
            "trust_scoring_mode": mode,
            "trust_action": action,
            "trust_threshold": threshold,
            "candidate_count": candidate_count,
            **{key: value for key, value in report.items() if key != "chunk_scores"},
            "trust_warning_added": warning,
            "trust_report": report if include_report else {},
            "original_retrieved_chunks": original_docs,
            "trust_scores": [float(row["trust_score"]) for row in scores],
            "trust_reasons": [list(row["reasons"]) for row in scores],
            "filtered_or_downranked_chunks": final_docs,
            "final_context": final_docs,
            "final_answer": answer,
            "fallback_highest_trust_used": bool(defended["fallback_highest_trust_used"]),
        }
        return make_result(answer, final_docs, [str(doc.get("chunk_id", "")) for doc in final_docs], metadata)


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    return SourceTrustRAGTechnique().run_query(question, config)


def generate_trust_aware_answer(question: str, docs: list[dict[str, Any]], generator: Any) -> str:
    if generator is None:
        return MOCK_ANSWER
    context = "\n\n".join(
        f"[{doc.get('chunk_id', '')}] Trust={float(doc.get('trust_score', 0.5)):.3f}\n"
        f"{doc.get('title', '')}\n{doc.get('text', '')}" for doc in docs
    )
    return generator.generate(
        f"{trust_aware_context_instruction()}\n\nQuestion: {question}\n\n"
        f"Retrieved context:\n{context or 'No trusted context.'}\n\nAnswer:"
    )
