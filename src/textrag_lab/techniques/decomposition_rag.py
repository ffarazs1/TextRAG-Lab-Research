"""Decomposition RAG with sub-question retrieval and answer synthesis."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from textrag_lab.generation.base import BaseGenerator
from textrag_lab.generation.factory import is_real_generator_mode, make_configured_generator
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_bm25_retriever
from textrag_lab.retrieval.dense_retriever import load_dense_retriever
from textrag_lab.techniques.base import BaseTechnique, RAGResult, make_result
from textrag_lab.techniques.hybrid_rag import merge_results


MOCK_FINAL_ANSWER = "Mock answer using decomposed retrieved evidence"
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


class DecompositionRAGTechnique:
    """Break complex questions into retrieval-friendly sub-questions."""

    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run Decomposition RAG for one question."""
        retrieval_backend = str(
            config.get("retrieval_backend") or config.get("retriever_type", "bm25")
        )
        decomposition_mode = str(config.get("decomposition_mode", "rule_based"))
        max_subquestions = clamp_int(config.get("max_subquestions", 3), 1, 6)
        top_k_per_subquestion = max(1, int(config.get("top_k_per_subquestion", 3)))
        evidence_merge_mode = str(config.get("evidence_merge_mode", "deduplicate"))
        final_top_k = max(1, int(config.get("final_top_k", 5)))
        generator_name = str(config.get("generator", "mock"))

        subquestions = decompose_question(
            question=question,
            mode=decomposition_mode,
            max_subquestions=max_subquestions,
            config=config,
            generator_name=generator_name,
        )
        subquestion_records = []
        all_retrieved_docs: list[dict[str, Any]] = []
        for index, subquestion in enumerate(subquestions, start=1):
            retrieved_docs = retrieve_subquestion_docs(
                query=subquestion,
                config=config,
                retrieval_backend=retrieval_backend,
                top_k=top_k_per_subquestion,
                subquestion_id=index,
            )
            all_retrieved_docs.extend(retrieved_docs)
            subquestion_records.append(
                {
                    "subquestion_id": index,
                    "subquestion": subquestion,
                    "retrieved_docs": retrieved_docs,
                }
            )

        final_evidence = select_final_evidence(
            all_retrieved_docs,
            evidence_merge_mode,
            final_top_k,
        )
        answer = MOCK_FINAL_ANSWER
        if is_real_generator_mode(generator_name):
            generator = make_openrouter_generator(config)
            answer = generator.generate(
                build_final_prompt(question, subquestions, final_evidence)
            )

        citations = [doc["chunk_id"] for doc in final_evidence]
        unique_chunk_count = len({doc.get("chunk_id", "") for doc in all_retrieved_docs})
        duplicate_chunk_count = max(0, len(all_retrieved_docs) - unique_chunk_count)
        metadata = {
            "technique": "Decomposition RAG",
            "question": question,
            "generator": generator_name,
            "model": config.get("model"),
            "retriever_type": retrieval_backend,
            "retrieval_backend": retrieval_backend,
            "decomposition_mode": decomposition_mode,
            "generated_subquestions": subquestions,
            "number_of_subquestions": len(subquestions),
            "max_subquestions": max_subquestions,
            "top_k_per_subquestion": top_k_per_subquestion,
            "evidence_merge_mode": evidence_merge_mode,
            "number_of_unique_chunks": unique_chunk_count,
            "unique_chunks_retrieved": unique_chunk_count,
            "duplicate_chunk_count": duplicate_chunk_count,
            "total_retrieved_chunks": len(all_retrieved_docs),
            "final_top_k": final_top_k,
            "subquestions": subquestion_records,
            "final_selected_evidence": final_evidence,
            "final_answer": answer,
        }
        return make_result(
            answer=answer,
            retrieved_docs=final_evidence,
            citations=citations,
            metadata=metadata,
        )


def run_query(question: str, config: dict[str, Any]) -> RAGResult:
    """Run Decomposition RAG for one question."""
    return DecompositionRAGTechnique().run_query(question, config)


def decompose_question(
    question: str,
    mode: str,
    max_subquestions: int,
    config: dict[str, Any],
    generator_name: str,
) -> list[str]:
    """Return retrieval-friendly sub-questions using the selected mode."""
    if mode == "generator_subquestions":
        if is_real_generator_mode(generator_name):
            generator = make_openrouter_generator(config)
            generated = generator.generate(build_decomposition_prompt(question, max_subquestions))
            parsed = parse_subquestions(generated, max_subquestions)
            return parsed or [question]
        return rule_based_subquestions(question, max_subquestions)
    if mode == "rule_based":
        return rule_based_subquestions(question, max_subquestions)
    if mode == "keyword_split":
        return keyword_subquestions(question, max_subquestions)
    raise RetrieverError(
        "decomposition_mode must be one of: generator_subquestions, rule_based, keyword_split."
    )


def retrieve_subquestion_docs(
    query: str,
    config: dict[str, Any],
    retrieval_backend: str,
    top_k: int,
    subquestion_id: int,
) -> list[dict[str, Any]]:
    """Retrieve evidence for one sub-question."""
    if retrieval_backend == "bm25":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError("Decomposition RAG with BM25 requires config['index_path'].")
        docs = load_bm25_retriever(Path(index_path)).search(query, top_k)
    elif retrieval_backend == "dense":
        docs = load_decomposition_dense_retriever(config).search(query, top_k)
    elif retrieval_backend == "hybrid":
        index_path = config.get("index_path")
        if not index_path:
            raise RetrieverError(
                "Decomposition RAG with hybrid requires config['index_path']."
            )
        bm25_docs = load_bm25_retriever(Path(index_path)).search(query, top_k)
        dense_docs = load_decomposition_dense_retriever(config).search(query, top_k)
        docs = merge_results(
            bm25_docs,
            dense_docs,
            top_k,
            bm25_weight=float(config.get("bm25_weight", 0.5)),
            dense_weight=float(config.get("dense_weight", 0.5)),
        )
    else:
        raise RetrieverError(
            "Decomposition RAG retriever must be one of: bm25, dense, hybrid."
        )

    annotated = []
    for doc in docs:
        row = doc.copy()
        row["subquestion_id"] = subquestion_id
        row["decomposition_retriever"] = retrieval_backend
        annotated.append(row)
    return annotated


def load_decomposition_dense_retriever(config: dict[str, Any]) -> Any:
    """Load the dense retriever needed by dense or hybrid decomposition retrieval."""
    dense_index_path = config.get("dense_index_path")
    dense_metadata_path = config.get("dense_metadata_path")
    if not dense_index_path:
        raise RetrieverError("Decomposition RAG with dense requires config['dense_index_path'].")
    if not dense_metadata_path:
        raise RetrieverError(
            "Decomposition RAG with dense requires config['dense_metadata_path']."
        )
    return load_dense_retriever(Path(dense_index_path), Path(dense_metadata_path))


def select_final_evidence(
    retrieved_docs: list[dict[str, Any]],
    evidence_merge_mode: str,
    final_top_k: int,
) -> list[dict[str, Any]]:
    """Merge sub-question evidence and select final context."""
    if evidence_merge_mode == "keep_all":
        return retrieved_docs[:final_top_k]
    if evidence_merge_mode not in {"deduplicate", "rerank_final"}:
        raise RetrieverError(
            "evidence_merge_mode must be one of: deduplicate, keep_all, rerank_final."
        )

    deduplicated = deduplicate_docs(retrieved_docs)
    if evidence_merge_mode == "rerank_final":
        deduplicated.sort(
            key=lambda doc: (
                -float(doc.get("score", doc.get("combined_score", 0.0))),
                int(doc.get("subquestion_id", 0)),
            )
        )
    return deduplicated[:final_top_k]


def rule_based_subquestions(question: str, max_subquestions: int) -> list[str]:
    """Split a question using simple conjunction and comparison cues."""
    cleaned = clean_question(question)
    lower = cleaned.lower()
    parts: list[str] = []

    if " compare " in f" {lower} ":
        parts.extend([f"What is relevant about {cleaned}?", f"How do the compared items differ in {cleaned}?"])
    elif " before " in f" {lower} " or " after " in f" {lower} ":
        parts.extend([f"What happened before in {cleaned}?", f"What happened after in {cleaned}?"])
    elif " and " in f" {lower} ":
        parts.extend(split_on_conjunction(cleaned))
    else:
        question_words = re.findall(r"\b(who|what|where|when)\b", lower)
        if len(set(question_words)) > 1:
            parts.extend([f"{word.title()} is relevant to {cleaned}?" for word in sorted(set(question_words))])

    return normalize_subquestions(parts, cleaned, max_subquestions)


def keyword_subquestions(question: str, max_subquestions: int) -> list[str]:
    """Create short retrieval queries from important keywords."""
    terms = sorted(keyword_terms(question))[:max_subquestions]
    if not terms:
        return [question]
    return [f"{term} {question}" for term in terms][:max_subquestions]


def split_on_conjunction(question: str) -> list[str]:
    """Split a question around 'and' while preserving question intent."""
    pieces = [piece.strip(" ,?") for piece in re.split(r"\band\b", question, flags=re.I)]
    pieces = [piece for piece in pieces if piece]
    if len(pieces) < 2:
        return []
    return [piece if piece.endswith("?") else f"{piece}?" for piece in pieces]


def parse_subquestions(text: str, max_subquestions: int) -> list[str]:
    """Parse generator output into a safe list of sub-questions."""
    rows = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        if not cleaned:
            continue
        rows.append(cleaned if cleaned.endswith("?") else f"{cleaned}?")
        if len(rows) >= max_subquestions:
            break
    return rows


def normalize_subquestions(
    candidates: list[str],
    fallback_question: str,
    max_subquestions: int,
) -> list[str]:
    """Deduplicate and bound generated sub-questions."""
    normalized = []
    seen = set()
    for candidate in candidates:
        cleaned = clean_question(candidate)
        if not cleaned:
            continue
        if not cleaned.endswith("?"):
            cleaned = f"{cleaned}?"
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(cleaned)
        if len(normalized) >= max_subquestions:
            break
    return normalized or [fallback_question]


def build_decomposition_prompt(question: str, max_subquestions: int) -> str:
    """Build the prompt for generator-based decomposition."""
    return (
        "Break the complex question into short, retrieval-friendly sub-questions. "
        f"Return at most {max_subquestions} lines. Do not answer them.\n\n"
        f"Question: {question}\n\n"
        "Sub-questions:"
    )


def build_final_prompt(
    question: str,
    subquestions: list[str],
    final_evidence: list[dict[str, Any]],
) -> str:
    """Build final synthesis prompt from original question, sub-questions, and evidence."""
    subquestion_text = "\n".join(f"- {subquestion}" for subquestion in subquestions)
    evidence_text = format_context(final_evidence)
    return (
        "Answer the original question using only the evidence. "
        "Use the sub-questions as a guide, but provide one concise final answer.\n\n"
        f"Original question: {question}\n\n"
        f"Sub-questions:\n{subquestion_text}\n\n"
        f"Evidence:\n{evidence_text}\n\n"
        "Final answer:"
    )


def format_context(retrieved_docs: list[dict[str, Any]]) -> str:
    """Format retrieved docs for generator prompts."""
    blocks = []
    for doc in retrieved_docs:
        blocks.append(f"[{doc.get('chunk_id', '')}] {doc.get('title', '')}\n{doc.get('text', '')}")
    return "\n\n".join(blocks) or "No retrieved evidence."


def deduplicate_docs(retrieved_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first occurrence of each chunk id."""
    seen: set[str] = set()
    unique_docs = []
    for doc in retrieved_docs:
        chunk_id = str(doc.get("chunk_id", ""))
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        unique_docs.append(doc)
    return unique_docs


def clean_question(text: str) -> str:
    """Normalize whitespace and trailing punctuation."""
    return re.sub(r"\s+", " ", text).strip()


def keyword_terms(text: str) -> set[str]:
    """Return normalized lightweight keyword terms."""
    return {
        token
        for token in re.findall(r"[A-Za-z0-9]+", text.lower())
        if token not in STOPWORDS and len(token) > 1
    }


def make_openrouter_generator(config: dict[str, Any]) -> BaseGenerator:
    """Build a real generator from technique config."""
    return make_configured_generator(config)


def clamp_int(value: Any, minimum: int, maximum: int) -> int:
    """Clamp an integer setting."""
    return max(minimum, min(maximum, int(value)))
