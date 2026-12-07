"""Safe internal tool registry for Agentic Text-only RAG."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from textrag_lab.evaluation.answer_verification import verify_answer_support
from textrag_lab.evaluation.confidence_scoring import score_confidence
from textrag_lab.reranking.cross_encoder_reranker import DEFAULT_RERANKER_MODEL, CrossEncoderReranker
from textrag_lab.retrieval.bm25_retriever import RetrieverError, load_bm25_retriever
from textrag_lab.retrieval.dense_retriever import load_dense_retriever
from textrag_lab.techniques.compression_rag import compress_retrieved_docs
from textrag_lab.techniques.hybrid_rag import merge_results
from textrag_lab.techniques.rerank_rag import retrieve_candidates as retrieve_rerank_candidates


BASE_TOOLS = {
    "bm25_retrieve",
    "dense_retrieve",
    "hybrid_retrieve",
    "rerank_retrieve",
    "compress_context",
    "verify_evidence",
    "confidence_score",
}


def allowed_tools_for_config(config: dict[str, Any]) -> set[str]:
    """Return enabled internal tools for the current run config."""
    tools = {"bm25_retrieve", "dense_retrieve", "hybrid_retrieve", "rerank_retrieve"}
    if bool(config.get("allow_context_compression", False)):
        tools.add("compress_context")
    if bool(config.get("allow_evidence_verification", False)):
        tools.add("verify_evidence")
    if bool(config.get("allow_confidence_check", False)):
        tools.add("confidence_score")
    return tools & BASE_TOOLS


def execute_tool(
    tool_name: str,
    tool_input: dict[str, Any],
    state: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Execute one safe internal tool."""
    if tool_name == "bm25_retrieve":
        docs = retrieve_docs("bm25", str(tool_input.get("query") or state["question"]), int(tool_input.get("top_k", 5)), config)
        state["evidence"].extend(docs)
        return {"retrieved_count": len(docs), "chunk_ids": [doc.get("chunk_id") for doc in docs], "retrieved_docs": docs}
    if tool_name == "dense_retrieve":
        docs = retrieve_docs("dense", str(tool_input.get("query") or state["question"]), int(tool_input.get("top_k", 5)), config)
        state["evidence"].extend(docs)
        return {"retrieved_count": len(docs), "chunk_ids": [doc.get("chunk_id") for doc in docs], "retrieved_docs": docs}
    if tool_name == "hybrid_retrieve":
        docs = retrieve_docs("hybrid", str(tool_input.get("query") or state["question"]), int(tool_input.get("top_k", 5)), config)
        state["evidence"].extend(docs)
        return {"retrieved_count": len(docs), "chunk_ids": [doc.get("chunk_id") for doc in docs], "retrieved_docs": docs}
    if tool_name == "rerank_retrieve":
        docs = retrieve_docs("rerank", str(tool_input.get("query") or state["question"]), int(tool_input.get("top_k", 5)), config)
        state["evidence"].extend(docs)
        return {"retrieved_count": len(docs), "chunk_ids": [doc.get("chunk_id") for doc in docs], "retrieved_docs": docs}
    if tool_name == "compress_context":
        evidence = dedupe_docs(state["evidence"])
        result = compress_retrieved_docs(
            state["question"],
            evidence,
            str(config.get("compression_mode", "extractive_sentence")),
            int(tool_input.get("max_context_tokens", config.get("max_context_tokens", 160))),
        )
        state["compressed_context"] = result
        return result
    if tool_name == "verify_evidence":
        evidence = dedupe_docs(state["evidence"])
        verification = verify_answer_support(
            state["question"],
            state.get("draft_answer", ""),
            evidence,
            [str(doc.get("chunk_id", "")) for doc in evidence],
            "lexical_overlap",
            float(tool_input.get("threshold", 0.25)),
        )
        state["verification"] = verification
        return verification
    if tool_name == "confidence_score":
        evidence = dedupe_docs(state["evidence"])
        confidence = score_confidence(
            state["question"],
            state.get("draft_answer", ""),
            evidence,
            str(tool_input.get("mode", "combined")),
        )
        state["confidence"] = confidence
        return confidence
    raise RetrieverError(f"Unknown or disallowed agent tool: {tool_name}")


def retrieve_docs(
    backend: str,
    query: str,
    top_k: int,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Retrieve docs with an internal backend."""
    if backend == "bm25":
        docs = load_bm25_retriever(Path(config["index_path"])).search(query, top_k)
    elif backend == "dense":
        docs = load_dense_retriever(Path(config["dense_index_path"]), Path(config["dense_metadata_path"])).search(query, top_k)
    elif backend == "hybrid":
        bm25_docs = load_bm25_retriever(Path(config["index_path"])).search(query, top_k)
        dense_docs = load_dense_retriever(Path(config["dense_index_path"]), Path(config["dense_metadata_path"])).search(query, top_k)
        docs = merge_results(
            bm25_docs,
            dense_docs,
            top_k,
            bm25_weight=float(config.get("bm25_weight", 0.5)),
            dense_weight=float(config.get("dense_weight", 0.5)),
        )
    elif backend == "rerank":
        candidates = retrieve_rerank_candidates(
            query,
            config,
            max(int(config.get("candidate_count", 20)), top_k),
            str(config.get("rerank_candidate_source", "bm25")),
        )
        docs = CrossEncoderReranker(str(config.get("reranker") or DEFAULT_RERANKER_MODEL)).rerank(query, candidates, top_k)
    else:
        raise RetrieverError("Agent retrieval backend must be bm25, dense, hybrid, or rerank.")
    return annotate_docs(docs, backend)


def annotate_docs(docs: list[dict[str, Any]], backend: str) -> list[dict[str, Any]]:
    """Annotate retrieved docs with the agent tool backend."""
    annotated = []
    for doc in docs:
        row = doc.copy()
        row["agent_retrieval_backend"] = backend
        annotated.append(row)
    return annotated


def dedupe_docs(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate evidence by chunk id."""
    seen = set()
    deduped = []
    for doc in docs:
        chunk_id = str(doc.get("chunk_id", ""))
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        deduped.append(doc)
    return deduped

