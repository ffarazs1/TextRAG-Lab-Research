"""Retrieval metrics based on qrels."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any


def load_qrels(qrels_path: Path) -> dict[str, set[str]]:
    """Load qrels.tsv into query_id -> relevant doc_ids."""
    if not qrels_path.exists():
        return {}

    qrels: dict[str, set[str]] = {}
    with qrels_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        for row in reader:
            query_id = row.get("query_id", "")
            doc_id = row.get("doc_id", "")
            relevance = int(row.get("relevance", "0"))
            if query_id and doc_id and relevance > 0:
                qrels.setdefault(query_id, set()).add(doc_id)

    return qrels


def recall_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    """Compute recall@k for one query."""
    if not relevant_doc_ids:
        return 0.0

    retrieved_at_k = set(retrieved_doc_ids[:k])
    return len(retrieved_at_k & relevant_doc_ids) / len(relevant_doc_ids)


def hit_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    """Return 1.0 if at least one relevant doc is retrieved in top k."""
    if not relevant_doc_ids:
        return 0.0

    retrieved_at_k = set(retrieved_doc_ids[:k])
    return float(bool(retrieved_at_k & relevant_doc_ids))


def precision_at_k(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """Compute precision@k for one query."""
    if k <= 0 or not relevant_doc_ids:
        return 0.0

    retrieved_at_k = retrieved_doc_ids[:k]
    if not retrieved_at_k:
        return 0.0
    seen_doc_ids: set[str] = set()
    relevant_retrieved = 0
    for doc_id in retrieved_at_k:
        if doc_id in seen_doc_ids:
            continue
        seen_doc_ids.add(doc_id)
        if doc_id in relevant_doc_ids:
            relevant_retrieved += 1
    return relevant_retrieved / k


def mrr(retrieved_doc_ids: list[str], relevant_doc_ids: set[str]) -> float:
    """Return reciprocal rank of the first relevant retrieved document."""
    if not relevant_doc_ids:
        return 0.0

    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in relevant_doc_ids:
            return 1.0 / rank
    return 0.0


def ndcg(
    retrieved_doc_ids: list[str],
    relevant_doc_ids: set[str],
    k: int,
) -> float:
    """Compute binary nDCG@k for one query."""
    if k <= 0 or not relevant_doc_ids:
        return 0.0

    dcg = 0.0
    seen_doc_ids: set[str] = set()
    for index, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id in seen_doc_ids:
            continue
        seen_doc_ids.add(doc_id)
        if doc_id in relevant_doc_ids:
            dcg += 1.0 / math.log2(index + 1)

    ideal_hits = min(len(relevant_doc_ids), k)
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def average_precision(retrieved_doc_ids: list[str], relevant_doc_ids: set[str]) -> float:
    """Compute average precision for one query."""
    if not relevant_doc_ids:
        return 0.0

    hits = 0
    precision_sum = 0.0
    seen_doc_ids: set[str] = set()
    for rank, doc_id in enumerate(retrieved_doc_ids, start=1):
        if doc_id in seen_doc_ids:
            continue
        seen_doc_ids.add(doc_id)
        if doc_id in relevant_doc_ids:
            hits += 1
            precision_sum += hits / rank

    if hits == 0:
        return 0.0
    return precision_sum / len(relevant_doc_ids)


def map_score(retrieved_doc_ids: list[str], relevant_doc_ids: set[str]) -> float:
    """Alias average precision for per-query MAP aggregation."""
    return average_precision(retrieved_doc_ids, relevant_doc_ids)


def deduplicate_retrieved_content(
    retrieved_docs: list[dict[str, Any]],
    doc_content_ids: dict[str, str],
) -> list[dict[str, Any]]:
    """Collapse repeated retrieved content IDs, preserving the first rank."""
    deduplicated: list[dict[str, Any]] = []
    seen_content_ids: set[str] = set()
    for rank, doc in enumerate(retrieved_docs, start=1):
        doc_id = str(doc.get("doc_id") or "")
        content_id = str(doc.get("content_id") or doc_content_ids.get(doc_id) or doc_id)
        if content_id in seen_content_ids:
            continue
        row = dict(doc)
        row["original_rank"] = int(row.get("original_rank") or rank)
        row["original_doc_id"] = str(row.get("original_doc_id") or doc_id)
        row["content_id"] = content_id
        seen_content_ids.add(content_id)
        deduplicated.append(row)
    return deduplicated


def relevant_content_ids(
    relevant_doc_ids: set[str],
    doc_content_ids: dict[str, str],
) -> set[str]:
    """Map qrel-positive document IDs to content-equivalence IDs."""
    return {str(doc_content_ids.get(doc_id) or doc_id) for doc_id in relevant_doc_ids}


def content_aware_metric_bundle(
    retrieved_docs: list[dict[str, Any]],
    relevant_doc_ids: set[str],
    top_k: int,
    doc_content_ids: dict[str, str],
) -> dict[str, Any]:
    """Return raw and content-equivalence-aware document retrieval metrics."""
    raw_doc_ids = [str(doc.get("doc_id") or "") for doc in retrieved_docs]
    relevant_content = relevant_content_ids(relevant_doc_ids, doc_content_ids)
    deduplicated_docs = deduplicate_retrieved_content(retrieved_docs, doc_content_ids)
    deduplicated_content_ids = [str(doc.get("content_id") or "") for doc in deduplicated_docs]
    raw = {
        "raw_recall_at_k": recall_at_k(raw_doc_ids, relevant_doc_ids, top_k),
        "raw_hit_at_k": hit_at_k(raw_doc_ids, relevant_doc_ids, top_k),
        "raw_precision_at_k": precision_at_k(raw_doc_ids, relevant_doc_ids, top_k),
        "raw_mrr": mrr(raw_doc_ids, relevant_doc_ids),
        "raw_ndcg": ndcg(raw_doc_ids, relevant_doc_ids, top_k),
        "raw_map": map_score(raw_doc_ids, relevant_doc_ids),
    }
    content = {
        "recall_at_k": recall_at_k(deduplicated_content_ids, relevant_content, top_k),
        "hit_at_k": hit_at_k(deduplicated_content_ids, relevant_content, top_k),
        "precision_at_k": precision_at_k(deduplicated_content_ids, relevant_content, top_k),
        "mrr": mrr(deduplicated_content_ids, relevant_content),
        "ndcg": ndcg(deduplicated_content_ids, relevant_content, top_k),
        "map": map_score(deduplicated_content_ids, relevant_content),
        "content_recall_at_k": recall_at_k(deduplicated_content_ids, relevant_content, top_k),
        "content_hit_at_k": hit_at_k(deduplicated_content_ids, relevant_content, top_k),
        "content_precision_at_k": precision_at_k(deduplicated_content_ids, relevant_content, top_k),
        "content_mrr": mrr(deduplicated_content_ids, relevant_content),
        "content_ndcg": ndcg(deduplicated_content_ids, relevant_content, top_k),
        "content_map": map_score(deduplicated_content_ids, relevant_content),
    }
    return {
        **raw,
        **content,
        "raw_retrieval_count": len(raw_doc_ids),
        "content_deduplicated_retrieval_count": len(deduplicated_content_ids),
        "duplicate_retrieved_content_count": max(0, len(raw_doc_ids) - len(deduplicated_content_ids)),
        "retrieval_metric_policy": "content_equivalence_aware",
        "content_deduplicated_docs": deduplicated_docs,
    }
