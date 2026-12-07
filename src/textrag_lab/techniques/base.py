"""Base interfaces for RAG techniques."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


RAGResult = Dict[str, Any]


class BaseTechnique(ABC):
    """Common interface for query-time RAG techniques."""

    @abstractmethod
    def run_query(self, question: str, config: dict[str, Any]) -> RAGResult:
        """Run one question and return answer, retrieval, citations, and metadata."""


def make_result(
    answer: str,
    retrieved_docs: list[dict[str, Any]] | None = None,
    citations: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> RAGResult:
    """Build a consistent technique response."""
    return {
        "answer": answer,
        "retrieved_docs": retrieved_docs or [],
        "citations": citations or [],
        "metadata": metadata or {},
    }
