"""Base retrieval interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseRetriever(ABC):
    """Common interface for retrievers."""

    @abstractmethod
    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Return the top matching chunks for a query."""
