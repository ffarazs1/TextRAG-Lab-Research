"""Base interfaces for text generators."""

from __future__ import annotations

from abc import ABC, abstractmethod


class GeneratorError(Exception):
    """Raised when a generator cannot return text."""


class BaseGenerator(ABC):
    """Common interface for local and remote text generators."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate text for a prompt."""
