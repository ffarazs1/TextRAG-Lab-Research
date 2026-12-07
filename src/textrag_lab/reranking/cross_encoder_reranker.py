"""CrossEncoder reranking with sentence-transformers."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from textrag_lab.retrieval.bm25_retriever import RetrieverError


DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankerError(RetrieverError):
    """Raised when a reranker cannot be loaded or used."""


class CrossEncoderReranker:
    """Rerank candidate chunks with a sentence-transformers CrossEncoder."""

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL) -> None:
        self.model_name = model_name or DEFAULT_RERANKER_MODEL
        self.model = load_cross_encoder(self.model_name)

    def rerank(
        self,
        question: str,
        candidates: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Score question/chunk pairs and return the highest ranked chunks."""
        if top_k <= 0:
            raise RerankerError("Top-k must be greater than 0.")
        if not candidates:
            return []

        pairs = [
            [question, format_candidate_text(candidate)]
            for candidate in candidates
        ]
        try:
            scores = self.model.predict(pairs)
        except Exception as exc:
            raise RerankerError(
                f"CrossEncoder reranking failed with model '{self.model_name}': {exc}"
            ) from exc

        reranked = []
        for candidate_rank, (candidate, score) in enumerate(
            zip(candidates, scores),
            start=1,
        ):
            row = candidate.copy()
            reranker_score = float(score)
            row["candidate_rank"] = candidate_rank
            row["retrieval_score"] = float(row.get("score", 0.0))
            row["reranker_score"] = reranker_score
            row["score"] = reranker_score
            row["reranker_model"] = self.model_name
            reranked.append(row)

        return sorted(
            reranked,
            key=lambda result: result["reranker_score"],
            reverse=True,
        )[:top_k]


@lru_cache(maxsize=4)
def load_cross_encoder(model_name: str) -> Any:
    """Load a CrossEncoder or raise a clean user-facing error."""
    try:
        from sentence_transformers import CrossEncoder
    except (ImportError, ModuleNotFoundError) as exc:
        raise RerankerError(
            "sentence-transformers is not installed, so CrossEncoder reranking "
            "is unavailable. Run 'pip install -r requirements.txt' in the active "
            "Python environment."
        ) from exc

    try:
        return CrossEncoder(model_name)
    except Exception as exc:
        raise RerankerError(
            f"Could not load CrossEncoder reranker model '{model_name}'. "
            "Make sure the model name is valid and available to this environment. "
            f"Original error: {exc}"
        ) from exc


def cross_encoder_dependency_available() -> tuple[bool, str]:
    """Return whether sentence-transformers exposes CrossEncoder."""
    try:
        from sentence_transformers import CrossEncoder  # noqa: F401
    except (ImportError, ModuleNotFoundError):
        return (
            False,
            "sentence-transformers CrossEncoder is not available in the active Python environment.",
        )
    except Exception as exc:
        return False, f"CrossEncoder dependency check failed: {exc}"
    return True, "CrossEncoder dependency is available."


def format_candidate_text(candidate: dict[str, Any]) -> str:
    """Build compact text for a reranker input pair."""
    title = str(candidate.get("title", "")).strip()
    text = str(candidate.get("text", "")).strip()
    if title:
        return f"{title}\n{text}"
    return text
