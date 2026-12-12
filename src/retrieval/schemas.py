"""Shared schemas and types for all retrieval modes."""

from dataclasses import dataclass
from typing import Literal

RetrievalMode = Literal["vector", "bm25", "hybrid", "hybrid_rerank"]

VALID_RETRIEVAL_MODES: tuple[str, ...] = ("vector", "bm25", "hybrid", "hybrid_rerank")


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved text chunk with citation metadata and relevance score."""

    chunk_id: str
    text: str
    source: str
    page: int
    score: float
    retrieval_mode: str
