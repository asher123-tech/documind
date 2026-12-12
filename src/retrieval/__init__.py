"""Retrieval modules: Vector, BM25, Hybrid (RRF), and Cross-Encoder Reranking."""

from pathlib import Path

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker, HybridRerankRetriever
from src.retrieval.schemas import RetrievalMode, RetrievedChunk, VALID_RETRIEVAL_MODES
from src.retrieval.vector import VectorRetriever


def retrieve(
    query: str,
    mode: RetrievalMode = "hybrid_rerank",
    top_k: int = 5,
    source_filter: str | None = None,
    chroma_dir: Path | None = None,
    collection_name: str | None = None,
) -> list[RetrievedChunk]:
    """Unified entrypoint to run any of DocuMind's four retrieval strategies."""
    if mode == "vector":
        return VectorRetriever(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
        ).retrieve(query=query, top_k=top_k, source_filter=source_filter)
    if mode == "bm25":
        return BM25Retriever(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
        ).retrieve(query=query, top_k=top_k, source_filter=source_filter)
    if mode == "hybrid":
        return HybridRetriever(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
        ).retrieve(query=query, top_k=top_k, source_filter=source_filter)
    if mode == "hybrid_rerank":
        return HybridRerankRetriever(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
        ).retrieve(query=query, top_k=top_k, source_filter=source_filter)
    raise ValueError(f"Unsupported retrieval mode: {mode!r}. Choose from {VALID_RETRIEVAL_MODES}.")


__all__ = [
    "BM25Retriever",
    "CrossEncoderReranker",
    "HybridRerankRetriever",
    "HybridRetriever",
    "RetrievalMode",
    "RetrievedChunk",
    "VALID_RETRIEVAL_MODES",
    "VectorRetriever",
    "reciprocal_rank_fusion",
    "retrieve",
]
