"""Hybrid retrieval combining dense vector search and BM25 via Reciprocal Rank Fusion.

Design decision:
- Vector cosine similarities ([0, 1]) and BM25 scores (unbounded) cannot be
  meaningfully added without brittle score normalization.
- Reciprocal Rank Fusion (RRF) merges ranked lists using only rank positions:
      RRF(doc) = sum( 1 / (k + rank_i(doc)) )   with k = 60
- Chunks that rank well in BOTH semantic and lexical search receive a strong
  combined boost, while top hits from either modality still surface.
"""

from collections import defaultdict
from pathlib import Path

from src.retrieval.bm25 import BM25Retriever
from src.retrieval.schemas import RetrievedChunk
from src.retrieval.vector import VectorRetriever


def reciprocal_rank_fusion(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int = 5,
    mode_label: str = "hybrid",
) -> list[RetrievedChunk]:
    """Fuse multiple ranked lists of RetrievedChunk using Reciprocal Rank Fusion."""
    if top_k <= 0:
        return []

    rrf_scores: dict[str, float] = defaultdict(float)
    chunk_by_id: dict[str, RetrievedChunk] = {}

    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            rrf_scores[chunk.chunk_id] += 1.0 / (rrf_k + rank)
            if chunk.chunk_id not in chunk_by_id:
                chunk_by_id[chunk.chunk_id] = chunk

    sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

    fused: list[RetrievedChunk] = []
    for cid in sorted_ids[:top_k]:
        base = chunk_by_id[cid]
        fused.append(
            RetrievedChunk(
                chunk_id=base.chunk_id,
                text=base.text,
                source=base.source,
                page=base.page,
                score=rrf_scores[cid],
                retrieval_mode=mode_label,
            )
        )
    return fused


class HybridRetriever:
    """Fuses VectorRetriever and BM25Retriever candidates via RRF."""

    def __init__(
        self,
        chroma_dir: Path | None = None,
        collection_name: str | None = None,
        embedding_model_name: str | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.vector_retriever = VectorRetriever(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            embedding_model_name=embedding_model_name,
        )
        self.bm25_retriever = BM25Retriever(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
        )
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int | None = None,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve `candidate_k` results from each modality and fuse down to `top_k`."""
        if not query.strip() or top_k <= 0:
            return []

        fetch_k = candidate_k or max(top_k * 4, 20)
        vector_hits = self.vector_retriever.retrieve(
            query=query,
            top_k=fetch_k,
            source_filter=source_filter,
        )
        bm25_hits = self.bm25_retriever.retrieve(
            query=query,
            top_k=fetch_k,
            source_filter=source_filter,
        )
        return reciprocal_rank_fusion(
            ranked_lists=[vector_hits, bm25_hits],
            rrf_k=self.rrf_k,
            top_k=top_k,
            mode_label="hybrid",
        )
