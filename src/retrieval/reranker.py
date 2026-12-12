"""Two-stage retrieval with Cross-Encoder reranking.

Design decision:
- Bi-encoders (`bge-small`) embed query and chunk separately (fast, O(1) at
  query time via ANN index), so subtle query-document interactions can be missed.
- A Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reads `(query, chunk)`
  jointly with full cross-attention. It is too slow to run on thousands of
  chunks, so we fetch top `candidate_k` (default 20) via Hybrid RRF and rerank
  down to `top_k` (default 5).
- Raw cross-encoder logits are passed through a sigmoid function (`1 / (1 + e^-x)`)
  so scores map cleanly to (0, 1) for downstream confidence gating.
"""

import logging
import math
from pathlib import Path

from sentence_transformers import CrossEncoder

from src.config import settings
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

_RERANKER_CACHE: dict[str, CrossEncoder] = {}


def get_reranker_model(model_name: str | None = None) -> CrossEncoder:
    """Load and cache the CrossEncoder reranker model."""
    name = model_name or settings.reranker_model
    if name not in _RERANKER_CACHE:
        logger.info("Loading cross-encoder reranker: %s", name)
        _RERANKER_CACHE[name] = CrossEncoder(name)
    return _RERANKER_CACHE[name]


def _sigmoid(logit: float) -> float:
    """Numerically stable sigmoid mapping raw logits to (0, 1)."""
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp_x = math.exp(logit)
    return exp_x / (1.0 + exp_x)


class CrossEncoderReranker:
    """Reranks a candidate list of RetrievedChunk using a CrossEncoder."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.reranker_model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
        mode_label: str = "hybrid_rerank",
    ) -> list[RetrievedChunk]:
        """Score `(query, chunk.text)` pairs and return the top-k reranked chunks."""
        if not candidates or top_k <= 0:
            return []

        model = get_reranker_model(self.model_name)
        pairs = [(query, c.text) for c in candidates]
        raw_scores = model.predict(pairs, show_progress_bar=False)

        reranked = [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                source=chunk.source,
                page=chunk.page,
                score=_sigmoid(float(logit)),
                retrieval_mode=mode_label,
            )
            for chunk, logit in zip(candidates, raw_scores)
        ]
        reranked.sort(key=lambda c: c.score, reverse=True)
        return reranked[:top_k]


class HybridRerankRetriever:
    """Two-stage retriever: Hybrid RRF candidates -> Cross-Encoder reranking."""

    def __init__(
        self,
        chroma_dir: Path | None = None,
        collection_name: str | None = None,
        embedding_model_name: str | None = None,
        reranker_model_name: str | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.hybrid_retriever = HybridRetriever(
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            embedding_model_name=embedding_model_name,
            rrf_k=rrf_k,
        )
        self.reranker = CrossEncoderReranker(model_name=reranker_model_name)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Fetch `candidate_k` hybrid hits and rerank down to `top_k`."""
        if not query.strip() or top_k <= 0:
            return []

        candidates = self.hybrid_retriever.retrieve(
            query=query,
            top_k=max(candidate_k, top_k),
            candidate_k=max(candidate_k, top_k * 4),
            source_filter=source_filter,
        )
        return self.reranker.rerank(query=query, candidates=candidates, top_k=top_k)
