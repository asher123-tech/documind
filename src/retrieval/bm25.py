"""Lexical keyword retrieval using BM25 (`rank_bm25`).

Design decision:
- BM25 excels on exact legal terms, party names, section numbers (e.g.,
  "Section 10.2"), dollar amounts, and acronyms where dense embeddings can blur
  exact tokens.
- The BM25 index is built directly from ChromaDB's stored chunks and
  auto-refreshes whenever the collection count changes, keeping vector and
  keyword indices strictly synchronized.
"""

from pathlib import Path
import re
from typing import Any

from rank_bm25 import BM25Okapi

from src.config import settings
from src.ingestion.indexer import get_chroma_collection, load_indexed_chunks
from src.retrieval.schemas import RetrievedChunk

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer preserving section numbers and codes."""
    return _TOKEN_PATTERN.findall(text.lower())


class BM25Retriever:
    """Keyword-based BM25 retriever synchronized with the ChromaDB chunk store."""

    def __init__(
        self,
        chroma_dir: Path | None = None,
        collection_name: str | None = None,
    ) -> None:
        self.chroma_dir = Path(chroma_dir or settings.chroma_dir)
        self.collection_name = collection_name or settings.chroma_collection
        self._chunks: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None
        self._indexed_count: int = -1

    def refresh(self) -> None:
        """Reload chunks from ChromaDB and rebuild the BM25 index."""
        self._chunks = load_indexed_chunks(
            chroma_dir=self.chroma_dir,
            collection_name=self.collection_name,
        )
        self._indexed_count = len(self._chunks)
        if not self._chunks:
            self._bm25 = None
            return
        tokenized_corpus = [tokenize(c["text"]) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def _ensure_index(self) -> None:
        """Rebuild the in-memory BM25 index if ChromaDB changed since last build."""
        collection = get_chroma_collection(
            chroma_dir=self.chroma_dir,
            collection_name=self.collection_name,
        )
        current_count = collection.count()
        if self._bm25 is None or current_count != self._indexed_count:
            self.refresh()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k chunks ranked by BM25 score (strictly > 0)."""
        query_tokens = tokenize(query)
        if not query_tokens or top_k <= 0:
            return []

        self._ensure_index()
        if self._bm25 is None or not self._chunks:
            return []

        scores = self._bm25.get_scores(query_tokens)

        scored_indices = [
            (idx, float(score))
            for idx, score in enumerate(scores)
            if score > 0.0
            and (source_filter is None or self._chunks[idx]["source"] == source_filter)
        ]
        scored_indices.sort(key=lambda item: item[1], reverse=True)

        results: list[RetrievedChunk] = []
        for idx, score in scored_indices[:top_k]:
            chunk = self._chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk["chunk_id"]),
                    text=str(chunk["text"]),
                    source=str(chunk["source"]),
                    page=int(chunk["page"]),
                    score=score,
                    retrieval_mode="bm25",
                )
            )
        return results
