"""Dense vector retrieval using BGE embeddings and ChromaDB cosine similarity.

Design decision:
- `BAAI/bge-small-en-v1.5` recommends prepending a short instruction prefix
  to queries ("Represent this sentence for searching relevant passages: ")
  while keeping document passages unprefixed.
- ChromaDB returns cosine distance (0 = identical, 2 = opposite), which we
  convert to `similarity = max(0.0, 1.0 - distance)` so higher always means
  more relevant.
"""

from pathlib import Path

from src.config import settings
from src.ingestion.indexer import get_chroma_collection, get_embedding_model
from src.retrieval.schemas import RetrievedChunk

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _format_query(query: str, model_name: str) -> str:
    """Add BGE retrieval instruction prefix when using BGE models."""
    if "bge" in model_name.lower():
        return f"{BGE_QUERY_PREFIX}{query.strip()}"
    return query.strip()


class VectorRetriever:
    """Semantic similarity retriever backed by ChromaDB."""

    def __init__(
        self,
        chroma_dir: Path | None = None,
        collection_name: str | None = None,
        embedding_model_name: str | None = None,
    ) -> None:
        self.chroma_dir = Path(chroma_dir or settings.chroma_dir)
        self.collection_name = collection_name or settings.chroma_collection
        self.embedding_model_name = embedding_model_name or settings.embedding_model

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k semantically similar chunks from ChromaDB."""
        if not query.strip() or top_k <= 0:
            return []

        collection = get_chroma_collection(
            chroma_dir=self.chroma_dir,
            collection_name=self.collection_name,
        )
        total_docs = collection.count()
        if total_docs == 0:
            return []

        model = get_embedding_model(self.embedding_model_name)
        formatted_query = _format_query(query, self.embedding_model_name)
        query_embedding = model.encode(
            [formatted_query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        query_kwargs: dict = {
            "query_embeddings": query_embedding,
            "n_results": min(top_k, total_docs),
            "include": ["documents", "metadatas", "distances"],
        }
        if source_filter:
            query_kwargs["where"] = {"source": source_filter}

        raw = collection.query(**query_kwargs)
        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
            meta = meta or {}
            score = max(0.0, 1.0 - float(dist))
            results.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", chunk_id)),
                    text=str(text),
                    source=str(meta.get("source", "unknown")),
                    page=int(meta.get("page", 0)),
                    score=score,
                    retrieval_mode="vector",
                )
            )
        return results
