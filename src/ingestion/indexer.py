"""Embedding and ChromaDB indexing pipeline.

Design decisions:
- Uses `BAAI/bge-small-en-v1.5` (384-dim, fast on CPU, strong retrieval quality)
  with L2-normalized embeddings and cosine similarity in ChromaDB.
- Uses `collection.upsert` with deterministic `chunk_id`s so re-running
  ingestion is idempotent.
- Exposes `load_indexed_chunks()` so Stage 3's BM25 index can build directly
  from the exact same chunk corpus stored in ChromaDB without drift.
"""

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.ingestion.chunker import TextChunk, chunk_pages
from src.ingestion.loader import load_pdf_pages, load_pdfs_from_directory

logger = logging.getLogger(__name__)

_EMBEDDING_MODEL_CACHE: dict[str, SentenceTransformer] = {}


@dataclass(frozen=True)
class IngestionStats:
    """Summary returned after running document ingestion."""

    files_processed: int
    pages_extracted: int
    chunks_indexed: int
    collection_count: int


def get_embedding_model(model_name: str | None = None) -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model."""
    name = model_name or settings.embedding_model
    if name not in _EMBEDDING_MODEL_CACHE:
        logger.info("Loading embedding model: %s", name)
        _EMBEDDING_MODEL_CACHE[name] = SentenceTransformer(name)
    return _EMBEDDING_MODEL_CACHE[name]


def reset_chroma_collection(
    chroma_dir: Path | None = None,
    collection_name: str | None = None,
) -> None:
    """Delete and recreate the ChromaDB collection to clear existing chunks."""
    persist_dir = Path(chroma_dir or settings.chroma_dir)
    col_name = collection_name or settings.chroma_collection
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    try:
        client.delete_collection(name=col_name)
    except Exception:
        pass
    client.get_or_create_collection(name=col_name, metadata={"hnsw:space": "cosine"})


def get_chroma_collection(
    chroma_dir: Path | None = None,
    collection_name: str | None = None,
) -> Collection:
    """Open (or create) the persistent ChromaDB collection configured for cosine space."""
    persist_dir = Path(chroma_dir or settings.chroma_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    return client.get_or_create_collection(
        name=collection_name or settings.chroma_collection,
        metadata={"hnsw:space": "cosine"},
    )


def index_chunks(
    chunks: list[TextChunk],
    chroma_dir: Path | None = None,
    collection_name: str | None = None,
    embedding_model_name: str | None = None,
    batch_size: int = 64,
) -> int:
    """Embed chunks and upsert them into ChromaDB. Returns total collection count."""
    collection = get_chroma_collection(chroma_dir=chroma_dir, collection_name=collection_name)
    if not chunks:
        return collection.count()

    model = get_embedding_model(embedding_model_name)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [c.text for c in batch]
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

        collection.upsert(
            ids=[c.chunk_id for c in batch],
            documents=texts,
            metadatas=[c.to_metadata() for c in batch],
            embeddings=embeddings,
        )

    return collection.count()


def ingest_directory(
    data_dir: Path | None = None,
    chroma_dir: Path | None = None,
    collection_name: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    embedding_model_name: str | None = None,
    reset: bool = False,
) -> IngestionStats:
    """Load all PDFs in `data_dir`, chunk them, and index them in ChromaDB."""
    target_dir = Path(data_dir or settings.data_dir)
    persist_dir = Path(chroma_dir or settings.chroma_dir)
    col_name = collection_name or settings.chroma_collection

    if reset:
        client = chromadb.PersistentClient(path=str(persist_dir))
        try:
            client.delete_collection(name=col_name)
        except Exception:
            pass

    pdf_files = sorted(
        p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )
    pages = load_pdfs_from_directory(target_dir)
    chunks = chunk_pages(
        pages,
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
    )
    total_count = index_chunks(
        chunks,
        chroma_dir=persist_dir,
        collection_name=col_name,
        embedding_model_name=embedding_model_name,
    )
    return IngestionStats(
        files_processed=len(pdf_files),
        pages_extracted=len(pages),
        chunks_indexed=len(chunks),
        collection_count=total_count,
    )


def ingest_single_pdf(
    pdf_path: Path,
    chroma_dir: Path | None = None,
    collection_name: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    embedding_model_name: str | None = None,
) -> IngestionStats:
    """Ingest a single PDF file (used by `/ingest` upload endpoint)."""
    pages = load_pdf_pages(pdf_path)
    chunks = chunk_pages(
        pages,
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap if chunk_overlap is not None else settings.chunk_overlap,
    )
    total_count = index_chunks(
        chunks,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
        embedding_model_name=embedding_model_name,
    )
    return IngestionStats(
        files_processed=1,
        pages_extracted=len(pages),
        chunks_indexed=len(chunks),
        collection_count=total_count,
    )


def load_indexed_chunks(
    chroma_dir: Path | None = None,
    collection_name: str | None = None,
) -> list[dict[str, Any]]:
    """Return all indexed chunks (`chunk_id`, `text`, `source`, `page`) from ChromaDB."""
    collection = get_chroma_collection(chroma_dir=chroma_dir, collection_name=collection_name)
    if collection.count() == 0:
        return []

    raw = collection.get(include=["documents", "metadatas"])
    ids = raw.get("ids") or []
    docs = raw.get("documents") or []
    metas = raw.get("metadatas") or []

    results: list[dict[str, Any]] = []
    for chunk_id, text, meta in zip(ids, docs, metas):
        meta = meta or {}
        results.append(
            {
                "chunk_id": meta.get("chunk_id", chunk_id),
                "text": text,
                "source": meta.get("source", "unknown"),
                "page": int(meta.get("page", 0)),
            }
        )
    return results


def main() -> None:
    """CLI entrypoint: `python -m src.ingestion.indexer`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Ingest PDFs from data/ into ChromaDB.")
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--chroma-dir", type=Path, default=settings.chroma_dir)
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument("--reset", action="store_true", help="Clear existing collection first.")
    args = parser.parse_args()

    stats = ingest_directory(
        data_dir=args.data_dir,
        chroma_dir=args.chroma_dir,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        reset=args.reset,
    )
    print(
        f"Ingestion complete: {stats.files_processed} PDFs, "
        f"{stats.pages_extracted} pages, {stats.chunks_indexed} chunks indexed "
        f"(total in ChromaDB: {stats.collection_count})."
    )


if __name__ == "__main__":
    main()
