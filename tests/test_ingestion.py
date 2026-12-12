"""Unit and integration tests for Stage 2 ingestion (loader, chunker, indexer)."""

from pathlib import Path

import pymupdf
import numpy as np
import pytest

from src.ingestion.chunker import chunk_pages, split_text_with_overlap
from src.ingestion.indexer import ingest_directory, load_indexed_chunks
from src.ingestion.loader import PageDocument, load_pdf_pages


class _FakeEmbedder:
    """Deterministic lightweight embedder for fast offline unit tests."""

    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False):
        vecs = []
        for idx, t in enumerate(texts):
            v = np.array([float(len(t) % 97 + 1), float((idx + 1) * 3), 1.0], dtype=np.float32)
            if normalize_embeddings:
                v = v / np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


def _create_sample_pdf(path: Path, pages_text: list[str]) -> Path:
    """Helper to generate a multi-page PDF with PyMuPDF for testing."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def test_split_text_with_overlap_bounds_and_overlap() -> None:
    """Chunks should stay within chunk_size and overlap across boundaries."""
    text = " ".join([f"Clause{i} governs confidentiality obligations." for i in range(40)])
    chunks = split_text_with_overlap(text, chunk_size=200, chunk_overlap=50)

    assert len(chunks) > 2
    assert all(len(c) <= 200 for c in chunks)
    # Consecutive chunks should share overlapping words
    tail_words = set(chunks[0].split()[-4:])
    head_words = set(chunks[1].split()[:8])
    assert tail_words & head_words


def test_split_text_validation_and_empty_input() -> None:
    """Invalid overlap/size raises ValueError; empty text returns empty list."""
    assert split_text_with_overlap("   \n\n ", chunk_size=100, chunk_overlap=20) == []
    with pytest.raises(ValueError):
        split_text_with_overlap("hello", chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError):
        split_text_with_overlap("hello", chunk_size=0, chunk_overlap=0)


def test_chunk_pages_preserves_metadata_and_ids() -> None:
    """Chunk IDs should encode source, 1-based page number, and chunk index."""
    pages = [
        PageDocument(source="nda.pdf", page=1, text="First page paragraph. " * 20),
        PageDocument(source="nda.pdf", page=3, text="Third page clause."),
    ]
    chunks = chunk_pages(pages, chunk_size=120, chunk_overlap=20)

    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "nda.pdf::p1::c0"
    assert chunks[-1].chunk_id == "nda.pdf::p3::c0"
    assert chunks[-1].to_metadata() == {
        "source": "nda.pdf",
        "page": 3,
        "chunk_id": "nda.pdf::p3::c0",
    }


def test_load_pdf_pages_preserves_page_numbers_and_skips_blank(tmp_path: Path) -> None:
    """PyMuPDF loader keeps exact 1-based page numbers and skips blank pages."""
    pdf_path = _create_sample_pdf(
        tmp_path / "service_agreement.pdf",
        ["Section 1: Services", "", "Section 2: Payment Terms"],
    )
    pages = load_pdf_pages(pdf_path)

    assert len(pages) == 2
    assert pages[0].source == "service_agreement.pdf"
    assert pages[0].page == 1
    assert "Section 1: Services" in pages[0].text
    assert pages[1].page == 3
    assert "Section 2: Payment Terms" in pages[1].text


def test_ingest_directory_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-ingesting the same PDF directory updates ChromaDB without duplicating chunks."""
    data_dir = tmp_path / "data"
    chroma_dir = tmp_path / "chroma"
    data_dir.mkdir()

    _create_sample_pdf(
        data_dir / "master_contract.pdf",
        ["Confidentiality applies for 5 years. " * 15, "Governing law is Delaware."],
    )

    monkeypatch.setattr("src.ingestion.indexer.get_embedding_model", lambda _name=None: _FakeEmbedder())

    stats1 = ingest_directory(
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        collection_name="test_collection",
        chunk_size=250,
        chunk_overlap=50,
    )
    stats2 = ingest_directory(
        data_dir=data_dir,
        chroma_dir=chroma_dir,
        collection_name="test_collection",
        chunk_size=250,
        chunk_overlap=50,
    )

    assert stats1.files_processed == 1
    assert stats1.pages_extracted == 2
    assert stats1.chunks_indexed > 1
    assert stats1.collection_count == stats1.chunks_indexed
    assert stats2.collection_count == stats1.collection_count

    stored = load_indexed_chunks(chroma_dir=chroma_dir, collection_name="test_collection")
    assert len(stored) == stats1.collection_count
    assert all({"chunk_id", "text", "source", "page"} <= set(item.keys()) for item in stored)
