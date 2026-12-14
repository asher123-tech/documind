"""Tests for Stage 5 FastAPI endpoints (/health, /ingest, /ask)."""

from pathlib import Path

from fastapi.testclient import TestClient
import pymupdf
import pytest

from src.api.app import app
from src.config import settings
from src.generation import ABSTENTION_ANSWER, Citation, GenerationResult
from src.retrieval.schemas import RetrievedChunk


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_health_endpoint_reports_chunks_and_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    """GET /health returns status, chunk count, and sorted unique document names."""

    class _FakeCol:
        def count(self) -> int:
            return 2

    monkeypatch.setattr("src.api.app.get_chroma_collection", lambda: _FakeCol())
    monkeypatch.setattr(
        "src.api.app.load_indexed_chunks",
        lambda: [
            {"source": "b.pdf", "page": 1, "chunk_id": "b::p1::c0", "text": "x"},
            {"source": "a.pdf", "page": 1, "chunk_id": "a::p1::c0", "text": "y"},
        ],
    )

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "chunks_indexed": 2,
        "documents": ["a.pdf", "b.pdf"],
    }


def test_ingest_rejects_non_pdf_and_accepts_pdf_upload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /ingest validates PDF extension and indexes uploaded files safely."""
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(
        "src.api.app.ingest_single_pdf",
        lambda path: type(
            "Stats",
            (),
            {
                "files_processed": 1,
                "pages_extracted": 1,
                "chunks_indexed": 3,
                "collection_count": 3,
            },
        )(),
    )

    client = TestClient(app)

    bad = client.post(
        "/ingest",
        files=[("files", ("notes.txt", b"hello", "text/plain"))],
    )
    assert bad.status_code == 400

    pdf_bytes = _make_pdf_bytes("Section 1: Confidentiality obligations.")
    ok = client.post(
        "/ingest",
        files=[("files", ("../../evil_dir/contract.pdf", pdf_bytes, "application/pdf"))],
    )
    assert ok.status_code == 200
    payload = ok.json()
    assert payload["files_processed"] == 1
    assert payload["chunks_indexed"] == 3
    assert payload["ingested_files"] == ["contract.pdf"]
    # Verify path traversal was stripped
    assert (tmp_path / "contract.pdf").exists()

    # Verify reset=true clears collection via reset_chroma_collection without re-ingesting old files
    reset_calls = []
    monkeypatch.setattr("src.api.app.reset_chroma_collection", lambda: reset_calls.append(True))
    ok_reset = client.post(
        "/ingest",
        files=[("files", ("fresh.pdf", pdf_bytes, "application/pdf"))],
        data={"reset": "true"},
    )
    assert ok_reset.status_code == 200
    assert reset_calls == [True]


def test_ask_endpoint_returns_citations_and_retrieved_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /ask returns answer, citations, abstained flag, and retrieved chunks."""
    sample_chunk = RetrievedChunk(
        chunk_id="nda.pdf::p2::c0",
        text="This Agreement shall be governed by Delaware law.",
        source="nda.pdf",
        page=2,
        score=0.91,
        retrieval_mode="hybrid_rerank",
    )

    monkeypatch.setattr("src.api.app.retrieve", lambda **kwargs: [sample_chunk])
    monkeypatch.setattr(
        "src.api.app.generate_answer",
        lambda **kwargs: GenerationResult(
            answer="The agreement is governed by Delaware law [nda.pdf, 2].",
            citations=[
                Citation(
                    source="nda.pdf",
                    page=2,
                    chunk_id="nda.pdf::p2::c0",
                    quote="This Agreement shall be governed by Delaware law.",
                    score=0.91,
                )
            ],
            abstained=False,
            retrieval_mode="hybrid_rerank",
            retrieved_chunks=[sample_chunk],
        ),
    )

    client = TestClient(app)
    resp = client.post(
        "/ask",
        json={"question": "What is the governing law?", "mode": "hybrid_rerank", "top_k": 5},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is False
    assert "[nda.pdf, 2]" in data["answer"]
    assert len(data["citations"]) == 1
    assert data["citations"][0]["source"] == "nda.pdf"
    assert len(data["retrieved_chunks"]) == 1


def test_ask_endpoint_abstains_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /ask returns canonical abstention when no supporting context exists."""
    monkeypatch.setattr("src.api.app.retrieve", lambda **kwargs: [])
    monkeypatch.setattr(
        "src.api.app.generate_answer",
        lambda **kwargs: GenerationResult(
            answer=ABSTENTION_ANSWER,
            citations=[],
            abstained=True,
            retrieval_mode="vector",
            retrieved_chunks=[],
        ),
    )

    client = TestClient(app)
    resp = client.post("/ask", json={"question": "What is the moon's mass?", "mode": "vector"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is True
    assert data["answer"] == ABSTENTION_ANSWER
    assert data["citations"] == []
