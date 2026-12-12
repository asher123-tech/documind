"""Unit and integration tests for Stage 3 retrieval modes."""

from pathlib import Path

import numpy as np
import pytest

from src.ingestion.chunker import TextChunk
from src.ingestion.indexer import index_chunks
from src.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    HybridRerankRetriever,
    HybridRetriever,
    RetrievedChunk,
    VectorRetriever,
    reciprocal_rank_fusion,
    retrieve,
)


class _KeywordEmbedder:
    """Deterministic embedder separating confidentiality, termination, and payment topics."""

    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False):
        vecs = []
        for text in texts:
            lower = text.lower()
            v = np.array(
                [
                    1.0 if "confidential" in lower else 0.1,
                    1.0 if ("terminate" in lower or "termination" in lower) else 0.1,
                    1.0 if ("payment" in lower or "fee" in lower) else 0.1,
                ],
                dtype=np.float32,
            )
            if normalize_embeddings:
                v = v / np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


class _FakeCrossEncoder:
    """Scores chunks higher when they contain the word 'delaware' or 'notice'."""

    def predict(self, pairs: list[tuple[str, str]], show_progress_bar: bool = False):
        scores = []
        for _query, doc in pairs:
            lower = doc.lower()
            if "30 days" in lower:
                scores.append(4.0)
            elif "confidential" in lower:
                scores.append(1.0)
            else:
                scores.append(-3.0)
        return np.array(scores, dtype=np.float32)


@pytest.fixture()
def populated_chroma(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a temporary ChromaDB index with synthetic contract chunks."""
    monkeypatch.setattr("src.ingestion.indexer.get_embedding_model", lambda _n=None: _KeywordEmbedder())
    monkeypatch.setattr("src.retrieval.vector.get_embedding_model", lambda _n=None: _KeywordEmbedder())

    chroma_dir = tmp_path / "chroma"
    chunks = [
        TextChunk(
            chunk_id="nda.pdf::p1::c0",
            text="Section 4.1 Confidential Information shall remain protected for five years.",
            source="nda.pdf",
            page=1,
        ),
        TextChunk(
            chunk_id="msa.pdf::p3::c0",
            text="Either party may terminate this Agreement upon 30 days prior written notice.",
            source="msa.pdf",
            page=3,
        ),
        TextChunk(
            chunk_id="msa.pdf::p5::c0",
            text="Customer shall pay monthly service fee invoices within net 45 days.",
            source="msa.pdf",
            page=5,
        ),
        TextChunk(
            chunk_id="license.pdf::p2::c0",
            text="Governing law is the State of Delaware without conflict of law rules.",
            source="license.pdf",
            page=2,
        ),
    ]
    index_chunks(chunks, chroma_dir=chroma_dir, collection_name="test_retrieval")
    return chroma_dir


def test_vector_retriever_and_source_filter(populated_chroma: Path) -> None:
    """VectorRetriever ranks semantically aligned chunks highest and honors source_filter."""
    retriever = VectorRetriever(chroma_dir=populated_chroma, collection_name="test_retrieval")

    hits = retriever.retrieve("confidential obligations", top_k=2)
    assert len(hits) == 2
    assert hits[0].chunk_id == "nda.pdf::p1::c0"
    assert hits[0].retrieval_mode == "vector"
    assert 0.0 <= hits[0].score <= 1.0

    filtered = retriever.retrieve("confidential obligations", top_k=2, source_filter="msa.pdf")
    assert all(h.source == "msa.pdf" for h in filtered)


def test_bm25_retriever_exact_terms_and_refresh(
    populated_chroma: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BM25 matches exact section tokens, skips zero-score queries, and refreshes on updates."""
    retriever = BM25Retriever(chroma_dir=populated_chroma, collection_name="test_retrieval")

    hits = retriever.retrieve("Section 4.1 Confidential", top_k=2)
    assert hits
    assert hits[0].chunk_id == "nda.pdf::p1::c0"
    assert hits[0].retrieval_mode == "bm25"

    assert retriever.retrieve("quantum cryptography", top_k=3) == []

    # Add a new chunk and ensure BM25 auto-refreshes when count changes
    monkeypatch.setattr("src.ingestion.indexer.get_embedding_model", lambda _n=None: _KeywordEmbedder())
    index_chunks(
        [
            TextChunk(
                chunk_id="supply.pdf::p7::c0",
                text="Force majeure excuses delay caused by earthquakes.",
                source="supply.pdf",
                page=7,
            )
        ],
        chroma_dir=populated_chroma,
        collection_name="test_retrieval",
    )
    new_hits = retriever.retrieve("earthquakes", top_k=2)
    assert len(new_hits) == 1
    assert new_hits[0].source == "supply.pdf"


def test_reciprocal_rank_fusion_boosts_overlap() -> None:
    """Chunks appearing at the top of both lists should outrank single-list chunks."""
    shared = RetrievedChunk("c_shared", "shared", "a.pdf", 1, 0.9, "vector")
    vec_only = RetrievedChunk("c_vec", "vec only", "a.pdf", 2, 0.95, "vector")
    bm25_only = RetrievedChunk("c_bm25", "bm25 only", "b.pdf", 1, 10.0, "bm25")

    fused = reciprocal_rank_fusion(
        ranked_lists=[[vec_only, shared], [bm25_only, shared]],
        rrf_k=60,
        top_k=3,
    )
    assert [c.chunk_id for c in fused] == ["c_shared", "c_vec", "c_bm25"]
    assert all(c.retrieval_mode == "hybrid" for c in fused)


def test_hybrid_and_reranker_pipeline(
    populated_chroma: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HybridRerankRetriever runs RRF followed by CrossEncoder sigmoid scoring."""
    monkeypatch.setattr("src.retrieval.reranker.get_reranker_model", lambda _n=None: _FakeCrossEncoder())

    hybrid = HybridRetriever(chroma_dir=populated_chroma, collection_name="test_retrieval")
    hybrid_hits = hybrid.retrieve("terminate written notice", top_k=3)
    assert hybrid_hits
    assert all(h.retrieval_mode == "hybrid" for h in hybrid_hits)

    reranker_retriever = HybridRerankRetriever(
        chroma_dir=populated_chroma,
        collection_name="test_retrieval",
    )
    reranked = reranker_retriever.retrieve("terminate within 30 days", top_k=2, candidate_k=4)
    assert len(reranked) == 2
    assert reranked[0].chunk_id == "msa.pdf::p3::c0"
    assert reranked[0].retrieval_mode == "hybrid_rerank"
    assert reranked[0].score > 0.9


def test_retrieve_dispatcher_validation(populated_chroma: Path) -> None:
    """Unified retrieve() validates mode names."""
    hits = retrieve(
        "Delaware",
        mode="bm25",
        top_k=1,
        chroma_dir=populated_chroma,
        collection_name="test_retrieval",
    )
    assert len(hits) == 1
    assert hits[0].source == "license.pdf"

    with pytest.raises(ValueError):
        retrieve("Delaware", mode="invalid_mode")  # type: ignore[arg-type]
