"""Unit tests for Stage 4 grounded generation and abstention behavior."""

import json
from types import SimpleNamespace

import pytest

from src.generation import ABSTENTION_ANSWER, generate_answer, get_gemini_client, is_low_confidence
from src.retrieval.schemas import RetrievedChunk


class _FakeModels:
    def __init__(self, response_text: str) -> None:
        self._response_text = response_text
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text=self._response_text)


class _FakeGeminiClient:
    def __init__(self, payload: dict | str) -> None:
        text = payload if isinstance(payload, str) else json.dumps(payload)
        self.models = _FakeModels(text)


def _sample_chunks(score: float = 0.85, mode: str = "hybrid_rerank") -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id="msa.pdf::p4::c0",
            text="Either party may terminate this Agreement upon 30 days prior written notice.",
            source="msa.pdf",
            page=4,
            score=score,
            retrieval_mode=mode,
        )
    ]


def test_low_confidence_gating_respects_retrieval_mode() -> None:
    """Calibrated modes gate on score threshold; RRF/BM25 only gate when empty."""
    assert is_low_confidence([], min_confidence_score=0.25) is True
    assert is_low_confidence(_sample_chunks(score=0.10, mode="hybrid_rerank"), 0.25) is True
    assert is_low_confidence(_sample_chunks(score=0.60, mode="hybrid_rerank"), 0.25) is False
    # RRF scores are ~0.016-0.033 and should NOT be dropped by a 0.25 probability threshold
    assert is_low_confidence(_sample_chunks(score=0.032, mode="hybrid"), 0.25) is False


def test_generate_answer_returns_abstention_without_calling_llm_on_low_confidence() -> None:
    """When retrieval confidence is below threshold, Gemini is not called."""
    fake_client = _FakeGeminiClient({"answer": "Should not run", "abstained": False})
    result = generate_answer(
        question="What is the company stock ticker?",
        chunks=_sample_chunks(score=0.05, mode="hybrid_rerank"),
        min_confidence_score=0.25,
        client=fake_client,  # type: ignore[arg-type]
    )
    assert result.abstained is True
    assert result.answer == ABSTENTION_ANSWER
    assert result.citations == []
    assert fake_client.models.calls == []


def test_generate_answer_verifies_citations_and_formats_inline_tags() -> None:
    """Hallucinated chunk IDs are filtered out; verified [doc, page] citations are kept."""
    fake_client = _FakeGeminiClient(
        {
            "answer": "Either party can terminate with 30 days prior written notice.",
            "abstained": False,
            "cited_chunks": [
                {
                    "chunk_id": "msa.pdf::p4::c0",
                    "supporting_quote": "terminate this Agreement upon 30 days prior written notice.",
                },
                {
                    "chunk_id": "invented.pdf::p99::c0",
                    "supporting_quote": "hallucinated quote",
                },
            ],
        }
    )

    result = generate_answer(
        question="How much notice is required to terminate?",
        chunks=_sample_chunks(score=0.90),
        client=fake_client,  # type: ignore[arg-type]
    )
    assert result.abstained is False
    assert "[msa.pdf, 4]" in result.answer
    assert len(result.citations) == 1
    assert result.citations[0].source == "msa.pdf"
    assert result.citations[0].page == 4
    assert "30 days" in result.citations[0].quote


def test_generate_answer_handles_model_abstention() -> None:
    """If Gemini reports abstained=True, output normalizes to canonical fallback."""
    fake_client = _FakeGeminiClient(
        {
            "answer": "I don't know based on the provided documents.",
            "abstained": True,
            "cited_chunks": [],
        }
    )
    result = generate_answer(
        question="What is the CEO's home address?",
        chunks=_sample_chunks(score=0.55),
        client=fake_client,  # type: ignore[arg-type]
    )
    assert result.abstained is True
    assert result.answer == ABSTENTION_ANSWER
    assert result.citations == []


def test_get_gemini_client_requires_api_key() -> None:
    """Missing GEMINI_API_KEY raises a clear RuntimeError."""
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        get_gemini_client(api_key="")
