"""Grounded answer generation using the Gemini API.

Design decisions:
- Confidence gating before calling the LLM:
  Score scales differ across retrieval modes (cross-encoder sigmoid in (0, 1),
  cosine similarity in [0, 1], BM25 unbounded > 0, RRF ~0.01-0.03). We gate on
  `min_confidence_score` for calibrated modes (`hybrid_rerank`, `vector`) and
  empty-results across all modes, saving latency/tokens on obvious misses.
- Structured JSON output + server-side verification:
  We ask Gemini (`temperature=0.0`) for structured JSON containing `answer`,
  `abstained`, and `cited_chunks` (`chunk_id`, `supporting_quote`). Every cited
  `chunk_id` is verified against the actually retrieved chunks so fabricated
  citations are stripped before returning to the user.
- Safe abstention normalization:
  If `abstained=True` or the answer states it does not know, we always return the
  exact canonical string `"I don't know based on the provided documents."` with
  no citations.
"""

from dataclasses import dataclass, field
import json
import logging
import re
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.config import settings
from src.generation.prompts import (
    ABSTENTION_ANSWER,
    SYSTEM_INSTRUCTION,
    build_qa_prompt,
)
from src.retrieval.schemas import RetrievedChunk

logger = logging.getLogger(__name__)


class _CitedChunkSchema(BaseModel):
    chunk_id: str = Field(description="Exact chunk_id from the context header.")
    supporting_quote: str = Field(description="Verbatim excerpt from that chunk supporting the answer.")


class _GeminiAnswerSchema(BaseModel):
    answer: str = Field(description="Concise grounded answer with inline [doc, page] citations.")
    abstained: bool = Field(
        description="True if the provided excerpts do not contain the answer."
    )
    cited_chunks: list[_CitedChunkSchema] = Field(default_factory=list)


@dataclass(frozen=True)
class Citation:
    """Verified citation pointing to a specific document, page, and supporting excerpt."""

    source: str
    page: int
    chunk_id: str
    quote: str
    score: float


@dataclass(frozen=True)
class GenerationResult:
    """Final RAG response returned by the generator and `/ask` API."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    abstained: bool = False
    retrieval_mode: str = "hybrid_rerank"
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)


def get_gemini_client(api_key: str | None = None) -> genai.Client:
    """Create a Gemini API client reading `GEMINI_API_KEY` from settings/.env."""
    key = (api_key if api_key is not None else settings.gemini_api_key).strip()
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your .env file before calling Gemini."
        )
    return genai.Client(api_key=key)


def is_low_confidence(
    chunks: list[RetrievedChunk],
    min_confidence_score: float | None = None,
) -> bool:
    """Check whether retrieved chunks are empty or below mode-appropriate confidence."""
    if not chunks:
        return True

    threshold = (
        settings.min_confidence_score
        if min_confidence_score is None
        else min_confidence_score
    )
    top_chunk = max(chunks, key=lambda c: c.score)
    mode = top_chunk.retrieval_mode

    # RRF scores (~0.016-0.033) and unbounded BM25 scores are not [0, 1] probabilities,
    # so only empty results trigger pre-LLM gating for those two modes.
    if mode in ("hybrid_rerank", "vector"):
        return top_chunk.score < threshold
    return False


def _looks_like_abstention(text: str) -> bool:
    """Detect whether model text indicates it cannot answer from context."""
    lowered = text.strip().lower()
    return (
        "i don't know based on the provided documents" in lowered
        or lowered.startswith("i don't know")
        or lowered.startswith("i do not know")
    )


def _format_inline_citation(source: str, page: int) -> str:
    return f"[{source}, {page}]"


def _parse_response_payload(raw_text: str) -> dict[str, Any]:
    """Parse structured JSON response, falling back safely to plain text if needed."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {
        "answer": raw_text.strip(),
        "abstained": _looks_like_abstention(raw_text),
        "cited_chunks": [],
    }


def generate_answer(
    question: str,
    chunks: list[RetrievedChunk],
    retrieval_mode: str = "hybrid_rerank",
    min_confidence_score: float | None = None,
    model_name: str | None = None,
    client: genai.Client | None = None,
) -> GenerationResult:
    """Generate a grounded answer with `[doc, page]` citations or abstain safely."""
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    if is_low_confidence(chunks, min_confidence_score=min_confidence_score):
        return GenerationResult(
            answer=ABSTENTION_ANSWER,
            citations=[],
            abstained=True,
            retrieval_mode=retrieval_mode,
            retrieved_chunks=chunks,
        )

    gemini_client = client or get_gemini_client()
    prompt = build_qa_prompt(question, chunks)
    target_model = model_name or settings.gemini_model

    response = gemini_client.models.generate_content(
        model=target_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=_GeminiAnswerSchema,
        ),
    )

    payload = _parse_response_payload(response.text or "")
    raw_answer = str(payload.get("answer", "")).strip()
    abstained = bool(payload.get("abstained", False)) or _looks_like_abstention(raw_answer)

    if abstained or not raw_answer:
        return GenerationResult(
            answer=ABSTENTION_ANSWER,
            citations=[],
            abstained=True,
            retrieval_mode=retrieval_mode,
            retrieved_chunks=chunks,
        )

    chunk_lookup = {c.chunk_id: c for c in chunks}
    citations: list[Citation] = []
    seen_chunk_ids: set[str] = set()

    for item in payload.get("cited_chunks") or []:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("chunk_id", "")).strip()
        if cid not in chunk_lookup or cid in seen_chunk_ids:
            continue
        seen_chunk_ids.add(cid)
        chunk = chunk_lookup[cid]
        quote = str(item.get("supporting_quote", "")).strip() or chunk.text[:240]
        citations.append(
            Citation(
                source=chunk.source,
                page=chunk.page,
                chunk_id=chunk.chunk_id,
                quote=quote,
                score=chunk.score,
            )
        )

    # Guarantee at least one verified [doc, page] tag appears in the final answer text.
    if citations:
        expected_tags = [_format_inline_citation(c.source, c.page) for c in citations]
        if not any(tag in raw_answer for tag in expected_tags):
            raw_answer = f"{raw_answer} {' '.join(dict.fromkeys(expected_tags))}"
    else:
        # If the model matched inline [doc, page] without populating cited_chunks, verify via text.
        for chunk in chunks:
            tag = _format_inline_citation(chunk.source, chunk.page)
            if tag in raw_answer and chunk.chunk_id not in seen_chunk_ids:
                seen_chunk_ids.add(chunk.chunk_id)
                citations.append(
                    Citation(
                        source=chunk.source,
                        page=chunk.page,
                        chunk_id=chunk.chunk_id,
                        quote=chunk.text[:240],
                        score=chunk.score,
                    )
                )

    return GenerationResult(
        answer=raw_answer,
        citations=citations,
        abstained=False,
        retrieval_mode=retrieval_mode,
        retrieved_chunks=chunks,
    )
