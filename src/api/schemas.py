"""Pydantic request and response schemas for the DocuMind FastAPI backend."""

from pydantic import BaseModel, Field

from src.retrieval.schemas import RetrievalMode


class HealthResponse(BaseModel):
    """Health check and index inventory response."""

    status: str = "ok"
    chunks_indexed: int = 0
    documents: list[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    """Summary returned after ingesting uploaded PDFs or the data directory."""

    files_processed: int
    pages_extracted: int
    chunks_indexed: int
    collection_count: int
    ingested_files: list[str] = Field(default_factory=list)


class AskRequest(BaseModel):
    """Question-answering request payload."""

    question: str = Field(..., min_length=1, description="Plain-English question about the documents.")
    mode: RetrievalMode = Field(
        default="hybrid_rerank",
        description="Retrieval strategy: vector, bm25, hybrid, or hybrid_rerank.",
    )
    top_k: int = Field(default=5, ge=1, le=20)
    source_filter: str | None = Field(
        default=None,
        description="Optional PDF filename to restrict search to a single document.",
    )


class CitationItem(BaseModel):
    """Verified citation referencing a specific document, page, and supporting quote."""

    source: str
    page: int
    chunk_id: str
    quote: str
    score: float


class RetrievedChunkItem(BaseModel):
    """Raw retrieved chunk returned for transparency and inspection in the UI."""

    chunk_id: str
    text: str
    source: str
    page: int
    score: float
    retrieval_mode: str


class AskResponse(BaseModel):
    """Structured answer response with grounded citations and retrieved passages."""

    question: str
    answer: str
    abstained: bool
    retrieval_mode: str
    citations: list[CitationItem] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunkItem] = Field(default_factory=list)
