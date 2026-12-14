"""FastAPI backend exposing `/health`, `/ingest`, and `/ask`.

Design decision:
- `POST /ingest` accepts either uploaded PDF files (`multipart/form-data`) OR
  no files (to re-index the configured `data/` folder), making both interactive
  UI uploads and batch directory ingestion use one endpoint.
- Uploaded filenames are sanitized with `Path(name).name` to prevent path
  traversal before saving to `settings.data_dir`.
"""

import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from src.api.schemas import (
    AskRequest,
    AskResponse,
    CitationItem,
    HealthResponse,
    IngestResponse,
    RetrievedChunkItem,
)
from src.config import settings
from src.generation import generate_answer
from src.ingestion.indexer import (
    get_chroma_collection,
    ingest_directory,
    ingest_single_pdf,
    load_indexed_chunks,
    reset_chroma_collection,
)
from src.retrieval import retrieve

logger = logging.getLogger(__name__)

app = FastAPI(
    title="DocuMind API",
    description="Hybrid RAG question-answering over contract and compliance PDFs.",
    version="0.1.0",
)


def _list_indexed_documents() -> list[str]:
    """Return sorted unique source filenames currently stored in ChromaDB."""
    chunks = load_indexed_chunks()
    sources = sorted({str(c["source"]) for c in chunks if c.get("source")})
    return sources


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report service health, indexed chunk count, and available document names."""
    collection = get_chroma_collection()
    count = collection.count()
    docs = _list_indexed_documents() if count > 0 else []
    return HealthResponse(status="ok", chunks_indexed=count, documents=docs)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    files: list[UploadFile] | None = File(default=None),
    reset: bool = Form(default=False),
) -> IngestResponse:
    """Ingest uploaded PDFs into `data/` and ChromaDB, or re-ingest `data/`."""
    data_dir = Path(settings.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if not files:
        stats = ingest_directory(data_dir=data_dir, reset=reset)
        ingested_files = sorted(
            p.name for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
        )
        return IngestResponse(
            files_processed=stats.files_processed,
            pages_extracted=stats.pages_extracted,
            chunks_indexed=stats.chunks_indexed,
            collection_count=stats.collection_count,
            ingested_files=ingested_files,
        )

    total_pages = 0
    total_chunks = 0
    collection_count = 0
    saved_names: list[str] = []

    if reset:
        # Clear existing collection without re-embedding old files in data/
        reset_chroma_collection()

    for upload in files:
        safe_name = Path(upload.filename or "").name
        if not safe_name.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail=f"Only PDF files are supported (got {upload.filename!r}).",
            )
        dest = data_dir / safe_name
        content = await upload.read()
        dest.write_bytes(content)

        stats = ingest_single_pdf(dest)
        total_pages += stats.pages_extracted
        total_chunks += stats.chunks_indexed
        collection_count = stats.collection_count
        saved_names.append(safe_name)

    return IngestResponse(
        files_processed=len(saved_names),
        pages_extracted=total_pages,
        chunks_indexed=total_chunks,
        collection_count=collection_count,
        ingested_files=saved_names,
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    """Retrieve relevant contract chunks and generate a cited answer."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    chunks = retrieve(
        query=question,
        mode=request.mode,
        top_k=request.top_k,
        source_filter=request.source_filter or None,
    )

    try:
        result = generate_answer(
            question=question,
            chunks=chunks,
            retrieval_mode=request.mode,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return AskResponse(
        question=question,
        answer=result.answer,
        abstained=result.abstained,
        retrieval_mode=result.retrieval_mode,
        citations=[
            CitationItem(
                source=c.source,
                page=c.page,
                chunk_id=c.chunk_id,
                quote=c.quote,
                score=c.score,
            )
            for c in result.citations
        ],
        retrieved_chunks=[
            RetrievedChunkItem(
                chunk_id=ch.chunk_id,
                text=ch.text,
                source=ch.source,
                page=ch.page,
                score=ch.score,
                retrieval_mode=ch.retrieval_mode,
            )
            for ch in result.retrieved_chunks
        ],
    )
