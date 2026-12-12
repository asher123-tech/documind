# DocuMind

A RAG-based question-answering system over contract and compliance PDFs with hybrid retrieval, cross-encoder reranking, strict citation grounding, and systematic evaluation.

## Problem & Goals

Legal and compliance teams frequently need fast, verifiable answers from dense contracts and regulatory documents. DocuMind lets users upload or select PDFs, ask questions in plain English, and receive answers grounded with exact `[document, page]` citations and supporting source excerpts. If the retrieved context does not support an answer, the system refuses to guess and replies:

> *"I don't know based on the provided documents."*

## Architecture

*(Architecture Mermaid diagram will be added once all pipeline stages are complete.)*

```
data/ (PDFs) ──► Ingestion (PyMuPDF + Chunking + BGE Embeddings + ChromaDB / BM25)
                    │
                    ▼
User Query ───► Retrieval (Vector | BM25 | Hybrid RRF | Hybrid + Cross-Encoder Reranker)
                    │
                    ▼
                Generation (Gemini API with strict [doc, page] citations & abstention)
                    │
                    ▼
                FastAPI (/ingest, /ask, /health) ◄──► Streamlit UI
```

## Project Structure

```text
documind/
├── .env.example          # Environment variable template (never commit .env)
├── .gitignore            # Excludes .env, raw PDFs, vector DBs, and caches
├── requirements.txt      # Python dependencies
├── data/                 # Local PDF contracts & compliance docs (gitignored)
├── src/
│   ├── config.py         # Typed settings loaded from .env
│   ├── ingestion/        # Stage 2: PDF parsing, chunking, embedding, indexing
│   ├── retrieval/        # Stage 3: Vector, BM25, Hybrid RRF, Reranker
│   ├── generation/       # Stage 4: Grounded Gemini prompting & citations
│   └── api/              # Stage 5: FastAPI backend (/ingest, /ask, /health)
├── ui/                   # Stage 5: Streamlit frontend
├── eval/                 # Stage 6: 50+ Q&A benchmark, LLM-as-judge, results
└── tests/                # Pytest suite
```

## Setup (Local)

1. **Create and activate a Python 3.11+ virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Edit .env and add your GEMINI_API_KEY
   ```

## Dataset Instructions (CUAD / Compliance PDFs)

DocuMind uses 15–20 publicly available commercial contracts from the **Contract Understanding Atticus Dataset (CUAD v1)** by The Atticus Project (hosted on [Zenodo](https://zenodo.org/records/4595826)).

1. **Download 18 text-extractable contracts into `data/`:**
   ```bash
   python scripts/download_cuad.py --count 18
   ```
   *(Or manually place any contract/compliance `.pdf` files in `data/`. All PDFs and `CUAD_v1.zip` are gitignored so large binary files are never committed.)*

2. **Run ingestion (extract pages, chunk, embed, and store in ChromaDB):**
   ```bash
   python -m src.ingestion.indexer --reset
   ```

## Evaluation Results

*(Real numbers from `eval/run_eval.py` comparing Vector, BM25, Hybrid RRF, and Hybrid + Reranker will be added in Stage 6 & Stage 8.)*

## Limitations & Future Work

*(To be completed after evaluation in Stage 8.)*
