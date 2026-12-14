# DocuMind

**Contract & compliance Q&A with verified citations.**

DocuMind is a retrieval-augmented generation (RAG) system that answers plain-English questions about contract and compliance PDFs. Every answer cites `[document, page]` along with the exact supporting excerpt, and when the documents do not support an answer, DocuMind refuses to guess:

> *"I don't know based on the provided documents."*

## Demo & Example Q&A

| Answer with verified citation | Refusal when unsupported |
|---|---|
| ![Answer with citation](docs/answer.png) | ![Refusal](docs/refusal.png) |

![Sidebar with retrieval settings](docs/sidebar.png)

**Example Q&A (from the CUAD benchmark):**

- **Grounded Question:** *"Who are the two parties to the Jacksonville Jaguars Sponsorship Agreement?"*  
  **Answer:** *"The two parties to the Jacksonville Jaguars Sponsorship Agreement are Jacksonville Jaguars, LLC ('Club') and The ARC Group, Inc. ('Sponsor') [ArcGroupInc_20171211_8-K_EX-10.1_10976103_EX-10.1_Sponsorship Agreement.pdf, 1]."*
- **Unanswerable Question:** *"What is the company's annual paid time off (PTO) and parental leave policy for full-time employees?"*  
  **Answer:** *"I don't know based on the provided documents."*

## Architecture

![DocuMind architecture](docs/architecture.png)

```mermaid
flowchart LR
    PDF["Contract PDFs (data/)"] --> Loader["PyMuPDF Page Loader\n(1-based page metadata)"]
    Loader --> Chunker["Overlapping Chunker\n(800 chars / 150 overlap)"]
    Chunker --> Embed["BAAI/bge-small-en-v1.5"]
    Embed --> Chroma[("ChromaDB\nCosine Vector Store")]
    Chroma --> BM25["BM25Okapi\nLexical Index"]

    Q["User Question"] --> VecSearch["Vector Search"]
    Q --> LexSearch["BM25 Search"]
    Chroma --> VecSearch
    BM25 --> LexSearch
    VecSearch --> RRF["Reciprocal Rank Fusion\n(k=60)"]
    LexSearch --> RRF
    RRF --> Rerank["Cross-Encoder Reranker\nms-marco-MiniLM-L-6-v2"]
    Rerank --> Gate{"Top Score >=\nMIN_CONFIDENCE_SCORE?"}
    Gate -- "No / Empty" --> IDK["Return: I don't know\nbased on the provided documents."]
    Gate -- "Yes" --> Gemini["Gemini API\n(Structured JSON + [doc, page])"]
    Gemini --> Verify["Server-Side Citation Check\n(Strip unknown chunk_ids)"]
    Verify --> UI["FastAPI (/ask) <-> Streamlit UI"]
```

**Ingestion (`POST /ingest`):** Uploaded PDFs are saved to `data/` (with filename sanitization against path traversal), parsed page-by-page via PyMuPDF, split into 800-character overlapping chunks (150-char overlap), embedded with `BAAI/bge-small-en-v1.5`, and upserted idempotently into ChromaDB using deterministic `chunk_id`s (`{source}::p{page}::c{idx}`). The BM25 index builds directly from ChromaDB's chunk store and auto-refreshes whenever the collection count changes.

**Query (`POST /ask`):** The `mode` parameter selects the retrieval strategy: `vector`, `bm25`, `hybrid` (RRF over top-20 vector + BM25 candidates), or `hybrid_rerank` (default: RRF top-20 reranked via `cross-encoder/ms-marco-MiniLM-L-6-v2`). Mode-aware confidence gating skips the LLM on empty results or low calibrated scores (`< MIN_CONFIDENCE_SCORE`), and Gemini outputs structured JSON whose `chunk_id` citations are verified server-side before returning.

### Components

| Component | Technology | Role |
|---|---|---|
| Frontend | Streamlit | Chat interface, retrieval settings, PDF upload, citation viewer |
| Backend | FastAPI + Uvicorn | `/health`, `/ingest`, `/ask` endpoints |
| PDF Parser | PyMuPDF (`pymupdf`) | Page-by-page extraction preserving 1-based page numbers |
| Vector Store | ChromaDB | Cosine similarity search over normalized chunk embeddings |
| Keyword Index | `rank_bm25` (`BM25Okapi`) | Exact-term matching (clause numbers, party names, amounts) |
| Embeddings | `BAAI/bge-small-en-v1.5` | Dense semantic embeddings (with BGE query instruction prefix) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Joint query-passage cross-attention scoring with sigmoid calibration |
| LLM | Google Gemini (`google-genai`) | Grounded answer generation and LLM-as-judge faithfulness eval |
| Evaluation | `eval/run_eval.py` | Hit Rate@5, MRR@5, LLM-judged faithfulness, refusal rate |
| Tests & Infra | `pytest`, Docker, Compose | 31 automated tests + containerized `api` & `ui` stack |

### Why This Design

- **Hybrid search (RRF):** Vector search captures semantic paraphrases, while BM25 catches exact tokens like `"Section 10.2"` or `"$55.00"`. Fusing ranks via Reciprocal Rank Fusion (`1 / (60 + rank)`) avoids brittle normalization across incompatible score scales and lifted Hit Rate@5 from `85.7%` (vector) / `88.1%` (BM25) to `92.9%`.
- **Two-stage cross-encoder reranking:** Bi-encoders are fast over thousands of chunks but encode query and passage separately. Cross-attention reranking on only the top-20 RRF candidates preserves `92.9%` Hit Rate@5 while boosting MRR@5 from `0.620` to `0.767`.
- **Mode-aware confidence gate + verified citations:** RRF scores (`~0.016–0.033`) and BM25 scores cannot share a probability threshold with cosine/sigmoid scores, so `is_low_confidence()` gates per retrieval mode and verifies returned `chunk_id`s against retrieved chunks.

## Evaluation

Evaluated on [eval/questions.json](eval/questions.json): **42 answerable** questions (drafted across 18 CUAD commercial contracts, marked `verified: false` for manual review) and **10 unanswerable** questions, with `top_k = 5` and `gemini-3.1-flash-lite`.

| Retrieval Mode | Hit Rate@5 | MRR@5 | Faithfulness (LLM Judge) | Correct "I don't know" Rate |
| --- | ---: | ---: | ---: | ---: |
| `vector` | 85.7% | 0.569 | 97.0% (33/42 answered) | 100.0% |
| `bm25` | 88.1% | 0.633 | 97.0% (33/42 answered) | 100.0% |
| `hybrid` | 92.9% | 0.620 | 97.2% (36/42 answered) | 100.0% |
| `hybrid_rerank` | **92.9%** | **0.767** | **100.0% (36/42 answered)** | **100.0%** |

![Evaluation chart](eval/results_chart.png)

### Key Takeaways

- **Hybrid RRF maximizes recall:** Combining semantic and lexical rankings finds the ground-truth `(source_doc, source_page)` in the top-5 for `92.9%` of questions, beating both single-modality baselines.
- **Reranking puts the right passage first:** Cross-encoder reranking raises MRR@5 from `0.620` to `0.767` and achieves `100.0%` faithfulness across all 36 answered questions.
- **Zero hallucinations on unanswerable queries:** All 10 unanswerable questions triggered `"I don't know based on the provided documents."` (`100.0%`) across all four modes.

### LLM-as-Judge Limitations

- **Same-family bias:** Faithfulness is evaluated by Gemini judging Gemini outputs, which can miss subtle legal misinterpretations that a human lawyer or an independent model family would catch.
- **Context-only scope:** The faithfulness judge checks whether claims are supported by the *retrieved* passages—not whether those passages are the best ones in the corpus (which is why Hit Rate@5 and MRR@5 are tracked separately).
- **Sample size & domain:** With 42 answerable questions, each question represents `~2.4` percentage points; results reflect text-based CUAD commercial contracts and may vary on scanned PDFs or multi-column tables.

## Project Structure

```text
documind/
├── .dockerignore         # Excludes .env, .venv, local PDFs, and ChromaDB from images
├── .env.example          # Environment variable template (never commit .env)
├── .gitignore            # Ignores .env, data/*.pdf, chroma_db/, and caches
├── Dockerfile            # Python 3.11-slim image for FastAPI + Streamlit
├── docker-compose.yml    # Orchestrates `api` and `ui` services with healthcheck
├── requirements.txt      # Python dependencies
├── data/                 # Local PDF contracts & compliance docs (gitignored)
├── docs/                 # Architecture diagram and UI screenshots
├── scripts/
│   └── download_cuad.py  # Downloads 15-20 text-extractable CUAD PDFs into data/
├── src/
│   ├── config.py         # Typed settings loaded from .env
│   ├── ingestion/        # PyMuPDF loader, overlapping chunker, ChromaDB indexer
│   ├── retrieval/        # Vector, BM25, Hybrid RRF, and Cross-Encoder reranker
│   ├── generation/       # Grounded Gemini prompting & citation verification
│   └── api/              # FastAPI backend (/health, /ingest, /ask)
├── ui/                   # Streamlit frontend (chat, citations, PDF upload)
├── eval/                 # 52-question benchmark, runner, results table & chart
└── tests/                # Pytest suite (31 tests across all modules)
```

## Setup & Usage

### 1. Configure Environment

```powershell
git clone https://github.com/asher123-tech/documind.git
cd documind
copy .env.example .env
```

Edit `.env` and set your Gemini API key (from [Google AI Studio](https://aistudio.google.com/apikey)):

```env
GEMINI_API_KEY=your_real_key
GEMINI_MODEL=gemini-3.1-flash-lite
```

> Never commit `.env`. It is excluded by `.gitignore`.

### 2. Download Dataset (18 CUAD Contracts)

DocuMind uses 18 public commercial contracts from the [CUAD v1 dataset](https://zenodo.org/records/4595826) (Atticus Project). Large PDFs are not committed to git; fetch them locally into `data/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/download_cuad.py --count 18
python -m src.ingestion.indexer --reset
```

### 3. Run Locally

Start the FastAPI backend (Terminal 1):

```powershell
uvicorn src.api.app:app --reload --port 8000
```

Start the Streamlit UI (Terminal 2):

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run ui/app.py
```

Open `http://localhost:8501` (API docs at `http://localhost:8000/docs`).

### 4. Run with Docker Compose

Ensure `.env` is configured and run:

```bash
docker compose up --build
```

- FastAPI runs on `http://localhost:8000` (with `/health` check)
- Streamlit runs on `http://localhost:8501` (connecting internally to `http://api:8000`)
- `./data`, `./chroma_db`, and HuggingFace model cache (`hf_cache`) persist across restarts.

### API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, indexed chunk count, and document inventory |
| `POST` | `/ingest` | Upload PDFs (`files`) or re-index `data/` (`reset=true` clears first) |
| `POST` | `/ask` | Ask a question (`question`, `mode`, `top_k`, `source_filter`) |

### Run Tests & Evaluation

```powershell
python -m pytest -v
python -m eval.run_eval
```

*(Use `python -m eval.run_eval --retrieval-only` to measure Hit Rate@5 and MRR@5 offline without calling Gemini.)*

## Limitations & Future Work

**Current Limitations:**
- **Text-based PDFs only:** Scanned image-only PDFs are skipped during ingestion because no OCR stage is wired in.
- **Fixed character chunking:** Long multi-page tables or cross-referenced definitions (`"as defined in Section 1.1"`) can split across chunks.
- **No query-level metadata routing:** When multiple contracts share similar boilerplate, broad queries without specifying a contract name or `source_filter` compete across all 18 documents.

**Future Work:**
- Add OCR fallback (e.g., Tesseract / document layout parsing) for scanned compliance filings.
- Add parent-document or section-header-aware chunking so legal definitions stay attached to clauses.
- Add streaming token responses in FastAPI/Streamlit and per-question latency + token-cost tracking in `eval/run_eval.py`.
