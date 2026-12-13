# DocuMind

**Contract & compliance Q&A with verified citations.**

DocuMind is a retrieval-augmented generation (RAG) system that answers plain-English questions about contract PDFs. Every answer cites the document and page it came from, and when the documents don't support an answer, DocuMind says "I don't know" instead of guessing.

## Demo

| Answer with verified citation | Refusal when unsupported |
|---|---|
| ![Answer with citation](docs/answer.png) | ![Refusal](docs/refusal.png) |

![Sidebar with retrieval settings](docs/sidebar.png)

## Architecture

### System overview

```mermaid
flowchart LR
    U["User"] --> UI["Streamlit UI<br/>(ui/app.py)"]
    UI -->|"HTTP (API_URL)"| API["FastAPI backend<br/>(src/api/app.py)"]

    API -->|"POST /ingest"| ING["Ingestion pipeline"]
    API -->|"POST /ask"| RET["Retrieval pipeline"]
    API -->|"GET /health"| HP["Health check"]

    ING --> DATA[("data/ PDFs")]
    ING --> CH[("ChromaDB<br/>vector index")]
    ING --> BM[("BM25 index<br/>bm25_index.pkl")]

    RET --> CH
    RET --> BM
    RET --> GEN["Gemini generation<br/>+ citation check"]
    GEN --> API
```

### Ingestion flow (`POST /ingest`)

```mermaid
flowchart LR
    A["Upload PDFs"] --> B["Save to data/"]
    B --> C["Extract text<br/>per page"]
    C --> D["Chunk<br/>800 chars, 150 overlap"]
    D --> E["Embed with<br/>BAAI/bge-small-en-v1.5"]
    E --> F[("ChromaDB")]
    D --> G[("BM25 index")]
```

### Query flow (`POST /ask`)

```mermaid
flowchart TD
    Q["Question + mode + top_k + optional source_filter"] --> V["Vector search<br/>(ChromaDB)"]
    Q --> K["Keyword search<br/>(BM25)"]
    V --> H["Hybrid fusion<br/>(reciprocal rank fusion)"]
    K --> H
    H --> R["Cross-encoder reranker<br/>ms-marco-MiniLM-L-6-v2"]
    R --> T{"Top score >=<br/>MIN_CONFIDENCE_SCORE?"}
    T -- "No" --> X["I don't know based on<br/>the provided documents"]
    T -- "Yes" --> L["Gemini answers only from<br/>the retrieved passages"]
    L --> C["Verify citations<br/>[document, page]"]
    C --> O["Answer + verified citations<br/>+ retrieved passages"]
```

The `mode` field selects how far through this pipeline a question goes: `vector` and `bm25` use a single search, `hybrid` adds fusion, and `hybrid_rerank` (the default) adds the reranker.

### Components

| Component | Technology | Role |
|---|---|---|
| Frontend | Streamlit | Chat interface, retrieval settings, PDF upload |
| Backend | FastAPI + Uvicorn | `/health`, `/ingest`, `/ask` endpoints |
| Vector store | ChromaDB | Semantic search over chunk embeddings |
| Keyword index | BM25 | Exact-term matching (clause names, numbers) |
| Embeddings | BAAI/bge-small-en-v1.5 | Turns chunks and questions into vectors |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Re-scores the top candidates for relevance |
| LLM | Google Gemini | Generates the answer and judges faithfulness in evaluation |
| Evaluation | `eval/run_eval.py` | Hit Rate, MRR, LLM-judged faithfulness, refusal rate |
| Tests | pytest | 28 tests across API, ingestion, retrieval, generation, eval, setup and UI |

### Why this design

- **Hybrid search:** vector search understands meaning, while BM25 catches exact terms such as "ninety (90) days" or a clause name. Combining them gave the highest hit rate in the evaluation.
- **Reranking:** a cross-encoder reads the question and each passage together, which put the correct passage higher (MRR 0.620 to 0.767).
- **Confidence gate and citation check:** the system refuses weak matches and shows the exact passage behind each citation, so answers can be verified.

1. **Ingestion:** PDFs are split into overlapping chunks and indexed twice: as embeddings in ChromaDB and as a BM25 keyword index.
2. **Retrieval:** four modes are available: `vector`, `bm25`, `hybrid` (reciprocal rank fusion) and `hybrid_rerank` (hybrid plus a cross-encoder reranker).
3. **Generation:** Gemini answers only from the retrieved passages and cites `[document, page]`.
4. **Refusal:** if no retrieved chunk passes the minimum confidence score (`MIN_CONFIDENCE_SCORE=0.25`), the system answers "I don't know based on the provided documents."

## Evaluation

Evaluated on `eval/questions.json`: 42 answerable and 10 unanswerable questions, top-K = 5. Faithfulness is judged by an LLM (Gemini) that checks whether each answer is supported by the retrieved passages.

| Retrieval mode | Hit Rate@5 | MRR@5 | Faithfulness (LLM judge) | Correct "I don't know" rate |
|---|---:|---:|---:|---:|
| `vector` | 85.7% | 0.569 | 97.0% | 100.0% |
| `bm25` | 88.1% | 0.633 | 97.0% | 100.0% |
| `hybrid` | 92.9% | 0.620 | 97.2% | 100.0% |
| `hybrid_rerank` | **92.9%** | **0.767** | **100.0%** | 100.0% |

![Evaluation chart](eval/results_chart.png)

**Takeaways**

- Hybrid retrieval finds the right chunk more often than vector-only or BM25-only search.
- The reranker leaves the hit rate unchanged but raises MRR from 0.620 to 0.767, so the correct passage is ranked higher.
- All 10 unanswerable questions were correctly refused in every mode.

**Limitations**

- Only 42 answerable questions, so one question is about 2.4 percentage points.
- Faithfulness is judged by an LLM, not by humans.
- Tested on contract PDFs only. Results on other document types are unknown.
- Text-based PDFs only. Scanned PDFs need OCR first.

## Tech stack

Python, FastAPI, Streamlit, ChromaDB, rank-bm25, sentence-transformers (BAAI/bge-small-en-v1.5 embeddings, cross-encoder reranker), Google Gemini API, pytest.

## Project structure

```
documind/
  src/        core code (config, ingestion, retrieval, generation, API in src/api/app.py)
  ui/         Streamlit frontend
  eval/       evaluation questions, runner and results
  scripts/    helper scripts
  tests/      pytest suite (28 tests)
  data/       PDFs to index
  docs/       README screenshots
```

## Setup

```powershell
git clone <your-repo-url>
cd documind
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and set your key (get one at https://aistudio.google.com/apikey):

```
GEMINI_API_KEY=your_real_key
GEMINI_MODEL=gemini-3.1-flash-lite
```

Never commit `.env`. It is listed in `.gitignore`.

## Run

Start the backend (terminal 1):

```powershell
uvicorn src.api.app:app --reload --port 8000
```

Start the frontend (terminal 2):

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run ui/app.py
```

Open http://localhost:8501. Upload PDFs with **Ingest uploaded PDFs** in the sidebar, then ask questions. Interactive API docs are at http://localhost:8000/docs.

### API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Service status |
| POST | `/ingest` | Upload PDFs and add them to the index (`reset=true` rebuilds it) |
| POST | `/ask` | Ask a question (`question`, `mode`, `top_k`, `source_filter`) |

Example request:

```json
{
  "question": "How much notice is needed to terminate for convenience?",
  "mode": "hybrid_rerank",
  "top_k": 5
}
```

## Run the tests and evaluation

```powershell
python -m pytest
python -m eval.run_eval
```

Note: the evaluation makes many Gemini calls. On the free tier, keep to the per-minute and per-day limits for your model.

## Configuration

All settings are in `.env` (see `.env.example`): model names, storage paths, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MIN_CONFIDENCE_SCORE` and `API_URL`.
