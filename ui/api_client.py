"""HTTP client helpers connecting the Streamlit UI to the FastAPI backend."""

import os
from typing import Any

import requests


def get_api_url() -> str:
    """Resolve FastAPI base URL from environment or default localhost."""
    return os.getenv("API_URL", "http://localhost:8000").rstrip("/")


def fetch_health(timeout: float = 5.0) -> dict[str, Any]:
    """Fetch backend health, chunk count, and indexed document list."""
    resp = requests.get(f"{get_api_url()}/health", timeout=timeout)
    resp.raise_for_status()
    return dict(resp.json())


def ingest_files(
    uploaded_files: list[tuple[str, bytes]],
    reset: bool = False,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Upload PDF files or trigger re-ingestion of the `data/` directory."""
    if uploaded_files:
        multipart = [
            ("files", (name, content, "application/pdf"))
            for name, content in uploaded_files
        ]
        resp = requests.post(
            f"{get_api_url()}/ingest",
            files=multipart,
            data={"reset": str(reset).lower()},
            timeout=timeout,
        )
    else:
        resp = requests.post(
            f"{get_api_url()}/ingest",
            data={"reset": str(reset).lower()},
            timeout=timeout,
        )
    resp.raise_for_status()
    return dict(resp.json())


def ask_question(
    question: str,
    mode: str = "hybrid_rerank",
    top_k: int = 5,
    source_filter: str | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Send a question to `/ask` and return answer, citations, and retrieved chunks."""
    payload: dict[str, Any] = {
        "question": question,
        "mode": mode,
        "top_k": top_k,
        "source_filter": source_filter,
    }
    resp = requests.post(f"{get_api_url()}/ask", json=payload, timeout=timeout)
    resp.raise_for_status()
    return dict(resp.json())
