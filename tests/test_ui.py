"""Streamlit AppTest verification for Stage 5 UI (`ui/app.py`)."""

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "ui" / "app.py"


def test_streamlit_app_renders_and_handles_question() -> None:
    """UI loads health inventory, submits a question, and renders citations + passages."""
    fake_health = {
        "status": "ok",
        "chunks_indexed": 42,
        "documents": ["nda.pdf", "msa.pdf"],
    }
    fake_ask = {
        "question": "What is the governing law?",
        "answer": "The agreement is governed by Delaware law [nda.pdf, 2].",
        "abstained": False,
        "retrieval_mode": "hybrid_rerank",
        "citations": [
            {
                "source": "nda.pdf",
                "page": 2,
                "chunk_id": "nda.pdf::p2::c0",
                "quote": "Governed by the laws of the State of Delaware.",
                "score": 0.92,
            }
        ],
        "retrieved_chunks": [
            {
                "chunk_id": "nda.pdf::p2::c0",
                "text": "Governed by the laws of the State of Delaware.",
                "source": "nda.pdf",
                "page": 2,
                "score": 0.92,
                "retrieval_mode": "hybrid_rerank",
            }
        ],
    }

    with (
        patch("ui.api_client.fetch_health", return_value=fake_health),
        patch("ui.api_client.ask_question", return_value=fake_ask),
    ):
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        assert not at.exception
        assert any("42 chunks" in s.value for s in at.sidebar.success)

        at.chat_input(key="chat_input").set_value("What is the governing law?").run()
        assert not at.exception
        assert len(at.chat_message) == 2
        assert any("Delaware law" in m.value for m in at.markdown)
