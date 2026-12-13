"""Unit tests for Stage 6 evaluation metrics, judge, and reporting."""

import json
from pathlib import Path
from types import SimpleNamespace

from eval.run_eval import (
    ModeEvalMetrics,
    compute_hit_and_rr,
    judge_faithfulness,
    load_questions,
    plot_results_chart,
    render_results_markdown,
)
from src.retrieval.schemas import RetrievedChunk


def test_questions_json_schema_and_counts() -> None:
    """Verify eval/questions.json contains 50+ questions including 10 unanswerable."""
    q_path = Path(__file__).resolve().parent.parent / "eval" / "questions.json"
    items = load_questions(q_path)

    assert len(items) >= 50
    answerable = [q for q in items if q["answerable"] is True]
    unanswerable = [q for q in items if q["answerable"] is False]
    assert len(answerable) >= 40
    assert len(unanswerable) == 10

    for item in answerable:
        assert item["source_doc"]
        assert isinstance(item["source_page"], int) and item["source_page"] >= 1
        assert item["expected_answer"]
        assert item["verified"] is False


def test_compute_hit_and_rr() -> None:
    """Hit@5 and MRR match on exact (source_doc, source_page) rank."""
    chunks = [
        RetrievedChunk("c1", "text", "other.pdf", 1, 0.9, "vector"),
        RetrievedChunk("c2", "text", "target.pdf", 3, 0.8, "vector"),
        RetrievedChunk("c3", "text", "target.pdf", 4, 0.7, "vector"),
    ]
    assert compute_hit_and_rr(chunks, "target.pdf", 4) == (1, 1.0 / 3.0)
    assert compute_hit_and_rr(chunks, "target.pdf", 3) == (1, 0.5)
    assert compute_hit_and_rr(chunks, "missing.pdf", 1) == (0, 0.0)


def test_judge_faithfulness_uses_structured_verdict() -> None:
    """LLM-as-judge parses structured JSON faithfulness verdict."""
    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **_kwargs: SimpleNamespace(
                text=json.dumps({"faithful": True, "reason": "Supported by excerpt."})
            )
        )
    )
    chunk = RetrievedChunk("a.pdf::p1::c0", "Governed by Delaware law.", "a.pdf", 1, 0.9, "hybrid")
    assert judge_faithfulness("What law?", "Delaware law [a.pdf, 1].", [chunk], fake_client) is True  # type: ignore[arg-type]


def test_render_markdown_and_chart(tmp_path: Path) -> None:
    """Report writer and matplotlib bar chart produce valid artifacts."""
    metrics = [
        ModeEvalMetrics("vector", 42, 10, 0.81, 0.65, 0.92, 40, 0.90),
        ModeEvalMetrics("bm25", 42, 10, 0.76, 0.61, 0.88, 38, 1.00),
    ]
    md = render_results_markdown(metrics, Path("eval/questions.json"), top_k=5, generation_enabled=True)
    assert "| `vector` | 81.0% | 0.650 |" in md
    assert "90.0%" in md

    chart = plot_results_chart(metrics, tmp_path / "chart.png")
    assert chart.exists() and chart.stat().st_size > 1000
