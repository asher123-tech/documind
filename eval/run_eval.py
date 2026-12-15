"""Evaluation runner comparing Vector, BM25, Hybrid (RRF), and Hybrid + Rerank.

Measures:
- Hit Rate@5 (answerable questions: target source_doc + source_page in top-5)
- MRR (Mean Reciprocal Rank@5 on answerable questions)
- Faithfulness (LLM-as-judge via Gemini: answer supported by retrieved context)
- Correct "I don't know" rate (unanswerable questions correctly abstained)

Outputs:
- `eval/results.md` (Markdown summary table + methodology notes)
- `eval/results_chart.png` (grouped bar chart comparing retrieval modes)

Usage:
    python -m eval.run_eval
    python -m eval.run_eval --retrieval-only
"""

import argparse
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Callable, TypeVar

from google import genai
from google.genai import types
import matplotlib
import matplotlib.pyplot as plt
from pydantic import BaseModel, Field

from src.config import settings
from src.generation import generate_answer, get_gemini_client
from src.generation.prompts import format_context_blocks
from src.retrieval import (
    BM25Retriever,
    HybridRerankRetriever,
    HybridRetriever,
    VALID_RETRIEVAL_MODES,
    VectorRetriever,
)
from src.retrieval.schemas import RetrievalMode, RetrievedChunk

matplotlib.use("Agg")
logger = logging.getLogger(__name__)
T = TypeVar("T")

JUDGE_SYSTEM_PROMPT = """You are a strict factual verification judge for a legal RAG system.
Given a user question, retrieved document excerpts, and the model's generated answer,
determine whether EVERY factual claim in the answer is directly supported by the excerpts.

Rules:
- If the answer introduces numbers, dates, party names, or legal obligations NOT present in the excerpts, mark `faithful` as false.
- Ignore citation bracket formatting like [doc, page] when judging factual claims.
- Respond with JSON matching the schema."""


class _JudgeVerdict(BaseModel):
    faithful: bool = Field(
        description="True only if all factual claims in the answer are supported by the context."
    )
    reason: str = Field(description="Brief one-sentence justification.")


@dataclass(frozen=True)
class ModeEvalMetrics:
    """Aggregated evaluation scores for a single retrieval mode."""

    mode: str
    answerable_count: int
    unanswerable_count: int
    hit_rate_at_5: float
    mrr_at_5: float
    faithfulness: float | None
    non_abstained_answered: int
    idk_rate: float | None


def load_questions(questions_path: Path) -> list[dict[str, Any]]:
    """Load the evaluation benchmark dataset from JSON."""
    data = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Expected a non-empty list in {questions_path}")
    return data


def compute_hit_and_rr(
    chunks: list[RetrievedChunk],
    source_doc: str,
    source_page: int,
) -> tuple[int, float]:
    """Return `(hit, reciprocal_rank)` for the first chunk matching `(source_doc, source_page)`."""
    for rank, chunk in enumerate(chunks, start=1):
        if chunk.source == source_doc and int(chunk.page) == int(source_page):
            return 1, 1.0 / rank
    return 0, 0.0


def _call_with_retry(fn: Callable[[], T], max_retries: int = 8, base_delay: float = 5.0) -> T:
    """Retry transient Gemini API or 429 rate-limit errors, honoring RetryInfo delays."""
    for attempt in range(max_retries):
        try:
            return fn()
        except Exception as exc:
            if attempt == max_retries - 1:
                raise
            msg = str(exc)
            match = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, flags=re.IGNORECASE)
            if match:
                wait = float(match.group(1)) + 2.0
            else:
                wait = min(65.0, base_delay * (2**attempt))
            logger.warning("Transient API error (%s); retrying in %.1fs...", type(exc).__name__, wait)
            time.sleep(wait)
    raise RuntimeError("Unreachable")


def judge_faithfulness(
    question: str,
    answer: str,
    chunks: list[RetrievedChunk],
    client: genai.Client,
    model_name: str | None = None,
) -> bool:
    """Use Gemini as an LLM judge to verify whether `answer` is supported by `chunks`."""
    context = format_context_blocks(chunks)
    prompt = (
        f"Question: {question}\n\n"
        f"Retrieved Context:\n{context}\n\n"
        f"Generated Answer:\n{answer}\n\n"
        "Is every factual claim in the Generated Answer directly supported by the Retrieved Context?"
    )
    response = client.models.generate_content(
        model=model_name or settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=JUDGE_SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=_JudgeVerdict,
        ),
    )
    raw = (response.text or "").strip()
    try:
        parsed = json.loads(raw)
        return bool(parsed.get("faithful", False))
    except json.JSONDecodeError:
        return '"faithful": true' in raw.lower()


def _has_usable_gemini_key() -> bool:
    key = settings.gemini_api_key.strip()
    return bool(key and "your_gemini_api_key" not in key)


def _build_retriever(mode: RetrievalMode):
    """Instantiate a single reusable retriever per mode (avoids rebuilding BM25 per query)."""
    if mode == "vector":
        return VectorRetriever()
    if mode == "bm25":
        return BM25Retriever()
    if mode == "hybrid":
        return HybridRetriever()
    if mode == "hybrid_rerank":
        return HybridRerankRetriever()
    raise ValueError(f"Unsupported retrieval mode: {mode!r}")


def evaluate_mode(
    mode: RetrievalMode,
    questions: list[dict[str, Any]],
    top_k: int = 5,
    run_generation: bool = True,
    client: genai.Client | None = None,
    sleep_seconds: float = 4.1,
) -> ModeEvalMetrics:
    """Run retrieval (and optionally generation + judge) for one retrieval mode."""
    answerable = [q for q in questions if q.get("answerable", True)]
    unanswerable = [q for q in questions if not q.get("answerable", True)]
    retriever = _build_retriever(mode)

    hits = 0
    rr_sum = 0.0
    faithful_count = 0
    answered_count = 0

    for idx, item in enumerate(answerable, start=1):
        q_text = str(item["question"])
        chunks = retriever.retrieve(query=q_text, top_k=top_k)
        hit, rr = compute_hit_and_rr(
            chunks=chunks,
            source_doc=str(item["source_doc"]),
            source_page=int(item["source_page"]),
        )
        hits += hit
        rr_sum += rr

        if run_generation and client is not None:
            gen = _call_with_retry(
                lambda: generate_answer(
                    question=q_text,
                    chunks=chunks,
                    retrieval_mode=mode,
                    client=client,
                )
            )
            if not gen.abstained:
                answered_count += 1
                if sleep_seconds > 0:
                    time.sleep(sleep_seconds)
                is_faithful = _call_with_retry(
                    lambda: judge_faithfulness(q_text, gen.answer, chunks, client=client)
                )
                if is_faithful:
                    faithful_count += 1
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)

        if idx % 10 == 0 or idx == len(answerable):
            logger.info("[%s] answerable progress: %d/%d", mode, idx, len(answerable))

    idk_correct = 0
    idk_rate: float | None = None
    if run_generation and client is not None and unanswerable:
        for item in unanswerable:
            q_text = str(item["question"])
            chunks = retriever.retrieve(query=q_text, top_k=top_k)
            gen = _call_with_retry(
                lambda: generate_answer(
                    question=q_text,
                    chunks=chunks,
                    retrieval_mode=mode,
                    client=client,
                )
            )
            if gen.abstained:
                idk_correct += 1
            if sleep_seconds > 0:
                time.sleep(sleep_seconds)
        idk_rate = idk_correct / len(unanswerable)
        logger.info("[%s] unanswerable IDK: %d/%d", mode, idk_correct, len(unanswerable))

    faithfulness: float | None = None
    if run_generation and client is not None:
        faithfulness = (faithful_count / answered_count) if answered_count > 0 else 0.0

    return ModeEvalMetrics(
        mode=mode,
        answerable_count=len(answerable),
        unanswerable_count=len(unanswerable),
        hit_rate_at_5=hits / len(answerable) if answerable else 0.0,
        mrr_at_5=rr_sum / len(answerable) if answerable else 0.0,
        faithfulness=faithfulness,
        non_abstained_answered=answered_count,
        idk_rate=idk_rate,
    )


def render_results_markdown(
    metrics: list[ModeEvalMetrics],
    questions_path: Path,
    top_k: int = 5,
    generation_enabled: bool = True,
) -> str:
    """Format evaluation results into a clean Markdown report."""
    ans_n = metrics[0].answerable_count if metrics else 0
    unans_n = metrics[0].unanswerable_count if metrics else 0

    lines = [
        "# DocuMind Evaluation Results",
        "",
        f"- **Dataset:** `{questions_path.as_posix()}` ({ans_n} answerable, {unans_n} unanswerable)",
        f"- **Top-K:** `{top_k}`",
        f"- **Generation + LLM-as-Judge:** {'Enabled (`' + settings.gemini_model + '`)' if generation_enabled else 'Skipped (`GEMINI_API_KEY` not configured)'}",
        "",
        "| Retrieval Mode | Hit Rate@5 | MRR@5 | Faithfulness (Judge) | Correct \"I don't know\" Rate |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for m in metrics:
        faith_str = (
            f"{m.faithfulness:.1%} ({m.non_abstained_answered}/{m.answerable_count} answered)"
            if m.faithfulness is not None
            else "N/A"
        )
        idk_str = f"{m.idk_rate:.1%}" if m.idk_rate is not None else "N/A"
        lines.append(
            f"| `{m.mode}` | {m.hit_rate_at_5:.1%} | {m.mrr_at_5:.3f} | {faith_str} | {idk_str} |"
        )

    lines.extend(
        [
            "",
            "![DocuMind Retrieval and Generation Evaluation](results_chart.png)",
            "",
        ]
    )
    return "\n".join(lines)


def plot_results_chart(metrics: list[ModeEvalMetrics], output_path: Path) -> Path:
    """Generate a grouped bar chart comparing retrieval modes and save to PNG."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    modes = [m.mode for m in metrics]
    series: list[tuple[str, list[float]]] = [
        ("Hit Rate@5", [m.hit_rate_at_5 for m in metrics]),
        ("MRR@5", [m.mrr_at_5 for m in metrics]),
    ]
    if any(m.faithfulness is not None for m in metrics):
        series.append(("Faithfulness", [m.faithfulness or 0.0 for m in metrics]))
    if any(m.idk_rate is not None for m in metrics):
        series.append(('Correct "I don\'t know"', [m.idk_rate or 0.0 for m in metrics]))

    x = list(range(len(modes)))
    n_series = len(series)
    bar_width = 0.72 / max(1, n_series)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = ["#2563eb", "#0891b2", "#16a34a", "#d97706"]

    for idx, (label, values) in enumerate(series):
        offset = (idx - (n_series - 1) / 2) * bar_width
        positions = [xi + offset for xi in x]
        bars = ax.bar(
            positions,
            values,
            width=bar_width,
            label=label,
            color=colors[idx % len(colors)],
        )
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(modes)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title("DocuMind Evaluation by Retrieval Mode", pad=34)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=n_series,
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run DocuMind RAG evaluation.")
    parser.add_argument("--questions", type=Path, default=Path("eval/questions.json"))
    parser.add_argument("--results-md", type=Path, default=Path("eval/results.md"))
    parser.add_argument("--chart-path", type=Path, default=Path("eval/results_chart.png"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(VALID_RETRIEVAL_MODES),
        choices=list(VALID_RETRIEVAL_MODES),
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Skip Gemini generation and LLM-as-judge (useful before GEMINI_API_KEY is set).",
    )
    args = parser.parse_args()

    questions = load_questions(args.questions)
    run_gen = (not args.retrieval_only) and _has_usable_gemini_key()
    client = get_gemini_client() if run_gen else None

    if not run_gen:
        logger.warning(
            "Running retrieval-only evaluation (GEMINI_API_KEY not set or --retrieval-only passed)."
        )

    checkpoint_path = args.results_md.parent / ".eval_checkpoint.json"
    cached: dict[str, dict[str, Any]] = {}
    if run_gen and checkpoint_path.exists():
        try:
            cached = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}

    all_metrics: list[ModeEvalMetrics] = []
    for mode in args.modes:
        if run_gen and mode in cached:
            logger.info("Loaded cached metrics for mode: %s", mode)
            all_metrics.append(ModeEvalMetrics(**cached[mode]))
            continue

        logger.info("Evaluating mode: %s", mode)
        metrics = evaluate_mode(
            mode=mode,
            questions=questions,
            top_k=args.top_k,
            run_generation=run_gen,
            client=client,
        )
        all_metrics.append(metrics)
        if run_gen:
            cached[mode] = asdict(metrics)
            checkpoint_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")

    report = render_results_markdown(
        all_metrics,
        questions_path=args.questions,
        top_k=args.top_k,
        generation_enabled=run_gen,
    )
    args.results_md.write_text(report, encoding="utf-8")
    plot_results_chart(all_metrics, args.chart_path)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    print(report)


if __name__ == "__main__":
    main()
