"""Prompt templates and context formatting for grounded legal Q&A."""

from src.retrieval.schemas import RetrievedChunk

ABSTENTION_ANSWER = "I don't know based on the provided documents."

SYSTEM_INSTRUCTION = """You are DocuMind, a careful contract and compliance assistant.
Answer the user's question strictly and ONLY using the retrieved document excerpts provided.

Rules:
1. Every factual claim in your answer MUST be cited inline using the exact format [doc, page], where `doc` is the exact source filename and `page` is the integer page number (e.g. [nda.pdf, 2]).
2. Do NOT use outside knowledge, extrapolate, or guess missing details.
3. If the provided excerpts do not contain enough information to answer the question with certainty, set `abstained` to true, set `answer` to "I don't know based on the provided documents.", and return an empty `cited_chunks` list.
4. For each cited chunk, return its exact `chunk_id` from the context header and a verbatim `supporting_quote` copied from that chunk."""


def format_context_blocks(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source, page, and chunk_id headers."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"--- Excerpt {idx} ---\n"
            f"chunk_id: {chunk.chunk_id}\n"
            f"doc: {chunk.source}\n"
            f"page: {chunk.page}\n"
            f"text:\n{chunk.text}"
        )
    return "\n\n".join(blocks)


def build_qa_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Construct the user prompt combining numbered excerpts and the question."""
    context = format_context_blocks(chunks)
    return (
        f"Context excerpts:\n{context}\n\n"
        f"Question: {question.strip()}\n\n"
        "Respond strictly from the context excerpts above."
    )
