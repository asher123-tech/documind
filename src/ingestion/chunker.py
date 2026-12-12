"""Sentence/paragraph-aware text chunking with configurable overlap.

Design decision:
- We split recursively along natural boundaries (`\\n\\n`, `\\n`, `. `, ` `)
  before falling back to hard character slices. This avoids cutting legal
  clauses mid-sentence whenever possible while bounding chunk length.
- Each chunk receives a deterministic `chunk_id` (`{source}::p{page}::c{i}`)
  so re-ingesting the same PDF updates ChromaDB idempotently without duplicates.
"""

from dataclasses import dataclass

from src.ingestion.loader import PageDocument

DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")


@dataclass(frozen=True)
class TextChunk:
    """A single text chunk along with citation and deduplication metadata."""

    chunk_id: str
    text: str
    source: str
    page: int

    def to_metadata(self) -> dict[str, str | int]:
        """Return Chroma-compatible metadata dictionary."""
        return {
            "source": self.source,
            "page": self.page,
            "chunk_id": self.chunk_id,
        }


def _find_split_end(text: str, start: int, max_end: int) -> int:
    """Choose the cleanest split position <= max_end using natural separators."""
    if max_end >= len(text):
        return len(text)

    window = text[start:max_end]
    min_keep = max(1, len(window) // 3)

    for sep in DEFAULT_SEPARATORS:
        if not sep:
            continue
        idx = window.rfind(sep)
        # Only split on separator if it keeps a meaningful chunk (>= 1/3 window)
        if idx >= min_keep:
            return start + idx + len(sep)

    return max_end


def split_text_with_overlap(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split raw text into overlapping chunks bounded by `chunk_size`.

    Args:
        text: Input text to split.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Target overlap characters between consecutive chunks.

    Returns:
        List of non-empty chunk strings.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        max_end = min(start + chunk_size, text_len)
        end = _find_split_end(cleaned, start, max_end)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        # Advance by at least 1 character to guarantee loop termination
        next_start = max(end - chunk_overlap, start + 1)
        # Avoid starting inside leading whitespace if possible
        while next_start < text_len and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def chunk_pages(
    pages: list[PageDocument],
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Convert extracted PDF pages into overlapping TextChunk objects."""
    all_chunks: list[TextChunk] = []
    for page_doc in pages:
        pieces = split_text_with_overlap(
            page_doc.text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for idx, piece in enumerate(pieces):
            chunk_id = f"{page_doc.source}::p{page_doc.page}::c{idx}"
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=piece,
                    source=page_doc.source,
                    page=page_doc.page,
                )
            )
    return all_chunks
