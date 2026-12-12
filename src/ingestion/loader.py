"""PDF loading and per-page text extraction using PyMuPDF.

Each page is extracted individually so that exact 1-based page numbers are
preserved in chunk metadata for grounded `[document, page]` citations.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
import re

import pymupdf  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PageDocument:
    """Extracted text for a single page of a PDF document."""

    source: str
    page: int
    text: str


def _clean_page_text(raw_text: str) -> str:
    """Normalize PDF whitespace while preserving paragraph boundaries."""
    lines = [line.rstrip() for line in raw_text.splitlines()]
    text = "\n".join(lines)
    # Collapse 3+ consecutive newlines down to a double newline (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf_pages(pdf_path: Path) -> list[PageDocument]:
    """Extract non-empty text pages from a single PDF file.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of PageDocument records with 1-based page numbers.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages: list[PageDocument] = []
    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            cleaned = _clean_page_text(page.get_text("text"))
            if not cleaned:
                continue
            pages.append(
                PageDocument(
                    source=pdf_path.name,
                    page=page_idx,
                    text=cleaned,
                )
            )

    if not pages:
        logger.warning("No extractable text found in %s (may be scanned images).", pdf_path.name)

    return pages


def load_pdfs_from_directory(data_dir: Path) -> list[PageDocument]:
    """Load all `.pdf` files in a directory (sorted deterministically).

    Args:
        data_dir: Directory containing PDF files.

    Returns:
        Combined list of PageDocument objects across all PDFs.
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = sorted(
        p for p in data_dir.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
    )
    all_pages: list[PageDocument] = []
    for pdf_path in pdf_files:
        all_pages.extend(load_pdf_pages(pdf_path))
    return all_pages
