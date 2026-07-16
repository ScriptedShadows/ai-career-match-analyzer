"""
pdf_parser.py
-------------
Handles extraction of text content from resume PDF files.
Uses pdfplumber as primary extractor with PyPDF2 as fallback.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Union

import pdfplumber
import pypdf

logger = logging.getLogger(__name__)


class PDFParseError(Exception):
    """Raised when PDF text extraction fails."""


def extract_text_from_bytes(pdf_bytes: bytes) -> str:
    """
    Extract all text from a PDF given its raw bytes.

    Tries pdfplumber first (better layout preservation), falls back to PyPDF2.

    Args:
        pdf_bytes: Raw bytes of the PDF file.

    Returns:
        Extracted text as a single string.

    Raises:
        PDFParseError: If both extractors fail or no text is found.
    """
    text = _extract_with_pdfplumber(pdf_bytes)

    if not text or len(text.strip()) < 50:
        logger.warning("pdfplumber returned little/no text — falling back to PyPDF2")
        text = _extract_with_pypdf2(pdf_bytes)

    if not text or len(text.strip()) < 50:
        raise PDFParseError(
            "Could not extract meaningful text from the PDF. "
            "The file may be scanned/image-based or password-protected."
        )

    cleaned = _clean_text(text)
    logger.info("Extracted %d characters from PDF", len(cleaned))
    return cleaned


def extract_text_from_path(pdf_path: Union[str, Path]) -> str:
    """
    Extract text from a PDF file on disk.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        Extracted text as a single string.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.suffix}")

    return extract_text_from_bytes(path.read_bytes())


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _extract_with_pdfplumber(pdf_bytes: bytes) -> str:
    """Extract text using pdfplumber."""
    try:
        pages: list[str] = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text(x_tolerance=3, y_tolerance=3)
                if page_text:
                    pages.append(page_text)
        return "\n\n".join(pages)
    except Exception as exc:
        logger.debug("pdfplumber extraction failed: %s", exc)
        return ""


def _extract_with_pypdf2(pdf_bytes: bytes) -> str:
    """Extract text using pypdf as fallback."""
    try:
        reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        if reader.is_encrypted:
            raise PDFParseError("PDF is password-protected and cannot be read.")
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    except PDFParseError:
        raise
    except Exception as exc:
        logger.debug("pypdf extraction failed: %s", exc)
        return ""


def _clean_text(text: str) -> str:
    """
    Normalize whitespace and remove junk characters common in PDF extraction.
    """
    import re

    # Replace multiple blank lines with a single blank line
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Replace tabs and non-breaking spaces
    text = text.replace("\t", " ").replace("\xa0", " ")
    # Collapse runs of spaces (but preserve newlines)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()
