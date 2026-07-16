"""
tests/test_pdf_parser.py
------------------------
Unit tests for the PDF text extraction module.
"""

import pytest

from src.pdf_parser import PDFParseError, _clean_text, extract_text_from_bytes


class TestCleanText:
    def test_collapses_multiple_blank_lines(self):
        raw = "Line 1\n\n\n\nLine 2"
        assert "\n\n\n" not in _clean_text(raw)

    def test_replaces_tabs(self):
        assert "\t" not in _clean_text("Hello\tWorld")

    def test_strips_leading_trailing_whitespace(self):
        assert _clean_text("  hello  ") == "hello"

    def test_collapses_multiple_spaces(self):
        result = _clean_text("Hello   World")
        assert "  " not in result


class TestExtractTextFromBytes:
    def test_raises_on_empty_bytes(self):
        with pytest.raises((PDFParseError, Exception)):
            extract_text_from_bytes(b"")

    def test_raises_on_invalid_bytes(self):
        with pytest.raises((PDFParseError, Exception)):
            extract_text_from_bytes(b"this is not a pdf")
