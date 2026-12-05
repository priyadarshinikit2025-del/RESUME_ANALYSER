"""Unit tests for Stage 2: resume validation and text extraction."""

import io
from pathlib import Path
import sys

import docx
from pypdf import PdfWriter
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from modules.resume_parser import (
    ParsedResume,
    ResumeParsingError,
    clean_extracted_text,
    parse_resume,
    validate_uploaded_file,
)


def _build_minimal_pdf(text: str) -> bytes:
    """Create a valid minimal single-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_content = f"BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream_content)} >>\nstream\n".encode("latin-1")
            + stream_content
            + b"endstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    buffer = io.BytesIO()
    buffer.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buffer.tell())
        buffer.write(obj)

    xref_pos = buffer.tell()
    buffer.write(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    buffer.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buffer.write(f"{off:010d} 00000 n \n".encode("latin-1"))
    buffer.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return buffer.getvalue()


def _build_blank_pdf() -> bytes:
    """Create a valid PDF with one blank page (simulating an empty/scanned PDF)."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def _build_docx(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    """Create an in-memory DOCX file with paragraphs and optional table rows."""
    document = docx.Document()
    for p in paragraphs:
        document.add_paragraph(p)
    if table_rows:
        table = document.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, value in enumerate(row):
                table.cell(r_idx, c_idx).text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_parse_valid_pdf():
    pdf_bytes = _build_minimal_pdf("Aarav Sharma - Python Developer - Skills: Python, SQL, Streamlit")
    result = parse_resume("aarav_resume.pdf", pdf_bytes)

    assert isinstance(result, ParsedResume)
    assert result.filename == "aarav_resume.pdf"
    assert result.file_type == "pdf"
    assert result.page_count == 1
    assert "Aarav Sharma" in result.text
    assert "Python" in result.text


def test_parse_valid_docx_with_tables():
    docx_bytes = _build_docx(
        paragraphs=["Priya Nair", "B.Tech Information Technology"],
        table_rows=[["Skills", "Python, Machine Learning, FastAPI"]],
    )
    result = parse_resume("priya_resume.docx", docx_bytes)

    assert result.file_type == "docx"
    assert "Priya Nair" in result.text
    assert "Machine Learning" in result.text


def test_reject_unsupported_extension():
    with pytest.raises(ResumeParsingError, match="Unsupported file format"):
        validate_uploaded_file("resume.txt", b"Some resume text content here")


def test_reject_empty_bytes():
    with pytest.raises(ResumeParsingError, match="empty"):
        validate_uploaded_file("resume.pdf", b"")


def test_reject_oversized_file():
    oversized = b"a" * (config.MAX_FILE_SIZE_BYTES + 1)
    with pytest.raises(ResumeParsingError, match="exceeds"):
        validate_uploaded_file("big_resume.pdf", oversized)


def test_reject_empty_pdf():
    blank_pdf = _build_blank_pdf()
    with pytest.raises(ResumeParsingError, match="no extractable text"):
        parse_resume("scanned.pdf", blank_pdf)


def test_reject_empty_docx():
    empty_docx = _build_docx(paragraphs=["   "])
    with pytest.raises(ResumeParsingError, match="no extractable text"):
        parse_resume("empty.docx", empty_docx)


def test_reject_corrupted_pdf():
    with pytest.raises(ResumeParsingError, match="corrupted"):
        parse_resume("broken.pdf", b"%PDF-1.4\nnot-a-valid-pdf-body")


def test_reject_corrupted_docx():
    with pytest.raises(ResumeParsingError, match="corrupted"):
        parse_resume("broken.docx", b"not-a-zip-docx-file")


def test_clean_extracted_text_normalizes_whitespace_and_null_bytes():
    raw = "Name:\x00 John Doe  \r\n\r\n\r\nSkills: Python\x07"
    cleaned = clean_extracted_text(raw)
    assert "\x00" not in cleaned
    assert "\x07" not in cleaned
    assert cleaned == "Name: John Doe\n\nSkills: Python"
