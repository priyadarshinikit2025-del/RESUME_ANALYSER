"""In-memory resume parsing and validation for PDF and DOCX files."""

from dataclasses import dataclass
import io
from pathlib import Path
import re
import zipfile

import docx
from docx.opc.exceptions import PackageNotFoundError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

import config


class ResumeParsingError(Exception):
    """Friendly exception raised when an uploaded resume cannot be validated or parsed."""


@dataclass
class ParsedResume:
    """Structured container for an extracted resume document."""

    filename: str
    file_type: str
    size_bytes: int
    page_count: int
    text: str
    char_count: int


def validate_uploaded_file(
    filename: str,
    file_bytes: bytes,
    max_size_bytes: int = config.MAX_FILE_SIZE_BYTES,
) -> str:
    """Validate file name, extension, non-empty content, and maximum size.

    Returns the normalized lowercase file extension ('pdf' or 'docx').
    """
    if not filename or not filename.strip():
        raise ResumeParsingError("Please select a valid resume file to upload.")

    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in config.ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(e.upper() for e in config.ALLOWED_EXTENSIONS))
        raise ResumeParsingError(
            f"Unsupported file format '.{ext or 'unknown'}'. Please upload a {allowed} file."
        )

    if not file_bytes:
        raise ResumeParsingError("The uploaded file is empty (0 bytes).")

    if len(file_bytes) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise ResumeParsingError(
            f"File size exceeds the {max_mb:.0f} MB limit. Please upload a smaller file."
        )

    return ext


def clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace and strip null/control bytes from extracted text."""
    if not raw_text:
        return ""

    # Remove null bytes and non-printable control characters except newlines and tabs
    cleaned = raw_text.replace("\x00", "")
    cleaned = re.sub(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")

    # Trim trailing spaces on each line and collapse excessive blank lines
    lines = [line.strip() for line in cleaned.split("\n")]
    normalized = "\n".join(lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def extract_text_from_pdf(file_bytes: bytes) -> tuple[str, int]:
    """Extract text page by page from an in-memory PDF document."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        if reader.is_encrypted:
            # Try decrypting with an empty password (common for read-protected PDFs)
            try:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    raise ResumeParsingError(
                        "This PDF is password-protected. Please upload an unlocked PDF."
                    )
            except ResumeParsingError:
                raise
            except Exception as exc:
                raise ResumeParsingError(
                    "This PDF is password-protected and could not be opened."
                ) from exc

        pages_text = []
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages_text.append(page_text)

        return "\n\n".join(pages_text), len(reader.pages)
    except ResumeParsingError:
        raise
    except (PdfReadError, Exception) as exc:
        raise ResumeParsingError(
            "Could not read the PDF file. It appears to be corrupted or invalid."
        ) from exc


def extract_text_from_docx(file_bytes: bytes) -> tuple[str, int]:
    """Extract paragraph and table text from an in-memory DOCX document."""
    try:
        document = docx.Document(io.BytesIO(file_bytes))
    except (PackageNotFoundError, zipfile.BadZipFile, Exception) as exc:
        raise ResumeParsingError(
            "Could not read the DOCX file. It appears to be corrupted or invalid."
        ) from exc

    parts: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    # Resumes often store skills or education inside Word tables
    seen_cells = set()
    for table in document.tables:
        for row in table.rows:
            row_values: list[str] = []
            for cell in row.cells:
                cell_id = id(cell._tc)
                if cell_id in seen_cells:
                    continue
                seen_cells.add(cell_id)
                cell_text = cell.text.strip()
                if cell_text:
                    row_values.append(cell_text)
            if row_values:
                parts.append(" | ".join(row_values))

    # DOCX does not expose fixed page counts reliably without Word rendering; report 1 if non-empty
    estimated_pages = 1 if parts else 0
    return "\n".join(parts), estimated_pages


def parse_resume(filename: str, file_bytes: bytes) -> ParsedResume:
    """Validate and extract text from an uploaded PDF or DOCX resume in memory."""
    file_type = validate_uploaded_file(filename, file_bytes)

    if file_type == "pdf":
        raw_text, page_count = extract_text_from_pdf(file_bytes)
    else:
        raw_text, page_count = extract_text_from_docx(file_bytes)

    cleaned_text = clean_extracted_text(raw_text)

    if not cleaned_text or len(cleaned_text) < config.MIN_RESUME_CHARS:
        raise ResumeParsingError(
            "The uploaded document contains too little or no extractable text. "
            "If this is a scanned/image-only PDF, please upload a text-based PDF or DOCX."
        )

    return ParsedResume(
        filename=Path(filename).name,
        file_type=file_type,
        size_bytes=len(file_bytes),
        page_count=page_count,
        text=cleaned_text,
        char_count=len(cleaned_text),
    )


def parse_uploaded_file(uploaded_file) -> ParsedResume:
    """Convenience wrapper for Streamlit UploadedFile objects."""
    if uploaded_file is None:
        raise ResumeParsingError("No resume file was uploaded.")

    file_bytes = uploaded_file.getvalue()
    return parse_resume(uploaded_file.name, file_bytes)
