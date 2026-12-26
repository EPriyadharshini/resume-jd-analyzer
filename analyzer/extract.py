"""Text extraction utilities for PDF and DOCX resume files."""

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import docx
import pdfplumber


class ExtractionError(Exception):
    """Raised when text cannot be extracted from an uploaded resume."""


def extract_text_from_pdf(file_obj: BinaryIO) -> str:
    """Extract text from a PDF file-like object using pdfplumber."""
    try:
        with pdfplumber.open(file_obj) as pdf:
            pages: list[str] = []
            for page in pdf.pages:
                page_text = (
                    page.extract_text(x_tolerance=1.5) or page.extract_text() or ""
                )
                if page_text.strip():
                    pages.append(page_text)
        text = "\n".join(pages).strip()
    except Exception as exc:
        raise ExtractionError(
            "Could not read PDF file. Scanned/image PDF not supported."
        ) from exc

    if not text:
        raise ExtractionError(
            "No extractable text found in PDF (scanned/image PDF not supported)."
        )
    return text


def extract_text_from_docx(file_obj: BinaryIO) -> str:
    """Extract text from a DOCX file-like object using python-docx."""
    try:
        document = docx.Document(file_obj)
        paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
        table_texts = [
            cell.text.strip()
            for table in document.tables
            for row in table.rows
            for cell in row.cells
            if cell.text.strip()
        ]
        text = "\n".join(paragraphs + table_texts).strip()
    except Exception as exc:
        raise ExtractionError("Could not read DOCX file.") from exc

    if not text:
        raise ExtractionError("No extractable text found in DOCX file.")
    return text


def extract_resume_text(filename: str, file_bytes: bytes) -> str:
    """Extract clean text from a PDF or DOCX resume given its filename and bytes."""
    ext = Path(filename).suffix.lower()
    buffer = BytesIO(file_bytes)

    if ext == ".pdf":
        return extract_text_from_pdf(buffer)
    if ext == ".docx":
        return extract_text_from_docx(buffer)
    raise ExtractionError(
        f"Unsupported file format '{ext}'. Please upload a PDF or DOCX file."
    )
