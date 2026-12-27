"""PDF text reader for JobFit AI."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader
from pypdf.errors import EmptyFileError, PdfReadError


class ResumeReadError(Exception):
    """Raised when a resume PDF cannot be read or has no usable text."""


def _page_has_images(page) -> bool:
    """Return True if a PDF page contains at least one embedded image."""
    resources = page.get("/Resources")
    if not resources:
        return False

    resources = resources.get_object()
    xobjects = resources.get("/XObject")
    if not xobjects:
        return False

    xobjects = xobjects.get_object()
    for obj in xobjects.values():
        try:
            xobj = obj.get_object()
        except Exception:
            continue
        if xobj.get("/Subtype") == "/Image":
            return True
    return False


def extract_text_from_pdf(source: str | Path | BinaryIO) -> str:
    """Extract clean text from a PDF file path or uploaded binary stream.

    Raises:
        ResumeReadError: If the file is missing, invalid, password-protected,
            empty, or appears to be a scanned/image-only PDF.
    """
    if source is None:
        raise ResumeReadError("No PDF file was provided.")

    if isinstance(source, (str, Path)):
        pdf_path = Path(source)
        if not pdf_path.exists():
            raise ResumeReadError(f"PDF file not found: {pdf_path}")
        if not pdf_path.is_file():
            raise ResumeReadError(f"Path is not a file: {pdf_path}")
        if pdf_path.stat().st_size == 0:
            raise ResumeReadError("This PDF file is empty (0 bytes).")
        pdf_input: str | Path | BinaryIO = pdf_path
    else:
        pdf_input = source

    try:
        reader = PdfReader(pdf_input)
    except EmptyFileError as exc:
        raise ResumeReadError("This PDF file is empty (0 bytes).") from exc
    except (PdfReadError, ValueError, OSError) as exc:
        raise ResumeReadError(
            "Could not read this file. Please upload a valid, non-corrupted PDF."
        ) from exc

    if reader.is_encrypted:
        raise ResumeReadError(
            "This PDF is password-protected. Please upload an unlocked PDF."
        )

    if len(reader.pages) == 0:
        raise ResumeReadError("This PDF is empty (it has no pages).")

    page_texts: list[str] = []
    has_images = False

    for page in reader.pages:
        try:
            text = (page.extract_text() or "").strip()
        except Exception as exc:
            raise ResumeReadError(
                "Could not extract text from a page in this PDF."
            ) from exc

        if text:
            page_texts.append(text)
        elif _page_has_images(page):
            has_images = True

    full_text = "\n\n".join(page_texts).strip()
    if not full_text:
        if has_images:
            raise ResumeReadError(
                "No selectable text found. This looks like a scanned or "
                "image-only PDF. Please upload a text-based PDF."
            )
        raise ResumeReadError("This PDF appears to be empty (no text found).")

    return full_text


def main() -> None:
    """Simple CLI check: python reader.py path/to/resume.pdf"""
    if len(sys.argv) < 2:
        print("Usage: python reader.py <path-to-pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]
    try:
        text = extract_text_from_pdf(pdf_path)
    except ResumeReadError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    print("=== EXTRACTED RESUME TEXT ===")
    print(text)


if __name__ == "__main__":
    main()
