from __future__ import annotations

import os
from pathlib import Path


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def extract_text_from_pdf(file_path: str | Path) -> str:
    try:
        import fitz  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PyMuPDF is required to read PDF files. Install it with: pip install pymupdf"
        ) from exc

    path = Path(file_path)
    with fitz.open(path) as document:
        max_pages = _max_pdf_pages()
        page_count = min(len(document), max_pages) if max_pages else len(document)
        return "\n".join(document[index].get_text("text") for index in range(page_count))


def extract_text_from_docx(file_path: str | Path) -> str:
    try:
        from docx import Document  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "python-docx is required to read DOCX files. Install it with: pip install python-docx"
        ) from exc

    document = Document(str(file_path))
    return "\n".join(paragraph.text for paragraph in document.paragraphs)


def extract_text_from_txt(file_path: str | Path) -> str:
    return Path(file_path).read_text(encoding="utf-8")


def extract_text(file_path: str | Path) -> str:
    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        return extract_text_from_pdf(path)
    if extension == ".docx":
        return extract_text_from_docx(path)
    if extension == ".txt":
        return extract_text_from_txt(path)

    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    raise ValueError(f"Unsupported CV file type '{extension}'. Supported: {supported}")


def _max_pdf_pages() -> int | None:
    raw_value = os.getenv("AI_COACH_MAX_PDF_PAGES", "8").strip()
    if not raw_value:
        return None
    try:
        value = int(raw_value)
    except ValueError:
        return 8
    return value if value > 0 else None
