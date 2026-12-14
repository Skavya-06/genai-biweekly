"""PDF ingestion: extract text page by page, preserving 1-based page numbers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

_WHITESPACE = re.compile(r"[ \t\u00a0]+")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")


@dataclass(frozen=True)
class Page:
    page_number: int
    text: str


def _normalize(raw: str) -> str:
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)  # rejoin words split across lines
    text = _WHITESPACE.sub(" ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip()


def load_pages(pdf_path: Path) -> list[Page]:
    """Extract every page; pages with empty/unreadable text are kept with empty text."""
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Assigned PDF not found at {pdf_path}. Place "
            "'mirai_academic_and_hostel_handbook_50p.pdf' in the data/ directory."
        )
    reader = PdfReader(str(pdf_path))
    pages: list[Page] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            text = _normalize(page.extract_text() or "")
        except Exception:
            # A single corrupt page must not abort ingestion.
            text = ""
        pages.append(Page(page_number=index, text=text))
    return pages


def pdf_fingerprint(pdf_path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with pdf_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
