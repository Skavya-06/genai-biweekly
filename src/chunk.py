"""Sentence-aware text chunking with page metadata preserved per chunk."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .load import Page

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    page_number: int
    source: str
    text: str


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]


def _hard_split(sentence: str, size: int) -> list[str]:
    return [sentence[i : i + size] for i in range(0, len(sentence), size)]


def chunk_pages(
    pages: list[Page],
    source_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Pack whole sentences into chunks of ~chunk_size characters, carrying a
    tail of sentences (up to chunk_overlap chars) into the next chunk."""
    chunks: list[Chunk] = []
    counter = 0
    for page in pages:
        if not page.text:
            continue
        sentences: list[str] = []
        for sentence in _split_sentences(page.text):
            if len(sentence) > chunk_size:
                sentences.extend(_hard_split(sentence, chunk_size))
            else:
                sentences.append(sentence)

        buffer: list[str] = []
        for sentence in sentences:
            candidate = " ".join(buffer + [sentence])
            if buffer and len(candidate) > chunk_size:
                text = " ".join(buffer)
                counter += 1
                chunks.append(Chunk(f"chunk_{counter:04d}", page.page_number, source_name, text))
                tail: list[str] = []
                length = 0
                for previous in reversed(buffer):
                    if length + len(previous) > chunk_overlap:
                        break
                    tail.insert(0, previous)
                    length += len(previous) + 1
                buffer = tail
            buffer.append(sentence)
        if buffer:
            counter += 1
            chunks.append(Chunk(f"chunk_{counter:04d}", page.page_number, source_name, " ".join(buffer)))
    return chunks
