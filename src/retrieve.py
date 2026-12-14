"""Similarity search with a distance gate: weak matches are treated as no evidence."""

from __future__ import annotations

from .config import Settings
from .vector_store import RetrievedChunk, VectorStore


def retrieve(question: str, store: VectorStore, settings: Settings) -> list[RetrievedChunk]:
    if not question.strip():
        return []
    results = store.query(question, top_k=settings.top_k)
    return [chunk for chunk in results if chunk.distance <= settings.max_distance]
