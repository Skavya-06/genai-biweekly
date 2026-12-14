"""Integration layer exposing the required answer(question) -> dict function."""

from __future__ import annotations

from .config import Settings, load_settings
from .embeddings import Embedder
from .generate import NOT_FOUND_ANSWER, generate_answer
from .retrieve import retrieve
from .vector_store import VectorStore


class Pipeline:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.embedder = Embedder(self.settings.embedding_model)
        self.store = VectorStore(self.settings, self.embedder)
        self.reindexed = self.store.ensure_index()

    def retrieve_context(self, question: str):
        return retrieve(question, self.store, self.settings)

    def answer(self, question: str) -> dict:
        """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
        chunks = self.retrieve_context(question)
        if not chunks:
            return {"answer": NOT_FOUND_ANSWER, "sources": []}
        return generate_answer(question, chunks, self.settings)


_pipeline: Pipeline | None = None


def get_pipeline() -> Pipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline()
    return _pipeline


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    return get_pipeline().answer(question)
