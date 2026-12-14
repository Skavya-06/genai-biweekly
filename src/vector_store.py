"""Persistent ChromaDB storage with fingerprint-based re-indexing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import chromadb

from .chunk import Chunk, chunk_pages
from .config import Settings
from .embeddings import Embedder
from .load import Page, load_pages, pdf_fingerprint

MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    page_number: int
    source: str
    text: str
    distance: float


class VectorStore:
    def __init__(self, settings: Settings, embedder: Embedder) -> None:
        self.settings = settings
        self.embedder = embedder
        settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(settings.chroma_dir))

    # -- manifest handles "has the source data or config changed?" -------------
    @property
    def _manifest_path(self) -> Path:
        return self.settings.chroma_dir / MANIFEST_NAME

    def _expected_manifest(self) -> dict:
        return {
            "pdf_sha256": pdf_fingerprint(self.settings.pdf_path),
            "embedding_model": self.settings.embedding_model,
            "chunk_size": self.settings.chunk_size,
            "chunk_overlap": self.settings.chunk_overlap,
        }

    def _read_manifest(self) -> dict | None:
        if not self._manifest_path.exists():
            return None
        try:
            return json.loads(self._manifest_path.read_text())
        except (json.JSONDecodeError, OSError):
            return None

    def needs_indexing(self) -> bool:
        if not self.settings.pdf_path.exists():
            raise FileNotFoundError(f"Assigned PDF not found at {self.settings.pdf_path}")
        stored = self._read_manifest()
        if stored != self._expected_manifest():
            return True
        try:
            collection = self.client.get_collection(self.settings.collection_name)
        except Exception:
            return True
        return collection.count() == 0

    # -- indexing --------------------------------------------------------------
    def index(self, pages: list[Page] | None = None) -> int:
        pages = pages if pages is not None else load_pages(self.settings.pdf_path)
        chunks: list[Chunk] = chunk_pages(
            pages,
            source_name=self.settings.pdf_path.name,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            raise ValueError("PDF produced no extractable text; cannot build the index.")

        try:
            self.client.delete_collection(self.settings.collection_name)
        except Exception:
            pass
        collection = self.client.create_collection(
            self.settings.collection_name, metadata={"hnsw:space": "cosine"}
        )

        batch = 64
        for start in range(0, len(chunks), batch):
            slice_ = chunks[start : start + batch]
            collection.add(
                ids=[chunk.chunk_id for chunk in slice_],
                documents=[chunk.text for chunk in slice_],
                embeddings=self.embedder.embed_documents([chunk.text for chunk in slice_]),
                metadatas=[
                    {
                        "page_number": chunk.page_number,
                        "chunk_id": chunk.chunk_id,
                        "source": chunk.source,
                    }
                    for chunk in slice_
                ],
            )

        self._manifest_path.write_text(json.dumps(self._expected_manifest(), indent=2))
        return len(chunks)

    def ensure_index(self, force: bool = False) -> bool:
        """Index when missing/stale; returns True if (re)indexing happened."""
        if not force and not self.needs_indexing():
            return False
        self.index()
        return True

    # -- querying --------------------------------------------------------------
    def query(self, question: str, top_k: int) -> list[RetrievedChunk]:
        collection = self.client.get_collection(self.settings.collection_name)
        result = collection.query(
            query_embeddings=[self.embedder.embed_query(question)],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        retrieved = []
        for text, metadata, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            retrieved.append(
                RetrievedChunk(
                    chunk_id=metadata["chunk_id"],
                    page_number=int(metadata["page_number"]),
                    source=metadata["source"],
                    text=text,
                    distance=float(distance),
                )
            )
        return retrieved
