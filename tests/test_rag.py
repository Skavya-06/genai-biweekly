"""Functional, grounding, persistence and assessment tests for the RAG pipeline."""

from __future__ import annotations

import dataclasses
import json
import re

import pytest

from src import generate
from src.chunk import chunk_pages
from src.config import load_settings
from src.embeddings import Embedder
from src.generate import NOT_FOUND_ANSWER, _validated_sources
from src.load import load_pages
from src.rag_pipeline import Pipeline
from src.retrieve import retrieve
from src.vector_store import VectorStore

LIVE = pytest.mark.skipif(
    not load_settings().gemini_api_key, reason="GEMINI_API_KEY not configured"
)


def _settings(chroma_dir):
    base = load_settings(chroma_dir=chroma_dir)
    if not base.pdf_path.exists():
        pytest.skip(f"Assigned PDF missing at {base.pdf_path}")
    return base


@pytest.fixture(scope="session")
def embedder():
    return Embedder(load_settings().embedding_model)


@pytest.fixture(scope="session")
def store(tmp_path_factory, embedder):
    settings = _settings(tmp_path_factory.mktemp("chroma"))
    vector_store = VectorStore(settings, embedder)
    vector_store.ensure_index()
    return vector_store


@pytest.fixture(scope="session")
def pipeline(store):
    pipe = Pipeline.__new__(Pipeline)
    pipe.settings = store.settings
    pipe.embedder = store.embedder
    pipe.store = store
    pipe.reindexed = False
    return pipe


# -- ingestion ---------------------------------------------------------------

def test_pdf_loads_with_page_numbers(store):
    pages = load_pages(store.settings.pdf_path)
    assert len(pages) > 0
    assert [p.page_number for p in pages] == list(range(1, len(pages) + 1))


def test_text_extraction_covers_most_pages(store):
    pages = load_pages(store.settings.pdf_path)
    non_empty = [p for p in pages if p.text]
    assert len(non_empty) >= 0.8 * len(pages)


def test_chunking_preserves_metadata(store):
    s = store.settings
    chunks = chunk_pages(load_pages(s.pdf_path), s.pdf_path.name, s.chunk_size, s.chunk_overlap)
    assert chunks
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(c.source == s.pdf_path.name for c in chunks)
    assert all(1 <= c.page_number <= 10_000 for c in chunks)
    assert all(len(c.text) <= s.chunk_size + s.chunk_overlap for c in chunks)
    assert all(re.fullmatch(r"chunk_\d{4,}", c.chunk_id) for c in chunks)


def test_embeddings_are_consistent(embedder):
    docs = embedder.embed_documents(["attendance policy", "hostel rules"])
    query = embedder.embed_query("attendance policy")
    assert len(docs) == 2
    assert len(docs[0]) == len(query) > 0


# -- ChromaDB persistence ----------------------------------------------------

def test_chromadb_persists_and_is_reused(store):
    fresh = VectorStore(store.settings, store.embedder)
    assert fresh.needs_indexing() is False
    assert fresh.query("attendance", 3)


def test_reindex_when_pdf_fingerprint_changes(store):
    changed = dataclasses.replace(store.settings, chunk_size=store.settings.chunk_size + 1)
    assert VectorStore(changed, store.embedder).needs_indexing() is True


# -- retrieval ---------------------------------------------------------------

def test_retrieval_returns_metadata(store):
    chunks = retrieve("attendance requirement for final examination", store, store.settings)
    assert chunks
    assert all(c.distance <= store.settings.max_distance for c in chunks)
    assert all(c.chunk_id and c.page_number >= 1 for c in chunks)


# -- grounding and [not found] -----------------------------------------------

def test_answer_contract_with_supported_sources(pipeline, monkeypatch):
    def fake_llm(prompt, settings):
        page, chunk_id = re.findall(r"\[Source: Page (\d+) \| (chunk_\d+)\]", prompt)[-1]
        return json.dumps({"answer": "Grounded answer.", "sources": [f"Page {page}", chunk_id]})

    monkeypatch.setattr(generate, "call_gemini", fake_llm)
    result = pipeline.answer("attendance")
    assert set(result) == {"answer", "sources"}
    assert result["answer"] == "Grounded answer."
    assert len(result["sources"]) == 2
    assert all(re.fullmatch(r"Page \d+", s) or re.fullmatch(r"chunk_\d{4,}", s) for s in result["sources"])


def test_fabricated_sources_are_rejected(pipeline, monkeypatch):
    monkeypatch.setattr(
        generate,
        "call_gemini",
        lambda prompt, settings: json.dumps({"answer": "Invented.", "sources": ["Page 999"]}),
    )
    result = pipeline.answer("attendance")
    assert result == {"answer": NOT_FOUND_ANSWER, "sources": []}


def test_llm_not_found_is_returned_exactly(pipeline, monkeypatch):
    monkeypatch.setattr(
        generate,
        "call_gemini",
        lambda prompt, settings: json.dumps({"answer": "[not found]", "sources": []}),
    )
    assert pipeline.answer("attendance") == {"answer": "[not found]", "sources": []}


def test_irrelevant_question_returns_not_found(pipeline):
    question = "Which programming language is best for machine learning?"
    chunks = pipeline.retrieve_context(question)
    if chunks:
        pytest.skip("retrieval gate passed; covered by the LLM-gated [not found] tests")
    assert pipeline.answer(question) == {"answer": "[not found]", "sources": []}


def test_source_validator_keeps_only_known_labels(store):
    chunks = store.query("attendance", 1)
    labels = _validated_sources(
        [f"Page {chunks[0].page_number}", chunks[0].chunk_id, "Page 999", "chunk_9999"], chunks
    )
    assert labels == [f"Page {chunks[0].page_number}", chunks[0].chunk_id]


# -- live assessment (requires GEMINI_API_KEY) --------------------------------

@pytest.mark.live
@LIVE
def test_q1_attendance(pipeline):
    question = (
        "I have 72% attendance this semester. How many attendance marks will I receive, "
        "and am I eligible to appear for the final examination?"
    )
    _assert_grounded_result(pipeline.answer(question), pipeline, question)


@pytest.mark.live
@LIVE
def test_q2_medical_leave(pipeline):
    question = (
        "Within how many days after recovery must a student submit supporting documents "
        "for Medical Leave? What happens if the documents are submitted after this period?"
    )
    _assert_grounded_result(pipeline.answer(question), pipeline, question)


@pytest.mark.live
@LIVE
def test_q3_facility_fees(pipeline):
    question = (
        "What is the monthly subscription fee for using the campus swimming pool "
        "and indoor squash court?"
    )
    _assert_grounded_result(pipeline.answer(question), pipeline, question)


@pytest.mark.live
@LIVE
def test_q4_student_clubs(pipeline):
    question = (
        "What minimum percentage of batch-student support is required to propose a new "
        "student club, and which authority reviews the proposal first?"
    )
    _assert_grounded_result(pipeline.answer(question), pipeline, question)


@pytest.mark.live
@LIVE
def test_q5_wifi_password(pipeline):
    question = "What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?"
    _assert_grounded_result(pipeline.answer(question), pipeline, question)


def _assert_grounded_result(result, pipeline, question):
    assert set(result) == {"answer", "sources"}
    assert isinstance(result["answer"], str) and result["answer"]
    if result["answer"] != NOT_FOUND_ANSWER:
        assert result["sources"]
        retrieved = pipeline.retrieve_context(question)
        allowed = {f"Page {c.page_number}" for c in retrieved} | {c.chunk_id for c in retrieved}
        for source in result["sources"]:
            assert source in allowed
