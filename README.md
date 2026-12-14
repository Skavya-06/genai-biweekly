# University Academic & Hostel Policy Advisor

A Retrieval-Augmented Generation (RAG) question-answering system that answers student queries **only** from the university's academic and hostel handbook PDF (`mirai_academic_and_hostel_handbook_50p.pdf`). If the handbook does not contain the answer, the system returns exactly `[not found]`.

## 1. Project Overview

Students frequently need answers about attendance rules, medical leave, campus facilities, student clubs, hostel rules and campus Wi-Fi. Those answers are buried in a 50-page handbook. This project builds a local RAG pipeline that:

- Ingests the assigned PDF page by page.
- Chunks the text with source metadata (page number, chunk ID, file name).
- Embeds the chunks and stores them in a persistent ChromaDB collection.
- Retrieves the most relevant chunks for a question.
- Generates a grounded answer with a few-shot Gemini prompt and validates every returned source reference.
- Returns `[not found]` when the handbook does not support an answer.

## 2. Problem Statement

A plain LLM would answer handbook questions from pretrained knowledge and hallucinate policies, fees and dates. A keyword search would return pages but not answers. This project solves both problems with strict RAG: retrieval supplies the only facts the model may use, and post-generation validation rejects any answer whose sources cannot be traced back to a retrieved chunk.

## 3. Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.13 |
| PDF processing | `pypdf` |
| Chunking | Custom sentence-aware splitter (`src/chunk.py`) |
| Embedding model | `sentence-transformers` — `all-MiniLM-L6-v2` (local, CPU) |
| Vector database | ChromaDB (persistent local storage) |
| LLM provider | Google Gemini (`google-genai` SDK, default `gemini-3.5-flash`) |
| Config / secrets | `python-dotenv` |
| Testing | `pytest` |

## 4. RAG Architecture

```text
PDF ──► Text Extraction ──► Chunking ──► Embedding Generation ──► ChromaDB (persistent)
                                                                    │
User question ──► Query Embedding ──► Similarity Search (top_k) ────┘
                                            │
                        distance gate (MAX_DISTANCE) ── no evidence ──► [not found]
                                            │
                                   Few-shot grounded prompt
                                            │
                            Gemini answer + source validation
                                            │
                             {"answer": ..., "sources": [...]}
```

Grounding safeguards (defense in depth):

1. **Retrieval gate** — chunks with cosine distance above `MAX_DISTANCE` are discarded; if nothing remains, the LLM is never called and `[not found]` is returned.
2. **Strict system prompt** — context-only rules, explicit ban on pretrained knowledge and assumptions, exact `[not found]` contract.
3. **Few-shot examples** — demonstrate supported answers, multi-chunk answers, and `[not found]` for missing/partial/irrelevant evidence.
4. **Source validation** — every source label returned by the model is matched against the labels of the chunks that were actually retrieved (`Page N`, `chunk_NNNN`). Fabricated page numbers are dropped; an answer whose sources are all invalid is downgraded to `[not found]`.
5. **JSON-only output** — forced `application/json` response mode, then parsed and normalized.

## 5. Project Structure

```text
genai-biweekly/
├── data/
│   └── mirai_academic_and_hostel_handbook_50p.pdf   # assigned corpus (not committed if restricted)
├── chroma_db/                # persistent ChromaDB storage (gitignored, regenerated on first run)
├── outputs/                  # assessment_results.json produced by `--eval` (gitignored)
├── src/
│   ├── config.py             # env-driven Settings (chunking, retrieval, model, paths)
│   ├── load.py               # PDF ingestion; 1-based page numbers; empty-page handling; SHA-256 fingerprint
│   ├── chunk.py              # sentence-aware chunking with chunk ID/page/source metadata
│   ├── embeddings.py         # single embedding model wrapper shared by indexing and queries
│   ├── vector_store.py       # ChromaDB create/add/query, manifest-based re-index detection
│   ├── retrieve.py           # similarity search + distance gate
│   ├── generate.py           # few-shot prompt, Gemini call, JSON parsing, source validation
│   ├── rag_pipeline.py       # integration + required `answer(question) -> dict`
│   └── __init__.py
├── tests/test_rag.py         # ingestion, chunking, embeddings, persistence, grounding, Q1–Q5 tests
├── main.py                   # CLI: interactive / --ask / --eval / --reindex
├── requirements.txt
├── .env.example
├── .env                      # real secrets (gitignored)
├── .gitignore
├── pytest.ini
└── README.md
```

## 6. Installation and Setup

```bash
git clone <this-repository-url>
cd genai-biweekly
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the assigned PDF at `data/mirai_academic_and_hostel_handbook_50p.pdf`.

## 7. Environment Variables

Copy the template and fill in your key:

```bash
cp .env.example .env
```

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — | Google AI Studio key (required for answer generation) |
| `GEMINI_MODEL` | `gemini-3.5-flash` | Generation model |
| `PDF_PATH` | `data/mirai_academic_and_hostel_handbook_50p.pdf` | Corpus location |
| `CHROMA_DIR` | `chroma_db` | Persistent vector store directory |
| `COLLECTION_NAME` | `handbook` | Chroma collection name |
| `CHUNK_SIZE` | `900` | Target chunk size (characters) |
| `CHUNK_OVERLAP` | `250` | Overlap carried between chunks (characters) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | sentence-transformers model |
| `TOP_K` | `5` | Retrieved chunks per question |
| `MAX_DISTANCE` | `0.75` | Cosine-distance gate for evidence |

Secrets live only in `.env` (gitignored). Nothing is hardcoded.

## 8. Running the Application

```bash
# interactive terminal Q&A
python main.py

# single question
python main.py --ask "What is the minimum attendance requirement?"

# run the five assessment questions and save outputs/assessment_results.json
python main.py --eval

# force re-index (e.g., after replacing the PDF)
python main.py --reindex
```

The first run extracts the PDF, embeds the chunks (~10–30 s on CPU) and writes `chroma_db/`. Later runs reload the existing index without re-embedding. Re-indexing triggers automatically when the PDF fingerprint (`SHA-256`) or chunking/embedding configuration changes, via the manifest stored in `chroma_db/manifest.json`.

`--eval` paces its Gemini calls (13 s between questions) to stay under the free-tier limit of 5 requests/minute; the Gemini client also honors 429 retry delays automatically.

Run the tests:

```bash
pytest                 # functional + grounding tests (live Q1-Q5 calls are skipped without a key)
pytest -m live         # additionally runs Q1-Q5 through Gemini (needs a key)
```

## 9. Assessment Questions

- **Q1.** "I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination?"
- **Q2.** "Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period?"
- **Q3.** "What is the monthly subscription fee for using the campus swimming pool and indoor squash court?"
- **Q4.** "What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first?"
- **Q5.** "What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?"

## 10. Generated Outputs

> Actual outputs of `python main.py --eval` against `mirai_academic_and_hostel_handbook_50p.pdf`, generated on 2026-12-14 with `gemini-3.5-flash` and `all-MiniLM-L6-v2`. Raw JSON: `outputs/assessment_results.json`; full console log: `outputs/execution_log.txt`.

**Q1.** "I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination?"

```json
{
  "answer": "With 72% attendance, you will receive 4 marks in the attendance evaluation tier. However, because 72% is below the mandatory 75% eligibility threshold, you are strictly debarred (not eligible) from appearing in the final examination for that subject unless condoned via an approved medical exemption buffer (up to 15%).",
  "sources": ["Page 7"]
}
```

**Q2.** "Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period?"

```json
{
  "answer": "Supporting documents for Medical Leave must be submitted to the Campus Manager within 7 days of recovery (counted from the last day of illness or treatment). If submitted after the 7-day window, requests will not be accepted under any circumstances; the absence will be treated as a regular unauthorized absence and will count against the student's attendance percentage with zero relaxation granted.",
  "sources": ["Page 24"]
}
```

**Q3.** "What is the monthly subscription fee for using the campus swimming pool and indoor squash court?"

```json
{
  "answer": "[not found]",
  "sources": []
}
```

**Q4.** "What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first?"

```json
{
  "answer": "Establishing a new student club requires verifiable support from at least 40% of total batch students. The formal proposal and budget must first be submitted to the designated Faculty Coordinator for initial review and feasibility approval.",
  "sources": ["Page 38"]
}
```

**Q5.** "What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?"

```json
{
  "answer": "[not found]",
  "sources": []
}
```

Retrieval evidence (top chunk per question, cosine distance, gate 0.75): Q1 → `chunk_0020`/`chunk_0019` on Page 7 (0.35); Q2 → `chunk_0068` on Page 24 (0.34); Q3 → no facility-fee chunk exists (nearest: Page 18 late-fee policy at 0.64 — rejected by the grounded prompt); Q4 → `chunk_0109` on Page 38 (0.39); Q5 → no Wi-Fi policy exists in the corpus.

## 11. Expected vs Actual Answers

> Expected answers were derived by reading the handbook PDF directly (page references included). Actual answers are unedited pipeline outputs from Section 10.

| Question | Expected Answer (from PDF) | Actual Generated Answer | Result |
|---|---|---|---|
| Q1 | 4 marks (60–74.99% band, p.7); not eligible for the final exam because 72% < 75% minimum; debarred unless condoned via medical exemption buffer (up to 15%) | 4 marks; strictly debarred, not eligible unless condoned via approved medical exemption buffer (up to 15%) — sources: Page 7 | ✅ Match |
| Q2 | Submit documents to Campus Manager within 7 days of recovery; late submissions not accepted, treated as unauthorized absence counting against attendance with zero relaxation (p.24) | Within 7 days of recovery; after the window requests are not accepted, treated as regular unauthorized absence against attendance, zero relaxation — sources: Page 24 | ✅ Match |
| Q3 | `[not found]` — the handbook contains no swimming pool or squash court subscription fees | `[not found]` with no sources | ✅ Correct refusal |
| Q4 | At least 40% of total batch students; Faculty Coordinator performs the initial review before forwarding to Management (p.38) | At least 40% of total batch students; submitted to the Faculty Coordinator for initial review and feasibility approval — sources: Page 38 | ✅ Match |
| Q5 | `[not found]` — the handbook contains no campus Wi-Fi policy or password | `[not found]` with no sources | ✅ Correct refusal |

## 12. Screenshots

![Execution output of `python main.py --eval`](assets/execution_screenshot.png)

The image is rendered from the captured console log of the actual run (`outputs/execution_log.txt`), produced with `python main.py --eval` in the project virtualenv. Reproduce it with the same command; the answers and sources above come from that run and are also stored in `outputs/assessment_results.json`.
# genai-biweekly
