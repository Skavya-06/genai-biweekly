"""Few-shot grounded answer generation via Gemini, with source-label validation."""

from __future__ import annotations

import json
import re

from .config import Settings
from .vector_store import RetrievedChunk

NOT_FOUND_ANSWER = "[not found]"

SYSTEM_INSTRUCTION = """You are a university handbook question-answering assistant.
Rules you must always follow:
1. Use ONLY the facts inside the provided context chunks. Ignore all pretrained knowledge.
2. Do not make assumptions and do not invent policies, dates, percentages, fees, or rules.
3. Arithmetic is allowed only when the context explicitly states the rules needed for it.
4. If the context does not contain sufficient evidence to fully answer the question,
   reply with exactly "[not found]" and an empty sources list.
5. If only part of a multi-part question is supported, reply with exactly "[not found]".
6. List the sources that actually support the answer, using the source labels exactly
   as they appear in the context (for example "Page 12" and "chunk_0015").
7. Never reference a page or chunk that was not given to you.
8. Keep the answer concise and relevant. Reply with JSON only."""

FEW_SHOT = """Example 1
Context:
[Source: Page 10 | chunk_0009]
The library operates from 9 AM to 8 PM on weekdays.
Question: What are the library operating hours on weekdays?
Output: {"answer": "The library operates from 9 AM to 8 PM on weekdays.", "sources": ["Page 10"]}

Example 2
Context:
[Source: Page 10 | chunk_0009]
The university library operates from 9 AM to 8 PM.
Question: What is the monthly hostel electricity fee?
Output: {"answer": "[not found]", "sources": []}

Example 3
Context:
[Source: Page 12 | chunk_0014]
Students must maintain the prescribed attendance percentage.
[Source: Page 13 | chunk_0016]
Students below the minimum attendance requirement may not be permitted to appear in the final examination.
Question: What happens if a student does not meet the minimum attendance requirement?
Output: {"answer": "Students below the minimum attendance requirement may not be permitted to appear in the final examination.", "sources": ["Page 12", "Page 13"]}

Example 4
Context:
[Source: Page 20 | chunk_0031]
Medical leave requires supporting medical documents submitted after recovery.
Question: What is the deadline for submitting medical documents, and what happens if they are submitted late?
Output: {"answer": "[not found]", "sources": []}

Example 5
Context:
[Source: Page 30 | chunk_0044]
Students can participate in university clubs and extracurricular activities.
Question: Which programming language is best for machine learning?
Output: {"answer": "[not found]", "sources": []}

(These examples are format demonstrations only; never treat them as handbook facts.)"""


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for chunk in chunks:
        blocks.append(f"[Source: Page {chunk.page_number} | {chunk.chunk_id}]\n{chunk.text}")
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    return (
        f"{FEW_SHOT}\n\n"
        f"CONTEXT (the only allowed source of facts):\n{_format_context(chunks)}\n\n"
        f"Question: {question}\n"
        'Output JSON with exactly two keys: "answer" (string) and "sources" (list of source labels).'
    )


def _retry_delay(exc: Exception) -> float:
    text = str(exc)
    match = re.search(r"retry in ([\d.]+)s", text) or re.search(
        r"retryDelay': '(\d+(?:\.\d+)?)s", text
    )
    return min(float(match.group(1)) + 2, 30.0) if match else 15.0


def call_gemini(prompt: str, settings: Settings) -> str:
    if not settings.gemini_api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to the .env file (see .env.example)."
        )
    import time

    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=settings.gemini_api_key)
    for attempt in range(6):
        try:
            response = client.models.generate_content(
                model=settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            return response.text or ""
        except errors.ClientError as exc:
            # Free-tier keys allow only a few requests per minute; wait out the window.
            if getattr(exc, "code", None) != 429 or attempt == 5:
                raise
            time.sleep(max(_retry_delay(exc), 12.0))
    raise RuntimeError("unreachable")


def _parse_json_reply(raw: str) -> dict | None:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, dict) else None


def _allowed_labels(chunks: list[RetrievedChunk]) -> set[str]:
    labels: set[str] = set()
    for chunk in chunks:
        labels.add(f"Page {chunk.page_number}")
        labels.add(chunk.chunk_id)
    return labels


def _validated_sources(raw_sources: object, chunks: list[RetrievedChunk]) -> list[str]:
    """Keep only labels traceable to a retrieved chunk; preserves model order."""
    if not isinstance(raw_sources, list):
        return []
    allowed = _allowed_labels(chunks)
    validated: list[str] = []
    for raw in raw_sources:
        if not isinstance(raw, str):
            continue
        for label in re.findall(r"chunk_\d+|Page\s+\d+", raw):
            normalized = re.sub(r"\s+", " ", label).replace("page ", "Page ")
            if normalized in allowed and normalized not in validated:
                validated.append(normalized)
    return validated


def generate_answer(
    question: str, chunks: list[RetrievedChunk], settings: Settings
) -> dict:
    raw = call_gemini(build_prompt(question, chunks), settings)
    parsed = _parse_json_reply(raw)
    if parsed is None:
        return {"answer": NOT_FOUND_ANSWER, "sources": []}

    answer = parsed.get("answer")
    answer = answer.strip() if isinstance(answer, str) else ""
    if not answer or answer.lower() == NOT_FOUND_ANSWER:
        return {"answer": NOT_FOUND_ANSWER, "sources": []}

    sources = _validated_sources(parsed.get("sources"), chunks)
    if not sources:
        # An answer with no traceable source is treated as unsupported.
        return {"answer": NOT_FOUND_ANSWER, "sources": []}
    return {"answer": answer, "sources": sources}
