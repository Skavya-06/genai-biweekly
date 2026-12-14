"""Central configuration loaded from environment variables (.env supported)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value if value else default


@dataclass(frozen=True)
class Settings:
    pdf_path: Path
    chroma_dir: Path
    collection_name: str
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    top_k: int
    max_distance: float
    gemini_api_key: str
    gemini_model: str


def load_settings(pdf_path: Path | None = None, chroma_dir: Path | None = None) -> Settings:
    settings = Settings(
        pdf_path=Path(pdf_path or _env("PDF_PATH", str(PROJECT_ROOT / "data" / "mirai_academic_and_hostel_handbook_50p.pdf"))),
        chroma_dir=Path(chroma_dir or _env("CHROMA_DIR", str(PROJECT_ROOT / "chroma_db"))),
        collection_name=_env("COLLECTION_NAME", "handbook"),
        chunk_size=int(_env("CHUNK_SIZE", "900")),
        chunk_overlap=int(_env("CHUNK_OVERLAP", "250")),
        embedding_model=_env("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        top_k=int(_env("TOP_K", "5")),
        max_distance=float(_env("MAX_DISTANCE", "0.75")),
        gemini_api_key=_env("GEMINI_API_KEY", ""),
        gemini_model=_env("GEMINI_MODEL", "gemini-3.5-flash"),
    )
    if settings.chunk_overlap >= settings.chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    return settings
