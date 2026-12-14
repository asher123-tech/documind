"""Centralized configuration loaded from environment variables (.env).

Keeping all configurable parameters (model names, chunk sizes, paths) in one
typed Settings object makes experiments reproducible and avoids hardcoding
secrets or magic constants across modules.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"

    # Embedding & Reranker models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Storage paths
    data_dir: Path = Path("./data")
    chroma_dir: Path = Path("./chroma_db")
    chroma_collection: str = "documind_chunks"
    bm25_index_path: Path = Path("./chroma_db/bm25_index.pkl")

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 150

    # Retrieval & generation
    top_k: int = 5
    min_confidence_score: float = 0.25

    # Frontend -> Backend URL
    api_url: str = "http://localhost:8000"


settings = Settings()
