"""Central configuration.

Every tunable value lives here instead of being hard-coded across the codebase.
`pydantic-settings` reads each field from (in priority order):
  1. real environment variables   e.g.  CHUNK_SIZE=800
  2. a `.env` file in the working directory
  3. the default written below

This is the "12-factor app" idea: the same code/Docker image runs anywhere,
only the environment changes (dev laptop vs. CI vs. a cloud server).
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Service ---
    app_name: str = "DocuMind"
    log_level: str = "INFO"

    # --- Storage: where the FAISS index is persisted between restarts ---
    # None = keep the index in memory only (used by the evaluation script).
    index_dir: Path | None = Path("storage/index")
    max_upload_mb: int = 20

    # --- Chunking ---
    # ~800 characters ≈ 150-200 tokens: small enough to be specific, big enough
    # to keep a full thought. Overlap stops a sentence being cut in half at a boundary.
    chunk_size: int = Field(800, ge=100, le=4000)
    chunk_overlap: int = Field(120, ge=0, le=1000)

    # --- Embeddings ---
    # all-MiniLM-L6-v2: 384-dim vectors, ~90 MB, fast on CPU. A standard RAG baseline.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Retrieval ---
    top_k: int = Field(4, ge=1, le=20)
    # Chunks with cosine similarity below this are treated as irrelevant.
    # If *no* chunk passes, we refuse to answer instead of letting the LLM guess.
    # Gate only clearly off-topic questions; the LLM + validator handle "on-topic but not covered".
    # Measured: off-topic questions score <= 0.11, questions about the documents >= 0.22 (docs/07).
    min_relevance: float = Field(0.15, ge=0.0, le=1.0)

    # --- Generation ---
    # "groq" uses the Groq API; "extractive" needs no API key (returns the best
    # matching source sentences) - handy for offline demos and tests.
    llm_provider: str = "groq"
    groq_api_key: str | None = None
    groq_model: str = "openai/gpt-oss-120b"  # https://console.groq.com/docs/models
    temperature: float = 0.0  # deterministic, factual answers

    # --- Grounding validation (anti-hallucination) ---
    # An answer sentence counts as "supported" if it is at least this similar
    # to some retrieved passage.
    support_threshold: float = Field(0.55, ge=0.0, le=1.0)
    # If fewer than this fraction of answer sentences are supported, the answer
    # is flagged as ungrounded and is NOT served as-is.
    min_grounding_score: float = Field(0.6, ge=0.0, le=1.0)


@lru_cache
def get_settings() -> Settings:
    """Cached so the .env file is parsed once, not on every request."""
    return Settings()
