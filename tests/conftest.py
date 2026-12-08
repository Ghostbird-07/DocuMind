"""Shared pytest fixtures.

Tests never download the real Sentence-Transformers model or call Groq:
  * HashingEmbeddings - deterministic bag-of-words vectors. Texts that share
    words get similar vectors, which is enough to test retrieval logic.
  * FakeGenerator     - returns a scripted answer and records its inputs.
That keeps the suite fast (< a few seconds), offline and deterministic.
"""

import hashlib
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.generation import GroundingValidator
from app.ingestion import Chunker
from app.main import create_app
from app.rag import RAGService

STOPWORDS = {"the", "a", "an", "is", "are", "of", "to", "in", "and", "for", "what", "it", "on", "by"}


class HashingEmbeddings(Embeddings):
    dim = 512

    def _embed(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype="float32")
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            if word in STOPWORDS:
                continue
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim
            vec[bucket] += 1.0
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeGenerator:
    name = "fake"

    def __init__(self, answer: str | None = None):
        self.answer = answer
        self.calls: list[tuple[str, list[str]]] = []

    def generate(self, question: str, passages: list[str]) -> str:
        self.calls.append((question, passages))
        # Default: answer by quoting the first passage - perfectly grounded.
        return self.answer if self.answer is not None else passages[0]


SOLAR_DOC = (
    "Solar panels convert sunlight into electricity using photovoltaic cells. "
    "A typical residential solar panel produces between 250 and 400 watts.\n\n"
    "Solar inverters convert the direct current from the panels into alternating current "
    "that household appliances can use."
)

COFFEE_DOC = (
    "Coffee beans are roasted at temperatures between 180 and 240 degrees Celsius. "
    "Light roasts keep more acidity while dark roasts taste more bitter.\n\n"
    "Espresso is brewed by forcing hot water through finely ground coffee under pressure."
)


@pytest.fixture
def embeddings() -> HashingEmbeddings:
    return HashingEmbeddings()


@pytest.fixture
def generator() -> FakeGenerator:
    return FakeGenerator()


@pytest.fixture
def service(embeddings, generator) -> RAGService:
    return RAGService(
        embeddings=embeddings,
        generator=generator,
        chunker=Chunker(chunk_size=200, chunk_overlap=20),
        validator=GroundingValidator(embeddings, support_threshold=0.5, min_grounding_score=0.6),
        top_k=3,
        min_relevance=0.2,
        index_dir=None,
    )


@pytest.fixture
def client(service):
    settings = Settings(llm_provider="extractive", max_upload_mb=1)
    with TestClient(create_app(service=service, settings=settings)) as c:
        yield c
