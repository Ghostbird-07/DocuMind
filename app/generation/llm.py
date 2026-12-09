"""Answer generators.

Two interchangeable implementations of the same tiny interface:

* `LLMGenerator`        - a LangChain chat model (Groq by default) driven by an
                          LCEL chain:  prompt | llm | StrOutputParser()
* `ExtractiveGenerator` - no LLM at all: returns the source sentences most
                          similar to the question. Needs no API key, so the
                          service, demos and CI all work offline.

The RAG service only depends on `AnswerGenerator`, so tests can inject a fake
generator and production can swap Groq for any other LangChain chat model.
"""

import logging
from typing import Protocol

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.config import Settings
from app.errors import LLMUnavailableError
from app.generation.grounding import normalize_llm_text, passage_sentences
from app.generation.prompts import BASELINE_PROMPT, GROUNDED_PROMPT, REFUSAL, format_context

logger = logging.getLogger(__name__)


class AnswerGenerator(Protocol):
    name: str

    def generate(self, question: str, passages: list[str]) -> str: ...


class LLMGenerator:
    def __init__(self, llm: BaseChatModel, name: str = "llm"):
        self.name = name
        # LCEL ("LangChain Expression Language"): the | operator pipes the
        # formatted prompt into the model and the model's message into a parser.
        self._grounded_chain = GROUNDED_PROMPT | llm | StrOutputParser()
        self._baseline_chain = BASELINE_PROMPT | llm | StrOutputParser()

    def generate(self, question: str, passages: list[str]) -> str:
        return self._invoke(self._grounded_chain, {"question": question, "context": format_context(passages)})

    def generate_without_context(self, question: str) -> str:
        return self._invoke(self._baseline_chain, {"question": question})

    @staticmethod
    def _invoke(chain, inputs: dict) -> str:
        try:
            # Normalise at the boundary: everything downstream (validator, API
            # response, evaluation) sees plain, consistent text.
            return normalize_llm_text(chain.invoke(inputs))
        except Exception as exc:  # network errors, rate limits, bad key, ...
            logger.warning("LLM call failed: %s", exc)
            raise LLMUnavailableError("The language model is unavailable", {"reason": str(exc)}) from exc


class ExtractiveGenerator:
    """Offline fallback: pick the passage sentences closest to the question."""

    name = "extractive"

    def __init__(self, embeddings: Embeddings, max_sentences: int = 3, min_similarity: float = 0.3):
        self._embeddings = embeddings
        self._max_sentences = max_sentences
        self._min_similarity = min_similarity

    def generate(self, question: str, passages: list[str]) -> str:
        candidates: list[tuple[str, int]] = []  # (sentence, passage number)
        for p_num, passage in enumerate(passages, start=1):
            for sentence in passage_sentences(passage):
                if len(sentence.split()) >= 4:  # skip short fragments
                    candidates.append((sentence, p_num))
        if not candidates:
            return REFUSAL

        q = np.asarray(self._embeddings.embed_query(question), dtype="float32")
        s = np.asarray(self._embeddings.embed_documents([c[0] for c in candidates]), dtype="float32")
        sims = (s @ q) / (np.linalg.norm(s, axis=1) * np.linalg.norm(q) + 1e-9)

        best = [i for i in np.argsort(-sims)[: self._max_sentences] if sims[i] >= self._min_similarity]
        if not best:
            return REFUSAL
        # Keep the original reading order of the chosen sentences.
        return " ".join(f"{candidates[i][0]} [{candidates[i][1]}]" for i in sorted(best))


def build_generator(settings: Settings, embeddings: Embeddings) -> AnswerGenerator:
    if settings.llm_provider == "groq":
        if not settings.groq_api_key:
            logger.warning("LLM_PROVIDER=groq but GROQ_API_KEY is not set - using extractive mode")
            return ExtractiveGenerator(embeddings)
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model=settings.groq_model,
            api_key=settings.groq_api_key,
            temperature=settings.temperature,
            max_retries=2,
            timeout=30,
        )
        return LLMGenerator(llm, name=f"groq:{settings.groq_model}")
    if settings.llm_provider == "extractive":
        return ExtractiveGenerator(embeddings)
    raise ValueError(f"Unknown LLM_PROVIDER '{settings.llm_provider}' (use 'groq' or 'extractive')")
