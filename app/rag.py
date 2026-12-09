"""RAGService - wires the reusable components into the full pipeline.

    INGEST:  bytes -> load_document -> Chunker -> FaissVectorStore.add -> save to disk
    QUERY:   question -> vector search -> relevance gate -> generator -> grounding check

The service receives its components through the constructor ("dependency
injection"). Production passes the real MiniLM model + Groq; tests pass a fake
embedding + fake generator. Nothing in here knows which one it got.
"""

import hashlib
import logging
import re
import time
from pathlib import Path

from langchain_core.embeddings import Embeddings

from app.errors import DocumentNotFoundError, IndexEmptyError
from app.generation import AnswerGenerator, GroundingValidator
from app.generation.grounding import is_refusal
from app.generation.prompts import REFUSAL
from app.ingestion import Chunker, load_document
from app.schemas import DocumentInfo, GroundingReport, QueryResponse, SourcePassage
from app.vectorstore import FaissVectorStore

logger = logging.getLogger(__name__)

UNGROUNDED_MESSAGE = (
    "I could not produce an answer that is fully supported by your documents. "
    "Please check the source passages below."
)


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)


# Words that say nothing about the topic of a question.
STOPWORDS = frozenset(
    """a about all also an and any are as at be been being by can could did do does done for from get give
    had has have he her his how i if in into is it its list me mine more most much my no not of on or our
    please she should so some tell than that the their them then there these they this those to us use used
    using was we were what when where which who whom whose why will with would you your""".split()
)


def keyword_overlap(question: str, passages: list[str]) -> set[str]:
    """Content words of the question that literally occur in the passages.

    Embeddings are weak on rare tokens - acronyms, names, IDs: "What is the CGPA?"
    scores only 0.14 against the chunk that says "CGPA: 7.91", although that
    chunk is ranked #1. An exact word match is strong evidence the question is
    on-topic (the idea behind keyword/BM25 search). Pure numbers are ignored -
    "2022" in a question about the World Cup says nothing about the topic.
    """
    words = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) >= 3}
    content = {w for w in words if w not in STOPWORDS and not w.isdigit()}
    source_words = set(re.findall(r"[a-z0-9]+", " ".join(passages).lower()))
    return content & source_words


class RAGService:
    def __init__(
        self,
        embeddings: Embeddings,
        generator: AnswerGenerator,
        chunker: Chunker,
        validator: GroundingValidator,
        top_k: int = 4,
        min_relevance: float = 0.15,
        index_dir: Path | None = None,
    ):
        self.store = FaissVectorStore(embeddings)
        self.generator = generator
        self.chunker = chunker
        self.validator = validator
        self.top_k = top_k
        self.min_relevance = min_relevance
        self.index_dir = index_dir
        if index_dir and self.store.load(index_dir):
            logger.info("Loaded index from %s (%d chunks)", index_dir, len(self.store))

    # ------------------------------------------------------------- documents
    def ingest(self, filename: str, data: bytes) -> DocumentInfo:
        # Content hash as id: uploading the same file twice is a no-op (idempotent).
        document_id = hashlib.sha256(data).hexdigest()[:16]
        existing = self.store.documents().get(document_id)
        if existing:
            return DocumentInfo(document_id=document_id, **existing)

        document = load_document(filename, data, document_id)
        chunks = self.chunker.split(document)
        self.store.add(chunks)
        self._persist()
        logger.info("Ingested %s as %s (%d chunks)", filename, document_id, len(chunks))
        return DocumentInfo(
            document_id=document_id,
            filename=filename,
            num_chunks=len(chunks),
            num_characters=len(document.page_content),
        )

    def list_documents(self) -> list[DocumentInfo]:
        return [DocumentInfo(document_id=d, **info) for d, info in self.store.documents().items()]

    def delete_document(self, document_id: str) -> None:
        if self.store.delete_document(document_id) == 0:
            raise DocumentNotFoundError(f"Document '{document_id}' not found")
        self._persist()

    def _persist(self) -> None:
        if self.index_dir:
            self.store.save(self.index_dir)

    # ----------------------------------------------------------------- query
    def query(
        self, question: str, top_k: int | None = None, document_ids: list[str] | None = None
    ) -> QueryResponse:
        if len(self.store) == 0:
            raise IndexEmptyError("No documents have been ingested yet - upload some first")
        if document_ids:
            # A typo'd or stale id would otherwise search nothing and silently answer "I don't know".
            unknown = sorted(set(document_ids) - set(self.store.documents()))
            if unknown:
                raise DocumentNotFoundError(
                    f"Unknown document_ids: {unknown}. List valid ids with GET /documents.",
                    details={"unknown_document_ids": unknown},
                )

        t_total = time.perf_counter()
        latency: dict[str, float] = {}

        # 1) Retrieve
        t = time.perf_counter()
        results = self.store.search(question, k=top_k or self.top_k, document_ids=document_ids)
        latency["retrieval_ms"] = _ms(t)

        sources = [
            SourcePassage(
                document_id=r.chunk.metadata["document_id"],
                filename=r.chunk.metadata["filename"],
                chunk_index=r.chunk.metadata["chunk_index"],
                score=round(r.score, 4),
                text=r.chunk.page_content,
            )
            for r in results
        ]
        # 2) Relevance gate: is the question in scope at all? FAISS returns results
        #    best-first, so we gate on the BEST score. If it passes, the LLM gets
        #    all top-k chunks - a weaker-scoring chunk can still hold the answer
        #    (evaluation found one at 0.299), and the grounding check below
        #    guards against misuse of weak context. If it fails, refuse WITHOUT
        #    calling the LLM.
        #    Rescue: a low score but an exact keyword match (acronyms, names) still
        #    counts as in scope. The gate only saves an LLM call on clearly off-topic
        #    questions; the prompt + validator are what keep answers honest.
        in_scope = bool(sources) and (
            sources[0].score >= self.min_relevance
            or bool(keyword_overlap(question, [s.text for s in sources]))
        )
        relevant = sources if in_scope else []

        if not relevant:
            latency["total_ms"] = _ms(t_total)
            return QueryResponse(
                question=question,
                answer=REFUSAL,
                status="no_relevant_context",
                sources=sources,
                latency_ms=latency,
            )

        # 3) Generate an answer grounded in the relevant passages only.
        passages = [s.text for s in relevant]
        t = time.perf_counter()
        answer = self.generator.generate(question, passages)
        latency["generation_ms"] = _ms(t)

        # 4) Validate the answer against those passages before serving it.
        t = time.perf_counter()
        grounding = self.validator.validate(answer, passages)
        latency["validation_ms"] = _ms(t)
        latency["total_ms"] = _ms(t_total)

        if is_refusal(answer):
            status = "no_relevant_context"
        elif grounding.is_grounded:
            status = "answered"
        else:
            status, answer = "ungrounded", UNGROUNDED_MESSAGE

        return QueryResponse(
            question=question,
            answer=answer,
            status=status,
            sources=relevant,
            grounding=GroundingReport(
                score=grounding.score,
                is_grounded=grounding.is_grounded,
                unsupported_sentences=grounding.unsupported_sentences,
            ),
            latency_ms=latency,
        )
