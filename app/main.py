"""FastAPI application - the HTTP layer.

This file only translates HTTP <-> RAGService calls. All the RAG logic lives
in app/rag.py, so it can be reused from a CLI, a notebook or tests.

Run locally:   uvicorn app.main:app --reload
Interactive API docs (OpenAPI / Swagger UI):  http://localhost:8000/docs
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Request, Response, UploadFile, status
from fastapi.responses import HTMLResponse

from app import __version__
from app.config import Settings, get_settings
from app.errors import (
    FileTooLargeError,
    LLMUnavailableError,
    UTF8JSONResponse,
    register_error_handlers,
)
from app.generation.llm import LLMGenerator
from app.schemas import (
    DocumentList,
    ErrorResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)

INDEX_HTML = Path(__file__).parent / "static" / "index.html"
ERROR_RESPONSES = {code: {"model": ErrorResponse} for code in (404, 409, 413, 415, 422, 500, 503)}


def build_service(settings: Settings):
    """Assemble the production pipeline from settings."""
    from app.embeddings import build_embeddings
    from app.generation import GroundingValidator, build_generator
    from app.ingestion import Chunker
    from app.rag import RAGService

    embeddings = build_embeddings(settings.embedding_model)
    return RAGService(
        embeddings=embeddings,
        generator=build_generator(settings, embeddings),
        chunker=Chunker(settings.chunk_size, settings.chunk_overlap),
        validator=GroundingValidator(embeddings, settings.support_threshold, settings.min_grounding_score),
        top_k=settings.top_k,
        min_relevance=settings.min_relevance,
        index_dir=settings.index_dir,
    )


def create_app(service=None, settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load the (heavy) embedding model ONCE at startup, not per request.
        app.state.rag = service or build_service(settings)
        yield

    app = FastAPI(
        title="DocuMind",
        version=__version__,
        description="RAG-based document Q&A: upload documents, ask questions, "
        "get answers grounded in - and validated against - your sources.",
        lifespan=lifespan,
        default_response_class=UTF8JSONResponse,
    )
    register_error_handlers(app)

    def rag(request: Request):
        return request.app.state.rag

    @app.get("/", include_in_schema=False)
    def home() -> HTMLResponse:
        """A minimal web page (plain HTML + JavaScript) that calls the same REST API."""
        return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        svc = rag(request)
        return HealthResponse(
            status="ok",
            version=__version__,
            llm_provider=svc.generator.name,
            embedding_model=settings.embedding_model,
            documents_indexed=len(svc.list_documents()),
            chunks_indexed=len(svc.store),
        )

    @app.post(
        "/documents",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        responses=ERROR_RESPONSES,
        tags=["documents"],
        summary="Upload and index one or more documents (.pdf, .txt, .md)",
    )
    def upload_documents(
        request: Request,
        # OpenAPI 3.1 marks files with `contentMediaType`, but Swagger UI only draws a file picker
        # for the older `format: binary` - without this, /docs shows a useless text box.
        files: list[UploadFile] = File(
            ..., json_schema_extra={"items": {"type": "string", "format": "binary"}}
        ),
    ) -> IngestResponse:
        svc = rag(request)
        max_bytes = settings.max_upload_mb * 1024 * 1024
        infos = []
        for upload in files:
            data = upload.file.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise FileTooLargeError(
                    f"'{upload.filename}' exceeds {settings.max_upload_mb} MB",
                    {"max_upload_mb": settings.max_upload_mb},
                )
            infos.append(svc.ingest(upload.filename or "upload", data))
        return IngestResponse(documents=infos, total_chunks_in_index=len(svc.store))

    @app.get("/documents", response_model=DocumentList, tags=["documents"])
    def list_documents(request: Request) -> DocumentList:
        svc = rag(request)
        return DocumentList(documents=svc.list_documents(), total_chunks_in_index=len(svc.store))

    @app.delete(
        "/documents/{document_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        responses=ERROR_RESPONSES,
        tags=["documents"],
    )
    def delete_document(request: Request, document_id: str) -> Response:
        rag(request).delete_document(document_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @app.post(
        "/query",
        response_model=QueryResponse,
        responses=ERROR_RESPONSES,
        tags=["query"],
        summary="Ask a question; the answer is grounded in and validated against your documents",
    )
    def query(request: Request, body: QueryRequest) -> QueryResponse:
        return rag(request).query(body.question, body.top_k, body.document_ids)

    @app.post(
        "/query/baseline",
        responses=ERROR_RESPONSES,
        tags=["query"],
        summary="Same LLM with NO retrieval - for comparing hallucination against /query",
    )
    def query_baseline(request: Request, body: QueryRequest) -> dict:
        generator = rag(request).generator
        if not isinstance(generator, LLMGenerator):
            raise LLMUnavailableError("The baseline needs an LLM provider (set GROQ_API_KEY)")
        return {"question": body.question, "answer": generator.generate_without_context(body.question)}

    return app


app = create_app()
