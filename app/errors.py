"""Structured error handling.

Instead of letting random Python exceptions leak out as HTTP 500s with stack
traces, every expected failure is a subclass of `DocuMindError` with:
  - an HTTP status code
  - a stable machine-readable `code` (clients can branch on it)
  - a human-readable message

All errors leave the API in ONE consistent JSON shape:
    {"error": {"code": "UNSUPPORTED_FILE_TYPE", "message": "...", "details": {...}}}
"""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class UTF8JSONResponse(JSONResponse):
    """JSON response that states its charset explicitly.

    The body is always UTF-8, but a bare `application/json` header makes some
    clients (e.g. Windows PowerShell 5.1's Invoke-RestMethod) fall back to
    ISO-8859-1, turning the LLM's curly apostrophes into mojibake ("donâ€™t").
    """

    media_type = "application/json; charset=utf-8"


logger = logging.getLogger(__name__)


class DocuMindError(Exception):
    status_code: int = 500
    code: str = "INTERNAL_ERROR"

    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class UnsupportedFileTypeError(DocuMindError):
    status_code = 415
    code = "UNSUPPORTED_FILE_TYPE"


class FileTooLargeError(DocuMindError):
    status_code = 413
    code = "FILE_TOO_LARGE"


class EmptyDocumentError(DocuMindError):
    status_code = 422
    code = "EMPTY_DOCUMENT"


class DocumentNotFoundError(DocuMindError):
    status_code = 404
    code = "DOCUMENT_NOT_FOUND"


class IndexEmptyError(DocuMindError):
    status_code = 409
    code = "INDEX_EMPTY"


class LLMUnavailableError(DocuMindError):
    status_code = 503
    code = "LLM_UNAVAILABLE"


def _error_body(code: str, message: str, details: dict | None = None) -> dict:
    return {"error": {"code": code, "message": message, "details": details or {}}}


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(DocuMindError)
    async def _documind_error(_: Request, exc: DocuMindError) -> JSONResponse:
        return UTF8JSONResponse(
            status_code=exc.status_code, content=_error_body(exc.code, exc.message, exc.details)
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        # Pydantic already produced precise field-level errors; reshape them.
        errors = [{"field": ".".join(str(p) for p in e["loc"]), "message": e["msg"]} for e in exc.errors()]
        return UTF8JSONResponse(
            status_code=422,
            content=_error_body("VALIDATION_ERROR", "Request validation failed", {"errors": errors}),
        )

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        # Log the full traceback server-side, but never leak internals to the client.
        logger.exception("Unhandled error: %s", exc)
        return UTF8JSONResponse(
            status_code=500, content=_error_body("INTERNAL_ERROR", "An unexpected error occurred")
        )
