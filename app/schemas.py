"""API contract: Pydantic models for every request and response.

Why this matters:
  * FastAPI validates incoming JSON against these models automatically. A request
    with `top_k: -3` or an empty question is rejected with a 422 *before* any of
    our code runs - "schema-based request validation".
  * The same models generate the OpenAPI spec, so /docs is always in sync with
    the code (no hand-written docs that drift).
"""

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, examples=["What is FAISS used for?"])
    top_k: int | None = Field(None, ge=1, le=20, description="Override how many chunks to retrieve")
    document_ids: list[str] | None = Field(
        None, description="Restrict retrieval to these documents (default: all)"
    )


class SourcePassage(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float = Field(..., description="Cosine similarity between question and chunk (0-1)")
    text: str


class GroundingReport(BaseModel):
    score: float = Field(..., description="Fraction of answer sentences supported by the sources")
    is_grounded: bool
    unsupported_sentences: list[str]


class QueryResponse(BaseModel):
    question: str
    answer: str
    status: str = Field(
        ...,
        description="answered | no_relevant_context | ungrounded",
        examples=["answered"],
    )
    sources: list[SourcePassage]
    grounding: GroundingReport | None = None
    latency_ms: dict[str, float]


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    num_chunks: int
    num_characters: int


class IngestResponse(BaseModel):
    documents: list[DocumentInfo]
    total_chunks_in_index: int


class DocumentList(BaseModel):
    documents: list[DocumentInfo]
    total_chunks_in_index: int


class HealthResponse(BaseModel):
    status: str
    version: str
    llm_provider: str
    embedding_model: str
    documents_indexed: int
    chunks_indexed: int


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict = {}


class ErrorResponse(BaseModel):
    error: ErrorDetail
