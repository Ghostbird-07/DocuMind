import pytest

from app.errors import DocumentNotFoundError, IndexEmptyError
from app.rag import keyword_overlap
from tests.conftest import COFFEE_DOC, SOLAR_DOC

# ------------------------------------------------------------- RAGService


class TestRAGService:
    def test_query_before_ingest_raises(self, service):
        with pytest.raises(IndexEmptyError):
            service.query("anything?")

    def test_ingest_is_idempotent(self, service):
        first = service.ingest("solar.txt", SOLAR_DOC.encode())
        chunks = len(service.store)
        second = service.ingest("copy.txt", SOLAR_DOC.encode())
        assert first.document_id == second.document_id
        assert len(service.store) == chunks  # no duplicate chunks

    def test_answers_from_the_right_document(self, service, generator):
        service.ingest("solar.txt", SOLAR_DOC.encode())
        service.ingest("coffee.txt", COFFEE_DOC.encode())

        result = service.query("How do solar panels convert sunlight into electricity?")

        assert result.status == "answered"
        assert result.sources[0].filename == "solar.txt"
        assert result.grounding.is_grounded
        assert {"retrieval_ms", "generation_ms", "validation_ms", "total_ms"} <= set(result.latency_ms)
        # the generator receives the top-k passages, best match first
        assert "photovoltaic" in generator.calls[0][1][0]

    def test_irrelevant_question_never_reaches_the_llm(self, service, generator):
        service.ingest("solar.txt", SOLAR_DOC.encode())
        result = service.query("Who won the football world cup?")
        assert result.status == "no_relevant_context"
        assert generator.calls == []  # relevance gate stopped it

    def test_hallucinated_answer_is_not_served(self, service, generator):
        service.ingest("solar.txt", SOLAR_DOC.encode())
        generator.answer = "Solar panels were invented by Thomas Edison in 1920 on the moon."
        result = service.query("Who invented solar panels electricity?")
        assert result.status == "ungrounded"
        assert "Edison" not in result.answer
        assert result.grounding.unsupported_sentences

    def test_delete_unknown_document(self, service):
        with pytest.raises(DocumentNotFoundError):
            service.delete_document("does-not-exist")

    def test_exact_keyword_rescues_a_low_score(self, service, generator):
        # Regression: "What is the CGPA?" scored 0.14 against the resume chunk with "CGPA: 7.91".
        service.ingest("solar.txt", SOLAR_DOC.encode())
        service.min_relevance = 0.99  # make the score gate fail for everything
        service.query("What do photovoltaic cells do?")
        assert len(generator.calls) == 1  # "photovoltaic" occurs in the source -> in scope
        result = service.query("Who won the football world cup?")
        assert result.status == "no_relevant_context" and len(generator.calls) == 1  # still blocked

    def test_unknown_document_ids_are_an_error_not_a_silent_refusal(self, service):
        # Regression: Swagger pre-fills "document_ids": ["string"] -> nothing searched -> "I don't know".
        service.ingest("solar.txt", SOLAR_DOC.encode())
        with pytest.raises(DocumentNotFoundError) as exc:
            service.query("What do solar panels do?", document_ids=["string"])
        assert exc.value.details == {"unknown_document_ids": ["string"]}


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is the CGPA?", {"cgpa"}),  # acronym found
        ("What is the capital of France?", set()),  # nothing in common
        ("What is it?", set()),  # stopwords only
        ("Who won in 2022?", set()),  # bare numbers are ignored
    ],
)
def test_keyword_overlap(question, expected):
    assert (
        keyword_overlap(question, ["CGPA: 7.91 (2022 - 2027). What is it? It is the grade average."])
        == expected
    )

    def test_index_persists_across_restarts(self, embeddings, generator, tmp_path):
        from app.generation import GroundingValidator
        from app.ingestion import Chunker
        from app.rag import RAGService

        def make():
            return RAGService(
                embeddings, generator, Chunker(200, 20), GroundingValidator(embeddings), index_dir=tmp_path
            )

        make().ingest("solar.txt", SOLAR_DOC.encode())
        assert [d.filename for d in make().list_documents()] == ["solar.txt"]


# ---------------------------------------------------------------- HTTP API


def upload(client, name: str, content: str | bytes):
    data = content.encode() if isinstance(content, str) else content
    return client.post("/documents", files=[("files", (name, data, "text/plain"))])


class TestAPI:
    def test_health(self, client):
        body = client.get("/health").json()
        assert body["status"] == "ok" and body["chunks_indexed"] == 0

    def test_home_page_is_served(self, client):
        resp = client.get("/")
        assert resp.status_code == 200 and "text/html" in resp.headers["content-type"]
        assert "DocuMind" in resp.text and "/query" in resp.text

    def test_json_responses_declare_utf8(self, client):
        # Without an explicit charset, Windows PowerShell 5.1 decodes as ISO-8859-1 (mojibake).
        assert client.get("/health").headers["content-type"] == "application/json; charset=utf-8"
        error = client.post("/query", json={})
        assert error.headers["content-type"] == "application/json; charset=utf-8"

    def test_swagger_ui_shows_a_file_picker_for_uploads(self, client):
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        files = schemas["Body_upload_documents_documents_post"]["properties"]["files"]
        assert files["items"]["format"] == "binary"  # what Swagger UI needs to draw "Choose File"

    def test_openapi_docs_are_generated(self, client):
        paths = client.get("/openapi.json").json()["paths"]
        assert {"/documents", "/query", "/health", "/documents/{document_id}"} <= set(paths)

    def test_upload_list_query_delete_flow(self, client):
        resp = upload(client, "solar.txt", SOLAR_DOC)
        assert resp.status_code == 201
        doc_id = resp.json()["documents"][0]["document_id"]

        assert client.get("/documents").json()["documents"][0]["filename"] == "solar.txt"

        answer = client.post("/query", json={"question": "What do solar inverters convert?"})
        assert answer.status_code == 200
        assert answer.json()["status"] == "answered"
        assert answer.json()["sources"][0]["document_id"] == doc_id

        assert client.delete(f"/documents/{doc_id}").status_code == 204
        assert client.get("/documents").json()["documents"] == []

    def test_unsupported_file_type_returns_structured_415(self, client):
        resp = upload(client, "photo.png", b"\x89PNG")
        assert resp.status_code == 415
        assert resp.json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"

    def test_file_too_large_returns_413(self, client):
        resp = upload(client, "big.txt", b"a" * (1024 * 1024 + 10))  # limit is 1 MB in the fixture
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "FILE_TOO_LARGE"

    @pytest.mark.parametrize(
        "payload, bad_field",
        [
            ({"question": "hi"}, "body.question"),  # too short
            ({"question": "valid question", "top_k": 0}, "body.top_k"),  # out of range
            ({}, "body.question"),  # missing
        ],
    )
    def test_schema_validation_errors(self, client, payload, bad_field):
        resp = client.post("/query", json=payload)
        assert resp.status_code == 422
        error = resp.json()["error"]
        assert error["code"] == "VALIDATION_ERROR"
        assert error["details"]["errors"][0]["field"] == bad_field

    def test_query_with_empty_index_returns_409(self, client):
        resp = client.post("/query", json={"question": "What is this?"})
        assert resp.status_code == 409
        assert resp.json()["error"]["code"] == "INDEX_EMPTY"

    def test_delete_missing_document_returns_404(self, client):
        assert client.delete("/documents/nope").json()["error"]["code"] == "DOCUMENT_NOT_FOUND"

    def test_query_with_unknown_document_id_returns_404(self, client):
        upload(client, "solar.txt", SOLAR_DOC)
        resp = client.post("/query", json={"question": "What is solar power?", "document_ids": ["string"]})
        assert resp.status_code == 404
        assert resp.json()["error"]["details"] == {"unknown_document_ids": ["string"]}

    def test_baseline_requires_an_llm(self, client):
        upload(client, "solar.txt", SOLAR_DOC)
        resp = client.post("/query/baseline", json={"question": "What is solar power?"})
        assert resp.status_code == 503
