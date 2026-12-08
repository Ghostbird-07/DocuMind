import pytest
from langchain_core.documents import Document

from app.errors import EmptyDocumentError, UnsupportedFileTypeError
from app.ingestion import Chunker, load_document


class TestLoaders:
    def test_loads_txt_with_metadata(self):
        doc = load_document("notes.txt", b"Hello   world.\n\n\n\nSecond line.", "doc1")
        assert doc.page_content == "Hello world.\n\nSecond line."  # whitespace normalised
        assert doc.metadata == {"document_id": "doc1", "filename": "notes.txt"}

    def test_extension_is_case_insensitive(self):
        assert load_document("README.MD", b"# Title", "d").page_content == "# Title"

    def test_non_utf8_text_does_not_crash(self):
        assert "caf" in load_document("x.txt", "café".encode("latin-1"), "d").page_content

    def test_rejects_unsupported_type(self):
        with pytest.raises(UnsupportedFileTypeError) as exc:
            load_document("image.png", b"\x89PNG", "d")
        assert ".pdf" in exc.value.details["supported"]

    def test_rejects_empty_document(self):
        with pytest.raises(EmptyDocumentError):
            load_document("blank.txt", b"   \n\n  ", "d")


class TestChunker:
    def test_chunks_respect_size_and_carry_metadata(self):
        text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(100))
        doc = Document(page_content=text, metadata={"document_id": "d", "filename": "f.txt"})
        chunks = Chunker(chunk_size=200, chunk_overlap=40).split(doc)

        assert len(chunks) > 1
        assert all(len(c.page_content) <= 200 for c in chunks)
        assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))
        assert all(c.metadata["document_id"] == "d" for c in chunks)

    def test_consecutive_chunks_overlap(self):
        text = " ".join(f"word{i}" for i in range(300))
        chunks = Chunker(chunk_size=100, chunk_overlap=30).split(
            Document(page_content=text, metadata={"document_id": "d", "filename": "f"})
        )
        # The last word of chunk N reappears at the start of chunk N+1.
        assert chunks[0].page_content.split()[-1] in chunks[1].page_content

    def test_short_document_is_single_chunk(self):
        doc = Document(page_content="Tiny.", metadata={"document_id": "d", "filename": "f"})
        assert len(Chunker(200, 20).split(doc)) == 1

    def test_invalid_overlap_rejected(self):
        with pytest.raises(ValueError):
            Chunker(chunk_size=100, chunk_overlap=100)
