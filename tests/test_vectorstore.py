from langchain_core.documents import Document

from app.vectorstore import FaissVectorStore


def make_chunk(text: str, doc_id: str, idx: int = 0) -> Document:
    return Document(
        page_content=text, metadata={"document_id": doc_id, "filename": f"{doc_id}.txt", "chunk_index": idx}
    )


CHUNKS = [
    make_chunk("Photovoltaic solar panels generate electricity from sunlight", "solar", 0),
    make_chunk("Espresso coffee is brewed under high pressure", "coffee", 0),
    make_chunk("Mount Everest is the highest mountain on Earth", "geo", 0),
]


def test_search_on_empty_store_returns_nothing(embeddings):
    assert FaissVectorStore(embeddings).search("anything") == []


def test_most_relevant_chunk_ranks_first(embeddings):
    store = FaissVectorStore(embeddings)
    store.add(CHUNKS)
    results = store.search("how do solar panels make electricity", k=3)

    assert results[0].chunk.metadata["document_id"] == "solar"
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)  # ordered by similarity
    assert -1.0 <= scores[-1] <= scores[0] <= 1.0001  # cosine range


def test_k_larger_than_index_is_safe(embeddings):
    store = FaissVectorStore(embeddings)
    store.add(CHUNKS[:2])
    assert len(store.search("coffee", k=10)) == 2


def test_document_filter(embeddings):
    store = FaissVectorStore(embeddings)
    store.add(CHUNKS)
    results = store.search("solar electricity", k=3, document_ids=["coffee"])
    assert [r.chunk.metadata["document_id"] for r in results] == ["coffee"]


def test_delete_document(embeddings):
    store = FaissVectorStore(embeddings)
    store.add(CHUNKS)
    assert store.delete_document("solar") == 1
    assert len(store) == 2
    assert all(r.chunk.metadata["document_id"] != "solar" for r in store.search("solar", k=3))
    assert store.delete_document("missing") == 0


def test_save_and_load_roundtrip(embeddings, tmp_path):
    store = FaissVectorStore(embeddings)
    store.add(CHUNKS)
    store.save(tmp_path)

    restored = FaissVectorStore(embeddings)
    assert restored.load(tmp_path) is True
    assert len(restored) == 3
    assert restored.search("Everest mountain", k=1)[0].chunk.metadata["document_id"] == "geo"
    # ids keep increasing after a reload, so new chunks never overwrite old ones
    restored.add([make_chunk("Green tea contains antioxidants", "tea")])
    assert len(restored) == 4


def test_load_from_missing_directory(embeddings, tmp_path):
    assert FaissVectorStore(embeddings).load(tmp_path / "nope") is False
