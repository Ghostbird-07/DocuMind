"""A small, explicit FAISS vector store.

How it works
------------
* Every chunk gets an integer id. FAISS stores   id -> vector   and we keep
  id -> chunk (text + metadata) in a Python dict next to it.
* Vectors are L2-normalised (length 1). For unit vectors the inner product
  equals the cosine similarity, so `IndexFlatIP` ("flat inner-product index")
  returns cosine scores in [-1, 1] where 1 = same meaning.
* `IndexFlatIP` is an EXACT search: it compares the query with every vector.
  With SIMD that is still ~1-2 ms for tens of thousands of 384-dim vectors,
  which is why retrieval stays sub-second at 1000+ documents. At millions of
  vectors you would switch to an approximate index (IVF / HNSW) - same API.
* `IndexIDMap2` lets us attach our own ids and later `remove_ids`, which is how
  a single document can be deleted from the index.
* `save()` / `load()` persist the index to disk so a restart (or a new Docker
  container with a mounted volume) does not need to re-embed everything.
"""

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"


@dataclass
class SearchResult:
    chunk: Document
    score: float


class FaissVectorStore:
    def __init__(self, embeddings: Embeddings):
        self._embeddings = embeddings
        self._index: faiss.IndexIDMap2 | None = None  # created lazily once we know the dimension
        self._chunks: dict[int, Document] = {}
        self._next_id = 0
        # FastAPI runs sync endpoints in a thread pool, so concurrent uploads are
        # possible. A lock keeps index + dict consistent.
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _to_matrix(vectors: list[list[float]]) -> np.ndarray:
        matrix = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(matrix)  # in-place; makes inner product == cosine
        return matrix

    def _ensure_index(self, dim: int) -> faiss.IndexIDMap2:
        if self._index is None:
            self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        return self._index

    # -------------------------------------------------------------- write ops
    def add(self, chunks: list[Document]) -> list[int]:
        if not chunks:
            return []
        matrix = self._to_matrix(self._embeddings.embed_documents([c.page_content for c in chunks]))
        with self._lock:
            index = self._ensure_index(matrix.shape[1])
            ids = np.arange(self._next_id, self._next_id + len(chunks), dtype="int64")
            index.add_with_ids(matrix, ids)
            for i, chunk in zip(ids.tolist(), chunks, strict=True):
                self._chunks[i] = chunk
            self._next_id += len(chunks)
        return ids.tolist()

    def delete_document(self, document_id: str) -> int:
        with self._lock:
            ids = [i for i, c in self._chunks.items() if c.metadata["document_id"] == document_id]
            if ids and self._index is not None:
                self._index.remove_ids(np.asarray(ids, dtype="int64"))
            for i in ids:
                del self._chunks[i]
            return len(ids)

    # --------------------------------------------------------------- read ops
    def search(self, query: str, k: int = 4, document_ids: list[str] | None = None) -> list[SearchResult]:
        with self._lock:
            if self._index is None or self._index.ntotal == 0:
                return []
            query_vec = self._to_matrix([self._embeddings.embed_query(query)])
            # With a document filter we search everything and filter afterwards;
            # for an exact flat index that costs the same as a normal search.
            fetch_k = self._index.ntotal if document_ids else min(k, self._index.ntotal)
            scores, ids = self._index.search(query_vec, fetch_k)

            wanted = set(document_ids) if document_ids else None
            results: list[SearchResult] = []
            for score, idx in zip(scores[0], ids[0], strict=True):
                if idx == -1:  # FAISS pads with -1 when fewer than k results exist
                    continue
                chunk = self._chunks[int(idx)]
                if wanted is not None and chunk.metadata["document_id"] not in wanted:
                    continue
                results.append(SearchResult(chunk=chunk, score=float(score)))
                if len(results) == k:
                    break
            return results

    def documents(self) -> dict[str, dict]:
        """Summary per document: filename, chunk count, character count."""
        summary: dict[str, dict] = {}
        with self._lock:
            for chunk in self._chunks.values():
                meta = chunk.metadata
                entry = summary.setdefault(
                    meta["document_id"],
                    {"filename": meta["filename"], "num_chunks": 0, "num_characters": 0},
                )
                entry["num_chunks"] += 1
                entry["num_characters"] += len(chunk.page_content)
        return summary

    def __len__(self) -> int:
        return len(self._chunks)

    # ------------------------------------------------------------ persistence
    def save(self, directory: Path) -> None:
        with self._lock:
            if self._index is None:
                return
            directory.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._index, str(directory / INDEX_FILE))
            payload = {
                "next_id": self._next_id,
                "chunks": {
                    str(i): {"text": c.page_content, "metadata": c.metadata} for i, c in self._chunks.items()
                },
            }
            (directory / CHUNKS_FILE).write_text(json.dumps(payload), encoding="utf-8")

    def load(self, directory: Path) -> bool:
        index_path, chunks_path = directory / INDEX_FILE, directory / CHUNKS_FILE
        if not (index_path.exists() and chunks_path.exists()):
            return False
        payload = json.loads(chunks_path.read_text(encoding="utf-8"))
        with self._lock:
            self._index = faiss.read_index(str(index_path))
            self._next_id = payload["next_id"]
            self._chunks = {
                int(i): Document(page_content=c["text"], metadata=c["metadata"])
                for i, c in payload["chunks"].items()
            }
        return True
