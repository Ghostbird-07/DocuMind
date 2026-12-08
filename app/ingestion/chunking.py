"""Step 2 of ingestion: split a document into overlapping chunks.

We use LangChain's RecursiveCharacterTextSplitter. "Recursive" means it tries
to split on the most meaningful boundary first:
    paragraph ("\\n\\n")  ->  line ("\\n")  ->  sentence (". ")  ->  word (" ")
and only falls back to a smaller separator when a piece is still too long.
So chunks tend to end at natural boundaries instead of mid-word.
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class Chunker:
    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split(self, document: Document) -> list[Document]:
        chunks = self._splitter.split_documents([document])
        # Each chunk inherits the parent's metadata (document_id, filename);
        # we add its position so answers can cite "chunk 3 of report.pdf".
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
        return chunks
