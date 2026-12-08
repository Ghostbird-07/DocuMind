"""Step 1 of ingestion: turn an uploaded file into plain text.

Each supported extension maps to a small loader function (a "registry"), so
adding e.g. .docx support later is one new function + one dict entry - nothing
else in the pipeline changes.
"""

import io
import re
from collections.abc import Callable

from langchain_core.documents import Document
from pypdf import PdfReader

from app.errors import EmptyDocumentError, UnsupportedFileTypeError


def _load_text(data: bytes) -> str:
    # utf-8 first; fall back to latin-1 which can decode any byte sequence.
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def _load_pdf(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join(page.extract_text() or "" for page in reader.pages)


LOADERS: dict[str, Callable[[bytes], str]] = {
    ".txt": _load_text,
    ".md": _load_text,
    ".pdf": _load_pdf,
}


def _clean(text: str) -> str:
    """Normalise whitespace: PDFs often produce ragged spacing and many blank lines."""
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_document(filename: str, data: bytes, document_id: str) -> Document:
    """Return ONE LangChain Document holding the whole file's text + metadata."""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    loader = LOADERS.get(ext)
    if loader is None:
        raise UnsupportedFileTypeError(
            f"File type '{ext or 'unknown'}' is not supported",
            {"supported": sorted(LOADERS)},
        )

    text = _clean(loader(data))
    if not text:
        raise EmptyDocumentError(f"No extractable text found in '{filename}'")

    return Document(
        page_content=text,
        metadata={"document_id": document_id, "filename": filename},
    )
