"""Text -> vector, using a Sentence-Transformers model through LangChain.

We use LangChain's `Embeddings` interface (`embed_documents`, `embed_query`)
everywhere else in the code. That means the vector store does not care WHICH
model produces the vectors - tests plug in a tiny fake model, production uses
MiniLM, and switching to e.g. bge-small is a config change.
"""

import logging

from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)


def build_embeddings(model_name: str) -> Embeddings:
    # Imported lazily: sentence-transformers pulls in PyTorch, which is slow to
    # import. Tests that use a fake embedding never pay that cost.
    from langchain_huggingface import HuggingFaceEmbeddings

    logger.info("Loading embedding model %s", model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        # Unit-length vectors => inner product == cosine similarity (see vectorstore.py)
        encode_kwargs={"normalize_embeddings": True, "batch_size": 64},
    )
