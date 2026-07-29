"""
Returns a VectorStore implementation by name, caching one instance per
backend (not just one instance total) -- a single session can have
documents split across Chroma AND FAISS, so both need to stay alive
simultaneously, not replace each other.
"""

import config

from .chroma_store import ChromaStore
from .faiss_store import FaissStore

_instances: dict = {}


def get_vector_store(name: str | None = None):
    name = name or config.VECTOR_DB

    if name in _instances:
        return _instances[name]

    if name == "chromadb":
        instance = ChromaStore()
    elif name == "faiss":
        instance = FaissStore()
    else:
        raise ValueError(
            f"Unsupported vector store '{name}'. Choose from: chromadb, faiss"
        )

    _instances[name] = instance
    return instance
