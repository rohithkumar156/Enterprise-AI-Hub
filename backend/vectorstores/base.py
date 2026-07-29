"""
The contract every vector store backend must implement. ingestion.py
only ever talks to THIS interface -- it never imports chromadb (or
faiss, or anything else) directly. That's what makes swapping backends
a config change instead of a rewrite.
"""

from abc import ABC, abstractmethod


class VectorStore(ABC):

    @abstractmethod
    def store_chunks(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        source: str,
        session_id: str,
    ) -> int:
        """Stores chunks + their embeddings. Returns the number stored."""
        raise NotImplementedError

    @abstractmethod
    def retrieve(
        self, query_embedding: list[float], session_id: str, top_k: int
    ) -> list[dict]:
        """Returns [{text, metadata, distance}, ...], closest match first."""
        raise NotImplementedError

    @abstractmethod
    def delete_document(self, session_id: str, filename: str) -> None:
        """Removes all chunks for one (session, filename) pair."""
        raise NotImplementedError

    @abstractmethod
    def list_documents(self, session_id: str) -> list[str]:
        """Distinct filenames uploaded in this session."""
        raise NotImplementedError

    @abstractmethod
    def get_document_chunks(self, session_id: str, filename: str) -> list[dict]:
        """ALL chunks for one document, in order -- for summarization, not similarity search."""
        raise NotImplementedError

    @abstractmethod
    def get_statistics(self) -> dict:
        """Backend statistics for monitoring/debugging. Every backend MUST
        return the same schema so the UI is backend-agnostic:
            {
                "current_store": str,      # human-readable backend name
                "collection_name": str,
                "total_documents": int,    # distinct (session_id, source) pairs
                "total_chunks": int,
                "embedding_model": str,
            }
        ingestion.get_vector_db_stats() enriches this with "vector_db",
        "embedding_model" (authoritative), and "embedding_dimension".
        """
        raise NotImplementedError

    @abstractmethod
    def get_all_documents(self) -> list[str]:
        """Returns all stored document filenames across the backend."""
        raise NotImplementedError

    @abstractmethod
    def get_all_chunks(self) -> list[dict]:
        """Returns all stored chunks across the backend."""
        raise NotImplementedError
