"""
ChromaDB implementation of the VectorStore interface. All the
Chroma-specific code (client setup, the cosine metric, the $and filter
syntax) lives ONLY here now -- ingestion.py doesn't know or care that
it's Chroma underneath.
"""

import uuid

import chromadb
import config

from .base import VectorStore


class ChromaStore(VectorStore):
    def __init__(self):
        self._client = None

    def _get_client(self):
        if self._client is None:
            self._client = chromadb.PersistentClient(path=config.CHROMA_DIR)
        return self._client

    def _get_collection(self):
        client = self._get_client()
        return client.get_or_create_collection(
            name=config.CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def store_chunks(self, chunks, embeddings, source, session_id):
        collection = self._get_collection()
        ids = [str(uuid.uuid4()) for _ in chunks]
        metadatas = [
            {"source": source, "chunk_index": i, "session_id": session_id}
            for i in range(len(chunks))
        ]
        collection.add(
            ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas
        )
        return len(chunks)

    def retrieve(self, query_embedding, session_id, top_k):
        collection = self._get_collection()
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"session_id": session_id},
        )
        if not results["documents"] or not results["documents"][0]:
            return []
        return [
            {"text": doc, "metadata": meta, "distance": dist}
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def delete_document(self, session_id, filename):
        collection = self._get_collection()
        collection.delete(
            where={"$and": [{"session_id": session_id}, {"source": filename}]}
        )

    def list_documents(self, session_id):
        collection = self._get_collection()
        results = collection.get(where={"session_id": session_id})
        return sorted({meta.get("source") for meta in results["metadatas"]})

    def get_document_chunks(self, session_id, filename):
        collection = self._get_collection()
        results = collection.get(
            where={"$and": [{"session_id": session_id}, {"source": filename}]}
        )
        chunks = [
            {"text": doc, "metadata": meta}
            for doc, meta in zip(results["documents"], results["metadatas"])
        ]
        chunks.sort(key=lambda c: c["metadata"].get("chunk_index", 0))
        return chunks

    def get_statistics(self):
        # Shared stats schema across all backends (see base.VectorStore).
        # "total_documents" = distinct (session_id, source) pairs, matching
        # FaissStore -- the same filename in two sessions is two documents.
        collection = self._get_collection()
        metadatas = collection.get().get("metadatas", []) or []
        distinct_docs = {
            (meta.get("session_id"), meta.get("source")) for meta in metadatas if meta
        }
        return {
            "current_store": "ChromaDB",
            "collection_name": config.CHROMA_COLLECTION_NAME,
            "total_documents": len(distinct_docs),
            "total_chunks": collection.count(),
            "embedding_model": config.EMBEDDING_MODEL_NAME,
        }

    def get_all_documents(self):
        collection = self._get_collection()
        results = collection.get()
        documents = {
            meta.get("source")
            for meta in results.get("metadatas", [])
            if meta and meta.get("source")
        }
        return sorted(documents)

    def get_all_chunks(self):
        collection = self._get_collection()
        results = collection.get()
        chunks = [
            {"text": doc, "metadata": meta}
            for doc, meta in zip(
                results.get("documents", []), results.get("metadatas", [])
            )
            if doc is not None
        ]
        chunks.sort(
            key=lambda c: (
                c["metadata"].get("session_id", ""),
                c["metadata"].get("source", ""),
                c["metadata"].get("chunk_index", 0),
            )
        )
        return chunks

    def cleanup_orphan_documents(self, valid_documents: set[tuple[str, str]]):
        """
        Remove vectors whose (session_id, filename) does not exist
        in the MongoDB document registry.
        """
        collection = self._get_collection()

        results = collection.get()

        ids_to_remove = []

        for doc_id, meta in zip(results["ids"], results["metadatas"]):
            key = (meta["session_id"], meta["source"])
            if key not in valid_documents:
                ids_to_remove.append(doc_id)

        if ids_to_remove:
            collection.delete(ids=ids_to_remove)

        return len(ids_to_remove)
