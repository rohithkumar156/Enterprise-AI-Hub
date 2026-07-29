"""
FAISS implementation of the VectorStore interface.

Unlike Chroma, FAISS only stores vectors -- it has no concept of
metadata or original text. We keep those in a JSON sidecar file,
keyed by the same integer ID FAISS uses internally. Both the index
and the sidecar are written to disk after every change, so data
survives container restarts (same as Chroma's persistence).

FAISS also has no metadata filtering built in -- session scoping is
done by over-fetching candidates from FAISS, then filtering in Python
by session_id before returning the top_k.
"""

import json
import os

import config
import faiss
import numpy as np

from .base import VectorStore

INDEX_PATH = os.path.join(config.FAISS_DIR, "index.faiss")
METADATA_PATH = os.path.join(config.FAISS_DIR, "metadata.json")


class FaissStore(VectorStore):
    def __init__(self):
        self._index = None
        self._metadata = None  # {str(int_id): {text, source, chunk_index, session_id}}

    def _load(self):
        if self._index is not None:
            return

        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH) as f:
                self._metadata = json.load(f)
        else:
            self._metadata = {}

        if os.path.exists(INDEX_PATH):
            self._index = faiss.read_index(INDEX_PATH)
        else:
            self._index = None  # created lazily once we know the embedding dimension

    def _save(self):
        faiss.write_index(self._index, INDEX_PATH)
        with open(METADATA_PATH, "w") as f:
            json.dump(self._metadata, f)

    def _next_id(self) -> int:
        if not self._metadata:
            return 0
        return max(int(k) for k in self._metadata) + 1

    def store_chunks(self, chunks, embeddings, source, session_id):
        self._load()

        vectors = np.array(embeddings, dtype="float32")
        faiss.normalize_L2(
            vectors
        )  # required for our cosine-distance conversion to be exact

        if self._index is None:
            dimension = vectors.shape[1]
            self._index = faiss.IndexIDMap2(faiss.IndexFlatL2(dimension))

        start_id = self._next_id()
        ids = np.array([start_id + i for i in range(len(chunks))], dtype="int64")
        self._index.add_with_ids(vectors, ids)

        for i, chunk in enumerate(chunks):
            self._metadata[str(start_id + i)] = {
                "text": chunk,
                "source": source,
                "chunk_index": i,
                "session_id": session_id,
            }

        self._save()
        return len(chunks)

    def retrieve(self, query_embedding, session_id, top_k):
        self._load()
        if self._index is None or self._index.ntotal == 0:
            return []

        query = np.array([query_embedding], dtype="float32")
        faiss.normalize_L2(query)

        # Over-fetch since FAISS can't filter by session_id itself --
        # we filter in Python afterward and stop once we have top_k matches.
        search_k = min(self._index.ntotal, max(top_k * 10, 50))
        squared_l2_distances, ids = self._index.search(query, search_k)

        results = []
        for squared_l2, idx in zip(squared_l2_distances[0], ids[0]):
            if idx == -1:
                continue
            meta = self._metadata.get(str(idx))
            if meta is None or meta["session_id"] != session_id:
                continue

            cosine_distance = float(squared_l2) / 2.0  # exact for normalized vectors

            results.append(
                {
                    "text": meta["text"],
                    "metadata": {
                        "source": meta["source"],
                        "chunk_index": meta["chunk_index"],
                        "session_id": meta["session_id"],
                    },
                    "distance": cosine_distance,
                }
            )
            if len(results) >= top_k:
                break

        return results

    def delete_document(self, session_id, filename):
        self._load()
        if self._index is None:
            return

        ids_to_remove = [
            int(k)
            for k, v in self._metadata.items()
            if v["session_id"] == session_id and v["source"] == filename
        ]
        if ids_to_remove:
            self._index.remove_ids(np.array(ids_to_remove, dtype="int64"))
            for k in ids_to_remove:
                del self._metadata[str(k)]
            self._save()

    def list_documents(self, session_id):
        self._load()
        return sorted(
            {
                v["source"]
                for v in self._metadata.values()
                if v["session_id"] == session_id
            }
        )

    def get_document_chunks(self, session_id, filename):
        self._load()
        items = [
            v
            for v in self._metadata.values()
            if v["session_id"] == session_id and v["source"] == filename
        ]
        items.sort(key=lambda v: v["chunk_index"])
        return [
            {
                "text": v["text"],
                "metadata": {
                    "source": v["source"],
                    "chunk_index": v["chunk_index"],
                    "session_id": v["session_id"],
                },
            }
            for v in items
        ]

    def get_statistics(self):
        self._load()

        total_chunks = len(self._metadata)
        distinct_docs = {
            (v["session_id"], v["source"]) for v in self._metadata.values()
        }

        return {
            "current_store": "FAISS",
            "collection_name": "faiss_index",
            "total_documents": len(distinct_docs),
            "total_chunks": total_chunks,
            "embedding_model": config.EMBEDDING_MODEL_NAME,
        }

    def get_all_documents(self):
        self._load()

        counts = {}

        for v in self._metadata.values():
            key = (v["session_id"], v["source"])
            counts[key] = counts.get(key, 0) + 1

        return [
            {
                "session_id": sid,
                "filename": filename,
                "chunk_count": count,
            }
            for (sid, filename), count in counts.items()
        ]

    def get_all_chunks(self):
        self._load()

        chunks = []

        for idx, meta in self._metadata.items():
            chunks.append(
                {
                    "id": int(idx),
                    "text": meta["text"],
                    "source": meta["source"],
                    "session_id": meta["session_id"],
                    "chunk_index": meta["chunk_index"],
                }
            )

        return chunks

    def cleanup_orphan_documents(self, valid_documents: set[tuple[str, str]]):
        """
        Remove vectors whose (session_id, filename) does not exist
        in the MongoDB document registry.
        """
        self._load()

        if self._index is None:
            return 0

        ids_to_remove = []

        for idx, meta in self._metadata.items():
            key = (meta["session_id"], meta["source"])
            if key not in valid_documents:
                ids_to_remove.append(int(idx))

        if ids_to_remove:
            self._index.remove_ids(np.array(ids_to_remove, dtype="int64"))

            for idx in ids_to_remove:
                del self._metadata[str(idx)]

            self._save()

        return len(ids_to_remove)
