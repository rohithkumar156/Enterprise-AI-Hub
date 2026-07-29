import db

from vectorstores.factory import get_vector_store


def cleanup_orphan_vectors():
    valid_documents = {
        (doc["session_id"], doc["filename"]) for doc in db.get_db().documents.find()
    }

    faiss_removed = get_vector_store("faiss").cleanup_orphan_documents(valid_documents)
    chroma_removed = get_vector_store("chromadb").cleanup_orphan_documents(
        valid_documents
    )

    return {
        "faiss_removed": faiss_removed,
        "chromadb_removed": chroma_removed,
    }


if __name__ == "__main__":
    result = cleanup_orphan_vectors()

    print(f"Removed {result['faiss_removed']} orphaned FAISS chunks")
    print(f"Removed {result['chromadb_removed']} orphaned ChromaDB chunks")
