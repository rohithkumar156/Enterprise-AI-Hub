"""
Day 3: MongoDB layer for chat sessions and conversation history.
Day 7: added a document registry -- tracks which vector DB backend each
uploaded file lives in, per session. This is the source of truth for
multi-vector-database support; ingestion.py and main.py read/write it
instead of guessing which backend a document is in.
"""

import uuid
from datetime import datetime, timezone

import config
import pymongo

_client = None


def get_client():
    global _client
    if _client is None:
        _client = pymongo.MongoClient(config.MONGO_URI)
    return _client


def get_db():
    return get_client()[config.MONGO_DB_NAME]


# --- Sessions ---


def create_session() -> str:
    session_id = str(uuid.uuid4())
    get_db().sessions.insert_one(
        {
            "_id": session_id,
            "title": "New Chat",
            "created_at": datetime.now(timezone.utc),
        }
    )
    return session_id


def list_sessions() -> list[dict]:
    sessions = list(get_db().sessions.find().sort("created_at", -1))
    session_ids_with_messages = set(get_db().messages.distinct("session_id"))
    return [
        {
            "session_id": s["_id"],
            "title": s.get("title", "Untitled"),
            "created_at": s["created_at"].isoformat(),
            "has_messages": s["_id"] in session_ids_with_messages,
        }
        for s in sessions
    ]


def get_most_recent_session_id() -> str | None:
    """Used on app load -- load the last chat instead of always creating
    a new one, so a container/Streamlit restart doesn't spam new sessions."""
    s = get_db().sessions.find_one(sort=[("created_at", -1)])
    return s["_id"] if s else None


def delete_session(session_id: str):
    dbh = get_db()

    dbh.sessions.delete_one({"_id": session_id})
    dbh.messages.delete_many({"session_id": session_id})
    dbh.documents.delete_many({"session_id": session_id})


def get_session(session_id: str) -> dict | None:
    session = get_db().sessions.find_one({"_id": session_id})

    if session is None:
        return None

    return {
        "session_id": session["_id"],
        "title": session.get("title", "Untitled"),
        "created_at": session["created_at"].isoformat(),
    }


def get_message_count(session_id: str) -> int:
    return get_db().messages.count_documents({"session_id": session_id})


def get_document_count(session_id: str) -> int:
    return get_db().documents.count_documents({"session_id": session_id})


def get_session_statistics(session_id: str) -> dict:
    return {
        "messages": get_message_count(session_id),
        "documents": get_document_count(session_id),
        "vector_dbs": get_session_vector_dbs(session_id),
    }


def get_document_names(session_id: str) -> list[str]:
    return [
        doc["filename"]
        for doc in get_db().documents.find({"session_id": session_id}, {"filename": 1})
    ]


def rename_session(session_id: str, title: str):
    get_db().sessions.update_one({"_id": session_id}, {"$set": {"title": title}})


def clear_messages(session_id: str):
    get_db().messages.delete_many({"session_id": session_id})


def get_app_statistics() -> dict:
    dbh = get_db()

    return {
        "sessions": dbh.sessions.count_documents({}),
        "messages": dbh.messages.count_documents({}),
        "documents": dbh.documents.count_documents({}),
    }


# --- Messages ---


def add_message(session_id: str, question: str, answer: str, mode: str, sources: list):
    dbh = get_db()

    if dbh.messages.count_documents({"session_id": session_id}) == 0:
        title = question if len(question) <= 60 else question[:57] + "..."
        dbh.sessions.update_one({"_id": session_id}, {"$set": {"title": title}})

    dbh.messages.insert_one(
        {
            "session_id": session_id,
            "question": question,
            "answer": answer,
            "mode": mode,
            "sources": sources,
            "timestamp": datetime.now(timezone.utc),
        }
    )


def get_messages(session_id: str) -> list[dict]:
    msgs = list(get_db().messages.find({"session_id": session_id}).sort("timestamp", 1))
    return [
        {
            "question": m["question"],
            "answer": m["answer"],
            "mode": m.get("mode"),
            "sources": m.get("sources", []),
        }
        for m in msgs
    ]


# --- Document registry (which vector DB each file lives in) ---


def _doc_id(session_id: str, filename: str) -> str:
    return f"{session_id}::{filename}"


def add_document(session_id: str, filename: str, vector_db: str, chunk_count: int):
    get_db().documents.update_one(
        {"_id": _doc_id(session_id, filename)},
        {
            "$set": {
                "session_id": session_id,
                "filename": filename,
                "vector_db": vector_db,
                "chunk_count": chunk_count,
                "uploaded_at": datetime.now(timezone.utc),
            }
        },
        upsert=True,
    )


def get_document(session_id: str, filename: str) -> dict | None:
    d = get_db().documents.find_one({"_id": _doc_id(session_id, filename)})
    if d is None:
        return None
    return {
        "filename": d["filename"],
        "vector_db": d["vector_db"],
        "chunk_count": d["chunk_count"],
        "uploaded_at": d["uploaded_at"].isoformat(),
    }


def list_documents(session_id: str) -> list[dict]:
    docs = list(
        get_db().documents.find({"session_id": session_id}).sort("uploaded_at", 1)
    )
    return [
        {
            "filename": d["filename"],
            "vector_db": d["vector_db"],
            "chunk_count": d["chunk_count"],
            "uploaded_at": d["uploaded_at"].isoformat(),
        }
        for d in docs
    ]


def delete_document_record(session_id: str, filename: str):
    get_db().documents.delete_one({"_id": _doc_id(session_id, filename)})


def get_session_vector_dbs(session_id: str) -> list[str]:
    """Which backend(s) this session actually has documents in -- retrieval
    only queries these, not every backend that theoretically exists."""
    return sorted(get_db().documents.distinct("vector_db", {"session_id": session_id}))
