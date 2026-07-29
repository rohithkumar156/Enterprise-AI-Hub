"""
Day 1-6: ingestion, retrieval, generation, sessions, OCR, multi-vector-DB backend abstraction.
Day 7: per-document backend selection exposed through the API.
Day 8: multi-format uploads (PDF, DOCX, TXT, PNG, JPG, JPEG). The upload
endpoint validates the extension against a single source of truth
(supported_extensions below) and calls ingestion.ingest_document(),
which dispatches extraction by format in ingestion.load_document_text().
Keep this set in sync with that dispatcher and the UI file_uploader.
"""

import os
import shutil

import config
import db
import ingestion
import llm
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

UPLOAD_FILE = File(...)

app = FastAPI(title="Enterprise AI Knowledge Hub - Backend", version="0.8.0")


@app.get("/health")
def health_check():
    return {"status": "ok"}


# --- Sessions ---


@app.post("/sessions/new")
def new_session():
    return {"session_id": db.create_session()}


@app.get("/sessions")
def get_sessions():
    return {"sessions": db.list_sessions()}


@app.get("/sessions/recent")
def get_recent_session():
    return {"session_id": db.get_most_recent_session_id()}


@app.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str):
    return {"messages": db.get_messages(session_id)}


# --- Documents ---


@app.post("/documents/upload")
def upload_document(
    session_id: str = Form(...),
    vector_db: str = Form(...),
    file: UploadFile = UPLOAD_FILE,
):
    # Keep in sync with ingestion.load_document_text() and the ui/app.py
    # file_uploader `type=` list.
    supported_extensions = {".pdf", ".docx", ".txt", ".png", ".jpg", ".jpeg"}

    ext = os.path.splitext(file.filename.lower())[1]
    if ext not in supported_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {sorted(supported_extensions)}",
        )

    dest_path = os.path.join(config.UPLOAD_DIR, file.filename)
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    result = ingestion.ingest_document(dest_path, file.filename, session_id, vector_db)
    return result


@app.get("/documents/list")
def list_documents(session_id: str):
    return {"documents": ingestion.list_documents(session_id)}


@app.delete("/documents/{filename}")
def delete_document(filename: str, session_id: str):
    ingestion.delete_document(session_id, filename)
    return {"deleted": filename}


@app.get("/documents/search")
def search_documents(query: str, session_id: str, top_k: int = 5):
    results = ingestion.retrieve_relevant_chunks(
        query, session_id, top_k=top_k, apply_threshold=False
    )
    return {"query": query, "results": results}


class SummarizeRequest(BaseModel):
    session_id: str
    filename: str


@app.post("/documents/summarize")
def summarize_document(request: SummarizeRequest):
    chunks = ingestion.get_document_chunks(request.session_id, request.filename)
    summary = llm.summarize_document(request.filename, chunks)
    return {"filename": request.filename, "summary": summary}


# --- Chat ---


class AskRequest(BaseModel):
    question: str
    session_id: str
    top_k: int = config.TOP_K
    mode: str = "documents_only"


@app.post("/chat/ask")
def ask_question(request: AskRequest):
    chunks = ingestion.retrieve_relevant_chunks(
        request.question, request.session_id, top_k=request.top_k
    )
    answer, used_chunks = llm.generate_answer(
        request.question, chunks, mode=request.mode
    )

    sources = [
        {
            "source": c["metadata"].get("source"),
            "distance": c["distance"],
            "vector_db": c["metadata"].get("vector_db"),
        }
        for c in used_chunks
    ]

    db.add_message(request.session_id, request.question, answer, request.mode, sources)

    return {
        "question": request.question,
        "answer": answer,
        "sources": sources,
        "mode": request.mode,
    }


# --- Vector DB stats (admin) ---


@app.get("/vectordb/stats")
def vectordb_stats(vector_db: str):
    return ingestion.get_vector_db_stats(vector_db)
