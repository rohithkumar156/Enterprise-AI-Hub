"""
Day 3: sidebar with New Chat + chat history.
Day 7: per-document vector DB selection, document management panel with
delete, vector DB stats, and a fix so restarting the app loads the most
recent chat instead of spawning a new empty one every time.
Day 8: multi-format upload -- PDF, DOCX, TXT, PNG, JPG, JPEG. Images go
through OCR; the type= list must stay in step with the backend's
supported_extensions and ingestion.load_document_text().
"""

import mimetypes
import os
import time

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
VECTOR_DB_OPTIONS = ["chromadb", "faiss"]

st.set_page_config(page_title="Enterprise AI Knowledge Hub", layout="wide")

if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []


def create_new_session():
    last_error = None
    for _ in range(5):
        try:
            response = requests.post(f"{BACKEND_URL}/sessions/new", timeout=5)
            st.session_state.session_id = response.json()["session_id"]
            st.session_state.messages = []
            return
        except requests.exceptions.ConnectionError as e:
            last_error = e
            time.sleep(2)
    st.error(f"Could not reach the backend after several attempts: {last_error}")


def load_session(session_id: str):
    st.session_state.session_id = session_id
    response = requests.get(f"{BACKEND_URL}/sessions/{session_id}/messages")
    st.session_state.messages = response.json()["messages"] if response.ok else []


def load_most_recent_or_create():
    recent_id = None
    for _ in range(5):
        try:
            response = requests.get(f"{BACKEND_URL}/sessions/recent", timeout=5)
            recent_id = response.json().get("session_id") if response.ok else None
            break
        except requests.exceptions.ConnectionError:
            time.sleep(2)

    if recent_id:
        load_session(recent_id)
    else:
        create_new_session()


with st.sidebar:
    st.header("Enterprise AI Knowledge Hub")

    if st.button("+ New Chat", use_container_width=True):
        create_new_session()
        st.rerun()

    if st.session_state.session_id is None:
        load_most_recent_or_create()

    st.divider()
    st.subheader("Upload a document")
    st.caption("Only searchable within this chat.")

    selected_vector_db = st.selectbox("Vector Database", VECTOR_DB_OPTIONS)
    uploaded_file = st.file_uploader(
        "Upload Document",
        type=["pdf", "docx", "txt", "png", "jpg", "jpeg"],
    )
    if uploaded_file is not None and st.button("Ingest"):
        with st.spinner("Extracting text + chunking + embedding + storing..."):
            mime_type = (
                mimetypes.guess_type(uploaded_file.name)[0]
                or "application/octet-stream"
            )
            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), mime_type)}
            data = {
                "session_id": st.session_state.session_id,
                "vector_db": selected_vector_db,
            }
            response = requests.post(
                f"{BACKEND_URL}/documents/upload", files=files, data=data
            )
        if response.ok:
            result = response.json()
            st.success(
                f"Stored {result.get('chunks_stored', 0)} chunks in {result.get('vector_db')}"
            )
        else:
            st.error(f"Upload failed: {response.text}")

    st.divider()
    st.subheader("Documents in this chat")
    docs_response = requests.get(
        f"{BACKEND_URL}/documents/list",
        params={"session_id": st.session_state.session_id},
    )
    if docs_response.ok:
        doc_list = docs_response.json()["documents"]
        if not doc_list:
            st.caption("No documents uploaded yet.")
        for doc in doc_list:
            col1, col2 = st.columns([4, 1])
            with col1:
                st.write(f"**{doc['filename']}**")
                st.caption(f"{doc['vector_db']} | {doc['chunk_count']} chunks")
            with col2:
                if st.button("🗑", key=f"delete_{doc['filename']}"):
                    requests.delete(
                        f"{BACKEND_URL}/documents/{doc['filename']}",
                        params={"session_id": st.session_state.session_id},
                    )
                    st.rerun()

        if doc_list:
            st.markdown("**Summarize a document**")
            selected_doc = st.selectbox(
                "Choose a document", [d["filename"] for d in doc_list]
            )
            if st.button("Summarize"):
                with st.spinner("Reading the whole document..."):
                    summary_response = requests.post(
                        f"{BACKEND_URL}/documents/summarize",
                        json={
                            "session_id": st.session_state.session_id,
                            "filename": selected_doc,
                        },
                        timeout=120,
                    )
                if summary_response.ok:
                    st.info(summary_response.json()["summary"])
                else:
                    st.error(f"Summarize failed: {summary_response.text}")

    st.divider()
    with st.expander("🗄 Vector Database Stats"):
        for backend_name in VECTOR_DB_OPTIONS:
            stats_response = requests.get(
                f"{BACKEND_URL}/vectordb/stats", params={"vector_db": backend_name}
            )
            if stats_response.ok:
                s = stats_response.json()
                st.write(f"**{backend_name}**")
                st.write(f"- Documents: {s['total_documents']}")
                st.write(f"- Chunks: {s['total_chunks']}")
                st.write(
                    f"- Embedding model: {s['embedding_model']} ({s['embedding_dimension']}d)"
                )

    st.divider()
    st.subheader("Previous Chats")
    sessions_response = requests.get(f"{BACKEND_URL}/sessions")
    if sessions_response.ok:
        for s in sessions_response.json()["sessions"]:
            is_current = s["session_id"] == st.session_state.session_id
            if not s.get("has_messages", False) and not is_current:
                continue
            label = ("▶ " if is_current else "") + s["title"]
            if st.button(
                label, key=f"session_{s['session_id']}", use_container_width=True
            ):
                load_session(s["session_id"])
                st.rerun()

st.title("Chat")

mode_choice = st.radio(
    "Answer Mode",
    ["Documents Only", "Documents + LLM Knowledge"],
    horizontal=True,
)
mode = "documents_only" if mode_choice == "Documents Only" else "documents_and_llm"

for msg in st.session_state.messages:
    with st.chat_message("user"):
        st.write(msg["question"])
    with st.chat_message("assistant"):
        st.write(msg["answer"])
        if msg.get("sources"):
            with st.expander(f"Sources ({len(msg['sources'])})"):
                for s in msg["sources"]:
                    st.write(
                        f"- {s['source']} [{s.get('vector_db', '?')}] (distance={s['distance']:.4f})"
                    )

question = st.chat_input("Ask a question about the document(s) in this chat...")

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/chat/ask",
                    json={
                        "question": question,
                        "session_id": st.session_state.session_id,
                        "mode": mode,
                    },
                    timeout=120,
                )
            except requests.exceptions.ConnectionError:
                st.error("Could not reach the backend.")
                response = None

        if response is not None and response.ok:
            data = response.json()
            st.write(data["answer"])
            if data["sources"]:
                with st.expander(f"Sources ({len(data['sources'])})"):
                    for s in data["sources"]:
                        st.write(
                            f"- {s['source']} [{s.get('vector_db', '?')}] (distance={s['distance']:.4f})"
                        )

            st.session_state.messages.append(
                {
                    "question": question,
                    "answer": data["answer"],
                    "sources": data["sources"],
                }
            )
        elif response is not None:
            st.error(f"Request failed: {response.text}")
