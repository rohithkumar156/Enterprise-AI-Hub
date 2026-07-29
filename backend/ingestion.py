"""
Day 1: ingestion + raw retrieval.
Day 2: threshold-filtered retrieval for LLM grounding.
Day 3: session-scoped chunks, document-level fetch, no duplicate re-ingestion.
Day 4: OCR fallback for scanned PDFs.
Day 5: vector storage behind the VectorStore interface.
Day 7: per-document backend selection -- each file can live in a
different vector store. db.py's document registry is the source of
truth for which backend a given file is in; retrieval queries every
backend the current session actually uses and merges results by
distance.
Day 8: multi-format ingestion. load_document_text() dispatches by file
extension -- PDF via pypdf (+OCR fallback), DOCX via python-docx, TXT
via a plain read, and images (PNG/JPG/JPEG) straight through OCR. No
separate loaders module: the extraction step is the only thing that
varies per format; chunk/embed/store downstream is identical.
"""

from pathlib import Path

import config
import db
import ocr
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from vectorstores.factory import get_vector_store

_embedding_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    return _embedding_model


def load_pdf_text(file_path: str) -> str:
    reader = PdfReader(file_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n\n".join(pages)

    num_pages = max(len(pages), 1)
    avg_chars_per_page = len(text.strip()) / num_pages

    if avg_chars_per_page < config.MIN_TEXT_CHARS_PER_PAGE:
        text = ocr.extract_text_with_ocr(file_path)

    return text


def load_docx_text(file_path: str) -> str:
    # Imported lazily so the pull-in of python-docx is only paid when a
    # DOCX is actually ingested (same pattern as ocr.get_reader()).
    from docx import Document

    document = Document(file_path)
    return "\n".join(
        paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()
    )


def load_txt_text(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_document_text(file_path: str) -> str:
    """Dispatches extraction by extension. Keep the accepted suffixes here
    in sync with main.py's supported_extensions and the UI file_uploader."""
    suffix = Path(file_path).suffix.lower()

    if suffix == ".pdf":
        return load_pdf_text(file_path)
    if suffix == ".docx":
        return load_docx_text(file_path)
    if suffix == ".txt":
        return load_txt_text(file_path)
    if suffix in (".png", ".jpg", ".jpeg"):
        return ocr.extract_text_with_ocr(file_path)

    raise ValueError(f"Unsupported file type: {suffix}")


def clean_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def chunk_text(text: str) -> list[str]:
    if config.CHUNK_OVERLAP >= config.CHUNK_SIZE:
        raise ValueError(
            f"CHUNK_OVERLAP ({config.CHUNK_OVERLAP}) must be smaller than "
            f"CHUNK_SIZE ({config.CHUNK_SIZE})."
        )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    return splitter.split_text(text)


def embed_chunks(chunks: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    embeddings = model.encode(chunks, show_progress_bar=False)
    return embeddings.tolist()


def ingest_document(
    file_path: str, original_filename: str, session_id: str, vector_db: str
) -> dict:
    return ingest_file(file_path, original_filename, session_id, vector_db)


def ingest_file(
    file_path: str, original_filename: str, session_id: str, vector_db: str
) -> dict:
    # If this exact file was already uploaded (possibly to a DIFFERENT
    # backend last time), remove the old copy from wherever it actually
    # lives before writing the new one -- prevents duplicates AND
    # orphaned data in a backend no longer referenced by the registry.
    existing = db.get_document(session_id, original_filename)
    if existing:
        get_vector_store(existing["vector_db"]).delete_document(
            session_id, original_filename
        )

    raw_text = load_document_text(file_path)
    cleaned = clean_text(raw_text)
    chunks = chunk_text(cleaned)

    if not chunks:
        return {
            "filename": original_filename,
            "chunks_stored": 0,
            "warning": "No extractable text found.",
        }

    embeddings = embed_chunks(chunks)
    vector_store = get_vector_store(vector_db)
    stored = vector_store.store_chunks(
        chunks, embeddings, original_filename, session_id
    )

    db.add_document(session_id, original_filename, vector_db, stored)

    return {
        "filename": original_filename,
        "chunks_stored": stored,
        "vector_db": vector_db,
    }


def retrieve_relevant_chunks(
    query: str,
    session_id: str,
    top_k: int | None = None,
    apply_threshold: bool = True,
) -> list[dict]:
    top_k = top_k or config.TOP_K

    backends_in_use = db.get_session_vector_dbs(session_id)
    if not backends_in_use:
        return []

    query_embedding = embed_chunks([query])[0]

    all_chunks = []
    for backend_name in backends_in_use:
        store = get_vector_store(backend_name)
        results = store.retrieve(query_embedding, session_id, top_k)
        for r in results:
            r["metadata"]["vector_db"] = backend_name
        all_chunks.extend(results)

    # Merge results from all backends and take the true top-k by distance,
    # not just top-k-per-backend.
    all_chunks.sort(key=lambda c: c["distance"])
    all_chunks = all_chunks[:top_k]

    if apply_threshold:
        all_chunks = [
            c for c in all_chunks if c["distance"] <= config.SIMILARITY_THRESHOLD
        ]

    return all_chunks


def list_documents(session_id: str) -> list[dict]:
    """Returns [{filename, vector_db, chunk_count}, ...] from the Mongo
    registry -- the authoritative list, since it's what decides which
    backend to query/delete/summarize from for each file."""
    return db.list_documents(session_id)


def delete_document(session_id: str, filename: str):
    record = db.get_document(session_id, filename)
    if record is None:
        return
    get_vector_store(record["vector_db"]).delete_document(session_id, filename)
    db.delete_document_record(session_id, filename)


def get_document_chunks(session_id: str, filename: str) -> list[dict]:
    record = db.get_document(session_id, filename)
    if record is None:
        return []
    return get_vector_store(record["vector_db"]).get_document_chunks(
        session_id, filename
    )


def get_vector_db_stats(vector_db: str) -> dict:
    model = get_embedding_model()
    stats = get_vector_store(vector_db).get_statistics()
    stats["vector_db"] = vector_db
    stats["embedding_model"] = config.EMBEDDING_MODEL_NAME
    stats["embedding_dimension"] = model.get_sentence_embedding_dimension()
    return stats
