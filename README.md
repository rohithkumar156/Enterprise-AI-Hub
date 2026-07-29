# Enterprise AI Knowledge Hub

An internal "ChatGPT for a company" — upload documents, retrieve grounded
answers, compare LLMs, and understand every layer of the RAG pipeline
(not just call `.invoke()` on a chain).

## Status

- [x] Day 1: PDF ingestion (loader -> clean -> chunk -> embed -> store in Chroma) + raw retrieval search
- [ ] Day 2: LLM answer generation + source citations
- [ ] Day 3: Second LLM + chat history in MongoDB + polish
- [ ] Day 4+: Re-ranking, response comparison, logging, advanced retrieval

## Architecture (Day 1 slice)

```
Streamlit UI  --upload PDF-->  FastAPI  -->  Ingestion Pipeline
                                                  |
                                Loader -> Clean -> Chunk -> Embed -> Chroma
```

## Running it

### Option A: Docker Compose (recommended)

```bash
cp .env.example .env
docker-compose up --build
```

- UI: http://localhost:8501
- Backend docs (Swagger): http://localhost:8000/docs

### Option B: Run locally without Docker

```bash
# Backend
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000

# UI (separate terminal)
cd ui
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Try it

1. Open the UI, upload a PDF in the sidebar, click **Ingest**.
2. Type a question related to the PDF's content in the search box.
3. You'll see the raw retrieved chunks with similarity distance and source
   metadata — this is what an LLM would receive as context on Day 2.

## Design notes (for interview talking points)

- **Why separate UI / backend / ingestion?** Mirrors how a real company
  would build this — the ingestion pipeline can be reused by a batch job,
  a Slack bot, or this UI without duplicating logic.
- **Why ChromaDB as an embedded persistent client instead of its own
  service?** Fewer moving parts for Day 1. It's straightforward to swap
  for the standalone Chroma server (or FAISS) later — that swap itself is
  a good interview story about vector DB tradeoffs.
- **Why `all-MiniLM-L6-v2` for embeddings?** Small, fast, runs on CPU with
  no API key needed while iterating. Swapping in OpenAI or BGE embeddings
  later is a one-line config change — intentionally designed that way.
