# Enterprise AI Knowledge Hub — Project Summary & Interview Prep

## 1. One-line pitch (use this to open when asked "tell me about a project")

> "I built an internal document Q&A system — like a private ChatGPT scoped to a company's own PDFs. Users upload documents, the system chunks and embeds them, stores the vectors in ChromaDB, and retrieves relevant context for answering questions. I containerized the whole thing with Docker Compose so it runs as three coordinated services: a Streamlit UI, a FastAPI backend, and MongoDB."

## 2. What it actually does (current state — Day 1 slice)

1. User uploads a PDF through the Streamlit UI
2. Streamlit sends it to FastAPI's `/documents/upload` endpoint
3. Backend pipeline runs: **load PDF → clean text → chunk → embed → store in ChromaDB**
4. User types a query in the UI, which hits `/documents/search`
5. Backend embeds the query, does a similarity search against Chroma, returns the top-k matching chunks with distance scores and source metadata

**Not yet built (next phases):** LLM answer generation on top of retrieved chunks, multi-LLM comparison, chat history in MongoDB, re-ranking, streaming responses. Be upfront about this in interviews — say what's built and what's planned. It's more credible than implying it's finished.

## 3. Architecture

```
Streamlit UI  --upload PDF-->  FastAPI  -->  Ingestion Pipeline
   (ui/app.py)                (backend/main.py)      |
                                                Loader -> Clean -> Chunk -> Embed -> Chroma
                                             (backend/ingestion.py)

Streamlit UI  --query-->  FastAPI /documents/search  -->  Chroma similarity search
```

Three containers via Docker Compose: `backend` (FastAPI), `ui` (Streamlit), `mongo` (reserved for chat history in a later phase).

## 4. Tech stack and why each piece was chosen

| Layer | Choice | Why |
|---|---|---|
| UI | Streamlit | Fast to build a working interface without writing frontend JS |
| API | FastAPI | Async support, automatic OpenAPI docs, type validation via Pydantic |
| Chunking | LangChain `RecursiveCharacterTextSplitter` | Respects paragraph/sentence boundaries better than naive fixed-length splitting |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Free, runs on CPU, no API key needed while iterating |
| Vector DB | ChromaDB (embedded, persistent) | Simple to run with no separate server; supports metadata filtering natively |
| Metadata store | MongoDB | Built for flexible, semi-structured records like chat logs |
| Containerization | Docker Compose | One command spins up all services with networking already wired |

## 5. Interview Questions & Answers

### RAG / retrieval concepts

**Q: Why do we chunk documents instead of embedding the whole thing?**
A: Embedding models have a limited context window, and a single embedding vector for an entire document loses granularity — you can't tell which part of a 20-page PDF actually answers a specific question. Chunking breaks the document into smaller units so each unit's embedding represents a focused, retrievable piece of meaning.

**Q: Why does chunk overlap matter?**
A: Concepts don't align to arbitrary boundaries. If a chunk cuts off mid-sentence or mid-idea, the split loses context that matters for retrieval and for the LLM's downstream answer. Overlap keeps continuity between adjoining chunks. I actually added a defensive check in `config.py` that fails fast at startup if `CHUNK_OVERLAP >= CHUNK_SIZE`, since that misconfiguration can cause a naive splitter to loop or produce degenerate empty chunks.

**Q: Why cosine similarity for retrieval?**
A: It measures the angle between two vectors rather than their magnitude, so it's robust to differences in text length — a short chunk and a long chunk can still be judged purely on directional similarity of meaning, not on how much text they contain.

**Q: What happens if retrieval returns nothing relevant?**
A: Right now the system just returns whatever's closest, even if it's a poor match. A production version should apply a similarity threshold — if nothing clears the bar, tell the user no relevant document was found rather than feeding the LLM a weak, misleading context (which is what causes hallucinated answers dressed up as "grounded" ones).

**Q: How would you reduce hallucinations in a RAG system?**
A: Several levers: tighten the similarity threshold on retrieval, instruct the LLM explicitly in the system prompt to answer only from provided context and say "I don't know" otherwise, show source citations so users can verify, and consider re-ranking retrieved chunks before they reach the LLM so the most relevant context is prioritized.

### Vector databases

**Q: Why ChromaDB over FAISS?**
A: FAISS is a fast similarity-search library, but it's just that — a library. It doesn't natively persist data, manage metadata, or expose a network API. Chroma wraps similarity search with metadata storage, persistence, and filtering built in, which matched what I needed without writing that plumbing myself. FAISS would be the better choice if I needed maximum raw search speed at large scale and was willing to build metadata handling separately.

**Q: How is metadata used here?**
A: Each stored chunk carries `source` (filename) and `chunk_index`. That's what lets the search endpoint tell the user which document and which part of it an answer came from — the basis for source citations later.

### System design / architecture

**Q: Why did you separate the ingestion pipeline from the API layer?**
A: `ingestion.py` has no FastAPI dependency at all — it's plain functions. That means the same pipeline could be triggered by a batch job, a CLI script, or a different API without change. `main.py` is intentionally thin — it just handles HTTP concerns (file upload, request/response shape) and calls into ingestion.

**Q: How would you scale this to more documents / more users?**
A: A few directions: move Chroma from embedded mode to a standalone server so multiple backend replicas can share one vector store; add a queue (e.g. Celery/Redis) so large PDF ingestion doesn't block the request thread; and cache embeddings for repeated queries. None of this is built yet — I kept Day 1 intentionally simple and would introduce these as real bottlenecks showed up, not preemptively.

**Q: Why Docker Compose instead of just running everything locally?**
A: It guarantees the same environment every time — dependency versions, service networking, and startup order are defined in code, not tribal knowledge. It also means anyone else could clone the repo and run one command instead of manually installing Mongo, Python packages, and configuring ports themselves.

### Practical / debugging (ties to your QA background)

**Q: How did you verify the pipeline actually worked before adding an LLM?**
A: I built a `/documents/search` debug endpoint that returns raw retrieved chunks with their similarity distance and metadata, with no LLM involved. That let me confirm ingestion and retrieval were correct in isolation before adding a layer (the LLM call) that could mask a retrieval bug with a plausible-sounding wrong answer. That's the same instinct I bring from testing — isolate the layer you're validating.

**Q: What would you unit test in this system?**
A: `chunk_text` for boundary behavior (empty input, overlap ≥ size, very short text), `clean_text` for whitespace/artifact handling, and the embedding/storage functions with a mocked Chroma client so tests don't depend on a running database.

## 6. Honest gaps to be upfront about

- No authentication yet
- No LLM answer generation yet — retrieval only
- Chunk metadata like page numbers isn't wired up yet (PDF loader currently returns whole-document text, not per-page)
- No automated tests written yet

Naming these proactively in an interview reads as engineering maturity, not weakness — it shows you know the difference between "demo" and "production-ready" and can reason about what's still missing.
