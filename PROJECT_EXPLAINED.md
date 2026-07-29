# Enterprise AI Knowledge Hub — Full End-to-End Explanation

## 1. The Business Problem

Companies accumulate large amounts of internal documents — policies, product specs,
compliance PDFs, onboarding material — scattered across drives and folders. Employees
waste time searching for information, and the information that IS found often isn't
verified against the source, leading to inconsistent or wrong answers.

The generic fix people reach for is "point ChatGPT at our documents." But a public LLM:
- Has no access to a company's private documents
- Can't cite which internal document an answer came from
- May "hallucinate" a plausible-sounding but false answer with nothing to check it against
- Sends potentially sensitive company data to a third party if used carelessly

## 2. The Business Solution

An **internal, document-grounded Q&A system** — this project. Employees upload company
PDFs; the system answers questions using only the content of those documents, and shows
which document(s) the answer came from. This is the standard architecture pattern
called **RAG — Retrieval-Augmented Generation**: instead of asking an LLM to answer from
its own trained knowledge, you retrieve the actually-relevant text first, then ask the
LLM to answer *using only that text*. This directly solves the hallucination and
"can't see our private data" problems above.

Additional business value beyond just Q&A: the same pipeline is provider-agnostic (can
run entirely on free local models via Ollama, avoiding per-query API costs) and
containerized (any engineer can run the exact same environment with one command).

## 3. Tools and Why Each Was Chosen

| Tool | Role | Why this one |
|---|---|---|
| **Docker / Docker Compose** | Runs the whole system as isolated, reproducible containers | Solves "works on my machine" — one command (`docker-compose up`) gives anyone the identical environment: same Python version, same package versions, same services wired together |
| **FastAPI** | Backend API framework | Async-friendly, automatic interactive API docs at `/docs`, built-in request validation via Pydantic |
| **Streamlit** | Frontend UI | Builds a working web UI in pure Python — no separate JS/React frontend needed for an internal tool |
| **LangChain** (`RecursiveCharacterTextSplitter`) | Splits documents into chunks | Splits on paragraph/sentence boundaries first, falling back to smaller units only if needed — better than a naive fixed-length cut that could slice a sentence in half |
| **sentence-transformers** (`all-MiniLM-L6-v2`) | Turns text into embedding vectors | Free, runs on CPU, no API key — good for local development before ever needing a paid provider |
| **ChromaDB** | Vector database | Stores embeddings + their metadata together, supports similarity search and filtering out of the box, runs embedded (no separate DB server needed) |
| **Ollama + Qwen2.5** | The LLM that generates answers | Runs entirely locally, free, no API key, no data leaving your machine — appropriate for a project you can't run up API costs on |
| **MongoDB** | Reserved for chat history / metadata | Document-oriented, good fit for storing variable-shaped records like "question, answer, sources, timestamp" (not yet wired up — a Day 3 item) |
| **VS Code** | Editor | Where you actually write and edit the code; Docker runs it, VS Code edits it (see section 5) |

## 4. Dependency List (`requirements.txt`) — what each package is for

```
fastapi                  -- the backend web framework
uvicorn[standard]         -- the server that actually runs FastAPI
python-multipart           -- required by FastAPI to accept file uploads (PDFs)
streamlit                 -- the UI framework
requests                  -- UI uses this to call the backend's HTTP API
pypdf                     -- extracts raw text out of PDF files
langchain                  -- provides the text-splitting (chunking) logic
langchain-text-splitters     -- the specific splitter classes
sentence-transformers      -- turns text into embedding vectors
chromadb                   -- the vector database client + engine
pymongo                    -- MongoDB client (reserved for chat history)
python-dotenv               -- loads your .env file into environment variables
```

All of these install into ONE container image (see section 7) — that's what
eliminates version-mismatch bugs between the UI and the backend.

## 5. How Setup Works With VS Code (the actual workflow)

This is the important mental model: **VS Code never runs your Python code directly.
Docker runs it. VS Code just edits the files that Docker is watching.**

```
You edit a file in VS Code (e.g. backend/ingestion.py)
        |
        v
File is saved to disk on your laptop
        |
        v
That file is "volume-mounted" into the running Docker container
(docker-compose.yml maps ./backend -> /app/backend inside the container)
        |
        v
Uvicorn (running --reload inside the container) detects the file changed
        |
        v
FastAPI restarts automatically with your new code -- no rebuild needed
```

Concretely, in `docker-compose.yml`:
```yaml
volumes:
  - ./backend:/app/backend
  - ./ui:/app/ui
```
This means the `backend/` and `ui/` folders on your actual laptop and the
folders inside the container are literally the same files — Docker isn't
copying them once at build time, it's live-linking them. That's why editing
in VS Code updates the running app instantly.

You only need to **rebuild** (`docker-compose up --build`) when you change
`requirements.txt` (a new dependency) — code edits alone never require a rebuild.

## 6. The RAG Pipeline — Step by Step

### 6a. Ingestion (what happens when you upload a PDF)

```
PDF uploaded via Streamlit
        |
        v
FastAPI /documents/upload receives the file, saves it to disk
        |
        v
ingestion.load_pdf_text()   -- pypdf extracts raw text, page by page
        |
        v
ingestion.clean_text()      -- strips blank lines and whitespace noise
        |
        v
ingestion.chunk_text()      -- RecursiveCharacterTextSplitter breaks the
                                cleaned text into ~800-character pieces,
                                with 120 characters of overlap between
                                consecutive chunks (so an idea that spans
                                a chunk boundary isn't lost)
        |
        v
ingestion.embed_chunks()    -- SentenceTransformer converts each chunk of
                                TEXT into a vector of 384 numbers -- this
                                vector is a numeric representation of the
                                chunk's MEANING, not its literal words
        |
        v
ingestion.store_chunks()    -- each (vector, original text, metadata) is
                                stored in ChromaDB. Metadata = which file
                                it came from + its position in that file
```

### 6b. Retrieval (what happens when you ask a question)

```
You type a question in the Chat tab
        |
        v
The SAME embedding model turns your question into a vector
        |
        v
ChromaDB compares your question's vector against every stored chunk
vector using COSINE DISTANCE (explicitly set in ingestion.get_collection())
        |
        v
Returns the top-k closest chunks (config.TOP_K, default 5)
        |
        v
Chunks with distance ABOVE config.SIMILARITY_THRESHOLD are filtered out
-- this is the guardrail against handing the LLM a weak/irrelevant match
```

**Why embeddings work for this:** two pieces of text with similar MEANING end
up as vectors that point in a similar direction in that 384-dimensional space,
even if they don't share exact words. "How do I reset my password" and
"password recovery steps" would land close together, even with zero
overlapping vocabulary. That's what makes semantic search more useful than
literal keyword matching.

### 6c. Generation (what happens after retrieval)

```
Filtered chunks + your question
        |
        v
llm.build_prompt()  -- assembles a single prompt:
                        [system instructions telling the model to answer
                         ONLY from the given context]
                        + [the retrieved chunk text, labeled by source file]
                        + [your actual question]
        |
        v
llm.call_ollama()   -- sends that prompt to Ollama's local API
                        (http://ollama:11434/api/generate) running the
                        qwen2.5:1.5b model
        |
        v
Ollama generates a natural-language answer based on the prompt
        |
        v
FastAPI returns {answer, sources} to Streamlit
        |
        v
UI displays the answer, with an expandable "Sources" list showing which
document(s) and how close a match they were
```

## 7. How Docker Is Actually Used Here

**The mental shift:** normally you'd install Python, then FastAPI, Streamlit,
Chroma, PyTorch, etc. directly on your laptop, and hope the versions all get
along. Docker replaces that with: define what should be installed in a
`Dockerfile`, and Docker builds an isolated Linux environment containing
exactly that — completely separate from your laptop's own Python.

**Three containers, defined in `docker-compose.yml`:**

| Container | What it runs | Image source |
|---|---|---|
| `ai-hub-app` | FastAPI (port 8000) + Streamlit (port 8501), started together by `start.sh` | Built from `docker/Dockerfile` (your own code) |
| `ai-hub-ollama` | The Qwen LLM, served over its own local API (port 11434) | Official `ollama/ollama` image, pulled from Docker Hub |
| `ai-hub-mongo` | MongoDB, for future chat history | Official `mongo:7` image, pulled from Docker Hub |

**`docker/Dockerfile`** — the recipe for the `app` image:
```
FROM python:3.11-slim         -- start from a minimal Linux + Python image
COPY requirements.txt .       -- copy in the dependency list
RUN pip install ...           -- install everything, baked into the image
COPY backend/ ./backend/      -- copy in your code (overridden by the
COPY ui/ ./ui/                    volume mount during dev, see section 5)
COPY start.sh .
CMD ["./start.sh"]            -- what runs when the container starts
```

**`start.sh`** — since one container needs to run TWO processes (FastAPI and
Streamlit) at once, this script launches both in the background and watches
them; if either crashes, it kills the other rather than leaving a broken
half-running container.

**`docker-compose.yml`** ties all three containers together on a shared
network, so `app` can reach `ollama` by the hostname `ollama` (not
`localhost`) and reach `mongo` by the hostname `mongo` — Docker Compose
handles that internal networking automatically.

**Why Ollama and Mongo are separate containers, not merged into `app`:**
They're not Python dependencies — they're standalone services with their own
processes, their own persistent data, and their own release cycles. Bundling
a database into your application container is an anti-pattern; keeping them
separate means you can restart or scale your app without touching your data.

## 8. How the "Database" (ChromaDB) Actually Works

ChromaDB isn't a traditional database with rows and columns — it's a
**vector database**, purpose-built to store high-dimensional vectors and
search by similarity rather than by exact match.

For every chunk, three things are stored together:
1. **The vector** (384 numbers, from the embedding model) — used for search
2. **The original text** — so you can show the actual content back to the user
3. **Metadata** (`source` filename, `chunk_index`) — used for citations

It's running in **embedded persistent mode** here
(`chromadb.PersistentClient(path=config.CHROMA_DIR)`) — meaning it's not a
separate server process, it's a library running inside the FastAPI process
itself, writing its index to disk at `/app/data/chroma` (which is
volume-mounted, so your ingested data survives container restarts).

**Search mechanism:** when you query, Chroma doesn't compare your question's
vector against every stored vector one by one (too slow at scale) — it uses
an **HNSW index** (Hierarchical Navigable Small World graph), an
approximate-nearest-neighbor algorithm that finds very-likely-closest matches
without checking everything exhaustively. The `hnsw:space: cosine` setting in
`ingestion.get_collection()` tells that index to measure "closeness" using
cosine distance specifically.

## 9. File-by-File Summary

| File | What it does |
|---|---|
| `backend/config.py` | All settings (paths, chunk size, model names, thresholds) in one place, loaded from `.env` |
| `backend/ingestion.py` | The ingestion pipeline (load -> clean -> chunk -> embed -> store) and shared retrieval function |
| `backend/llm.py` | Prompt construction + the call to Ollama for answer generation |
| `backend/main.py` | FastAPI routes: `/documents/upload`, `/documents/search` (debug), `/chat/ask` (full RAG) |
| `ui/app.py` | Streamlit UI: sidebar upload, Chat tab (real answers), Debug tab (raw retrieval) |
| `requirements.txt` | Every Python package needed, one shared list for the whole app container |
| `docker/Dockerfile` | Recipe for building the `app` container image |
| `start.sh` | Launches FastAPI and Streamlit together inside that one container |
| `docker-compose.yml` | Wires up all three containers (`app`, `ollama`, `mongo`) with networking and volumes |
| `.env.example` | Template for local config values |

## 10. Data Flow, All the Way Through (one diagram)

```
                          VS Code (you edit code here)
                                    |
                          (volume-mounted into container)
                                    v
+---------------------------- Docker ------------------------------+
|                                                                    |
|   ai-hub-app container                                            |
|   +-------------+        +----------------------------------+    |
|   |  Streamlit  |--HTTP-->|              FastAPI              |    |
|   |  (8501)     |<--------|              (8000)               |    |
|   +-------------+        +---------------+------------------+    |
|                                            |                       |
|                             +--------------+---------------+       |
|                             v              v               v       |
|                       ingestion.py     ChromaDB        llm.py      |
|                       (chunk/embed)   (vector store)  (prompt +    |
|                                                         Ollama call)|
|                                                             |       |
|   ai-hub-ollama container                                  |       |
|   +----------------------------------------------------------+    |
|   |  Ollama serving qwen2.5:1.5b  (port 11434)                |<---+
|   +----------------------------------------------------------+    |
|                                                                    |
|   ai-hub-mongo container (reserved for chat history, not wired up)|
|   +----------------------------------------------------------+    |
|   |  MongoDB  (port 27017)                                    |    |
|   +----------------------------------------------------------+    |
+--------------------------------------------------------------------+
```

## 11. What's Genuinely Not Built Yet (be upfront about this)

- No authentication/user accounts
- Chat history isn't persisted to MongoDB yet — every question is stateless
- No multi-LLM comparison (only Ollama/Qwen wired up)
- No re-ranking step after retrieval
- No automated tests
- Page-level citation (which page of the PDF) isn't tracked — only which file

Quick reference for your project
Situation	Command
First run	docker compose up --build
Normal start	docker compose up
Run in background	docker compose up -d
Stop (from terminal)	Ctrl + C
Stop and remove containers	docker compose down
Rebuild after changing Dockerfile or requirements.txt	docker compose up --build
View running containers	docker ps
View logs	docker compose logs -f
docker compose restart app
docker-compose restart app

Streamlit:
http://localhost:8501

FastAPI:
http://localhost:8000

FastAPI Health:
http://localhost:8000/health

Ollama:
http://localhost:11434

MongoDB:
mongodb://localhost:27017

My recommended startup checklist

Whenever you begin working on the project:

cd C:\Users\TROR\Desktop\Projects\enterprise-ai-hub

docker compose up -d

docker exec -it ai-hub-app bash

cd /app/backend

python -m vectorstores.cleanup

uvicorn main:app --reload --host 0.0.0.0 --port 8000
1. Open PowerShell

Go to your project:

cd C:\Users\TROR\Desktop\Projects\enterprise-ai-hub
2. Enter the Docker container
docker exec -it ai-hub-app bash
3. Go to the backend
cd /app/backend
4. Run cleanup
python -m vectorstores.cleanup

Expected output:

Removed 0 orphaned FAISS chunks
Removed 0 orphaned ChromaDB chunks

If it says 0, your databases are already synchronized.