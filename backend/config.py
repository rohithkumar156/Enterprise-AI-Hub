"""
Central place for all configuration.
Keeping this separate (instead of scattering os.environ calls everywhere)
is a small thing, but it's exactly the kind of "why did you structure it
this way" question that comes up in interviews.
"""

from pathlib import Path
import os

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"

UPLOAD_DIR = os.getenv("UPLOAD_DIR", str(DATA_DIR / "uploads"))
CHROMA_DIR = os.getenv("CHROMA_DIR", str(DATA_DIR / "chroma"))
FAISS_DIR = os.getenv("FAISS_DIR", str(DATA_DIR / "faiss"))

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "enterprise_ai_hub")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        f"CHUNK_OVERLAP ({CHUNK_OVERLAP}) must be smaller than CHUNK_SIZE "
        f"({CHUNK_SIZE}). Check your .env file."
    )

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "documents")
VECTOR_DB = os.getenv("VECTOR_DB", "chromadb")

TOP_K = int(os.getenv("TOP_K", "5"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "1.0"))
STRONG_MATCH_THRESHOLD = float(os.getenv("STRONG_MATCH_THRESHOLD", "0.80"))

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")

# If PyPDF extracts fewer than this many characters per page on average,
# the PDF is treated as scanned/image-based and OCR runs instead.
MIN_TEXT_CHARS_PER_PAGE = int(os.getenv("MIN_TEXT_CHARS_PER_PAGE", "20"))

# --- LLM provider selection ---
LLM_PROVIDER = os.getenv(
    "LLM_PROVIDER", "ollama"
).lower()  # ollama | openai | claude | gemini

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-3-5-haiku-20241022")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")


def _require_env(name: str, value: str | None) -> str:
    if not value:
        raise ValueError(
            f"{name} is required for LLM_PROVIDER={LLM_PROVIDER}. "
            f"Set {name} in your .env file."
        )
    return value


if LLM_PROVIDER not in {"ollama", "openai", "claude", "gemini"}:
    raise ValueError(
        f"Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. Choose from: "
        "ollama, openai, claude, gemini."
    )

if LLM_PROVIDER == "openai":
    OPENAI_API_KEY = _require_env("OPENAI_API_KEY", OPENAI_API_KEY)
elif LLM_PROVIDER == "claude":
    ANTHROPIC_API_KEY = _require_env("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY)
elif LLM_PROVIDER == "gemini":
    GEMINI_API_KEY = _require_env("GEMINI_API_KEY", GEMINI_API_KEY)

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)
os.makedirs(FAISS_DIR, exist_ok=True)
