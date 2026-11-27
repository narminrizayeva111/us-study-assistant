"""Central settings for the project. Change values here or via environment variables."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")  # reads LLM_API_KEY etc. from .env (never committed)
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"                 # put PDFs / .txt / .md / .html files here
PROCESSED_DIR = DATA_DIR / "processed"
SOURCES_FILE = DATA_DIR / "sources.txt"    # one URL per line (official pages to download)
CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
INDEX_DIR = PROCESSED_DIR / "index"

# Chunking: ~800 characters with 150 characters of overlap between neighbouring chunks
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

# Retrieval
TOP_K = int(os.getenv("TOP_K", 5))
RRF_K = int(os.getenv("RRF_K", 60))           # Reciprocal Rank Fusion constant (hybrid search)
MIN_SCORE = float(os.getenv("MIN_SCORE", 0.82))  # below this E5 similarity the bot says "not found" (calibrated in evaluate)

# Embeddings: "e5" (multilingual neural model, works for English/Russian/Azerbaijani)
# or "tfidf" (simple keyword baseline that needs no download)
EMBEDDER = os.getenv("EMBEDDER", "hybrid")
E5_MODEL = os.getenv("E5_MODEL", "intfloat/multilingual-e5-small")

# LLM: any OpenAI-compatible API (OpenAI, Groq, Google Gemini, local Ollama...).
# Leave LLM_API_KEY empty to run in "retrieval only" mode (no generated answer).
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
