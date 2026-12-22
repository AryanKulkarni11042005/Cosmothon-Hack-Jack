"""Central path and runtime configuration for Quasar."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Load simple KEY=VALUE pairs from repo `.env` without overriding real env vars."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            os.environ.setdefault(key, val)


_load_dotenv(REPO_ROOT / ".env")
ASTRO_DATA_DIR = REPO_ROOT / "astro-data"
DATA_V1_DIR = Path(os.getenv("QUASAR_DATA_V1_DIR", ASTRO_DATA_DIR / "data" / "v1" / "data"))
EVAL_V1_DIR = Path(os.getenv("QUASAR_EVAL_V1_DIR", ASTRO_DATA_DIR / "data" / "v1_eval"))
FINGERPRINTS_PATH = Path(
    os.getenv("QUASAR_FINGERPRINTS_PATH", ASTRO_DATA_DIR / "data" / "v1" / "eval_fingerprints.json")
)

CORPUS_CLEAN_PATH = DATA_V1_DIR / "corpus_clean.jsonl"
GENERAL_CHAT_PATH = DATA_V1_DIR / "general_chat.jsonl"
CATALOG_CSV_DIR = Path(os.getenv("QUASAR_CATALOG_CSV_DIR", Path(__file__).resolve().parent / "tools" / "csv"))
BRIGHT_STARS_PATH = Path(os.getenv("QUASAR_BRIGHT_STARS_PATH", CATALOG_CSV_DIR / "bright_stars.csv"))
DEEP_SKY_PATH = Path(os.getenv("QUASAR_DEEP_SKY_PATH", CATALOG_CSV_DIR / "deep_sky.csv"))

SKYFIELD_DIR = Path(os.getenv("QUASAR_SKYFIELD_DIR", REPO_ROOT / "data" / "skyfield"))
RAG_DIR = Path(os.getenv("QUASAR_RAG_DIR", REPO_ROOT / "data" / "rag"))
SFT_DIR = Path(os.getenv("QUASAR_SFT_DIR", REPO_ROOT / "data" / "sft"))
EVAL_OUT_DIR = Path(os.getenv("QUASAR_EVAL_OUT_DIR", REPO_ROOT / "data" / "eval_out"))
MODELS_DIR = Path(os.getenv("QUASAR_MODELS_DIR", REPO_ROOT / "data" / "models"))
CHATS_DB_PATH = Path(os.getenv("QUASAR_CHATS_DB", REPO_ROOT / "data" / "chats.db"))

MODEL_NAME = os.getenv("QUASAR_MODEL_NAME", "Qwen/Qwen3.5-2B")
EMBED_MODEL_NAME = os.getenv("QUASAR_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
# "hybrid" = dense (FAISS) + BM25 fused with Reciprocal Rank Fusion when data/rag/bm25/ exists; "dense" = FAISS only
RETRIEVAL_MODE = os.getenv("QUASAR_RETRIEVAL", "hybrid")
# Chat sends passages if the best dense cosine >= RAG_MIN_SCORE OR the best BM25 score >= RAG_BM25_MIN_SCORE
# (see quasar/rag/gate.py; BM25 threshold 9.0 comes from app/compare_retrieval.py above highest off-topic 8.85).
RAG_MIN_SCORE = float(os.getenv("QUASAR_RAG_MIN_SCORE", "0.70"))
RAG_BM25_MIN_SCORE = float(os.getenv("QUASAR_RAG_BM25_MIN_SCORE", "9.0"))
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "QUASAR_ALLOWED_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5173,http://localhost:5173",
    ).split(",")
    if o.strip()
]
EPHEMERIS_NAME = os.getenv("QUASAR_EPHEMERIS", "de421.bsp")
LLM_BASE_URL = os.getenv("QUASAR_LLM_URL", "http://127.0.0.1:8080/v1")
LLM_API_KEY = os.getenv("QUASAR_LLM_API_KEY", "not-needed")
# Passages per answer: sft_v1 trained both models with k = 3 (CONTRACTS.md section 3).
RAG_K = int(os.getenv("QUASAR_RAG_K", "3"))

# Optional live web search via Tavily (online-only freshness & RAG-miss fallback)
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "").strip()
TAVILY_API_URL = os.getenv("QUASAR_TAVILY_URL", "https://api.tavily.com/search")
TAVILY_TIMEOUT_S = float(os.getenv("QUASAR_TAVILY_TIMEOUT_S", "12.0"))
TAVILY_MAX_RESULTS = int(os.getenv("QUASAR_TAVILY_MAX_RESULTS", str(RAG_K)))

# Chat models the UI can switch between. Each runs in its own llama-server (same flags, different port).
# Both were fine-tuned on the same sft_v1 data, prompt format and tools_v1, so the backend treats them identically.
CHAT_MODELS: dict[str, dict[str, str]] = {
    "2b": {
        "label": "Quasar 2B",
        "description": "Fine-tuned Qwen3.5-2B: better answers",
        "url": LLM_BASE_URL,
        "model": os.getenv("QUASAR_MODEL_NAME", "quasar-2b"),
        "gguf": "data/models/gguf/quasar-2b-Q4_K_M.gguf",
    },
    "0.8b": {
        "label": "Quasar Mini 0.8B",
        "description": "Fine-tuned Qwen3.5-0.8B: faster, runs on phones",
        "url": os.getenv("QUASAR_MINI_LLM_URL", "http://127.0.0.1:8081/v1"),
        "model": os.getenv("QUASAR_MINI_MODEL_NAME", "quasar-mini-0.8b"),
        "gguf": "data/models/quasar-mini/v1/gguf/quasar-mini-0.8b-v1.Q4_K_M.gguf",
    },
}
DEFAULT_CHAT_MODEL = os.getenv("QUASAR_DEFAULT_MODEL", "2b")
