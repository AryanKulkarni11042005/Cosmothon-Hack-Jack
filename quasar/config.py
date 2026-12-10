"""Central path and runtime configuration for Quasar."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
ASTRO_DATA_DIR = REPO_ROOT / "astro-data"
DATA_V1_DIR = Path(os.getenv("QUASAR_DATA_V1_DIR", ASTRO_DATA_DIR / "data" / "v1" / "data"))
EVAL_V1_DIR = Path(os.getenv("QUASAR_EVAL_V1_DIR", ASTRO_DATA_DIR / "data" / "v1_eval"))
FINGERPRINTS_PATH = Path(
    os.getenv("QUASAR_FINGERPRINTS_PATH", ASTRO_DATA_DIR / "data" / "v1" / "eval_fingerprints.json")
)

CORPUS_CLEAN_PATH = DATA_V1_DIR / "corpus_clean.jsonl"
GENERAL_CHAT_PATH = DATA_V1_DIR / "general_chat.jsonl"
BRIGHT_STARS_PATH = DATA_V1_DIR / "bright_stars.csv"
DEEP_SKY_PATH = DATA_V1_DIR / "deep_sky.csv"

SKYFIELD_DIR = Path(os.getenv("QUASAR_SKYFIELD_DIR", REPO_ROOT / "data" / "skyfield"))
RAG_DIR = Path(os.getenv("QUASAR_RAG_DIR", REPO_ROOT / "data" / "rag"))
SFT_DIR = Path(os.getenv("QUASAR_SFT_DIR", REPO_ROOT / "data" / "sft"))
EVAL_OUT_DIR = Path(os.getenv("QUASAR_EVAL_OUT_DIR", REPO_ROOT / "data" / "eval_out"))
MODELS_DIR = Path(os.getenv("QUASAR_MODELS_DIR", REPO_ROOT / "data" / "models"))
CHATS_DB_PATH = Path(os.getenv("QUASAR_CHATS_DB", REPO_ROOT / "data" / "chats.db"))

MODEL_NAME = os.getenv("QUASAR_MODEL_NAME", "Qwen/Qwen3.5-2B")
EMBED_MODEL_NAME = os.getenv("QUASAR_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EPHEMERIS_NAME = os.getenv("QUASAR_EPHEMERIS", "de421.bsp")
LLM_BASE_URL = os.getenv("QUASAR_LLM_URL", "http://127.0.0.1:8080/v1")
LLM_API_KEY = os.getenv("QUASAR_LLM_API_KEY", "not-needed")
