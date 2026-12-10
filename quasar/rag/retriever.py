"""FAISS float16 retriever with byte-offset chunk lookup (minimal RAM)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from ..config import EMBED_MODEL_NAME, RAG_DIR

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Retriever:
    def __init__(self, rag_dir: Path = RAG_DIR, embed_model: str | None = None):
        self.rag_dir = Path(rag_dir)
        meta_path = self.rag_dir / "index_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.embed_model_name = embed_model or meta.get("embed_model") or EMBED_MODEL_NAME
        self.index = faiss.read_index(str(self.rag_dir / "index.faiss"))
        self.offsets = np.load(self.rag_dir / "chunks.offsets.npy")
        self.chunks_path = self.rag_dir / "chunks.jsonl"
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(self.embed_model_name, device=device)

    @property
    def n_chunks(self) -> int:
        return int(self.index.ntotal)

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        q = (query or "").strip()
        if not q or self.n_chunks == 0:
            return []
        prompt = f"{BGE_QUERY_PREFIX}{q}" if "bge" in self.embed_model_name.lower() else q
        vec = self.model.encode([prompt], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        k_eff = min(max(1, k), self.n_chunks)
        scores, ids = self.index.search(vec, k_eff)

        results: list[dict] = []
        with open(self.chunks_path, "rb") as f:
            for score, idx in zip(scores[0], ids[0]):
                if idx < 0 or idx >= len(self.offsets):
                    continue
                f.seek(int(self.offsets[idx]))
                rec = json.loads(f.readline().decode("utf-8"))
                rec["score"] = round(float(score), 4)
                results.append(rec)
        return results


@lru_cache(maxsize=2)
def get_retriever(rag_dir: str = str(RAG_DIR)) -> Retriever:
    return Retriever(Path(rag_dir))


def retrieve(query: str, k: int = 5, *, rag_dir: Path = RAG_DIR) -> list[dict]:
    return get_retriever(str(rag_dir)).retrieve(query, k=k)
