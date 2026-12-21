"""Hybrid retriever: FAISS float16 dense search + BM25 lexical search, fused with Reciprocal Rank Fusion.

Chunks are looked up by byte offset (minimal RAM). Row i of index.faiss, line i of chunks.jsonl and BM25 doc i are the
same chunk. Without data/rag/bm25/ (or with QUASAR_RETRIEVAL=dense) retrieval is dense-only, as before.

Each result keeps the chunk fields plus:
  score       cosine similarity to the query (dense), also for chunks found only by BM25
  bm25_score  BM25 score, or None if BM25 did not return the chunk
  rrf_score   fused rank score (hybrid mode only)
  retrieval   "hybrid" or "dense"
"""
from __future__ import annotations

import contextlib
import json
import logging
import threading
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from ..config import EMBED_MODEL_NAME, RAG_DIR, RETRIEVAL_MODE
from .bm25 import BM25Index, bm25_exists

log = logging.getLogger("rag.retriever")

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RRF_K = 60            # standard RRF constant (Cormack et al. 2009)
CANDIDATES_MIN = 50   # candidates taken from each retriever before fusion


def rrf_fuse(ranked_lists: list[list[int]], k: int, rrf_k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (rrf_k + rank), rank starting at 1."""
    fused: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:k]


class Retriever:
    def __init__(self, rag_dir: Path = RAG_DIR, embed_model: str | None = None, mode: str | None = None):
        self.rag_dir = Path(rag_dir)
        meta_path = self.rag_dir / "index_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.embed_model_name = embed_model or meta.get("embed_model") or EMBED_MODEL_NAME
        self.index = faiss.read_index(str(self.rag_dir / "index.faiss"))
        self.offsets = np.load(self.rag_dir / "chunks.offsets.npy")
        self.chunks_path = self.rag_dir / "chunks.jsonl"
        self._chunks_lock = threading.Lock()
        self._chunks_file = self.chunks_path.open("rb")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = SentenceTransformer(self.embed_model_name, device=device)

        requested = (mode or RETRIEVAL_MODE).lower()
        if requested not in ("hybrid", "dense"):
            raise ValueError(f"retrieval mode must be 'hybrid' or 'dense', got {requested!r}")
        self.bm25: BM25Index | None = None
        if requested == "hybrid":
            if bm25_exists(self.rag_dir):
                self.bm25 = BM25Index(self.rag_dir)
                if self.bm25.n_docs != self.n_chunks:
                    raise ValueError(f"BM25 index has {self.bm25.n_docs} docs but FAISS has {self.n_chunks}: "
                                     f"rebuild with `python -m quasar.rag.bm25`")
            else:
                log.warning("No BM25 index in %s: dense-only retrieval (build: python -m quasar.rag.bm25)",
                            self.rag_dir / "bm25")
        self.mode = "hybrid" if self.bm25 is not None else "dense"

    @property
    def n_chunks(self) -> int:
        return int(self.index.ntotal)

    def _embed(self, q: str) -> np.ndarray:
        prompt = f"{BGE_QUERY_PREFIX}{q}" if "bge" in self.embed_model_name.lower() else q
        return self.model.encode([prompt], normalize_embeddings=True, convert_to_numpy=True).astype("float32")

    def close(self) -> None:
        with self._chunks_lock:
            fh = getattr(self, "_chunks_file", None)
            if fh is not None and not fh.closed:
                fh.close()
                self._chunks_file = None

    def __del__(self) -> None:
        with contextlib.suppress(OSError, AttributeError):
            self.close()

    def _read_chunk(self, idx: int) -> dict:
        with self._chunks_lock:
            if self._chunks_file is None or self._chunks_file.closed:
                self._chunks_file = self.chunks_path.open("rb")
            self._chunks_file.seek(int(self.offsets[idx]))
            return json.loads(self._chunks_file.readline().decode("utf-8"))

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        q = (query or "").strip()
        if not q or self.n_chunks == 0:
            return []
        k_eff = min(max(1, k), self.n_chunks)
        vec = self._embed(q)

        if self.bm25 is None:
            scores, ids = self.index.search(vec, k_eff)
            picked = [(int(i), None) for i in ids[0] if 0 <= i < len(self.offsets)]
            dense = {int(i): float(s) for s, i in zip(scores[0], ids[0])}
            bm25: dict[int, float] = {}
        else:
            n_cand = min(max(CANDIDATES_MIN, 10 * k_eff), self.n_chunks)
            scores, ids = self.index.search(vec, n_cand)
            dense = {int(i): float(s) for s, i in zip(scores[0], ids[0]) if 0 <= i < len(self.offsets)}
            bm25 = dict(self.bm25.search(q, n_cand))
            dense_rank = [i for i in ids[0].tolist() if i in dense]
            bm25_rank = sorted(bm25, key=lambda i: -bm25[i])
            picked = rrf_fuse([dense_rank, bm25_rank], k_eff)

        results: list[dict] = []
        for idx, rrf in picked:
            rec = self._read_chunk(idx)
            cos = dense.get(idx)
            if cos is None:  # found only by BM25: report its real cosine similarity too
                cos = float(self.index.reconstruct(idx) @ vec[0])
            rec["score"] = round(cos, 4)
            rec["bm25_score"] = round(bm25[idx], 4) if idx in bm25 else None
            if rrf is not None:
                rec["rrf_score"] = round(rrf, 5)
            rec["retrieval"] = self.mode
            results.append(rec)
        return results


@lru_cache(maxsize=2)
def get_retriever(rag_dir: str = str(RAG_DIR)) -> Retriever:
    return Retriever(Path(rag_dir))


def retrieve(query: str, k: int = 5, *, rag_dir: Path = RAG_DIR) -> list[dict]:
    return get_retriever(str(rag_dir)).retrieve(query, k=k)
