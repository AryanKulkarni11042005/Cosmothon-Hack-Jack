"""Retriever for the demo app: query -> bge-small embedding -> FAISS top-k over app/data/index.faiss.

Built by app/build_index.py. Passages go to system_message(now, location, passages) as [(source, title, text), ...]
(CONTRACTS.md §3, k = 3).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
# bge-small-en-v1.5's instruction for short retrieval queries (passages are embedded without it)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Retriever:
    def __init__(self, data: Path = DATA):
        import faiss
        import torch
        from sentence_transformers import SentenceTransformer

        self.meta = json.loads((data / "index_meta.json").read_text())
        self.index = faiss.read_index(str(data / "index.faiss"))
        with open(data / "chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        if self.index.ntotal != len(self.chunks):
            raise ValueError(f"index has {self.index.ntotal} vectors but chunks.jsonl has {len(self.chunks)} rows")
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SentenceTransformer(self.meta["model"], device=device)
        self.search("warm-up")   # first MPS call compiles kernels; keep it out of the first user query

    def search(self, query: str, k: int = 3) -> tuple[list[tuple[float, dict]], float]:
        """Top-k chunks by cosine similarity, and the retrieval time in seconds (embedding + search)."""
        t0 = time.time()
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True)
        scores, ids = self.index.search(q.astype("float32"), k)
        hits = [(float(s), self.chunks[i]) for s, i in zip(scores[0], ids[0]) if i >= 0]
        return hits, time.time() - t0
