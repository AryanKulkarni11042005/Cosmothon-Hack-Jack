"""Retriever for the demo app: hybrid search (bge-small + FAISS, and BM25) over the chunks from app/build_index.py.

    hybrid: FAISS top-20 (query embedded with bge's query instruction) + BM25 top-20 (bm25s, same tokenisation as the
            index), merged with reciprocal rank fusion: fused(d) = sum over lists of 1 / (RRF_K + rank), RRF_K = 60
    vector: FAISS only (for comparison)

Passages go to system_message(now, location, passages) as [(source, title, text), ...] (CONTRACTS.md §3, k = 3).
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
# bge-small-en-v1.5's instruction for short retrieval queries (passages are embedded without it). BM25 gets the raw query.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CANDIDATES = 20   # top-n from each retriever before fusion
RRF_K = 60
# Query-time dedupe: drop a candidate whose word 5-grams are >= 60% contained in a higher-ranked kept one (or vice
# versa): containment = |A & B| / min(|A|, |B|). Jaccard misses copies of one article with different boilerplate tails
# (the two "It's the brightest planet" ORBIT copies: Jaccard 0.50, containment 0.87).
DEDUP_CONTAINMENT = 0.6
_WORD = re.compile(r"\w+")


def shingles(text: str, n: int = 5) -> set[str]:
    w = _WORD.findall(text.lower())
    return {" ".join(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def containment(a: set, b: set) -> float:
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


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
        # NVIDIA GPU (e.g. RTX 3050) > Apple Silicon > CPU
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = SentenceTransformer(self.meta["model"], device=device)

        self.bm25 = None
        if (data / "bm25" / "params.index.json").exists():
            import bm25s
            import Stemmer

            self.bm25 = bm25s.BM25.load(str(data / "bm25"), show_progress=False)
            n_docs = self.bm25.scores["num_docs"]
            if n_docs != len(self.chunks):
                raise ValueError(f"BM25 index has {n_docs} docs but chunks.jsonl has {len(self.chunks)} rows: rebuild "
                                 "with python app/build_index.py --bm25-only")
            bm = self.meta.get("bm25", {})
            self._bm25s, self._stopwords = bm25s, bm.get("stopwords", "en_plus")
            self._stemmer = Stemmer.Stemmer(bm.get("stemmer", "PyStemmer english").split()[-1])
        self.search("warm-up")   # first GPU call initialises kernels; keep it out of the first user query

    @property
    def has_bm25(self) -> bool:
        return self.bm25 is not None

    def _vector(self, query: str, n: int) -> list[tuple[int, float]]:
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True)
        scores, ids = self.index.search(q.astype("float32"), n)
        return [(int(i), float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]

    def _bm25(self, query: str, n: int) -> list[tuple[int, float]]:
        toks = self._bm25s.tokenize([query], lower=True, stopwords=self._stopwords, stemmer=self._stemmer,
                                    return_ids=False, show_progress=False)
        if not toks[0]:   # only stopwords (e.g. "who are you?"): nothing to match
            return []
        ids, scores = self.bm25.retrieve(toks, k=n, show_progress=False)
        # bm25s fills k with zero-score docs when fewer match; those aren't matches
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if s > 0]

    def search(self, query: str, k: int = 3, mode: str = "hybrid") -> dict:
        """Top-k chunks. mode "hybrid" (RRF of vector + BM25) or "vector".

        Returns {"hits": [{"chunk", "vec_rank", "vec_score", "bm25_rank", "bm25_score", "fused"}, ...],
                 "dropped": [{"chunk_id", "dup_of" (1-based hit), "containment", "jaccard"}, ...] near-dups skipped,
                 "best_vec": top-1 cosine, "best_bm25": top-1 BM25 score (None in vector mode),
                 "ms": {"vector": ..., "bm25": ..., "total": ...}, "mode": mode}
        Ranks are 1-based within each retriever's top-20 (None = not in that list)."""
        if mode == "hybrid" and not self.has_bm25:
            mode = "vector"
        t0 = time.time()
        vec = self._vector(query, CANDIDATES)
        t1 = time.time()
        bm = self._bm25(query, CANDIDATES) if mode == "hybrid" else []
        t2 = time.time()
        rows: dict[int, dict] = {}
        empty = {"vec_rank": None, "vec_score": None, "bm25_rank": None, "bm25_score": None}
        for rank, (i, s) in enumerate(vec, 1):
            rows.setdefault(i, dict(empty)).update(vec_rank=rank, vec_score=s)
        for rank, (i, s) in enumerate(bm, 1):
            rows.setdefault(i, dict(empty)).update(bm25_rank=rank, bm25_score=s)
        for r in rows.values():
            r["fused"] = sum(1 / (RRF_K + rk) for rk in (r["vec_rank"], r["bm25_rank"]) if rk is not None)
        if mode == "vector":   # plain cosine order
            order = sorted(rows, key=lambda i: -rows[i]["vec_score"])
        else:                  # RRF; ties broken by the vector rank
            order = sorted(rows, key=lambda i: (-rows[i]["fused"], rows[i]["vec_rank"] or 10**6))
        # Query-time dedupe (no index change): walk the fused order, keep a candidate only if it is not a near-duplicate
        # (word 5-gram containment >= DEDUP_CONTAINMENT) of one already kept; stop at k. Neighbouring chunks of the same
        # doc are kept: they share only the ~200-char overlap and often carry the context the other one lacks.
        hits, dropped, kept_sh = [], [], []
        for i in order:
            sh = shingles(self.chunks[i]["text"])
            dup = max(((containment(sh, ks), n) for n, ks in enumerate(kept_sh)), default=(0.0, None))
            if dup[0] >= DEDUP_CONTAINMENT:
                dropped.append({"chunk_id": self.chunks[i]["id"], "dup_of": dup[1] + 1, "containment": round(dup[0], 3),
                                "jaccard": round(jaccard(sh, kept_sh[dup[1]]), 3)})
                continue
            hits.append({"chunk": self.chunks[i], **rows[i]})
            kept_sh.append(sh)
            if len(hits) == k:
                break
        return {"hits": hits, "dropped": dropped, "best_vec": vec[0][1] if vec else None,
                "best_bm25": (bm[0][1] if bm else 0.0) if mode == "hybrid" else None, "mode": mode,
                "ms": {"vector": (t1 - t0) * 1000, "bm25": (t2 - t1) * 1000, "total": (time.time() - t0) * 1000}}
