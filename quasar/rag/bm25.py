"""BM25 lexical index over the same chunks as the FAISS index (row i = FAISS id i = line i of chunks.jsonl).

Dense retrieval (bge-small) is good at meaning but weak on exact tokens such as catalog names ("M42", "NGC 1976"),
mission names and numbers; BM25 catches those. The retriever fuses both with Reciprocal Rank Fusion.

    uv run python -m quasar.rag.bm25                 # build data/rag/bm25/ from data/rag/chunks.jsonl
    uv run python -m quasar.rag.bm25 --rag-dir PATH
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import bm25s
import Stemmer

from ..config import RAG_DIR

log = logging.getLogger("rag.bm25")

BM25_SUBDIR = "bm25"
# Index and queries must be tokenized identically: same stopwords, same stemmer.
STOPWORDS = "en"
_STEMMER = Stemmer.Stemmer("english")


def tokenize(texts: list[str], *, return_ids: bool, show_progress: bool = False):
    return bm25s.tokenize(texts, stopwords=STOPWORDS, stemmer=_STEMMER, return_ids=return_ids,
                          show_progress=show_progress)


def bm25_dir(rag_dir: Path) -> Path:
    return Path(rag_dir) / BM25_SUBDIR


def bm25_exists(rag_dir: Path) -> bool:
    return (bm25_dir(rag_dir) / "params.index.json").exists()


def _chunk_text(rec: dict) -> str:
    # Title is part of what people search for ("Orion Nebula") but chunk text may not repeat it.
    title = (rec.get("title") or "").strip()
    text = rec.get("text") or ""
    return f"{title}\n{text}" if title and not text.startswith(title) else text


def build_bm25(rag_dir: Path = RAG_DIR, *, chunks: list[dict] | None = None) -> dict:
    """Build data/rag/bm25/ from chunks (in FAISS order) or from rag_dir/chunks.jsonl."""
    rag_dir = Path(rag_dir)
    t0 = time.time()
    if chunks is None:
        chunks_path = rag_dir / "chunks.jsonl"
        if not chunks_path.exists():
            raise FileNotFoundError(f"{chunks_path} missing: build or pull the FAISS index first")
        with open(chunks_path, encoding="utf-8") as f:
            texts = [_chunk_text(json.loads(line)) for line in f if line.strip()]
    else:
        texts = [_chunk_text(c) for c in chunks]
    if not texts:
        raise RuntimeError("no chunks to index")

    tokens = tokenize(texts, return_ids=True, show_progress=True)
    retriever = bm25s.BM25()  # Lucene BM25, k1=1.5, b=0.75
    retriever.index(tokens, show_progress=True)
    out = bm25_dir(rag_dir)
    out.mkdir(parents=True, exist_ok=True)
    retriever.save(str(out), show_progress=False)

    meta = {
        "n_docs": len(texts),
        "vocab_size": len(tokens.vocab),
        "stopwords": STOPWORDS,
        "stemmer": "snowball-english (PyStemmer)",
        "method": "lucene",
        "k1": 1.5,
        "b": 0.75,
        "fields": "title + text",
        "build_seconds": round(time.time() - t0, 1),
        "bytes": sum(p.stat().st_size for p in out.iterdir() if p.is_file()),
    }
    (out / "bm25_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("BM25: %d docs, vocab %d, %.1f MB in %.0fs -> %s", meta["n_docs"], meta["vocab_size"],
             meta["bytes"] / 1e6, meta["build_seconds"], out)
    return meta


class BM25Index:
    """Memory-mapped BM25 index; search returns (row id, score) pairs with score > 0."""

    def __init__(self, rag_dir: Path = RAG_DIR):
        self.dir = bm25_dir(rag_dir)
        self.model = bm25s.BM25.load(str(self.dir), mmap=True, show_progress=False)
        meta_path = self.dir / "bm25_meta.json"
        self.meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    @property
    def n_docs(self) -> int:
        return int(self.model.scores["num_docs"])

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        q_tokens = tokenize([query], return_ids=False)
        if not q_tokens or not q_tokens[0]:
            return []
        k_eff = min(max(1, k), self.n_docs)
        ids, scores = self.model.retrieve(q_tokens, k=k_eff, show_progress=False)
        # Queries with no known terms still return k rows, all scored 0: drop those.
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if s > 0]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rag-dir", type=Path, default=RAG_DIR)
    args = ap.parse_args()
    print(json.dumps(build_bm25(args.rag_dir), indent=2))


if __name__ == "__main__":
    main()
