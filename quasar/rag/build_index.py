"""Build deployable float16 FAISS index (~100-150k chunks) + BM25 index from astro-data v1 corpus_clean.jsonl."""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from ..config import CORPUS_CLEAN_PATH, EMBED_MODEL_NAME, MODEL_NAME, RAG_DIR
from .bm25 import build_bm25
from .chunker import CHUNK_TOKENS, OVERLAP_TOKENS, chunk_document, get_tokenizer

log = logging.getLogger("rag.build")

TARGET_TOPICS = {"astrophotography", "observing_sky", "telescopes_equipment", "stars", "planets_moons", "galaxies"}
LEVEL_PRIORITY = {"beginner": 0, "intermediate": 1, "research": 2}


def _orbit_priority_key(doc: dict) -> tuple[int, int, int]:
    lvl = LEVEL_PRIORITY.get(doc.get("reading_level", "research"), 2)
    topic_bonus = 0 if doc.get("topic_bucket") in TARGET_TOPICS else 1
    return (lvl, topic_bonus, int(doc.get("n_tokens") or 99999))


def select_and_chunk(
    corpus_path: Path,
    *,
    max_chunks: int = 140_000,
    sample_docs: int | None = None,
    tokenizer=None,
) -> tuple[list[dict], dict]:
    """Keep all NASA/Wikipedia/arXiv, then fill remaining budget with beginner/intermediate ORBIT."""
    tok = tokenizer or get_tokenizer(MODEL_NAME)
    curated: list[dict] = []
    orbit_docs: list[dict] = []

    with open(corpus_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if sample_docs is not None and i >= sample_docs:
                break
            if not line.strip():
                continue
            doc = json.loads(line)
            if doc.get("source") == "orbit":
                orbit_docs.append(doc)
            else:
                curated.append(doc)

    chunks: list[dict] = []
    source_counts = Counter()

    for doc in tqdm(curated, desc="Chunking curated docs (wiki/nasa/arxiv)"):
        for ch in chunk_document(doc, tokenizer=tok, chunk_tokens=CHUNK_TOKENS, overlap_tokens=OVERLAP_TOKENS):
            chunks.append(ch)
            source_counts[ch["source"]] += 1

    orbit_docs.sort(key=_orbit_priority_key)
    for doc in tqdm(orbit_docs, desc="Chunking prioritized ORBIT docs"):
        if len(chunks) >= max_chunks:
            break
        for ch in chunk_document(doc, tokenizer=tok, chunk_tokens=CHUNK_TOKENS, overlap_tokens=OVERLAP_TOKENS):
            chunks.append(ch)
            source_counts[ch["source"]] += 1
            if len(chunks) >= max_chunks:
                break

    stats = {
        "total_chunks": len(chunks),
        "chunks_by_source": dict(source_counts),
        "curated_docs": len(curated),
        "orbit_pool_docs": len(orbit_docs),
    }
    return chunks, stats


def build_faiss_index(
    corpus_path: Path = CORPUS_CLEAN_PATH,
    out_dir: Path = RAG_DIR,
    *,
    embed_model: str = EMBED_MODEL_NAME,
    max_chunks: int = 140_000,
    batch_size: int = 128,
    sample_docs: int | None = None,
    build_bm25_index: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    chunks, stats = select_and_chunk(corpus_path, max_chunks=max_chunks, sample_docs=sample_docs)
    if not chunks:
        raise RuntimeError(f"No chunks produced from {corpus_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Embedding %d chunks with %s on %s", len(chunks), embed_model, device)
    model = SentenceTransformer(embed_model, device=device)

    texts = [c["text"] for c in chunks]
    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype("float32")

    dim = emb.shape[1]
    index = faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)
    index.train(emb)
    index.add(emb)

    index_path = out_dir / "index.faiss"
    chunks_path = out_dir / "chunks.jsonl"
    offsets_path = out_dir / "chunks.offsets.npy"
    meta_path = out_dir / "index_meta.json"

    faiss.write_index(index, str(index_path))

    offsets = np.empty(len(chunks), dtype=np.int64)
    with open(chunks_path, "wb") as f:
        for i, ch in enumerate(chunks):
            offsets[i] = f.tell()
            f.write((json.dumps(ch, ensure_ascii=False) + "\n").encode("utf-8"))
    np.save(offsets_path, offsets)

    meta = {
        **stats,
        "embed_model": embed_model,
        "dim": dim,
        "quantization": "QT_fp16",
        "chunk_tokens": CHUNK_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS,
        "index_bytes": index_path.stat().st_size,
        "chunks_bytes": chunks_path.stat().st_size,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Wrote %s (%.1f MB) and %s (%.1f MB)", index_path, meta["index_bytes"] / 1e6, chunks_path, meta["chunks_bytes"] / 1e6)
    if build_bm25_index:
        meta["bm25"] = build_bm25(out_dir, chunks=chunks)  # same chunk order as the FAISS rows
    return meta


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, default=CORPUS_CLEAN_PATH)
    ap.add_argument("--out-dir", type=Path, default=RAG_DIR)
    ap.add_argument("--max-chunks", type=int, default=140_000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--sample-docs", type=int, default=None, help="Quick smoke test on first N docs")
    ap.add_argument("--no-bm25", action="store_true", help="Skip building the BM25 index (data/rag/bm25/)")
    args = ap.parse_args()
    build_faiss_index(
        args.corpus,
        args.out_dir,
        max_chunks=args.max_chunks,
        batch_size=args.batch_size,
        sample_docs=args.sample_docs,
        build_bm25_index=not args.no_bm25,
    )


if __name__ == "__main__":
    main()
