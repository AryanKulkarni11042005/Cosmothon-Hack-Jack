"""Build the RAG index for the demo app: chunks of corpus_clean.jsonl (release v1) -> bge-small embeddings -> FAISS.

    python app/build_index.py                       # Wikipedia + NASA (non-research) + ORBIT (beginner)
    python app/build_index.py --sources wikipedia nasa
    python app/build_index.py --bm25-only          # (re)build only the BM25 index from an existing chunks.jsonl

Input:  astro-data/data/processed/corpus_clean.jsonl (download v1/data/corpus_clean.jsonl from the private HF dataset
        AryanKulkarni1104/quasar-astro-data; never the -eval repo)
Output: app/data/index.faiss (IndexFlatIP over L2-normalised vectors = cosine similarity)
        app/data/chunks.jsonl (one row per vector, same order: id, doc_id, source, title, text)
        app/data/index_meta.json (settings + counts)
        app/data/bm25/ (bm25s index over the same chunks, same row order; "title. text", lowercased, English
                        stopwords (bm25s "en_plus"), PyStemmer English stemming)

Passages match the ones the model was trained on (training/gen_sft.py, --passage-chars 1900): same text normalisation
(section headings dropped, whitespace collapsed), same title clean-up, cut on sentence boundaries, ~1,900 chars.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO / "astro-data" / "data" / "processed" / "corpus_clean.jsonl"
OUT = Path(__file__).resolve().parent / "data"
MODEL = "BAAI/bge-small-en-v1.5"
SENT_RE = re.compile(r"(?<=[.!?])\s+")
BM25_STOPWORDS = "en_plus"   # bm25s list (179 words, NLTK-style); "en" (33 words) keeps "what/who/how/me/about"
BM25_STEMMER = "english"     # PyStemmer (Snowball)


def bm25_text(row: dict) -> str:
    """What BM25 indexes for a chunk: the title helps exact-name queries (e.g. "M42", "Proxima Centauri b")."""
    return f"{row['title']}. {row['text']}"


def build_bm25(rows: list[dict], out: Path) -> dict:
    """bm25s index over the chunks, row i = chunk i of chunks.jsonl. Returns its meta for index_meta.json."""
    import bm25s
    import Stemmer

    t0 = time.time()
    tokens = bm25s.tokenize([bm25_text(r) for r in rows], lower=True, stopwords=BM25_STOPWORDS,
                            stemmer=Stemmer.Stemmer(BM25_STEMMER), show_progress=False)
    bm25 = bm25s.BM25()   # defaults: Lucene variant, k1=1.5, b=0.75
    bm25.index(tokens, show_progress=False)
    bm25.save(str(out / "bm25"), show_progress=False)
    meta = {"library": "bm25s", "docs": len(rows), "vocab": len(tokens.vocab), "text": "title. text",
            "stopwords": BM25_STOPWORDS, "stemmer": f"PyStemmer {BM25_STEMMER}", "method": "lucene k1=1.5 b=0.75",
            "seconds": round(time.time() - t0, 1)}
    print(f"bm25: {meta}")
    return meta


def keep(r: dict, sources: set[str]) -> bool:
    s, lvl = r["source"], r.get("reading_level")
    if s not in sources:
        return False
    if s in ("wikipedia", "nasa"):
        return lvl != "research"
    if s == "orbit":
        return lvl == "beginner"
    return False


def clean_title(t: str | None) -> str:
    # same as training/gen_sft.py load_seed_docs
    return re.sub(r"\s+", " ", (t or "").replace("NASA Science | ", "")).strip() or "web"


def normalise(text: str) -> str:
    # same as training/make_smoke_data.py passage(): drop "== Heading ==" lines, collapse whitespace
    return re.sub(r"\s+", " ", re.sub(r"^=+.*?=+\s*$", " ", text, flags=re.M)).strip()


def chunk(text: str, size: int, overlap: int, min_chars: int) -> list[str]:
    """Greedy sentence packing up to `size` chars; each chunk starts with the last ~`overlap` chars of whole
    sentences from the previous one. Sentences longer than `size` are split on spaces."""
    sents = []
    for s in SENT_RE.split(text):
        while len(s) > size:
            cut = s[:size].rsplit(" ", 1)[0] or s[:size]
            sents.append(cut)
            s = s[len(cut):].lstrip()
        if s:
            sents.append(s)
    chunks, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s])) > size:
            chunks.append(" ".join(cur))
            tail, n = [], 0
            for prev in reversed(cur):          # carry whole trailing sentences, up to ~overlap chars
                if n + len(prev) > overlap:
                    break
                tail.insert(0, prev)
                n += len(prev) + 1
            cur = tail
        cur.append(s)
    if cur:
        last = " ".join(cur)
        if not chunks or len(last) >= min_chars:
            chunks.append(last)
    return [c for c in chunks if len(c) >= min_chars] or chunks[:1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", default=["wikipedia", "nasa", "orbit"])
    ap.add_argument("--chunk-chars", type=int, default=1900)
    ap.add_argument("--overlap-chars", type=int, default=200)
    ap.add_argument("--min-chars", type=int, default=300, help="drop tail chunks shorter than this (training: 300)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--bm25-only", action="store_true", help="rebuild app/data/bm25 from the existing chunks.jsonl")
    args = ap.parse_args()
    if args.bm25_only:
        with open(OUT / "chunks.jsonl", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        meta = json.loads((OUT / "index_meta.json").read_text())
        meta["bm25"] = build_bm25(rows, OUT)
        (OUT / "index_meta.json").write_text(json.dumps(meta, indent=1))
        return
    if not CORPUS.exists():
        raise SystemExit(f"missing {CORPUS}: download v1/data/corpus_clean.jsonl from AryanKulkarni1104/quasar-astro-data")

    import faiss
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    rows, docs, skipped_lists = [], 0, 0
    with open(CORPUS, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if not keep(r, set(args.sources)):
                continue
            title = clean_title(r.get("title"))
            if title.lower().startswith("list of"):   # training skips these too
                skipped_lists += 1
                continue
            docs += 1
            for i, c in enumerate(chunk(normalise(r["text"]), args.chunk_chars, args.overlap_chars, args.min_chars)):
                rows.append({"id": f"{r['id']}#c{i}", "doc_id": r["id"], "source": r["source"], "title": title,
                             "text": c})
    t_chunk = time.time() - t0
    per_src = {s: sum(r["source"] == s for r in rows) for s in args.sources}
    print(f"{docs} docs -> {len(rows)} chunks {per_src} (skipped {skipped_lists} 'List of' pages) in {t_chunk:.0f}s")

    # NVIDIA GPU (e.g. RTX 3050) > Apple Silicon > CPU
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(MODEL, device=device)
    print(f"embedding with {MODEL} on {device} (max_seq_length {model.max_seq_length})")
    # longest first: batches of similar length waste less padding
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["text"]))
    t1 = time.time()
    emb = model.encode([rows[i]["text"] for i in order], batch_size=args.batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=True).astype("float32")
    vecs = np.empty_like(emb)
    vecs[order] = emb
    t_embed = time.time() - t1

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    OUT.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(OUT / "index.faiss"))
    with open(OUT / "chunks.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    bm25_meta = build_bm25(rows, OUT)
    meta = {"model": MODEL, "device": device, "sources": args.sources, "chunk_chars": args.chunk_chars,
            "overlap_chars": args.overlap_chars, "min_chars": args.min_chars, "docs": docs, "chunks": len(rows),
            "chunks_per_source": per_src, "skipped_list_pages": skipped_lists, "dim": int(vecs.shape[1]),
            "chunk_seconds": round(t_chunk, 1), "embed_seconds": round(t_embed, 1),
            "total_seconds": round(time.time() - t0, 1), "corpus": str(CORPUS.relative_to(REPO)), "bm25": bm25_meta}
    (OUT / "index_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))
    print(f"index.faiss {(OUT / 'index.faiss').stat().st_size / 1e6:.1f} MB, "
          f"chunks.jsonl {(OUT / 'chunks.jsonl').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
