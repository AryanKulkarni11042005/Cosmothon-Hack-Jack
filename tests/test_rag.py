"""Tests for RAG chunker, FAISS index building, retrieval, and recall@5 evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from quasar.rag.chunker import chunk_document, split_sections


class _FakeTokenizer:
    """Whitespace token proxy for deterministic unit tests without network HF calls."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"w{i}" for i in ids)


def test_wikipedia_plain_heading_splitting():
    text = (
        "Orion Nebula is a diffuse nebula in the Milky Way.\n\n"
        "Physical characteristics\n"
        "The nebula is visible to the naked eye as the middle star in Orion's sword.\n\n"
        "History of observation\n"
        "Nicolas-Claude Fabri de Peiresc recorded it in 1610."
    )
    sections = split_sections("wikipedia", text)
    assert len(sections) == 3
    assert sections[1].startswith("Physical characteristics\n")
    assert sections[2].startswith("History of observation\n")


def test_chunk_document_preserves_metadata_and_windows():
    doc = {
        "id": "orbit-test123",
        "source": "orbit",
        "title": "Test Doc",
        "url": "https://example.org/test",
        "license": "Apache-2.0",
        "attribution": "Test",
        "reading_level": "beginner",
        "topic_bucket": "stars",
        "text": " ".join(f"word{i}" for i in range(600)),
    }
    chunks = chunk_document(doc, tokenizer=_FakeTokenizer(), chunk_tokens=200, overlap_tokens=40)
    assert len(chunks) >= 3
    assert chunks[0]["chunk_id"] == "orbit-test123#0"
    assert chunks[0]["reading_level"] == "beginner"
    assert chunks[0]["license"] == "Apache-2.0"


def test_faiss_build_and_retrieve_smoke(tmp_path: Path, monkeypatch):
    # Create tiny local corpus + mock SentenceTransformer so test is fast and offline.
    corpus = tmp_path / "corpus.jsonl"
    docs = [
        {
            "id": "wiki-1",
            "source": "wikipedia",
            "title": "Mars",
            "url": "https://en.wikipedia.org/wiki/Mars",
            "license": "CC BY-SA 4.0",
            "attribution": "Wiki",
            "reading_level": "beginner",
            "topic_bucket": "planets_moons",
            "n_tokens": 20,
            "text": "Mars appears red because of iron oxide rust dust on its surface.",
        },
        {
            "id": "nasa-1",
            "source": "nasa",
            "title": "Orion Nebula",
            "url": "https://science.nasa.gov/m42",
            "license": "NASA",
            "attribution": "NASA",
            "reading_level": "beginner",
            "topic_bucket": "stars",
            "n_tokens": 20,
            "text": "The Orion Nebula M42 is a bright stellar nursery visible to the naked eye.",
        },
    ]
    corpus.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")

    class _MockST:
        def __init__(self, *a, **kw):
            pass

        def encode(self, texts, normalize_embeddings=True, **kw):
            vecs = []
            for t in texts:
                low = t.lower()
                v = np.array([
                    1.0 if ("mars" in low or "red" in low or "iron" in low) else 0.05,
                    1.0 if ("orion" in low or "nebula" in low or "m42" in low) else 0.05,
                    0.1,
                    0.1,
                ], dtype="float32")
                if normalize_embeddings:
                    v = v / np.linalg.norm(v)
                vecs.append(v)
            return np.stack(vecs)

    import quasar.rag.build_index as bi
    import quasar.rag.retriever as ret_mod

    monkeypatch.setattr(bi, "SentenceTransformer", _MockST)
    monkeypatch.setattr(ret_mod, "SentenceTransformer", _MockST)
    monkeypatch.setattr(bi, "get_tokenizer", lambda *a, **kw: _FakeTokenizer())

    rag_dir = tmp_path / "rag"
    meta = bi.build_faiss_index(corpus, rag_dir, max_chunks=50, batch_size=8)
    assert meta["total_chunks"] == 2
    assert (rag_dir / "index.faiss").exists()

    retriever = ret_mod.Retriever(rag_dir)
    hits = retriever.retrieve("Why is Mars red?", k=1)
    assert len(hits) == 1
    assert hits[0]["doc_id"] == "wiki-1"


def test_rrf_fuse_prefers_items_ranked_high_in_both_lists():
    from quasar.rag.retriever import rrf_fuse

    fused = rrf_fuse([[1, 2, 3], [3, 1, 4]], k=3)
    ids = [i for i, _ in fused]
    assert ids[0] == 1  # rank 1 + rank 2 beats rank 3 + rank 1
    assert set(ids) == {1, 3, 2}
    assert fused[0][1] == 1 / 61 + 1 / 62


def test_bm25_build_and_search(tmp_path: Path):
    from quasar.rag.bm25 import BM25Index, bm25_exists, build_bm25

    chunks = [
        {"title": "Mars", "text": "Mars appears red because of iron oxide dust."},
        {"title": "Orion Nebula", "text": "M42 is a bright stellar nursery in Orion's sword."},
        {"title": "Jupiter", "text": "Jupiter is the largest planet in the Solar System."},
    ]
    meta = build_bm25(tmp_path, chunks=chunks)
    assert meta["n_docs"] == 3
    assert bm25_exists(tmp_path)

    idx = BM25Index(tmp_path)
    assert idx.n_docs == 3
    assert idx.search("Tell me about M42", k=2)[0][0] == 1
    assert idx.search("Orion Nebula", k=3)[0][0] == 1  # title is indexed too
    assert idx.search("zzzunknownword", k=3) == []      # no known terms -> nothing, not k zero-score rows


def test_hybrid_retriever_reports_mode_and_scores(tmp_path: Path, monkeypatch):
    """build_faiss_index also writes the BM25 index; Retriever then runs hybrid and keeps the dense cosine score."""
    corpus = tmp_path / "corpus.jsonl"
    docs = [
        {"id": "wiki-1", "source": "wikipedia", "title": "Mars", "url": "", "license": "", "attribution": "",
         "reading_level": "beginner", "topic_bucket": "planets_moons", "n_tokens": 20,
         "text": "Mars appears red because of iron oxide rust dust on its surface."},
        {"id": "nasa-1", "source": "nasa", "title": "NGC 7000", "url": "", "license": "", "attribution": "",
         "reading_level": "beginner", "topic_bucket": "stars", "n_tokens": 20,
         "text": "NGC 7000 is the North America Nebula in Cygnus."},
    ]
    corpus.write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")

    class _FlatST:  # every text embeds to the same vector, so only BM25 can tell the chunks apart
        def __init__(self, *a, **kw):
            pass

        def encode(self, texts, normalize_embeddings=True, **kw):
            return np.tile(np.array([[0.5, 0.5, 0.5, 0.5]], dtype="float32"), (len(texts), 1))

    import quasar.rag.build_index as bi
    import quasar.rag.retriever as ret_mod

    monkeypatch.setattr(bi, "SentenceTransformer", _FlatST)
    monkeypatch.setattr(ret_mod, "SentenceTransformer", _FlatST)
    monkeypatch.setattr(bi, "get_tokenizer", lambda *a, **kw: _FakeTokenizer())

    rag_dir = tmp_path / "rag"
    meta = bi.build_faiss_index(corpus, rag_dir, max_chunks=50, batch_size=8)
    assert meta["bm25"]["n_docs"] == 2

    hybrid = ret_mod.Retriever(rag_dir, mode="hybrid")
    assert hybrid.mode == "hybrid"
    hits = hybrid.retrieve("What is NGC 7000?", k=2)
    assert hits[0]["doc_id"] == "nasa-1"
    assert hits[0]["retrieval"] == "hybrid"
    assert hits[0]["bm25_score"] > 0
    assert abs(hits[0]["score"] - 1.0) < 1e-3  # cosine of identical unit vectors

    dense = ret_mod.Retriever(rag_dir, mode="dense")
    assert dense.mode == "dense"
    assert dense.retrieve("What is NGC 7000?", k=1)[0]["retrieval"] == "dense"
    hybrid.close()
    dense.close()


def test_relevant_passages_hybrid_bm25_gate():
    from quasar.rag.gate import relevant_passages

    exact_catalog = [{"text": "NGC 7000", "score": 0.62, "bm25_score": 11.4}]
    weak_noise = [{"text": "random text", "score": 0.62, "bm25_score": 4.2}]
    strong_dense = [{"text": "Orion Nebula", "score": 0.81, "bm25_score": 1.0}]

    assert relevant_passages(exact_catalog, min_score=0.70, bm25_min_score=9.0) == exact_catalog
    assert relevant_passages(weak_noise, min_score=0.70, bm25_min_score=9.0) == []
    assert relevant_passages(strong_dense, min_score=0.70, bm25_min_score=9.0) == strong_dense
