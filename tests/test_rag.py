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
