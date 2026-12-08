"""Unified corpus record:
{id, source, url, title, text, license, attribution, fetched_at, n_chars, n_tokens, meta}

`meta` holds source-specific extras (scores, tags, image credits, ...). NASA records also carry a
top-level boolean `third_party_flag`.
"""
from __future__ import annotations

import hashlib

from .io import now_iso
from .tok import count_tokens

REQUIRED = ("id", "source", "url", "title", "text", "license", "attribution", "fetched_at", "n_chars", "n_tokens")


def make_id(source: str, key: str) -> str:
    return f"{source}-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:16]}"


def make_record(source: str, text: str, *, key: str, url: str | None, title: str | None, license: str,
                attribution: str, meta: dict | None = None, **top) -> dict:
    rec = {"id": make_id(source, key), "source": source, "url": url, "title": title, "text": text,
           "license": license, "attribution": attribution, "fetched_at": now_iso(),
           "n_chars": len(text), "n_tokens": None, **top, "meta": meta or {}}
    return rec


def fill_tokens(records: list[dict], tokenizer_name: str) -> list[dict]:
    counts = count_tokens([r["text"] for r in records], tokenizer_name)
    for r, n in zip(records, counts):
        r["n_tokens"] = n
    return records


def validate(rec: dict) -> None:
    missing = [k for k in REQUIRED if k not in rec]
    if missing:
        raise ValueError(f"record {rec.get('id')} missing fields {missing}")
    if not isinstance(rec["text"], str) or not rec["text"]:
        raise ValueError(f"record {rec['id']} has empty text")
    if rec["n_tokens"] is None:
        raise ValueError(f"record {rec['id']} has no n_tokens")
