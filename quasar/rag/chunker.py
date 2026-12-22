"""Token-aware chunker (512 tokens, 64 overlap) handling Wikipedia's plain-text headings."""
from __future__ import annotations

import re
from functools import lru_cache

from ..config import MODEL_NAME

CHUNK_TOKENS = 512
OVERLAP_TOKENS = 64
MIN_CHUNK_TOKENS = 32

_SENTENCE_END = re.compile(r"[.!?;:,\"')\]\u201d]$")


@lru_cache(maxsize=1)
def get_tokenizer(model_name: str = MODEL_NAME):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def _is_heading_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 80:
        return False
    words = s.split()
    if not (1 <= len(words) <= 10):
        return False
    if _SENTENCE_END.search(s):
        return False
    return s[0].isupper() or s[0].isdigit()


def split_sections(source: str, text: str) -> list[str]:
    """Split Wikipedia/NASA text on standalone section headings before token windowing."""
    if source not in ("wikipedia", "nasa"):
        return [text.strip()] if text.strip() else []

    lines = text.splitlines()
    sections: list[str] = []
    buf: list[str] = []

    for i, raw in enumerate(lines):
        s = raw.strip()
        prev_blank = i == 0 or not lines[i - 1].strip()
        next_has_body = i + 1 < len(lines) and bool(lines[i + 1].strip())
        if buf and prev_blank and next_has_body and _is_heading_line(s):
            sec = "\n".join(buf).strip()
            if sec:
                sections.append(sec)
            buf = [s]
        else:
            buf.append(raw)

    if buf:
        sec = "\n".join(buf).strip()
        if sec:
            sections.append(sec)
    return sections


def chunk_document(
    doc: dict,
    tokenizer=None,
    chunk_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[dict]:
    """Split a corpus_clean record into overlapping 512-token chunks preserving citation metadata."""
    tok = tokenizer or get_tokenizer()
    text = (doc.get("text") or "").strip()
    if not text:
        return []

    title = (doc.get("title") or "").strip()
    sections = split_sections(doc.get("source", ""), text)
    if not sections:
        return []

    # Reserve room for optional title prefix on multi-chunk sections.
    prefix = f"{title}\n\n" if title else ""
    prefix_ids = tok.encode(prefix, add_special_tokens=False) if prefix else []
    body_limit = max(128, chunk_tokens - min(len(prefix_ids), 64))
    stride = max(64, body_limit - overlap_tokens)

    chunks_text: list[str] = []
    for sec in sections:
        ids = tok.encode(sec, add_special_tokens=False)
        if not ids:
            continue
        if len(ids) <= body_limit:
            chunks_text.append(f"{prefix}{sec}" if prefix and not sec.startswith(title) else sec)
            continue
        start = 0
        while start < len(ids):
            end = min(start + body_limit, len(ids))
            window = ids[start:end]
            if chunks_text and len(window) < MIN_CHUNK_TOKENS and end == len(ids):
                break
            piece = tok.decode(window, skip_special_tokens=True).strip()
            if piece:
                chunks_text.append(f"{prefix}{piece}" if prefix else piece)
            if end == len(ids):
                break
            start += stride

    out: list[dict] = []
    for idx, ctext in enumerate(chunks_text):
        out.append({
            "chunk_id": f"{doc['id']}#{idx}",
            "doc_id": doc["id"],
            "source": doc["source"],
            "title": doc.get("title"),
            "url": doc.get("url"),
            "license": doc["license"],
            "attribution": doc.get("attribution"),
            "reading_level": doc.get("reading_level"),
            "topic_bucket": doc.get("topic_bucket"),
            "text": ctext,
        })
    return out
