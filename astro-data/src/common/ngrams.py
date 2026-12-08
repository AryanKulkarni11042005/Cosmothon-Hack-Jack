"""Normalisation + word n-gram hashing shared by eval fingerprints and decontamination."""
from __future__ import annotations

import hashlib
import re
import unicodedata

NGRAM_N = 13
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = _PUNCT.sub(" ", t)
    return _WS.sub(" ", t).strip()


def _h(s: str) -> str:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).hexdigest()


def ngram_hashes(text: str, n: int = NGRAM_N) -> set[str]:
    words = normalize(text).split()
    return {_h(" ".join(words[i:i + n])) for i in range(len(words) - n + 1)}
