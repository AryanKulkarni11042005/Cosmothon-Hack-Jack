"""Eval decontamination checker against astro-data eval_fingerprints.json (13-grams + 8..12-word phrases)."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from ..config import FINGERPRINTS_PATH

NGRAM_N = 13
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = _PUNCT.sub(" ", t)
    return _WS.sub(" ", t).strip()


def _h(s: str) -> str:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).hexdigest()


class Decontaminator:
    def __init__(self, fp_path: Path = FINGERPRINTS_PATH):
        fp = json.loads(Path(fp_path).read_text(encoding="utf-8"))
        self.h13: set[str] = set(fp["hashes"])
        pre: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for length, pairs in fp.get("short_hashes", {}).items():
            for prefix_h, full_h in pairs:
                pre[prefix_h].append((int(length), full_h))
        self.pre: dict[str, list[tuple[int, str]]] = dict(pre)
        self.short_min: int = int(fp.get("short_min_words", 8))

    def count_hits(self, text: str) -> tuple[int, int]:
        words = normalize(text).split()
        hits13 = 0
        for i in range(len(words) - NGRAM_N + 1):
            if _h(" ".join(words[i : i + NGRAM_N])) in self.h13:
                hits13 += 1
        hits_short = 0
        k = self.short_min
        if self.pre:
            for i in range(len(words) - k + 1):
                cands = self.pre.get(_h(" ".join(words[i : i + k])))
                if cands:
                    for length, full in cands:
                        if i + length <= len(words) and _h(" ".join(words[i : i + length])) == full:
                            hits_short += 1
        return hits13, hits_short

    def is_contaminated_messages(self, messages: list[dict]) -> bool:
        parts = [str(m.get("content") or "") for m in messages]
        combined = "\n".join(parts)
        h13, hs = self.count_hits(combined)
        return (h13 + hs) > 0
