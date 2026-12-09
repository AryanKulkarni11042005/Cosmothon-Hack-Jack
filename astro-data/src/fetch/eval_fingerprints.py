"""Build eval_fingerprints.json: the set of normalised word-13-gram hashes over every eval item.

Text per item = question + all options + answer text + parse/explanation (+ matching columns). Including
options/explanations makes decontamination stricter (a corpus doc quoting an explanation leaks the answer).

Text parts shorter than 13 words cannot produce a 13-gram. Parts with 8..12 words are stored as a hash of
the whole normalised part, keyed by word length (`short_hashes`), so decontamination can hash every L-gram of
a doc and check membership. Parts under 8 words (e.g. matching options like "Galileo") are too generic to
match on and are only counted. No readable eval text is written: this file ships in the main release.
"""
from __future__ import annotations

import json
import logging

from ..common.io import iter_jsonl, now_iso, write_json
from ..common.ngrams import NGRAM_N, ngram_hashes, normalize
from ._cli import out_dir, parse

log = logging.getLogger("fingerprints")
MIN_SHORT_WORDS = 8


def item_text(r: dict) -> list[str]:
    parts = [r.get("question"), r.get("prompt"), r.get("parse")]
    if isinstance(r.get("answer"), str):
        parts.append(r["answer"])
    parts += list((r.get("options") or {}).values())
    for col in (r.get("columns") or {}).values():
        parts += col
    return [p for p in parts if isinstance(p, str) and p.strip()]


def main():
    args, cfg = parse(__doc__)
    d = out_dir(cfg, "eval_locked", args.sample)
    files = sorted(p for p in d.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No eval JSONL in {d}; run eval_astrobench and eval_astroqa first")
    hashes: set[str] = set()
    short: dict[int, set[str]] = {}
    per_source = {}
    for f in files:
        n_items = n_no13 = parts_short = parts_tiny = 0
        for r in iter_jsonl(f):
            n_items += 1
            item_h = set()
            for part in item_text(r):
                ph = ngram_hashes(part)
                if ph:
                    item_h |= ph
                    continue
                words = normalize(part).split()
                L = len(words)
                if L >= MIN_SHORT_WORDS:
                    # (8-word prefix hash, full hash): decontamination scans 8-grams once, then confirms full L.
                    pre = next(iter(ngram_hashes(" ".join(words[:MIN_SHORT_WORDS]), MIN_SHORT_WORDS)))
                    short.setdefault(L, set()).add((pre, next(iter(ngram_hashes(part, L)))))
                    parts_short += 1
                elif L:
                    parts_tiny += 1
            if not item_h:
                n_no13 += 1
            hashes |= item_h
        per_source[f.name] = {"items": n_items, "items_without_any_13gram": n_no13,
                              "short_parts_hashed_8_12_words": parts_short, "tiny_parts_ignored_lt8_words": parts_tiny}
    out = d / "eval_fingerprints.json"
    write_json(out, {"created_at": now_iso(), "n": NGRAM_N, "hash": "blake2b-64 over normalised word n-grams",
                     "normalisation": "NFKC, lowercase, punctuation->space, whitespace collapsed",
                     "per_file": per_source, "n_hashes": len(hashes),
                     "short_min_words": MIN_SHORT_WORDS,
                     "short_hashes": {str(L): sorted([p, h] for p, h in v) for L, v in sorted(short.items())},
                     "hashes": sorted(hashes)})
    log.info("%d unique 13-gram hashes from %s -> %s", len(hashes), json.dumps(per_source), out)


if __name__ == "__main__":
    main()
