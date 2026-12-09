"""Per-document EDA features for the cleaned corpus + eval-set profile.

doc features (data/processed/eda/doc_features.parquet), one row per corpus_clean doc:
  id, source, license_label, third_party_flag, n_chars, n_tokens, fk_grade, level,
  hits_<bucket> for every topic bucket, primary_bucket, n_buckets
Reading level: textstat Flesch-Kincaid grade on the first 3,000 chars.
  beginner <= 9  < intermediate <= 13 < research   (US school-grade bands)
Topic buckets: keyword hits (src/common/astro_terms.BUCKETS); a doc is IN a bucket with >= 2 hits;
  primary_bucket = bucket with most hits ("none" if no bucket reaches 2).
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from ..common.astro_terms import BUCKETS, bucket_hits
from ..common.io import iter_jsonl

BUCKET_NAMES = list(BUCKETS)
MIN_BUCKET_HITS = 2
LEVELS = [("beginner", 9.0), ("intermediate", 13.0), ("research", float("inf"))]
LICENSE_LABEL = {"wikipedia": "CC BY-SA 4.0", "nasa": "NASA (US gov, no copyright)",
                 "arxiv": "CC0 1.0 (arXiv metadata)", "orbit": "Apache-2.0 / ODC-By 1.0 (FineWeb-Edu)"}


def level_of(grade: float) -> str:
    for name, hi in LEVELS:
        if grade <= hi:
            return name
    return "research"  # NaN grade (empty text) falls through to research


def label_text(text: str) -> dict:
    """Reading level + topic labels for one doc. The single source of truth: the EDA and the
    `reading_level` / `topic_bucket` / `topic_buckets` fields in corpus_clean.jsonl both come from here."""
    import textstat
    hits = bucket_hits(text)
    grade = float(textstat.flesch_kincaid_grade(text[:3000])) if text.strip() else float("nan")
    inb = {b: h for b, h in hits.items() if h >= MIN_BUCKET_HITS}
    return {"fk_grade": grade, "level": level_of(grade), "hits": hits,
            "primary_bucket": max(inb, key=inb.get) if inb else "none",
            "buckets": sorted(inb, key=lambda b: (-inb[b], b))}


def _doc_row(r: dict) -> dict:
    lab = label_text(r["text"])
    lic = LICENSE_LABEL.get(r["source"], r["license"])
    if r.get("third_party_flag"):
        lic += " [third-party notice]"
    return {"id": r["id"], "source": r["source"], "license_label": lic,
            "third_party_flag": bool(r.get("third_party_flag")), "n_chars": r["n_chars"], "n_tokens": r["n_tokens"],
            "fk_grade": lab["fk_grade"], "level": lab["level"], **{f"hits_{b}": h for b, h in lab["hits"].items()},
            "primary_bucket": lab["primary_bucket"], "n_buckets": len(lab["buckets"])}


def _light(path: Path):
    for r in iter_jsonl(path):
        yield {k: r.get(k) for k in ("id", "source", "license", "third_party_flag", "n_chars", "n_tokens", "text")}


def doc_features(corpus: Path, out: Path, workers: int = 3) -> pd.DataFrame:
    if out.exists() and out.stat().st_mtime > corpus.stat().st_mtime:
        return pd.read_parquet(out)
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_doc_row, _light(corpus), chunksize=128))
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df


# ----------------------------------------------------------------------------- eval profile
def _answer_text(r: dict) -> str | None:
    a = r.get("answer")
    if a is None or isinstance(a, bool):
        return None
    opts = r.get("options") or {}
    if opts and isinstance(a, str) and set(a) <= set(opts):
        return " ".join(str(opts[k]) for k in a if opts.get(k))
    return str(a)


def eval_profile(eval_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(eval_dir.glob("*.jsonl")):
        for r in iter_jsonl(f):
            q = " ".join(x for x in [r.get("question") or "", *map(str, (r.get("options") or {}).values())] if x)
            hits = bucket_hits(q)
            inb = {b: h for b, h in hits.items() if h >= 1}  # eval items are short: 1 hit is enough
            ans = _answer_text(r)
            rows.append({"file": f.name, "question_type": r["question_type"],
                         "has_answer_key": bool(r.get("answer_key_available")),
                         "q_words": len((r.get("question") or "").split()),
                         "answer_words": len(ans.split()) if ans else None,
                         "primary_bucket": max(inb, key=inb.get) if inb else "none",
                         **{f"in_{b}": b in inb for b in BUCKET_NAMES}})
    return pd.DataFrame(rows)


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
