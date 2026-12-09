"""Cleaning: normalise -> drop short -> English -> exact dedupe -> near dedupe -> decontaminate.

Inputs : data/processed/{wikipedia,nasa,arxiv,orbit}.jsonl, data/eval_locked/eval_fingerprints.json
Outputs: data/processed/corpus_clean.jsonl            (unified schema; text cleaned, n_chars/n_tokens updated)
         data/processed/clean_log/removed.jsonl        (one line per removed doc: step, reason, detail)
         data/processed/clean_log/dup_clusters.jsonl   (exact + near-dup clusters, for EDA)
         data/processed/clean_stats.json               (funnel per source per step, timings)

Dedupe keeps the copy from the higher-priority source (license clarity): wikipedia > nasa > arxiv > orbit;
within a source the first-seen doc is kept. Near-dupes: MinHash (128 perm, 5-word shingles), LSH Jaccard >= 0.8,
both within and across sources. Decontamination: drop a doc sharing >= 1 normalised 13-gram with the eval
fingerprints, or containing a whole 8-12-word eval text part.

Memory-lean: pass 1 streams docs through worker processes that return compact features only; pass 2 re-reads
and writes survivors. --sample runs on data/processed/_sample/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from ..common.config import load_config, path
from ..common.io import iter_jsonl, write_json
from ..eda.metrics import label_text
from .content_filter import drop_reason
from ..common.ngrams import NGRAM_N, normalize
from .boilerplate import clean_text

log = logging.getLogger("clean")
SOURCES = ["wikipedia", "nasa", "arxiv", "orbit"]  # also the dedupe priority order
NUM_PERM, SHINGLE, JACCARD = 128, 5, 0.8
MH_SCHEME = "affine32"  # datasketch 2.x default MinHash scheme (seed 1)
MIN_CHARS, MIN_LANG_CONF = 200, 0.65

# ----------------------------------------------------------------------------- worker side
_W: dict = {}


def _init_worker(fp_path: str, model_dir: str):
    fp = json.loads(Path(fp_path).read_text(encoding="utf-8"))
    _W["h13"] = set(fp["hashes"])
    pre: dict[str, list] = defaultdict(list)
    for L, pairs in fp.get("short_hashes", {}).items():
        for p, h in pairs:
            pre[p].append((int(L), h))
    _W["pre8"] = dict(pre)
    _W["short_min"] = fp.get("short_min_words", 8)
    _W["model_dir"] = model_dir


def _h(s: str) -> str:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).hexdigest()


def _features(item: tuple[str, str, str]) -> dict:
    from datasketch import MinHash
    from ..common.lang import detect
    key, source, text, rid, *rest = item
    content_drop = rest[0] if rest else None
    ctext, n_bp = clean_text(text)
    norm = normalize(ctext)
    words = norm.split()
    lang, conf = detect(ctext, _W["model_dir"]) if ctext else ("und", 0.0)
    # contamination
    hits13 = 0
    for i in range(len(words) - NGRAM_N + 1):
        if _h(" ".join(words[i:i + NGRAM_N])) in _W["h13"]:
            hits13 += 1
    hits_short = 0
    k = _W["short_min"]
    if _W["pre8"]:
        for i in range(len(words) - k + 1):
            cands = _W["pre8"].get(_h(" ".join(words[i:i + k])))
            if cands:
                for L, full in cands:
                    if i + L <= len(words) and _h(" ".join(words[i:i + L])) == full:
                        hits_short += 1
    # minhash on word 5-shingles
    m = MinHash(num_perm=NUM_PERM)
    sh = {" ".join(words[i:i + SHINGLE]) for i in range(max(len(words) - SHINGLE + 1, 1))}
    m.update_batch([s.encode("utf-8") for s in sh])
    lab = label_text(ctext)
    return {"id": key, "rid": rid, "content_drop": content_drop, "level": lab["level"],
            "fk_grade": lab["fk_grade"], "primary_bucket": lab["primary_bucket"], "buckets": lab["buckets"],
            "source": source, "n_chars": len(ctext), "changed": ctext != text, "bp_lines": n_bp,
            "lang": lang, "conf": round(conf, 4), "norm_hash": _h(norm), "hits13": hits13, "hits_short": hits_short,
            "mh": m.hashvalues.tolist(), "snippet": ctext[:160]}


def _iter_items(files: dict[str, Path]):
    """Docs are keyed by position (source#row), not by id: a source can contain the same id twice
    (ORBIT ids hash the text, so repeated rows are exact duplicates); those must be counted and logged."""
    for src in SOURCES:
        for i, r in enumerate(iter_jsonl(files[src])):
            yield (f"{src}#{i}", src, r["text"], r["id"], drop_reason(src, r.get("url"), r.get("title")))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    import numpy as np
    from datasketch import LeanMinHash, MinHash, MinHashLSH
    from ..common.schema import fill_tokens, validate
    from ..common.io import append_jsonl

    cfg = load_config()
    sub = "_sample" if args.sample else ""
    proc = path(cfg, "processed") / sub
    fp_path = path(cfg, "eval_locked") / sub / "eval_fingerprints.json"
    files = {s: proc / f"{s}.jsonl" for s in SOURCES}
    missing = [str(p) for p in [*files.values(), fp_path] if not p.exists()]
    if missing:
        raise FileNotFoundError(f"cleaning needs: {missing}")
    logdir = proc / "clean_log"
    logdir.mkdir(parents=True, exist_ok=True)
    out = proc / "corpus_clean.jsonl"
    for f in (out, logdir / "removed.jsonl", logdir / "dup_clusters.jsonl"):
        f.unlink(missing_ok=True)  # cleaning is a pure function of its inputs: rebuild from scratch

    t0 = time.time()
    feats: dict[str, dict] = {}
    model_dir = str(path(cfg, "raw") / "_models")
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(str(fp_path), model_dir)) as ex:
        for i, f in enumerate(ex.map(_features, _iter_items(files), chunksize=64), 1):
            f["mh"] = np.array(f["mh"], dtype=np.uint64)
            feats[f["id"]] = f
            if i % 10000 == 0:
                log.info("pass 1: %d docs featurised (%.0fs)", i, time.time() - t0)
    t1 = time.time()
    log.info("pass 1 done: %d docs in %.0fs", len(feats), t1 - t0)

    order = list(feats)  # already in priority order (SOURCES), then file order
    funnel = {s: Counter() for s in SOURCES}
    for fid in order:
        funnel[feats[fid]["source"]]["0_input"] += 1
    removed: list[dict] = []
    alive = set(order)

    def drop(fid, step, reason, **detail):
        alive.discard(fid)
        f = feats[fid]
        if "dup_of" in detail:
            detail["dup_of"] = feats[detail["dup_of"]]["rid"]
        removed.append({"id": f["rid"], "row": fid, "source": f["source"], "step": step, "reason": reason,
                        **detail, "snippet": f["snippet"]})

    def snap(name):
        for fid in order:
            if fid in alive:
                funnel[feats[fid]["source"]][name] += 1

    for fid in order:
        if feats[fid]["content_drop"]:
            drop(fid, "0_content_filter", feats[fid]["content_drop"])
    snap("0b_after_content_filter")
    for fid in [x for x in order if x in alive]:
        if feats[fid]["n_chars"] < MIN_CHARS:
            drop(fid, "1_min_chars", f"< {MIN_CHARS} chars after normalisation", n_chars=feats[fid]["n_chars"])
    snap("1_after_min_chars")
    for fid in [x for x in order if x in alive]:
        f = feats[fid]
        if f["lang"] != "en" or f["conf"] < MIN_LANG_CONF:
            drop(fid, "2_language", "not English", lang=f["lang"], conf=f["conf"])
    snap("2_after_language")

    clusters = []
    first_by_hash: dict[str, str] = {}
    exact_groups: dict[str, list] = defaultdict(list)
    for fid in [x for x in order if x in alive]:
        h = feats[fid]["norm_hash"]
        exact_groups[h].append(fid)
        if h in first_by_hash:
            keep = first_by_hash[h]
            drop(fid, "3_exact_dup", "exact duplicate (normalised text)", dup_of=keep,
                 cross_source=feats[keep]["source"] != feats[fid]["source"])
        else:
            first_by_hash[h] = fid
    for h, ids in exact_groups.items():
        if len(ids) > 1:
            clusters.append({"type": "exact", "kept": feats[ids[0]]["rid"], "size": len(ids),
                             "members": [feats[i]["rid"] for i in ids],
                             "sources": sorted({feats[i]["source"] for i in ids}),
                             "snippet": feats[ids[0]]["snippet"]})
    snap("3_after_exact_dedupe")

    lsh = MinHashLSH(threshold=JACCARD, num_perm=NUM_PERM)
    near_groups: dict[str, list] = defaultdict(list)
    for fid in [x for x in order if x in alive]:
        m = LeanMinHash(seed=1, hashvalues=feats[fid]["mh"], scheme=MH_SCHEME)
        cands = lsh.query(m)
        if cands:
            best, best_j = None, -1.0
            for c in cands:
                j = float(np.mean(feats[c]["mh"] == feats[fid]["mh"]))
                if j > best_j:
                    best, best_j = c, j
            if best_j >= JACCARD:
                drop(fid, "4_near_dup", f"near duplicate (MinHash Jaccard >= {JACCARD})", dup_of=best,
                     jaccard=round(best_j, 3), cross_source=feats[best]["source"] != feats[fid]["source"])
                near_groups[best].append(fid)
                continue
        lsh.insert(fid, m)
    for keep, ids in near_groups.items():
        clusters.append({"type": "near", "kept": feats[keep]["rid"], "size": len(ids) + 1,
                         "members": [feats[i]["rid"] for i in [keep, *ids]],
                         "sources": sorted({feats[i]["source"] for i in [keep, *ids]}),
                         "snippet": feats[keep]["snippet"]})
    snap("4_after_near_dedupe")

    for fid in [x for x in order if x in alive]:
        f = feats[fid]
        if f["hits13"] or f["hits_short"]:
            drop(fid, "5_decontam", "shares text with eval sets", hits13=f["hits13"], hits_short=f["hits_short"])
    snap("5_after_decontam")
    t2 = time.time()

    append_jsonl(logdir / "removed.jsonl", removed)
    append_jsonl(logdir / "dup_clusters.jsonl", sorted(clusters, key=lambda c: -c["size"]))

    # pass 2: write survivors, re-tokenise only docs whose text changed
    tok = cfg["tokenizer"]["name"]
    kept_tokens = Counter()
    batch: list[dict] = []
    batch_keys: list[str] = []
    written_ids: set[str] = set()

    def flush():
        changed = [r for r, k in zip(batch, batch_keys) if feats[k]["changed"]]
        if changed:
            fill_tokens(changed, tok)
        for r in batch:
            validate(r)
            kept_tokens[r["source"]] += r["n_tokens"]
        append_jsonl(out, batch)
        batch.clear()
        batch_keys.clear()

    for src in SOURCES:
        for i, r in enumerate(iter_jsonl(files[src])):
            key = f"{src}#{i}"
            if key not in alive:
                continue
            if r["id"] in written_ids:
                raise RuntimeError(f"two surviving rows share id {r['id']} ({key}); not exact duplicates - "
                                   "fix the fetcher's key before cleaning")
            written_ids.add(r["id"])
            batch_keys.append(key)
            ctext, _ = clean_text(r["text"])
            r["text"], r["n_chars"] = ctext, len(ctext)
            r.setdefault("third_party_flag", False)
            f = feats[key]
            r["reading_level"] = f["level"]          # beginner / intermediate / research (FK grade bands)
            r["topic_bucket"] = f["primary_bucket"]  # bucket with most keyword hits (>= 2), else "none"
            r["topic_buckets"] = f["buckets"]        # every bucket with >= 2 hits, most hits first
            batch.append(r)
            if len(batch) >= 500:
                flush()
    flush()

    by_step = Counter((r["source"], r["step"]) for r in removed)
    stats = {"sources": SOURCES, "funnel": {s: dict(funnel[s]) for s in SOURCES},
             "removed_by_step": {f"{s}|{st}": n for (s, st), n in sorted(by_step.items())},
             "content_filter_removed": {s: by_step.get((s, "0_content_filter"), 0) for s in SOURCES},
             "decontam_removed": {s: by_step.get((s, "5_decontam"), 0) for s in SOURCES},
             "cross_source_dups": sum(1 for r in removed if r.get("cross_source")),
             "boilerplate_lines_removed": {s: sum(f["bp_lines"] for f in feats.values() if f["source"] == s)
                                           for s in SOURCES},
             "kept_tokens": dict(kept_tokens), "kept_total": len(alive),
             "params": {"min_chars": MIN_CHARS, "min_lang_conf": MIN_LANG_CONF, "num_perm": NUM_PERM,
                        "shingle_words": SHINGLE, "jaccard": JACCARD, "ngram": NGRAM_N},
             "timing_s": {"pass1": round(t1 - t0), "decisions": round(t2 - t1), "pass2": round(time.time() - t2)}}
    write_json(proc / "clean_stats.json", stats)
    log.info("DONE: kept %d of %d; funnel %s", len(alive), len(order),
             {s: dict(funnel[s]) for s in SOURCES})


if __name__ == "__main__":
    main()
