"""ORBIT-Astro 1B.jsonl (streamed, never fully downloaded) -> data/processed/orbit.jsonl

Fields upstream: text, score, model_output (no url/title/id). Filters (config sources.orbit.filters):
  min_chars, English (fastText lid.176, min_lang_conf), keyword density (astronomy terms / 100 words),
  optional min_score / min_model_output. Thresholds were chosen on a hand-labelled pool
  (see src/clean/orbit_thresholds.py and DECISIONS.md).

Modes:
  --label-pool   stream the first `label_pool_docs` docs UNFILTERED with their features to
                 data/raw/orbit/label_pool.jsonl (input for hand labelling). No corpus output.
  --sample       keep up to `sample_docs` passing docs -> data/processed/_sample/orbit.jsonl
  (default)      keep up to `max_docs` passing docs.
Resumable: checkpoint stores the byte offset after the last fully processed line (HTTP Range resume).
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter

from ..common.astro_terms import keyword_density
from ..common.config import path
from ..common.http import PoliteSession
from ..common.io import Checkpoint, append_jsonl, iter_jsonl, write_json
from ..common.lang import backend, detect
from ..common.schema import fill_tokens, make_record, validate
from ._cli import out_dir, parse, raw_dir, state_path

log = logging.getLogger("orbit")


def features(text: str, model_dir: str) -> dict:
    lang, conf = detect(text, model_dir)
    return {"n_chars": len(text), "lang": lang, "lang_conf": round(conf, 4),
            "kw_density": round(keyword_density(text), 3)}


def reject_reason(doc: dict, f: dict, flt: dict) -> str | None:
    if f["n_chars"] < flt["min_chars"]:
        return "too_short"
    if f["lang"] != "en" or f["lang_conf"] < flt["min_lang_conf"]:
        return "not_english"
    if flt.get("min_kw_density") is not None and f["kw_density"] < flt["min_kw_density"]:
        return "low_kw_density"
    if flt.get("blocklist_regex") and re.search(flt["blocklist_regex"], doc["text"], re.IGNORECASE):
        return "blocklist"
    if flt.get("min_score") is not None and doc["score"] < flt["min_score"]:
        return "low_score"
    if flt.get("min_model_output") is not None and doc["model_output"] < flt["min_model_output"]:
        return "low_model_output"
    return None


def stream_lines(sess: PoliteSession, url: str, offset: int, headers: dict):
    """Yield (line_bytes, end_offset) from byte `offset` onwards."""
    resp = sess._request("GET", url, headers={**headers, "Range": f"bytes={offset}-"}, stream=True)
    if offset and resp.status_code != 206:
        resp.close()
        raise RuntimeError(f"Server ignored Range header (HTTP {resp.status_code}); cannot resume at {offset}")
    buf, pos = b"", offset
    try:
        for chunk in resp.iter_content(1 << 20):
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                pos += len(line) + 1
                yield line, pos
    finally:
        resp.close()


def main():
    args, cfg = parse(__doc__, lambda ap: ap.add_argument("--label-pool", action="store_true"))
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    c = cfg["sources"]["orbit"]
    flt = c["filters"]
    model_dir = str(path(cfg, "raw") / "_models")
    sess = PoliteSession.from_config(cfg)
    url = hf_hub_url(c["repo"], c["file"], repo_type="dataset")
    headers = build_hf_headers()
    log.info("language ID backend: %s", backend(model_dir))

    if args.label_pool:
        out = raw_dir(cfg, "orbit") / "label_pool.jsonl"
        if out.exists():
            log.info("label pool exists: %s (delete to rebuild)", out)
            return
        pool = []
        for i, (line, _) in enumerate(stream_lines(sess, url, 0, headers)):
            if i >= c["label_pool_docs"]:
                break
            d = json.loads(line)
            pool.append({"line_no": i, "score": d["score"], "model_output": d["model_output"],
                         **features(d["text"], model_dir), "text": d["text"]})
        append_jsonl(out, pool)
        log.info("label pool: %d docs -> %s", len(pool), out)
        return

    cap = c["sample_docs"] if args.sample else c["max_docs"]
    out = out_dir(cfg, "processed", args.sample) / "orbit.jsonl"
    ck = Checkpoint(state_path(cfg, "orbit", args.sample),
                    {"offset": 0, "line_no": 0, "kept": 0, "rejected": {}, "done": False, "filters": flt})
    if ck["done"]:
        log.info("already done: %d kept", ck["kept"])
        return
    if ck["filters"] != flt:
        raise RuntimeError(f"Filters changed since this run started ({ck['filters']} -> {flt}). "
                           f"Delete {ck.path} and {out} to restart with the new filters.")
    n_out = sum(1 for _ in iter_jsonl(out))
    if n_out != ck["kept"]:
        raise RuntimeError(f"{out} has {n_out} rows but checkpoint says {ck['kept']}; refusing to guess. "
                           "Delete both to restart.")
    rejected = Counter(ck["rejected"])
    batch, tok_name = [], cfg["tokenizer"]["name"]
    line_no = ck["line_no"]

    def flush(end_offset):
        if batch:
            fill_tokens(batch, tok_name)
            for b in batch:
                validate(b)
            append_jsonl(out, batch)
            ck["kept"] += len(batch)
            batch.clear()
        ck["offset"], ck["line_no"], ck["rejected"] = end_offset, line_no, dict(rejected)
        ck.save()

    end = ck["offset"]
    for line, end in stream_lines(sess, url, ck["offset"], headers):
        d = json.loads(line)
        f = features(d["text"], model_dir)
        why = reject_reason(d, f, flt)
        if why:
            rejected[why] += 1
        else:
            batch.append(make_record(
                "orbit", d["text"], key=d["text"], url=f"{url}#L{line_no}", title=None,
                license=f"{c['license']} (ORBIT-Astro); upstream {c['upstream_license']}",
                attribution="ORBIT-Astro (ericmofre23/ORBIT-Astro), derived from HuggingFaceFW/fineweb-edu",
                meta={"line_no": line_no, "score": d["score"], "model_output": d["model_output"], **f}))
        line_no += 1
        if ck["kept"] + len(batch) >= cap:
            break
        if len(batch) >= 500:
            flush(end)
            log.info("kept %d / seen %d ; rejected %s", ck["kept"], line_no, dict(rejected))
    flush(end)
    ck["done"] = True
    ck.save()
    stats = {"kept": ck["kept"], "seen": line_no, "rejected": dict(rejected), "bytes_streamed": ck["offset"],
             "mb_streamed": round(ck["offset"] / 1e6, 1), "filters": flt, "lang_backend": backend(model_dir)}
    write_json(out.with_suffix(".stats.json"), stats)
    log.info("DONE: %s", stats)


if __name__ == "__main__":
    main()
