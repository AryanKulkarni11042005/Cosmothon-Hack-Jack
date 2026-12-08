"""Astro-QA (figshare 28235639, CC BY 4.0) EN xlsx files -> data/eval_locked/astroqa_en.jsonl

One record per question with a `question_type`. File -> type mapping (from the paper, Table 1):
  SMC(4)_EN  single_choice_4   SMC(5)_EN single_choice_5   MMC_EN multi_choice
  JU_EN      true_false        TM&SQ_EN  terminology | short_answer (from its `Type` column)
  MT_EN      matching  -> one record per group (Title ID); NO public answer key (the official scorer reads a
             separate, unpublished answer sheet), so `answer` is null and answer_key_available=false.
"""
from __future__ import annotations

import io
import json
import logging
import math

import pandas as pd

from ..common.http import PoliteSession
from ..common.io import now_iso, write_json
from ..common.schema import make_id
from ._cli import out_dir, parse, raw_dir

log = logging.getLogger("astroqa")

TYPES = {"SMC(4)_EN.xlsx": "single_choice_4", "SMC(5)_EN.xlsx": "single_choice_5", "MMC_EN.xlsx": "multi_choice",
         "JU_EN.xlsx": "true_false", "TM&SQ_EN.xlsx": None, "MT_EN.xlsx": "matching"}
LICENSE = "CC BY 4.0 (per paper doi:10.1038/s41597-025-04613-9 and GitHub README; figshare metadata lists none)"


def clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return str(v).strip() if not isinstance(v, bool) else v


def parse_note(v):
    v = clean(v)
    return None if v in (None, "Omitted", "Explanation omitted") else v


def convert(name: str, df: pd.DataFrame, base: dict) -> list[dict]:
    qt = TYPES[name]
    recs = []
    if qt == "matching":
        group, gid = [], None
        groups = []
        for _, r in df.iterrows():
            if not (isinstance(r["Title ID"], float) and math.isnan(r["Title ID"])):
                if group:
                    groups.append((gid, group))
                gid, group = int(r["Title ID"]), []
            group.append(r)
        if group:
            groups.append((gid, group))
        for gid, rows in groups:
            cols = {c: [clean(r[c]) for r in rows] for c in ("Group 1", "Group 2", "Group 3", "Group 4")}
            cols = {c: v for c, v in cols.items() if any(x is not None for x in v)}
            recs.append({**base, "id": make_id("astroqa", f"MT:{gid}"), "file": name, "question_type": qt,
                         "group_id": gid, "row_ids": [int(r["ID"]) for r in rows], "columns": cols,
                         "question": " | ".join(x for x in cols.get("Group 1", []) if x),
                         "answer": None, "answer_key_available": False, "parse": None})
        return recs
    for _, r in df.iterrows():
        rec = {**base, "id": make_id("astroqa", f"{name}:{int(r['ID'])}"), "file": name, "row_id": int(r["ID"]),
               "question": clean(r["Question"]), "answer_key_available": True}
        if name == "TM&SQ_EN.xlsx":
            t = clean(r["Type"])
            rec["question_type"] = "terminology" if t == "terminology" else "short_answer"
            rec["source_type_label"] = t
            rec["prompt"] = clean(r["Prompt"])
            rec["answer"] = clean(r["Answer"])
            rec["max_chars"] = int(r["World Count"])
        else:
            rec["question_type"] = qt
            opts = [k for k in "ABCDE" if k in df.columns]
            if opts:
                rec["options"] = {k: clean(r[k]) for k in opts}
            ans = r["Answer"]
            rec["answer"] = bool(ans) if qt == "true_false" else clean(ans)
            rec["parse"] = parse_note(r.get("Parse"))
        if rec["answer"] in (None, ""):
            raise ValueError(f"{name} ID {rec['row_id']}: empty answer")
        recs.append(rec)
    return recs


def main():
    args, cfg = parse(__doc__)
    c = cfg["sources"]["astroqa"]
    sess = PoliteSession.from_config(cfg)
    raw = raw_dir(cfg, "astroqa")
    meta = sess.get(c["api_url"], respect_robots=False, cache_dir=raw / "_api").json()
    files = {f["name"]: f for f in meta["files"]}
    missing = [n for n in TYPES if n not in files]
    if missing:
        raise RuntimeError(f"Expected EN files missing from figshare: {missing}")
    base = {"source": "astroqa_en", "license": LICENSE, "url": "https://doi.org/10.6084/m9.figshare.28235639.v1",
            "fetched_at": now_iso()}
    out_recs, stats = [], {}
    for name in TYPES:
        resp = sess.get(files[name]["download_url"], respect_robots=False, cache_dir=raw / "_files")
        df = pd.read_excel(io.BytesIO(resp.content))
        recs = convert(name, df, base)
        if args.sample:
            recs = recs[:5]
        stats[name] = {"sheet_rows": int(len(df)), "records": len(recs)}
        out_recs.extend(recs)
    by_type = {}
    for r in out_recs:
        by_type[r["question_type"]] = by_type.get(r["question_type"], 0) + 1
    out = out_dir(cfg, "eval_locked", args.sample) / "astroqa_en.jsonl"
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out_recs), encoding="utf-8")
    write_json(out.with_suffix(".stats.json"), {"files": stats, "by_question_type": by_type,
                                                "with_answer_key": sum(r["answer_key_available"] for r in out_recs)})
    log.info("wrote %d records -> %s ; by type %s", len(out_recs), out, by_type)


if __name__ == "__main__":
    main()
