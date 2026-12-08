"""HuggingFaceTB/smol-smoltalk -> data/processed/general_chat.jsonl (native `messages` format, Apache-2.0)

Full: download the train split (4 parquet files, ~922 MB), shuffle(seed=42), take 1,000 rows (uniform).
--sample: stream the first 2,000 train rows and draw 20 with seed 42 (NOT uniform over the split; demo only).
"""
from __future__ import annotations

import json
import logging
import random

from ..common.io import now_iso, write_json
from ..common.schema import make_id
from ._cli import out_dir, parse, raw_dir

log = logging.getLogger("general_chat")


def main():
    args, cfg = parse(__doc__)
    from datasets import load_dataset
    c = cfg["sources"]["general_chat"]
    out = out_dir(cfg, "processed", args.sample) / "general_chat.jsonl"
    if out.exists() and not args.sample:
        log.info("already done: %s (delete it to rebuild)", out)
        return
    if args.sample:
        ds = load_dataset(c["repo"], split="train", streaming=True)
        pool = [r for _, r in zip(range(2000), ds)]
        rows = random.Random(c["seed"]).sample(pool, 20)
        method = "sample: 20 of first 2000 streamed rows, random.Random(42)"
    else:
        ds = load_dataset(c["repo"], split="train", cache_dir=str(raw_dir(cfg, "general_chat") / "hf_cache"))
        rows = ds.shuffle(seed=c["seed"]).select(range(c["n_rows"]))
        method = f"datasets shuffle(seed={c['seed']}).select(range({c['n_rows']})) over {len(ds)} train rows"
    recs = []
    for r in rows:
        key = json.dumps(r["messages"], ensure_ascii=False)
        recs.append({"id": make_id("smoltalk", key), "source": "smol-smoltalk", "messages": r["messages"],
                     "orig_subset": r["source"], "license": c["license"],
                     "url": f"https://huggingface.co/datasets/{c['repo']}", "fetched_at": now_iso()})
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs), encoding="utf-8")
    subsets = {}
    for r in recs:
        subsets[r["orig_subset"]] = subsets.get(r["orig_subset"], 0) + 1
    write_json(out.with_suffix(".stats.json"), {"rows": len(recs), "method": method, "orig_subsets": subsets,
                                                "turns_mean": sum(len(r["messages"]) for r in recs) / len(recs)})
    log.info("wrote %d chats -> %s ; subsets %s", len(recs), out, subsets)


if __name__ == "__main__":
    main()
