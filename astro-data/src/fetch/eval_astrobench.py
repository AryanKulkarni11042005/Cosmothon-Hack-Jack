"""AstroMLab/Astrobench_MCQ_v1_Public -> data/eval_locked/astrobench_mcq.jsonl

The public release deliberately has NO answer key (see dataset README). `answer` is null; this set is used
for decontamination fingerprints only. Never generate answers for it.
"""
from __future__ import annotations

import logging

from ..common.io import now_iso, write_json
from ..common.schema import make_id
from ._cli import out_dir, parse

log = logging.getLogger("astrobench")


def main():
    args, cfg = parse(__doc__)
    from datasets import load_dataset
    c = cfg["sources"]["astrobench"]
    ds = load_dataset(c["repo"], split="train")
    if list(ds.features) != ["question", "A", "B", "C", "D"]:
        raise RuntimeError(f"Schema changed upstream: {ds.features}")
    rows = ds.select(range(20)) if args.sample else ds
    out = out_dir(cfg, "eval_locked", args.sample) / "astrobench_mcq.jsonl"
    recs = []
    for i, r in enumerate(rows):
        recs.append({"id": make_id("astrobench", f"{i}:{r['question']}"), "source": "astrobench_mcq_v1_public",
                     "row": i, "question_type": "mcq_single_4", "question": r["question"],
                     "options": {k: r[k] for k in "ABCD"}, "answer": None, "answer_key_available": False,
                     "license": "MIT", "url": f"https://huggingface.co/datasets/{c['repo']}", "fetched_at": now_iso()})
    import json
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in recs), encoding="utf-8")
    write_json(out.with_suffix(".stats.json"), {"rows": len(recs), "answer_key_available": False})
    log.info("wrote %d rows -> %s", len(recs), out)


if __name__ == "__main__":
    main()
