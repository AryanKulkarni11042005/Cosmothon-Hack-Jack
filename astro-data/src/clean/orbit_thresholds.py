"""Pick ORBIT filter thresholds from the hand-labelled pool.

Inputs : data/raw/orbit/label_pool.jsonl (features) + labels/orbit_labels.csv (line_no,label,note)
Output : data/raw/orbit/threshold_report.json and a printed table.

For each feature (kw_density, score, model_output) it reports ROC-AUC (rank separation) and, for every
candidate threshold, precision / recall / kept share on the labelled set. Rule for the suggested threshold:
the highest precision achievable while keeping recall >= `min_recall` (ties -> lower threshold, keeps more).
The baseline precision (no filter) is the share of positives in the labelled set.
"""
from __future__ import annotations

import argparse
import csv
import json

from ..common.config import ROOT, load_config, path
from ..common.io import iter_jsonl, write_json

FEATURES = ["kw_density", "score", "model_output"]


def auc(pos: list[float], neg: list[float]) -> float:
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def sweep(rows: list[dict], feat: str, min_recall: float) -> dict:
    vals = sorted({r[feat] for r in rows})
    n_pos = sum(r["label"] for r in rows)
    table, best = [], None
    for t in vals:
        kept = [r for r in rows if r[feat] >= t]
        tp = sum(r["label"] for r in kept)
        prec = tp / len(kept) if kept else 0.0
        rec = tp / n_pos if n_pos else 0.0
        row = {"threshold": t, "kept": len(kept), "tp": tp, "fp": len(kept) - tp, "precision": round(prec, 4),
               "recall": round(rec, 4)}
        table.append(row)
        if rec >= min_recall and (best is None or prec > best["precision"]):
            best = row
    return {"table": table, "suggested": best}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--min-recall", type=float, default=0.95)
    args = ap.parse_args()
    cfg = load_config()
    pool = {r["line_no"]: r for r in iter_jsonl(path(cfg, "raw") / "orbit" / "label_pool.jsonl")}
    with open(ROOT / "labels" / "orbit_labels.csv", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    rows = []
    for l in labels:
        r = pool[int(l["line_no"])]
        rows.append({"line_no": r["line_no"], "label": int(l["label"]), "note": l["note"],
                     **{k: r[k] for k in FEATURES}})
    n, n_pos = len(rows), sum(r["label"] for r in rows)
    print(f"labelled docs: {n}  positives (astronomy): {n_pos}  negatives: {n - n_pos}")
    print(f"baseline precision (no filter): {n_pos / n:.3f}\n")
    report = {"n_labelled": n, "n_pos": n_pos, "n_neg": n - n_pos, "baseline_precision": n_pos / n,
              "min_recall": args.min_recall, "features": {}}
    for feat in FEATURES:
        pos = [r[feat] for r in rows if r["label"]]
        neg = [r[feat] for r in rows if not r["label"]]
        s = sweep(rows, feat, args.min_recall)
        a = auc(pos, neg)
        report["features"][feat] = {"auc": a, "pos_mean": sum(pos) / len(pos), "neg_mean": sum(neg) / len(neg),
                                    **s}
        sg = s["suggested"]
        print(f"{feat:<13} AUC={a:.3f}  mean pos={sum(pos) / len(pos):.3f} neg={sum(neg) / len(neg):.3f}  "
              f"suggested >= {sg['threshold']} -> precision {sg['precision']:.3f} recall {sg['recall']:.3f} "
              f"(kept {sg['kept']}/{n}, FP {sg['fp']})")
    print("\nnegatives with their feature values:")
    for r in sorted(rows, key=lambda r: r["kw_density"]):
        if not r["label"]:
            print(f"   L{r['line_no']:<4} kw={r['kw_density']:<7} score={r['score']:.3f} mo={r['model_output']:.3f}  {r['note']}")
    print("\nlowest-density positives:")
    for r in sorted((r for r in rows if r["label"]), key=lambda r: r["kw_density"])[:6]:
        print(f"   L{r['line_no']:<4} kw={r['kw_density']:<7} score={r['score']:.3f} mo={r['model_output']:.3f}  {r['note']}")
    # Evaluate the configured rule exactly as the fetcher applies it.
    from ..fetch.orbit import reject_reason
    flt = cfg["sources"]["orbit"]["filters"]
    kept = []
    for r in rows:
        p = pool[r["line_no"]]
        f = {k: p[k] for k in ("n_chars", "lang", "lang_conf", "kw_density")}
        if reject_reason({"text": p["text"], "score": p["score"], "model_output": p["model_output"]}, f, flt) is None:
            kept.append(r)
    tp = sum(r["label"] for r in kept)
    final = {"filters": flt, "kept": len(kept), "tp": tp, "fp": len(kept) - tp,
             "precision": tp / len(kept) if kept else None, "recall": tp / n_pos,
             "false_positives": [f"L{r['line_no']}: {r['note']}" for r in kept if not r["label"]],
             "false_negatives": [f"L{r['line_no']}: {r['note']}" for r in rows if r["label"] and r not in kept]}
    report["final_rule"] = final
    print(f"\nCONFIGURED RULE on labelled set: kept {final['kept']}/{n}, precision {final['precision']:.3f}, "
          f"recall {final['recall']:.3f}\n   FP: {final['false_positives']}\n   FN: {final['false_negatives']}")
    full_pool = list(pool.values())
    pool_kept = sum(1 for p in full_pool if reject_reason(
        {"text": p["text"], "score": p["score"], "model_output": p["model_output"]},
        {k: p[k] for k in ("n_chars", "lang", "lang_conf", "kw_density")}, flt) is None)
    report["final_rule"]["pool_keep_rate"] = pool_kept / len(full_pool)
    print(f"   keep rate on all {len(full_pool)} pool docs: {pool_kept / len(full_pool):.3f}")
    out = path(cfg, "raw") / "orbit" / "threshold_report.json"
    write_json(out, report)
    print(f"\nreport -> {out}")


if __name__ == "__main__":
    main()
