"""Build reports/EDA_REPORT.md + reports/figures/*.png + reports/eda_numbers.json.

Inputs: data/processed/{corpus_clean.jsonl, clean_stats.json, clean_log/*, <source>.stats.json},
        data/eval_locked/*.jsonl, reports/findings.md (hand-written Key findings + Recommendations).
  uv run python -m src.eda.make_report [--sample]
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.config import ROOT, load_config, path
from ..common.io import iter_jsonl, now_iso, write_json
from . import plots
from .metrics import BUCKET_NAMES, doc_features, eval_profile, load_json

log = logging.getLogger("eda")
SOURCES = plots.SOURCES
TARGET_BUCKETS = ["observing_sky", "telescopes_equipment", "astrophotography"]
GAP_THRESHOLD_PCT = 5.0


def md_table(df: pd.DataFrame, floatfmt: str = "{:,.1f}") -> str:
    def f(v):
        if v is pd.NA or v is None:
            return ""
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        return str(v).replace("|", "\\|").replace("\n", " ")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    df = df.copy()
    for c in df.columns:  # count columns that were upcast to float (dict -> DataFrame.T) print as integers
        col = df[c]
        if col.dtype.kind == "f" and col.notna().any() and (col.dropna() % 1 == 0).all():
            df[c] = col.astype("Int64")
    for idx, row in df.astype(object).iterrows():  # object dtype: int columns stay int in mixed rows
        lines.append("| " + " | ".join([str(idx)] + [f(v) for v in row.to_numpy()]) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    cfg = load_config()
    sub = "_sample" if args.sample else ""
    proc = path(cfg, "processed") / sub
    eval_dir = path(cfg, "eval_locked") / sub
    reports = path(cfg, "reports") / sub
    figs = reports / "figures"
    corpus = proc / "corpus_clean.jsonl"
    cs = load_json(proc / "clean_stats.json")
    if not corpus.exists() or not cs:
        raise FileNotFoundError("run src.clean.run_clean first")
    N: dict = {"generated_at": now_iso(), "sample": args.sample}
    S: list[str] = []  # report sections

    df = doc_features(corpus, proc / "eda" / "doc_features.parquet", args.workers)
    log.info("features for %d docs", len(df))
    srcs = [s for s in SOURCES if (df.source == s).any()]

    # ---------------- 1. funnel
    fetch = {s: load_json(proc / f"{s}.stats.json") for s in SOURCES}
    fetch_rows = {
        "wikipedia": f"{fetch['wikipedia'].get('candidate_titles', '?'):,} candidate titles from "
                     f"{fetch['wikipedia'].get('categories_crawled', '?'):,} categories -> "
                     f"{fetch['wikipedia'].get('kept', '?'):,} articles (cap {fetch['wikipedia'].get('cap', '?'):,}; "
                     f"empty {fetch['wikipedia'].get('empty_extracts', '?')}, missing {fetch['wikipedia'].get('missing_pages', '?')})"
        if fetch["wikipedia"] else "n/a",
        "nasa": f"candidates {json.dumps(fetch['nasa'].get('candidates'))} -> kept {fetch['nasa'].get('kept')} "
                f"(per group {json.dumps(fetch['nasa'].get('per_group'))}; failed {fetch['nasa'].get('failed')}, "
                f"empty {fetch['nasa'].get('empty')})" if fetch["nasa"] else "n/a",
        "arxiv": f"{fetch['arxiv'].get('rows_scanned', 0):,} rows scanned in {len(fetch['arxiv'].get('files_touched', []))} "
                 f"files ({fetch['arxiv'].get('mb_read')} MB read) -> {fetch['arxiv'].get('kept', 0):,} kept; "
                 f"stop: {fetch['arxiv'].get('stop_reason')}" if fetch["arxiv"] else "n/a",
        "orbit": f"{fetch['orbit'].get('seen', 0):,} docs streamed ({fetch['orbit'].get('mb_streamed')} MB) -> "
                 f"{fetch['orbit'].get('kept', 0):,} kept; rejected {json.dumps(fetch['orbit'].get('rejected'))}"
        if fetch["orbit"] else "n/a"}
    fun = pd.DataFrame(cs["funnel"])[srcs]
    fun.index.name = "step"
    fun["total"] = fun.sum(axis=1)
    N["fetch"] = fetch
    N["funnel"] = fun.to_dict()
    plots.funnel(fun[srcs], figs / "01_funnel.png")
    S.append("## 1. Document counts before and after each step\n\n**Fetch stage** (filters applied while "
             "downloading):\n\n" + "\n".join(f"- **{s}**: {fetch_rows[s]}" for s in SOURCES) +
             "\n\n**Cleaning stage** (docs remaining after each step):\n\n" + md_table(fun, "{:,.0f}") +
             f"\n\nBoilerplate lines stripped during normalisation: {json.dumps(cs['boilerplate_lines_removed'])}."
             "\n\n![funnel](figures/01_funnel.png)\n")

    # ---------------- 2. token lengths
    rows = {}
    for s in srcs + ["ALL"]:
        v = df.n_tokens if s == "ALL" else df.loc[df.source == s, "n_tokens"]
        rows[s] = {"docs": len(v), "mean": v.mean(), "p50": v.quantile(.5), "p90": v.quantile(.9),
                   "p99": v.quantile(.99), "max": v.max(), "total_tokens": v.sum()}
    tok = pd.DataFrame(rows).T
    tok.index.name = "source"
    N["tokens"] = tok.to_dict(orient="index")
    plots.token_hist(df, figs / "02_token_lengths.png")
    S.append("## 2. Token length distribution (Qwen/Qwen3.5-2B tokenizer)\n\n" + md_table(tok, "{:,.0f}") +
             "\n\n![tokens](figures/02_token_lengths.png)\n")

    # ---------------- 3. topic coverage
    in_b = pd.DataFrame({b: df[f"hits_{b}"] >= 2 for b in BUCKET_NAMES})
    in_b["source"] = df.source
    cnt = in_b.groupby("source")[BUCKET_NAMES].sum().reindex(srcs)
    pct = cnt.div(df.groupby("source").size().reindex(srcs), axis=0) * 100
    pct.loc["ALL"] = in_b[BUCKET_NAMES].mean() * 100
    cnt.loc["ALL"] = in_b[BUCKET_NAMES].sum()
    tok_b = pd.DataFrame({b: df.n_tokens.where(in_b[b], 0) for b in BUCKET_NAMES}).sum()
    prim = df.groupby(["source", "primary_bucket"]).size().unstack(fill_value=0).reindex(srcs)
    N["topics"] = {"pct_docs": pct.to_dict(orient="index"), "count_docs": cnt.to_dict(orient="index"),
                   "tokens_in_bucket": tok_b.to_dict(), "primary": prim.to_dict(orient="index"),
                   "no_bucket_pct": float((df.primary_bucket == "none").mean() * 100)}
    plots.heatmap(pct, figs / "03_topics.png", "Share of docs in each topic bucket (>= 2 keyword hits; multi-label)")
    cnt.index.name = pct.index.name = "source"
    S.append("## 3. Topic coverage\n\nA doc is in a bucket when it has >= 2 keyword hits for that bucket "
             "(multi-label; term lists in `src/common/astro_terms.py`). "
             f"{N['topics']['no_bucket_pct']:.1f}% of docs reach no bucket.\n\n**Docs per bucket (count)**\n\n"
             + md_table(cnt, "{:,.0f}") + "\n\n**Docs per bucket (% of source)**\n\n" + md_table(pct) +
             "\n\n**Primary bucket (most hits) counts**\n\n" + md_table(prim.rename_axis("source"), "{:,.0f}") +
             "\n\n![topics](figures/03_topics.png)\n")

    # ---------------- 4. reading level
    lv = (df.groupby("source")["level"].value_counts(normalize=True).unstack(fill_value=0) * 100) \
        .reindex(srcs).reindex(columns=["beginner", "intermediate", "research"], fill_value=0)
    lv["median_FK_grade"] = df.groupby("source").fk_grade.median().reindex(srcs)
    lv.loc["ALL"] = list(df["level"].value_counts(normalize=True).reindex(["beginner", "intermediate", "research"],
                                                                        fill_value=0) * 100) + [df.fk_grade.median()]
    lv.index.name = "source"
    N["reading"] = lv.to_dict(orient="index")
    plots.stacked_levels(lv.drop(index="ALL")[["beginner", "intermediate", "research"]], figs / "04_reading_level.png")
    S.append("## 4. Reading level (textstat Flesch-Kincaid grade, first 3,000 chars)\n\nBands: beginner <= grade 9, "
             "intermediate <= 13, research > 13.\n\n" + md_table(lv) + "\n\n![reading](figures/04_reading_level.png)\n")

    # ---------------- 5. duplicates
    removed = list(iter_jsonl(proc / "clean_log" / "removed.jsonl"))
    clusters = list(iter_jsonl(proc / "clean_log" / "dup_clusters.jsonl"))
    rem = pd.DataFrame(removed) if removed else pd.DataFrame(columns=["source", "step", "cross_source"])
    dup = {}
    for s in srcs:
        n_in = cs["funnel"][s]["2_after_language"]
        r = rem[rem.source == s] if len(rem) else rem
        ex = int((r.step == "3_exact_dup").sum()) if len(r) else 0
        nr = int((r.step == "4_near_dup").sum()) if len(r) else 0
        xs = int(r.get("cross_source", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()) if len(r) else 0
        dup[s] = {"docs_in": n_in, "exact_dups": ex, "near_dups": nr, "exact_%": 100 * ex / max(n_in, 1),
                  "near_%": 100 * nr / max(n_in, 1), "cross_source": xs}
    dupt = pd.DataFrame(dup).T
    dupt.index.name = "source"
    N["duplicates"] = dupt.to_dict(orient="index")
    plots.grouped_bars(dupt[["exact_%", "near_%"]].rename(columns={"exact_%": "exact duplicate",
                                                                   "near_%": "near duplicate"}),
                       figs / "05_duplicates.png", "Duplicate rate by source", "% of docs removed")
    top = sorted(clusters, key=lambda c: -c["size"])[:20]
    topt = pd.DataFrame([{"size": c["size"], "type": c["type"], "sources": ",".join(c["sources"]),
                          "snippet": c["snippet"][:110]} for c in top])
    topt.index = range(1, len(topt) + 1)
    topt.index.name = "#"
    N["top_dup_clusters"] = topt.to_dict(orient="records")
    S.append("## 5. Duplicate and near-duplicate rates\n\nExact = identical normalised text; near = MinHash "
             "Jaccard >= 0.8 (128 perms, 5-word shingles). Kept copy prefers wikipedia > nasa > arxiv > orbit.\n\n"
             + md_table(dupt) + "\n\n![dups](figures/05_duplicates.png)\n\n**Top 20 most-duplicated snippets**\n\n"
             + (md_table(topt, "{:,.0f}") if len(topt) else "_no duplicate clusters_") + "\n")

    # ---------------- 6. contamination
    con = pd.DataFrame({"removed_docs": cs["decontam_removed"]}).reindex(srcs)
    con["% of docs reaching step"] = [100 * cs["decontam_removed"][s] / max(cs["funnel"][s]["4_after_near_dedupe"], 1)
                                      for s in srcs]
    from ..clean import run_clean as rc
    rc._init_worker(str(eval_dir / "eval_fingerprints.json"), str(path(cfg, "raw") / "_models"))
    ids = set(random.Random(0).sample(list(df.id), min(3000, len(df))))
    resid = sum(1 for r in iter_jsonl(corpus) if r["id"] in ids and
                (lambda f: f["hits13"] + f["hits_short"])(rc._features((r["id"], r["source"], r["text"], r["id"]))))
    con.index.name = "source"
    N["contamination"] = {"removed": cs["decontam_removed"], "residual_check_docs": len(ids), "residual_hits": resid}
    plots.hbar(con["removed_docs"], figs / "06_contamination.png", "Docs removed by decontamination",
               "docs sharing >= 1 eval 13-gram or a whole 8-12-word eval phrase")
    S.append("## 6. Contamination (eval overlap)\n\n" + md_table(con) +
             f"\n\nResidual check after cleaning: re-scanned {len(ids):,} random docs of `corpus_clean.jsonl` "
             f"against the fingerprints -> **{resid} docs with any hit** (expected 0).\n\n"
             "![contamination](figures/06_contamination.png)\n")

    # ---------------- 7. eval profile
    ev = eval_profile(eval_dir)
    qt = ev.groupby(["file", "question_type"]).agg(items=("question_type", "size"),
                                                   with_answer_key=("has_answer_key", "sum"),
                                                   median_q_words=("q_words", "median"),
                                                   median_answer_words=("answer_words", "median"))
    qt.index = [f"{f} / {t}" for f, t in qt.index]
    qt.index.name = "file / question_type"
    evb = pd.Series({b: ev[f"in_{b}"].mean() * 100 for b in BUCKET_NAMES})
    N["eval"] = {"by_type": qt.to_dict(orient="index"), "bucket_pct": evb.to_dict(), "items": len(ev)}
    plots.hbar(ev.question_type.value_counts(), figs / "07a_eval_types.png", "Eval items by question type", "items")
    plots.eval_answer_lengths(ev, figs / "07b_eval_answer_len.png")
    S.append("## 7. Eval set profile (`data/eval_locked/`, never used for training)\n\n" + md_table(qt) +
             "\n\n**Eval items touching each topic bucket (>= 1 keyword hit, %)**\n\n" +
             md_table(evb.to_frame("% of eval items").rename_axis("bucket")) +
             "\n\n![types](figures/07a_eval_types.png)\n\n![answers](figures/07b_eval_answer_len.png)\n")

    # ---------------- 8. coverage gaps
    tot_tok = df.n_tokens.sum()
    gap = pd.DataFrame({"% corpus docs": pct.loc["ALL"], "% corpus tokens": tok_b / tot_tok * 100,
                        "% eval items": evb})
    gap["target_user_topic"] = ["yes" if b in TARGET_BUCKETS else "" for b in gap.index]
    gap["under_represented (<5% docs)"] = ["YES" if v < GAP_THRESHOLD_PCT else "" for v in gap["% corpus docs"]]
    gap.index.name = "bucket"
    N["gaps"] = gap.to_dict(orient="index")
    plots.grouped_bars(gap[["% corpus docs", "% eval items"]].sort_values("% corpus docs"), figs / "08_gaps.png",
                       "Topic share: corpus vs eval set", "% of docs / items")
    S.append("## 8. Coverage gaps\n\nTarget-user topics: observing / naked-eye sky (incl. 'tonight's sky'), "
             "telescopes & equipment, astrophotography. A bucket is flagged when < 5% of corpus docs reach it.\n\n"
             + md_table(gap) + "\n\n![gaps](figures/08_gaps.png)\n")

    # ---------------- 9. license summary
    lic = df.groupby("license_label").agg(docs=("id", "size"), tokens=("n_tokens", "sum"))
    lic["% tokens"] = lic.tokens / lic.tokens.sum() * 100
    lic = lic.sort_values("tokens", ascending=False)
    N["licenses"] = lic.to_dict(orient="index")
    plots.hbar(lic.tokens, figs / "09_licenses.png", "Tokens per license", "tokens")
    S.append("## 9. License summary\n\n" + md_table(lic, "{:,.1f}") +
             "\n\nNASA pages with a third-party copyright notice are listed separately (`third_party_flag`); "
             "review or drop them before redistribution.\n\n![licenses](figures/09_licenses.png)\n")

    # ---------------- 10. examples
    ex_lines = []
    by_src: dict[str, list] = {s: [] for s in srcs}
    for r in iter_jsonl(corpus):
        by_src[r["source"]].append((r["id"], r.get("title"), r["text"]))
    for s in srcs:
        ex_lines.append(f"### {s}\n")
        for rid, title, text in random.Random(42).sample(by_src[s], min(5, len(by_src[s]))):
            snippet = " ".join(text.split())[:350]
            ex_lines.append(f"- `{rid}` **{title or '(no title)'}**: {snippet}…")
        ex_lines.append("")
    S.append("## 10. Random examples (5 per source, seed 42, truncated to 350 chars)\n\n" + "\n".join(ex_lines))

    # ---------------- assemble
    write_json(reports / "eda_numbers.json", N)
    findings = reports / "findings.md"
    head = (f"# EDA report: Quasar (V0) astronomy corpus{' (SAMPLE RUN)' if args.sample else ''}\n\n"
            f"Generated {N['generated_at']} by `src/eda/make_report.py` from `{corpus.relative_to(ROOT)}` "
            f"({len(df):,} docs, {int(df.n_tokens.sum()):,} tokens). Every number below is computed from the data; "
            "figures have the same numbers in the table beside them.\n\n")
    tail = findings.read_text(encoding="utf-8") if findings.exists() else \
        "## Key findings\n\n_Not written yet: `reports/findings.md` is written after reviewing these numbers._\n"
    (reports / "EDA_REPORT.md").write_text(head + "\n".join(S) + "\n" + tail, encoding="utf-8")
    log.info("report -> %s", reports / "EDA_REPORT.md")


if __name__ == "__main__":
    main()
