"""Write DATA_CARD.md from the actual stats files (no hand-typed counts).

  uv run python -m src.eda.data_card
"""
from __future__ import annotations

import json

from ..common.config import ROOT, load_config, path
from ..common.io import now_iso


def j(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    cfg = load_config()
    proc, ev, rep = path(cfg, "processed"), path(cfg, "eval_locked"), path(cfg, "reports")
    st = {s: j(proc / f"{s}.stats.json") for s in
          ("orbit", "nasa", "wikipedia", "arxiv", "general_chat", "bright_stars", "deep_sky")}
    cs, N = j(proc / "clean_stats.json"), j(rep / "eda_numbers.json")
    ab, aq, fp = j(ev / "astrobench_mcq.stats.json"), j(ev / "astroqa_en.stats.json"), j(ev / "eval_fingerprints.json")
    fun = cs.get("funnel", {})
    kept_tok = cs.get("kept_tokens", {})

    def row(src, license_, how, raw_n):
        f = fun.get(src, {})
        return (f"| `{src}.jsonl` | {license_} | {how} | {raw_n:,} | {f.get('5_after_decontam', 0):,} | "
                f"{kept_tok.get(src, 0):,} |")

    o, w, a, n = st["orbit"], st["wikipedia"], st["arxiv"], st["nasa"]
    lines = [
        f"# Data card: Quasar (V0) astronomy corpus\n\nGenerated {now_iso()} by `src/eda/data_card.py` from the "
        "pipeline's stats files. Decisions and reasons: `DECISIONS.md` (repo root). Analysis: `reports/EDA_REPORT.md`.\n",
        "## Knowledge corpus (RAG + SFT generation)\n",
        "| file | license | how fetched | docs fetched | docs in `corpus_clean.jsonl` | tokens in clean corpus |",
        "|---|---|---|---|---|---|",
        row("orbit", "Apache-2.0 (ORBIT-Astro); upstream ODC-By 1.0 (FineWeb-Edu)",
            f"HF `ericmofre23/ORBIT-Astro` `1B.jsonl`, streamed by HTTP Range ({o.get('mb_streamed')} MB of 4,656 MB); "
            f"filters: >=200 chars, English (fastText), astro keyword density >= 1.9, pseudoscience blocklist; "
            f"{o.get('seen', 0):,} docs seen", o.get("kept", 0)),
        row("nasa", "NASA content (no US copyright); `third_party_flag` marks © notices",
            f"science.nasa.gov sitemaps, quotas {json.dumps(n.get('quota'))}, trafilatura; 1 req/s, robots.txt "
            f"respected, HTML cached; per group {json.dumps(n.get('per_group'))}", n.get("kept", 0)),
        row("wikipedia", "CC BY-SA 4.0",
            f"MediaWiki API: category crawl (13 roots, depth 2, {w.get('categories_crawled', 0):,} categories, "
            f"{w.get('candidate_titles', 0):,} titles) + TextExtracts, 1 req/s, round-robin across roots", w.get("kept", 0)),
        row("arxiv", "CC0 1.0 (arXiv metadata)",
            f"HF `librarian-bots/arxiv-metadata-snapshot`, astro-ph*, first version >= 2020-01-01, title + abstract; "
            f"{a.get('rows_scanned', 0):,} rows scanned, {a.get('mb_read')} MB read; stop: {a.get('stop_reason')}",
            a.get("kept", 0)),
        f"\n`corpus_clean.jsonl`: {cs.get('kept_total', 0):,} docs, {sum(kept_tok.values()):,} tokens after "
        "dropping low-value pages (Wikipedia minor-planet lists, NASA event/community pages; removed per source: "
        f"{json.dumps(cs.get('content_filter_removed'))}), normalisation, < 200 chars, English, exact + near dedupe (MinHash Jaccard >= 0.8) and eval decontamination "
        f"(removed per source: {json.dumps(cs.get('decontam_removed'))}).\n",
        "Schema (JSONL): `id, source, url, title, text, license, attribution, fetched_at, n_chars, n_tokens, meta` "
        "(+ `third_party_flag`). `n_tokens` uses the `Qwen/Qwen3.5-2B` tokenizer.\n",
        "Filter fields in `corpus_clean.jsonl` (DECISIONS D28): `reading_level` (beginner <= Flesch-Kincaid grade 9 < "
        "intermediate <= 13 < research), `topic_bucket` (bucket with the most keyword hits, or `none`) and "
        "`topic_buckets` (every bucket with >= 2 hits). Same logic as the EDA report.\n",
        "## General chat mix\n",
        f"- `general_chat.jsonl`: {st['general_chat'].get('rows', 0):,} rows from `HuggingFaceTB/smol-smoltalk` "
        f"(Apache-2.0), {st['general_chat'].get('method')}, native `messages` format.\n",
        "## Structured catalogs (tools)\n",
        f"- `bright_stars.csv`: {st['bright_stars'].get('bright_rows', 0):,} stars with V mag <= 3.5 "
        f"({st['bright_stars'].get('with_proper_name', 0)} with proper names) from HYG v4.1 "
        "(`astronexus/HYG-Database`, CC BY-SA 4.0). The Sun is excluded.",
        f"- `deep_sky.csv`: {st['deep_sky'].get('rows_out', 0):,} objects ({st['deep_sky'].get('messier_unique', 0)} "
        f"Messier, {st['deep_sky'].get('ngc_selected', 0)} NGC with mag <= 10; magnitude band counts "
        f"{json.dumps(st['deep_sky'].get('mag_band_counts'))}; missing Messier: {st['deep_sky'].get('messier_missing')}) "
        "from OpenNGC (CC BY-SA 4.0).",
        f"- Ephemeris `de421.bsp` (JPL, via Skyfield's loader) is in `data/raw/skyfield/`; it is a tool file and is "
        "not part of releases.\n",
        "## Evaluation sets (`data/eval_locked/`; NEVER train on these)\n",
        f"- `astrobench_mcq.jsonl`: {ab.get('rows', 0):,} MCQs (AstroMLab, MIT). **No answer key** (withheld by the "
        "publishers), so it is used for decontamination only.",
        f"- `astroqa_en.jsonl`: {sum(aq.get('by_question_type', {}).values()):,} records by type "
        f"{json.dumps(aq.get('by_question_type'))}; {aq.get('with_answer_key', 0):,} with answer keys "
        "(matching has none publicly). License CC BY 4.0 (paper + GitHub README).",
        f"- `eval_fingerprints.json`: {fp.get('n_hashes', 0):,} normalised 13-gram hashes plus 8–12-word phrase "
        "hashes; contains no readable eval text and ships in the main release.\n",
        "## Known limitations\n",
        "- ORBIT filter thresholds were chosen on 60 hand-labelled docs (precision 0.981 in-sample, only 8 negatives); "
        "SEO spam wrapped around real news and astrology blog posts can pass.",
        "- Topic buckets and reading level are keyword and formula heuristics (Flesch-Kincaid), not human judgments.",
        "- Wikipedia text is the live revision at fetch time (revision id in `meta.revid`). Titles that redirect to an "
        f"article already fetched are skipped ({w.get('redirect_duplicates_skipped', 0):,} in this run; DECISIONS D24).",
        f"- `orbit.jsonl` keeps ORBIT's own repeated rows ({cs.get('removed_by_step', {}).get('orbit|3_exact_dup', 0):,} "
        "exact duplicates); they are removed in `corpus_clean.jsonl`, so use the clean file, not the per-source file, "
        "for counts and training.",
        "- NASA pages flagged `third_party_flag` include third-party images or credits; review before redistribution.",
    ]
    if N:
        lines.append(f"\nEDA numbers generated {N.get('generated_at')}; see `reports/EDA_REPORT.md`.")
    (ROOT / "DATA_CARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {ROOT / 'DATA_CARD.md'}")


if __name__ == "__main__":
    main()
