# Data card: Quasar (V0) astronomy corpus

Generated 2026-12-09T05:52:51Z by `src/eda/data_card.py` from the pipeline's stats files. Decisions and reasons: `DECISIONS.md` (repo root). Analysis: `reports/EDA_REPORT.md`.

## Knowledge corpus (RAG + SFT generation)

| file | license | how fetched | docs fetched | docs in `corpus_clean.jsonl` | tokens in clean corpus |
|---|---|---|---|---|---|
| `orbit.jsonl` | Apache-2.0 (ORBIT-Astro); upstream ODC-By 1.0 (FineWeb-Edu) | HF `ericmofre23/ORBIT-Astro` `1B.jsonl`, streamed by HTTP Range (1119.5 MB of 4,656 MB); filters: >=200 chars, English (fastText), astro keyword density >= 1.9, pseudoscience blocklist; 178,556 docs seen | 150,000 | 121,731 | 146,303,440 |
| `nasa.jsonl` | NASA content (no US copyright); `third_party_flag` marks © notices | science.nasa.gov sitemaps, quotas {"topic": 1500, "mission": 800, "exoplanet": 300, "page": 200, "post": 200}, trafilatura; 1 req/s, robots.txt respected, HTML cached; per group {"topic": 1698, "mission": 800, "exoplanet": 300, "page": 2, "post": 200} | 3,000 | 2,287 | 1,952,754 |
| `wikipedia.jsonl` | CC BY-SA 4.0 | MediaWiki API: category crawl (13 roots, depth 2, 1,888 categories, 33,302 titles) + TextExtracts, 1 req/s, round-robin across roots | 10,000 | 9,449 | 11,187,867 |
| `arxiv.jsonl` | CC0 1.0 (arXiv metadata) | HF `librarian-bots/arxiv-metadata-snapshot`, astro-ph*, first version >= 2020-01-01, title + abstract; 483,274 rows scanned, 405.6 MB read; stop: cap 30000 reached | 30,000 | 29,966 | 9,891,514 |

`corpus_clean.jsonl`: 163,433 docs, 169,335,575 tokens after dropping low-value pages (Wikipedia minor-planet lists, NASA event/community pages; removed per source: {"wikipedia": 82, "nasa": 494, "arxiv": 0, "orbit": 0}), normalisation, < 200 chars, English, exact + near dedupe (MinHash Jaccard >= 0.8) and eval decontamination (removed per source: {"wikipedia": 49, "nasa": 9, "arxiv": 11, "orbit": 1206}).

Schema (JSONL): `id, source, url, title, text, license, attribution, fetched_at, n_chars, n_tokens, meta` (+ `third_party_flag`). `n_tokens` uses the `Qwen/Qwen3.5-2B` tokenizer.

Filter fields in `corpus_clean.jsonl` (DECISIONS D28): `reading_level` (beginner <= Flesch-Kincaid grade 9 < intermediate <= 13 < research), `topic_bucket` (bucket with the most keyword hits, or `none`) and `topic_buckets` (every bucket with >= 2 hits). Same logic as the EDA report.

## General chat mix

- `general_chat.jsonl`: 1,000 rows from `HuggingFaceTB/smol-smoltalk` (Apache-2.0), datasets shuffle(seed=42).select(range(1000)) over 460341 train rows, native `messages` format.

## Structured catalogs (tools)

- `bright_stars.csv`: 291 stars with V mag <= 3.5 (189 with proper names) from HYG v4.1 (`astronexus/HYG-Database`, CC BY-SA 4.0). The Sun is excluded.
- `deep_sky.csv`: 520 objects (109 Messier, 410 NGC with mag <= 10; magnitude band counts {"V": 486, "B": 26, "none": 8}; missing Messier: ['M102']) from OpenNGC (CC BY-SA 4.0).
- Ephemeris `de421.bsp` (JPL, via Skyfield's loader) is in `data/raw/skyfield/`; it is a tool file and is not part of releases.

## Evaluation sets (`data/eval_locked/`; NEVER train on these)

- `astrobench_mcq.jsonl`: 3,846 MCQs (AstroMLab, MIT). **No answer key** (withheld by the publishers), so it is used for decontamination only.
- `astroqa_en.jsonl`: 2,805 records by type {"single_choice_4": 1297, "single_choice_5": 402, "multi_choice": 157, "true_false": 317, "terminology": 323, "short_answer": 231, "matching": 78}; 2,727 with answer keys (matching has none publicly). License CC BY 4.0 (paper + GitHub README).
- `eval_fingerprints.json`: 262,295 normalised 13-gram hashes plus 8–12-word phrase hashes; contains no readable eval text and ships in the main release.

## Known limitations

- ORBIT filter thresholds were chosen on 60 hand-labelled docs (precision 0.981 in-sample, only 8 negatives); SEO spam wrapped around real news and astrology blog posts can pass.
- Topic buckets and reading level are keyword and formula heuristics (Flesch-Kincaid), not human judgments.
- Wikipedia text is the live revision at fetch time (revision id in `meta.revid`). Titles that redirect to an article already fetched are skipped (1,498 in this run; DECISIONS D24).
- `orbit.jsonl` keeps ORBIT's own repeated rows (19,799 exact duplicates); they are removed in `corpus_clean.jsonl`, so use the clean file, not the per-source file, for counts and training.
- NASA pages flagged `third_party_flag` include third-party images or credits; review before redistribution.

EDA numbers generated 2026-12-09T05:52:00Z; see `reports/EDA_REPORT.md`.
