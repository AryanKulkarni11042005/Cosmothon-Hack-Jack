## Key findings

_Written by hand on 2026-12-09 after reading the numbers above; every figure comes from this report or from queries on
`corpus_clean.jsonl` and `doc_features.parquet`._

1. **ORBIT dominates the corpus: 86.4% of tokens** (146.3M of 169.3M) and 74.5% of docs (121,731 of 163,433). Any
   training or retrieval mix that samples uniformly will mostly be web text.
2. **ORBIT repeats itself: 19,799 of its 150,000 rows (13.2%) were exact duplicates**, plus 7,264 near duplicates
   (4.8%). The curated sources are almost clean (Wikipedia 0.1% near; arXiv < 0.1%). Cross-source duplicates are
   rare (121): 105 ORBIT copies of NASA pages and 16 of Wikipedia articles, and the NASA or Wikipedia copy was kept.
3. **The corpus is not beginner-level: only 9.1% of docs score Flesch-Kincaid grade ≤ 9** (14,891 docs: ORBIT
   12,472, Wikipedia 1,782, NASA 499, arXiv 138). arXiv is 87.9% research-level (median grade 16.5); the median doc
   overall reads at grade 12.4.
4. **Astrophotography is the one flagged gap: 1.6% of docs** (2,674), and only 209 of them are beginner-level.
   Observing the sky reaches 17.0% of docs (5,515 beginner-level), telescopes & equipment 40.4%.
5. **The corpus and the eval sets weight topics differently.** Missions & spacecraft appear in 46.8% of corpus docs
   but only 5.9% of eval items; stars (38.1% of eval items) and galaxies (24.0%) are what the evals test most.
6. **Lengths are moderate and well bounded:** overall p50 666 tokens, p90 1,844, p99 7,486. arXiv abstracts are
   uniform (p50 333, max 720); Wikipedia has the longest tail (p99 10,205; max 41,647).
7. **Contamination was small and is now cleared:** 1,275 docs shared text with the eval sets (ORBIT 1,206 = 1.0%,
   Wikipedia 49, arXiv 11, NASA 9). A re-scan of 3,000 random clean docs found 0 hits.
8. **Low-value pages were dropped (DECISIONS D27):** 82 Wikipedia "List of minor planets" pages and 494 NASA
   event / community pages (seminars, ExoPAG meetings, SIG/SAG groups) were removed before cleaning. Net effect on
   the clean corpus: −50 Wikipedia, −343 NASA docs. Wikipedia near duplicates fell from 42 to 11, since those list
   pages were most of them. 225 other Wikipedia "List of …" pages remain (lists of exoplanets, stars, craters) and
   are kept.

## Recommendations

| # | Recommendation | Based on |
|---|---|---|
| R1 | **SFT generation must rewrite to beginner level.** Use source docs for facts, but generate answers at a beginner reading level. | Only 9.1% of source docs are beginner-level |
| R2 | **Cap ORBIT at ≤ 50% of SFT seed docs; oversample astrophotography** (and observing the sky). Prefer Wikipedia or NASA when a topic is covered by both. | ORBIT is 86.4% of tokens; astrophotography is 1.6% of docs |
| R3 | **RAG chunking: 512-token chunks with 64-token overlap.** Split Wikipedia on section headings (TextExtracts keeps `==` headings) before the token window. | 90%+ of arXiv abstracts (p90 452) and the median NASA page (p50 399) fit in one chunk; median ORBIT doc (p50 811) is 2 chunks; about 456k chunks in total |
| R4 | **Seed beginner questions from Wikipedia and NASA first** (1,782 + 499 beginner docs), filtering on `reading_level == "beginner"`. Tilt toward stars and galaxies. | Stars and galaxies are what the evals test most |
| R5 | **Use arXiv for retrieval, not beginner SFT.** Keep it in the RAG index for "what's new" questions. | 87.9% of arXiv is research-level |
| R6 | **Review the 15 NASA pages with `third_party_flag`** before any redistribution. | They carry third-party copyright notices |
| R7 | **Close the astrophotography gap with a new source** (for example CC-licensed astrophotography guides or more Wikipedia imaging categories). | The Wikipedia Astrophotography root contributed only 50 articles |
| R8 | **Treat topic buckets and reading levels as heuristics** (keyword counts and a readability formula). | 14.1% of arXiv docs match no bucket, which points at missing vocabulary (e.g. gravitational waves), not off-topic papers |
