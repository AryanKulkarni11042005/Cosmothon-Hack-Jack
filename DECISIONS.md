# Data decisions: Quasar (V0)

Each data decision with a one-line reason. Newest entries at the bottom of each section. Status:
**ACTIVE** = in effect; **PENDING** = needs a team decision before the full run.

## Sources

| # | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D1 | 2026-12-08 | **HYG v4.1** (`astronexus/HYG-Database`, `hyg/CURRENT/hygdata_v41.csv`, CC BY-SA 4.0) replaces Hipparcos for `bright_stars.csv` | CDS `/ftp/cats/` returned 404 "currently unavailable" for `hip_main.dat`; HYG also carries proper names, Bayer/Flamsteed, HIP/HD/HR ids | ACTIVE |
| D2 | 2026-12-08 | Exclude the Sun (HYG id 0) from `bright_stars.csv` | It is not a night-sky star for tool lookups | ACTIVE |
| D3 | 2026-12-08 | arXiv filter on **`versions[0].created` ≥ 2020-01-01** (first-version date), not `update_date`; **cap lowered 60k → 30k** | `update_date` is the latest revision, so old papers revised after 2020 would pass (sample: only 200 of 63,375 scanned rows qualify). Lower cap: beginner focus; arXiv is the lowest-priority source | ACTIVE |
| D4 | 2026-12-08 | arXiv: read parquet row groups with only the needed columns, stop when a row group's max `update_date` < 2020; **transfer ceiling 2.5 GB** (approved) | Snapshot is sorted by `update_date` desc, and created ≤ updated, so nothing older can qualify. If the ceiling is hit before 30k, the run stops and reports the shortfall | ACTIVE |
| D5 | 2026-12-08 | Wikipedia **titles via MediaWiki API** (`generator=categorymembers`, ns=0, depth ≤ 2, disambiguation pages dropped via `pageprops`) | Requested; one call returns 500 members plus disambiguation flags | ACTIVE |
| D6 | 2026-12-08 | ~~Wikipedia text from HF `wikimedia/wikipedia` 20231101.en~~ → **Wikipedia text via the TextExtracts API** (`prop=extracts&explaintext`, 1 article/request, 1 req/s, cap 10k), cut at the first trailing References/External links/See also/... section; checkpoint every 100 articles | The dump route needed a ~6 MB row-group read per article (~15–30 GB for 10k) and was frozen at 2023-11. The API is ~3 h, a few hundred MB, current text (revision id recorded per article) | ACTIVE (superseded the dump plan) |
| D7 | 2026-12-08 | NASA: sitemap groups with **quotas topic 1500 / mission 800 / exoplanet 300 / page 200 / post 200**; quota a group cannot fill (too few candidates, empty or failed pages) **spills over to topic**. First-path-segment allow/deny rules (deny: researchers, biological-physical, earth-science, climate-change, about-us, ...) | Strict priority would have filled all 3,000 with topic pages (~3.5k pass the rules); quotas keep missions, exoplanet catalog entries and news in the mix. Note: exoplanet-catalog pages are short template entries, hence the small quota | ACTIVE |
| D8 | 2026-12-08 | NASA `third_party_flag` = page shows "©" / "(c) YYYY" / "copyright"; snippets kept in `meta.third_party_notices` | Simple, auditable rule; flags pages that need care before reuse | ACTIVE |
| D9 | 2026-12-08 | OpenNGC NGC selection uses **V-Mag, falling back to B-Mag**; `mag_band` column records V/B/none | V-Mag is often empty in OpenNGC; sample: 486 V, 26 B, 8 none | ACTIVE |
| D10 | 2026-12-08 | OpenNGC: drop Type `Dup` and `NonEx` from the NGC ≤ 10 mag selection; keep every Messier row | Duplicates and non-existent objects are not useful tool targets | ACTIVE |
| D11 | 2026-12-08 | **M102 is absent** from `deep_sky.csv` | OpenNGC does not assign M102 (historically ambiguous); not guessed | ACTIVE |
| D12 | 2026-12-08 | smol-smoltalk: download the full train split (922 MB) and `shuffle(seed=42).select(1000)` | Uniform sample needs the whole split; under the 2 GB limit | ACTIVE |

## ORBIT filtering

| # | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D13 | 2026-12-08 | Filters: ≥ 200 chars; English via fastText lid.176 with confidence ≥ 0.65; **astronomy keyword density ≥ 1.9 hits / 100 words**; blocklist regex `electric universe\|thunderbolts\|plasma cosmology` | Chosen on 60 hand-labelled docs (52 astronomy / 8 not). Density separated best (AUC 0.805) vs `score` (0.692) and `model_output` (0.671), so those two are unused | ACTIVE |
| D14 | 2026-12-08 | Final rule on the labelled set: **precision 0.981, recall 0.981** (kept 52/60; 1 FP = astrology post, 1 FN = news with messy comments); baseline precision without filtering 0.867; keeps 89% of the 200-doc pool | In-sample estimate (threshold picked on the same 60 docs, only 8 negatives), so real precision is likely lower. Labels: `astro-data/labels/orbit_labels.csv` (labelled by Claude from text only, without seeing scores; please spot-check) | ACTIVE |
| D15 | 2026-12-08 | Do **not** block `astrolog*` terms | They also hit legitimate history-of-astronomy docs (Star of Bethlehem, Antikythera mechanism) in the pool | ACTIVE |
| D16 | 2026-12-08 | Known gap: SEO spam wrapped around real astronomy news passes (e.g. diamond-jewellery ad + "diamond rain on Saturn", density 3.4) | Keyword features cannot separate it; near-dedupe and EDA spot checks will show how common it is | ACTIVE |

## Evaluation sets

| # | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D17 | 2026-12-08 | **Astrobench MCQ has no answer key**: used for decontamination only; `answer` is null; answers are never generated | Dataset README: keys "intentionally omitted"; scoring is by emailing predictions to AstroMLab. No other AstroMLab HF dataset or GitHub repo carries keys | ACTIVE |
| D18 | 2026-12-08 | Astro-QA license recorded as **CC BY 4.0** | Stated in the paper (doi:10.1038/s41597-025-04613-9, "Data Records") and the GitHub README (ACMISLab/Astro-QA); figshare metadata lists none | ACTIVE |
| D19 | 2026-12-08 | **Astro-QA matching (MT, 355 rows / 78 groups) has no public answer key**: one record per group, `answer` null, decontamination only | Group columns are shuffled options; the official scorer reads a separate, unpublished `answer_sheet`; GitHub `matching_EN.xlsx` is byte-identical in content to figshare `MT_EN.xlsx` | ACTIVE |
| D20 | 2026-12-08 | Astro-QA SMC(4) (1,297), SMC(5) (402), MMC (157), JU (317) have complete keys (0 missing) and are the main scored MCQ/TF benchmark; TM&SQ (554) has reference answers | Verified by reading every row | ACTIVE |
| D21 | 2026-12-08 | Fingerprints = blake2b-64 of normalised word **13-grams** over question + options + answer text + explanation; text parts of 8–12 words are hashed whole (by length); parts under 8 words are ignored and counted | Stricter decontamination (explanations leak answers); very short parts like "Galileo" would flag huge numbers of docs. The file holds no readable eval text, so it can ship in the main release | ACTIVE |

## Release

| # | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D22 | 2026-12-08 | Releases go to `astro-data/releases/v{N}/` (git-ignored), eval package separately in `v{N}_eval/`; `eval_fingerprints.json` in main; MANIFEST with rows / bytes / sha256 and git commit; export refuses if code paths are dirty (unless `--allow-dirty`) or the version exists | Reproducibility plus eval isolation | ACTIVE |
| D23 | 2026-12-08 | Releases **exclude tools and caches**: fastText `lid.176.bin`, `de421.bsp`, any `.bin/.ftz/.bsp/.safetensors/.pt/.onnx`, temp/lock files, dotfiles; only `data/processed`, eval files and docs are packaged | Tools are reproducible from their sources and aren't our data (licensing and size) | ACTIVE |

## Open questions

- ORBIT labels (`labels/orbit_labels.csv`) are being spot-checked by Aryan; **thresholds (D13/D14) stay frozen until that review is back**.
- Resolved 2026-12-08: Wikipedia source → TextExtracts (D6); arXiv transfer ≤ 2.5 GB with cap 30k (D3/D4); NASA quotas (D7).
