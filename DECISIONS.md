# Data decisions: Quasar (V0)

Every data decision, with the reason behind it. Sections follow the pipeline order; newest entries are at the bottom
of each section. **ACTIVE** = in effect; **SUPERSEDED** = replaced by a later entry.

## Sources

| # | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D1 | 2026-12-08 | **HYG v4.1** (`astronexus/HYG-Database`, `hyg/CURRENT/hygdata_v41.csv`, CC BY-SA 4.0) replaces Hipparcos for `bright_stars.csv` | CDS `/ftp/cats/` returned 404 "currently unavailable" for `hip_main.dat`; HYG also carries proper names, Bayer/Flamsteed, HIP/HD/HR ids | ACTIVE |
| D2 | 2026-12-08 | Exclude the Sun (HYG id 0) from `bright_stars.csv` | It is not a night-sky star for tool lookups | ACTIVE |
| D3 | 2026-12-08 | arXiv filter on **`versions[0].created` ≥ 2020-01-01** (first-version date), not `update_date`; **cap lowered 60k → 30k** | `update_date` is the latest revision, so old papers revised after 2020 would pass (sample: only 200 of 63,375 scanned rows qualify). Lower cap: beginner focus; arXiv is the lowest-priority source | ACTIVE |
| D4 | 2026-12-08 | arXiv: read parquet row groups with only the needed columns, stop when a row group's max `update_date` < 2020; **transfer ceiling 2.5 GB** (approved) | Snapshot is sorted by `update_date` desc, and created ≤ updated, so nothing older can qualify. If the ceiling is hit before 30k, the run stops and reports the shortfall | ACTIVE |
| D5 | 2026-12-08 | Wikipedia **titles via MediaWiki API** (`generator=categorymembers`, ns=0, depth ≤ 2, disambiguation pages dropped via `pageprops`) | Requested; one call returns 500 members plus disambiguation flags | ACTIVE |
| D6 | 2026-12-08 | **Wikipedia text via the TextExtracts API** (replaced the planned HF `wikimedia/wikipedia` dump) (`prop=extracts&explaintext`, 1 article/request, 1 req/s, cap 10k), cut at the first trailing References/External links/See also/... section; checkpoint every 100 articles | The dump route needed a ~6 MB row-group read per article (~15–30 GB for 10k) and was frozen at 2023-11. The API is ~3 h, a few hundred MB, current text (revision id recorded per article) | ACTIVE |
| D7 | 2026-12-08 | NASA: sitemap groups with **quotas topic 1500 / mission 800 / exoplanet 300 / page 200 / post 200**; quota a group cannot fill (too few candidates, empty or failed pages) **spills over to topic**. First-path-segment allow/deny rules (deny: researchers, biological-physical, earth-science, climate-change, about-us, ...) | Strict priority would have filled all 3,000 with topic pages (~3.5k pass the rules); quotas keep missions, exoplanet catalog entries and news in the mix (exoplanet pages are short templates, hence the small quota). Full run: `page` had only 2 candidates, so the result is topic 1,698 / mission 800 / exoplanet 300 / page 2 / post 200; 1 URL failed (404), 21 pages were empty | ACTIVE |
| D8 | 2026-12-08 | NASA `third_party_flag` = page shows "©" / "(c) YYYY" / "copyright"; snippets kept in `meta.third_party_notices` | Simple, auditable rule; flags pages that need care before reuse | ACTIVE |
| D9 | 2026-12-08 | OpenNGC NGC selection uses **V-Mag, falling back to B-Mag**; `mag_band` column records V/B/none | V-Mag is often empty in OpenNGC; sample: 486 V, 26 B, 8 none | ACTIVE |
| D10 | 2026-12-08 | OpenNGC: drop Type `Dup` and `NonEx` from the NGC ≤ 10 mag selection; keep every Messier row | Duplicates and non-existent objects are not useful tool targets | ACTIVE |
| D11 | 2026-12-08 | **M102 is absent** from `deep_sky.csv` | OpenNGC does not assign M102 (historically ambiguous); not guessed | ACTIVE |
| D12 | 2026-12-08 | smol-smoltalk: download the full train split (1.9 GB on disk) and `shuffle(seed=42).select(1000)` | A uniform sample needs the whole split; still under the 2 GB per-download limit | ACTIVE |

## ORBIT filtering

| # | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D13 | 2026-12-08 | Filters: ≥ 200 chars; English via fastText lid.176 with confidence ≥ 0.65; **astronomy keyword density ≥ 1.9 hits / 100 words**; blocklist regex `electric universe\|thunderbolts\|plasma cosmology` | Chosen on 60 hand-labelled docs (52 astronomy / 8 not). Density separated best (AUC 0.805) vs `score` (0.692) and `model_output` (0.671), so those two are unused | ACTIVE |
| D14 | 2026-12-08 | Final rule on the labelled set: **precision 0.981, recall 0.981** (kept 52/60; 1 FP = astrology post, 1 FN = news with messy comments); baseline precision without filtering 0.867; keeps 89% of the 200-doc pool | In-sample estimate (threshold picked on the same 60 docs, only 8 negatives), so real precision is likely lower. Labels: `astro-data/labels/orbit_labels.csv`. **The labels are model-generated (Claude, from text only, without seeing scores) and not human-verified**: no human spot-check was done (team decision 2026-12-09), so the 1.9 threshold is kept as is | ACTIVE |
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

## Cleaning

| # | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D24 | 2026-12-09 | Wikipedia: a fetched page whose **resolved** pageid is already in the output is skipped (`redirect_duplicates_skipped`), and titles are deduped by pageid across roots. The first full run had 886 such repeats (all identical text); the file was deduped to 9,114 (original kept as `data/raw/wikipedia/wikipedia.jsonl.before_dedupe_2026-12-09`) and topped up to the 10k cap | Different crawl titles redirect to the same article; counting them would silently fill the cap with duplicates | ACTIVE |
| D25 | 2026-12-09 | Cleaning keys docs by **row position** (`source#row`), not by `id`; repeated ids are handled by exact dedupe and logged in `removed.jsonl`; pass 2 refuses to write two survivors with the same id | ORBIT ids hash the text, and ORBIT repeats itself (19,799 exact duplicates after normalisation). Keying by id merged them silently (the funnel showed 130,555 input rows instead of 150,000) and let the copies into `corpus_clean.jsonl` | ACTIVE |
| D26 | 2026-12-09 | Cleaning parameters: < 200 chars after normalisation, fastText English conf ≥ 0.65, exact dedupe on normalised text, MinHash 128 perms on word 5-shingles with Jaccard ≥ 0.8, decontamination on any 13-gram hit or exact 8–12-word phrase hit; priority wikipedia > nasa > arxiv > orbit decides which copy survives | Keeps the curated sources when the web crawl copies them | ACTIVE |
| D27 | 2026-12-09 | First cleaning step drops low-value pages by **url + title rules** (`src/clean/content_filter.py`): Wikipedia titles starting "List of minor planets" (82 removed) and NASA event / community pages: URL with `/community/`, `/meetings/`, `/events/` or seminar / webinar / workshop / meeting / kickoff / splinter / colloquium / town hall / symposium, or those words (plus conference / agenda) in the title (494 removed). Net change in the clean corpus: Wikipedia −50, NASA −343 | EDA showed the minor-planet lists were the biggest near-duplicate clusters and the NASA pages are dates and agendas, useless for beginner Q&A. URL/title rules are auditable; NASA technology overviews and other "List of …" pages (exoplanets, stars) are kept | ACTIVE |
| D28 | 2026-12-09 | Every `corpus_clean.jsonl` record carries **`reading_level`** (beginner ≤ FK grade 9 < intermediate ≤ 13 < research), **`topic_bucket`** (bucket with the most keyword hits, ≥ 2; else `none`) and **`topic_buckets`** (all buckets with ≥ 2 hits, most first). Computed by `src/eda/metrics.label_text`, the same function the EDA uses | Teammates can filter for SFT generation and RAG without recomputing, and the labels cannot drift from the report | ACTIVE |

## Release

| # | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D22 | 2026-12-08 | Releases go to `astro-data/releases/v{N}/` (git-ignored), eval package separately in `v{N}_eval/`; `eval_fingerprints.json` in main; MANIFEST with rows / bytes / sha256 and git commit; export refuses if code paths are dirty (unless `--allow-dirty`) or the version exists | Reproducibility plus eval isolation | ACTIVE |
| D23 | 2026-12-08 | Releases **exclude tools and caches**: fastText `lid.176.bin`, `de421.bsp`, any `.bin/.ftz/.bsp/.safetensors/.pt/.onnx`, temp/lock files, run logs (`.log`), dotfiles; only `data/processed`, eval files and docs are packaged | Tools are reproducible from their sources and aren't our data (licensing and size) | ACTIVE |

## Training formats and setup

| # | Date | Decision | Reason | Status |
|---|---|---|---|---|
| D29 | 2026-12-09 | **CONTRACTS.md v1**: SFT records in Qwen chat format; tool calls in Qwen3.5's native XML format with `arguments` as JSON objects; tool results as `tool` messages; system prompt v1; RAG context as `[n] (source: title) text`, k=3, cited `[n]` | Verified by rendering through Qwen3.5's own chat template: string arguments crash it (`TypeError`), tool results land in user turns so the assistant-only mask excludes them | ACTIVE |
| D30 | 2026-12-09 | **`tools_v1` frozen** in `contracts/tools_v1.json` (checksum over canonical JSON in CONTRACTS.md §4); training and llama-server use the identical file; every example (incl. general chat) is rendered with all four tools. Block = 625 tokens (202 fixed Qwen text + 420 ours); `identify.datetime` and `scope_calc.eyepiece_afov_deg` dropped (now / 50° defaults); `identify` covers Moon and planets; planets go to `sky_now`, not `catalog` | Same prompt shape in training and inference; the long first draft cost 929 tokens | ACTIVE |
| D31 | 2026-12-09 | Loss mask = Unsloth `train_on_responses_only` on the official template (`<|im_start|>user\n` / `<|im_start|>assistant\n`), not TRL's `qwen3_5_nothink_training` template; over-length examples are dropped, never truncated | TRL's training template always emits the think block, so multi-turn training text would differ from inference rendering | ACTIVE |
| D32 | 2026-12-09 | Training environment is separate from the data environment (`training/.venv`): unsloth 2026.12.5 needs transformers ≤ 5.17 and datasets < 5; resolved locally to transformers 5.17.0, trl 1.15.0, peft 0.22.0, torch 2.14.1+cu130. No pins invented: Kaggle versions are frozen into `training/requirements-kaggle.txt` from a real run | The data env has transformers 5.27 / datasets 5.2, outside Unsloth's ranges | ACTIVE |
| D33 | 2026-12-09 | On GPUs without bf16 (Kaggle T4) Unsloth **forces float32** for `qwen3_5` ("Qwen3.5 GDN layers produce NaN grad norms in float16"), so T4 runs are float32, not fp16; local RTX 3050 runs bf16. **Both models train on Kaggle T4 in the same float32 path**, so precision is identical for the 0.8B and the 2B and the size comparison stays fair; local bf16 runs are smoke tests only | Found in Unsloth's loader source; affects T4 memory and speed estimates | ACTIVE (T4 behaviour to confirm on the first Kaggle run) |
| D34 | 2026-12-09 | **`max_seq_len` is decided by a memory probe** on Kaggle T4: the notebook's `MEMORY_PROBE` mode (Qwen3.5-2B, 3072-token sequences, 3 optimizer steps × 16 micro-batches so memory and s/step match real training, float32 path; also projects full-run hours). Peak reserved memory leaves ≥ ~2 GB headroom → **3072 for both models** (512-token chunks, k=3); otherwise **2048 for both**. Note: with the v1.1 header lines, 2048 + 350-token chunks at k=3 would drop ~half the grounded examples, so the 2048 branch needs ≤ 250-token chunks at k=3 or ≤ 350 at k=2 (CONTRACTS.md §7). One config value (`MAX_SEQ_LEN`) | Measured, not guessed; same value for both sizes keeps the comparison fair | PENDING (probe result) |
| D35 | 2026-12-09 | **CONTRACTS v1.1**: the system message always carries `Current local time: <ISO 8601 with offset>` and, when the app knows it, `User location: <city>, <lat>, <lon>`; sky questions use the location line, else a location the user gives, else **ask for it (never guess)**; "tonight at 9 pm" uses the date from the time line, "now" omits `datetime`. Training data varies dates across the whole year and evening/night times. Cost: 31 + 20 tokens | The smoke model invented a date (2026-12-19) for "tonight" because nothing told it the date | ACTIVE |

## Open questions

- Closed 2026-12-09: ORBIT labels were not human spot-checked; threshold 1.9 kept, labels recorded as model-generated (D14).
- Open: `max_seq_len` memory probe on Kaggle (D34).
- Resolved 2026-12-08: Wikipedia source → TextExtracts (D6); arXiv transfer ≤ 2.5 GB with cap 30k (D3/D4); NASA quotas (D7).
- Resolved 2026-12-09: Wikipedia redirect duplicates (D24); cleaner duplicate-id handling (D25).
