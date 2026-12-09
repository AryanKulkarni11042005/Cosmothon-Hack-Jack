# EDA report: Quasar (V0) astronomy corpus

Generated 2026-12-09T05:52:00Z by `src/eda/make_report.py` from `data\processed\corpus_clean.jsonl` (163,433 docs, 169,335,575 tokens). Every number below is computed from the data; figures have the same numbers in the table beside them.

## 1. Document counts before and after each step

**Fetch stage** (filters applied while downloading):

- **wikipedia**: 33,302 candidate titles from 1,888 categories -> 10,000 articles (cap 10,000; empty 0, missing 0)
- **nasa**: candidates {"topic": {"all": 6434, "pass_rules": 3353}, "mission": {"all": 2028, "pass_rules": 2028}, "exoplanet": {"all": 6476, "pass_rules": 6476}, "page": {"all": 6, "pass_rules": 2}, "post": {"all": 64832, "pass_rules": 6681}} -> kept 3000 (per group {"topic": 1698, "mission": 800, "exoplanet": 300, "page": 2, "post": 200}; failed 1, empty 21)
- **arxiv**: 483,274 rows scanned in 2 files (405.6 MB read) -> 30,000 kept; stop: cap 30000 reached
- **orbit**: 178,556 docs streamed (1119.5 MB) -> 150,000 kept; rejected {"low_kw_density": 27813, "blocklist": 687, "not_english": 56}

**Cleaning stage** (docs remaining after each step):

| step | wikipedia | nasa | arxiv | orbit | total |
|---|---|---|---|---|---|
| 0_input | 10,000 | 3,000 | 30,000 | 150,000 | 193,000 |
| 0b_after_content_filter | 9,918 | 2,506 | 30,000 | 150,000 | 192,424 |
| 1_after_min_chars | 9,527 | 2,389 | 29,995 | 150,000 | 191,911 |
| 2_after_language | 9,509 | 2,364 | 29,984 | 150,000 | 191,857 |
| 3_after_exact_dedupe | 9,509 | 2,332 | 29,981 | 130,201 | 172,023 |
| 4_after_near_dedupe | 9,498 | 2,296 | 29,977 | 122,937 | 164,708 |
| 5_after_decontam | 9,449 | 2,287 | 29,966 | 121,731 | 163,433 |

Boilerplate lines stripped during normalisation: {"wikipedia": 2, "nasa": 325, "arxiv": 0, "orbit": 1232}.

![funnel](figures/01_funnel.png)

## 2. Token length distribution (Qwen/Qwen3.5-2B tokenizer)

| source | docs | mean | p50 | p90 | p99 | max | total_tokens |
|---|---|---|---|---|---|---|---|
| wikipedia | 9,449 | 1,184 | 507 | 2,883 | 10,205 | 41,647 | 11,187,867 |
| nasa | 2,287 | 854 | 399 | 1,472 | 4,506 | 93,320 | 1,952,754 |
| arxiv | 29,966 | 330 | 333 | 452 | 557 | 720 | 9,891,514 |
| orbit | 121,731 | 1,202 | 811 | 2,044 | 7,962 | 70,906 | 146,303,440 |
| ALL | 163,433 | 1,036 | 666 | 1,844 | 7,486 | 93,320 | 169,335,575 |

![tokens](figures/02_token_lengths.png)

## 3. Topic coverage

A doc is in a bucket when it has >= 2 keyword hits for that bucket (multi-label; term lists in `src/common/astro_terms.py`). 3.0% of docs reach no bucket.

**Docs per bucket (count)**

| source | planets_moons | sun | stars | galaxies | cosmology | exoplanets | missions_spacecraft | telescopes_equipment | observing_sky | astrophotography | history |
|---|---|---|---|---|---|---|---|---|---|---|---|
| wikipedia | 4,623 | 3,551 | 5,564 | 2,110 | 835 | 1,654 | 2,859 | 2,878 | 2,241 | 163 | 1,022 |
| nasa | 1,488 | 794 | 1,045 | 478 | 244 | 480 | 1,485 | 737 | 317 | 57 | 184 |
| arxiv | 4,063 | 2,839 | 12,207 | 10,236 | 7,880 | 2,347 | 2,358 | 3,671 | 455 | 182 | 327 |
| orbit | 89,600 | 76,424 | 76,015 | 44,589 | 29,281 | 19,357 | 69,768 | 58,681 | 24,708 | 2,272 | 13,131 |
| ALL | 99,774 | 83,608 | 94,831 | 57,413 | 38,240 | 23,838 | 76,470 | 65,967 | 27,721 | 2,674 | 14,664 |

**Docs per bucket (% of source)**

| source | planets_moons | sun | stars | galaxies | cosmology | exoplanets | missions_spacecraft | telescopes_equipment | observing_sky | astrophotography | history |
|---|---|---|---|---|---|---|---|---|---|---|---|
| wikipedia | 48.9 | 37.6 | 58.9 | 22.3 | 8.8 | 17.5 | 30.3 | 30.5 | 23.7 | 1.7 | 10.8 |
| nasa | 65.1 | 34.7 | 45.7 | 20.9 | 10.7 | 21.0 | 64.9 | 32.2 | 13.9 | 2.5 | 8.0 |
| arxiv | 13.6 | 9.5 | 40.7 | 34.2 | 26.3 | 7.8 | 7.9 | 12.3 | 1.5 | 0.6 | 1.1 |
| orbit | 73.6 | 62.8 | 62.4 | 36.6 | 24.1 | 15.9 | 57.3 | 48.2 | 20.3 | 1.9 | 10.8 |
| ALL | 61.0 | 51.2 | 58.0 | 35.1 | 23.4 | 14.6 | 46.8 | 40.4 | 17.0 | 1.6 | 9.0 |

**Primary bucket (most hits) counts**

| source | astrophotography | cosmology | exoplanets | galaxies | history | missions_spacecraft | none | observing_sky | planets_moons | stars | sun | telescopes_equipment |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wikipedia | 16 | 120 | 218 | 983 | 95 | 1,303 | 507 | 118 | 2,231 | 2,641 | 386 | 831 |
| nasa | 1 | 34 | 33 | 189 | 6 | 661 | 38 | 5 | 881 | 250 | 127 | 62 |
| arxiv | 49 | 4,754 | 728 | 6,158 | 106 | 613 | 4,225 | 134 | 2,646 | 7,827 | 1,618 | 1,108 |
| orbit | 30 | 4,891 | 1,531 | 16,573 | 490 | 11,623 | 112 | 473 | 55,634 | 20,559 | 5,986 | 3,829 |

![topics](figures/03_topics.png)

## 4. Reading level (textstat Flesch-Kincaid grade, first 3,000 chars)

Bands: beginner <= grade 9, intermediate <= 13, research > 13.

| source | beginner | intermediate | research | median_FK_grade |
|---|---|---|---|---|
| wikipedia | 18.9 | 53.4 | 27.7 | 11.3 |
| nasa | 21.8 | 49.4 | 28.8 | 11.4 |
| arxiv | 0.5 | 11.7 | 87.9 | 16.5 |
| orbit | 10.2 | 59.0 | 30.8 | 11.8 |
| ALL | 9.1 | 49.8 | 41.1 | 12.4 |

![reading](figures/04_reading_level.png)

## 5. Duplicate and near-duplicate rates

Exact = identical normalised text; near = MinHash Jaccard >= 0.8 (128 perms, 5-word shingles). Kept copy prefers wikipedia > nasa > arxiv > orbit.

| source | docs_in | exact_dups | near_dups | exact_% | near_% | cross_source |
|---|---|---|---|---|---|---|
| wikipedia | 9,509 | 0 | 11 | 0.0 | 0.1 | 0 |
| nasa | 2,364 | 32 | 36 | 1.4 | 1.5 | 0 |
| arxiv | 29,984 | 3 | 4 | 0.0 | 0.0 | 0 |
| orbit | 150,000 | 19,799 | 7,264 | 13.2 | 4.8 | 121 |

![dups](figures/05_duplicates.png)

**Top 20 most-duplicated snippets**

| # | size | type | sources | snippet |
|---|---|---|---|---|
| 1 | 7 | near | wikipedia | As minor planet discoveries are confirmed, they are given a permanent number by the IAU's Minor Planet Center  |
| 2 | 7 | near | nasa | The ExoPAG Executive Committee is selected by NASA through a Dear Colleague letter. The EC serves to coordinat |
| 3 | 6 | exact | nasa | Featured Products  Find planetary science data from NASA-funded missions and research. Discover tools to help  |
| 4 | 6 | near | nasa | Programs This page is a placeholder. It was created because there are child pages of /heliophysics/programs, b |
| 5 | 5 | exact | nasa | Webb is the premier observatory of the next decade, serving thousands of astronomers worldwide. It studies eve |
| 6 | 5 | near | nasa | Guest Observer Program 2019A While the state-of-the-art spectrometer is being developed, the NASA-NSF partners |
| 7 | 4 | near | wikipedia | This is a List of exoplanets discovered in 2010. For exoplanets detected only by radial velocity, the mass val |
| 8 | 4 | near | nasa | Development Heliophysics research and exploration aims to explore the Sun-Earth system to understand the Sun a |
| 9 | 4 | near | nasa | Webb is the premier observatory of the next decade, serving thousands of astronomers worldwide. It studies eve |
| 10 | 4 | near | nasa,orbit | Resembling looming rain clouds on a stormy day, dark lanes of dust crisscross the giant elliptical galaxy Cent |
| 11 | 4 | near | orbit | \|Part of a series on\| \|Part of a series on\| Spaceflight (also written space flight) is ballistic flight into o |
| 12 | 4 | near | orbit | The world, it seems, is soon to see the first picture of a black hole. On Wednesday, astronomers across the gl |
| 13 | 4 | near | orbit | New observations by two Arizona State University astronomers using the Hubble Space Telescope have caught a re |
| 14 | 3 | exact | nasa | Space Weather Commercial Observations Demonstration NASA's Heliophysics Division is accelerating the developme |
| 15 | 3 | exact | orbit | A large asteroid visits our fair corner of the solar system this week, and with a little planning you may just |
| 16 | 3 | exact | orbit | From the ESA/HUBBLE INFORMATION CENTRE Astronomers have discovered that the well-studied exoplanet WASP-12b re |
| 17 | 3 | exact | orbit | Meteorite accumulation at Victoria Crater. Credit: Image courtesy of University of Stirling The lack of liquid |
| 18 | 3 | exact | orbit | Comets are the big “question marks” of observational astronomy. Some, such as Comet Hyakutake and the Great Da |
| 19 | 3 | exact | orbit | Everybody gets a moon! With the discovery of a small moon orbiting the third-largest dwarf planet, all the lar |
| 20 | 3 | exact | orbit | But consider, for a moment, the following information regarding asteroids: In the previous 12 years—thanks to  |

## 6. Contamination (eval overlap)

| source | removed_docs | % of docs reaching step |
|---|---|---|
| wikipedia | 49 | 0.5 |
| nasa | 9 | 0.4 |
| arxiv | 11 | 0.0 |
| orbit | 1,206 | 1.0 |

Residual check after cleaning: re-scanned 3,000 random docs of `corpus_clean.jsonl` against the fingerprints -> **0 docs with any hit** (expected 0).

![contamination](figures/06_contamination.png)

## 7. Eval set profile (`data/eval_locked/`, never used for training)

| file / question_type | items | with_answer_key | median_q_words | median_answer_words |
|---|---|---|---|---|
| astrobench_mcq.jsonl / mcq_single_4 | 3,846 | 0 | 16.0 |  |
| astroqa_en.jsonl / matching | 78 | 0 | 15.5 |  |
| astroqa_en.jsonl / multi_choice | 157 | 157 | 12.0 | 13 |
| astroqa_en.jsonl / short_answer | 231 | 231 | 8.0 | 93 |
| astroqa_en.jsonl / single_choice_4 | 1,297 | 1,297 | 13.0 | 2 |
| astroqa_en.jsonl / single_choice_5 | 402 | 402 | 14.0 | 1 |
| astroqa_en.jsonl / terminology | 323 | 323 | 2.0 | 59 |
| astroqa_en.jsonl / true_false | 317 | 317 | 15.0 |  |

**Eval items touching each topic bucket (>= 1 keyword hit, %)**

| bucket | % of eval items |
|---|---|
| planets_moons | 25.9 |
| sun | 19.4 |
| stars | 38.1 |
| galaxies | 24.0 |
| cosmology | 10.6 |
| exoplanets | 3.7 |
| missions_spacecraft | 5.9 |
| telescopes_equipment | 6.8 |
| observing_sky | 5.4 |
| astrophotography | 0.4 |
| history | 2.1 |

![types](figures/07a_eval_types.png)

![answers](figures/07b_eval_answer_len.png)

## 8. Coverage gaps

Target-user topics: observing / naked-eye sky (incl. 'tonight's sky'), telescopes & equipment, astrophotography. A bucket is flagged when < 5% of corpus docs reach it.

| bucket | % corpus docs | % corpus tokens | % eval items | target_user_topic | under_represented (<5% docs) |
|---|---|---|---|---|---|
| planets_moons | 61.0 | 77.2 | 25.9 |  |  |
| sun | 51.2 | 70.7 | 19.4 |  |  |
| stars | 58.0 | 72.1 | 38.1 |  |  |
| galaxies | 35.1 | 42.8 | 24.0 |  |  |
| cosmology | 23.4 | 32.8 | 10.6 |  |  |
| exoplanets | 14.6 | 23.3 | 3.7 |  |  |
| missions_spacecraft | 46.8 | 64.3 | 5.9 |  |  |
| telescopes_equipment | 40.4 | 56.3 | 6.8 | yes |  |
| observing_sky | 17.0 | 32.7 | 5.4 | yes |  |
| astrophotography | 1.6 | 5.2 | 0.4 | yes | YES |
| history | 9.0 | 23.1 | 2.1 |  |  |

![gaps](figures/08_gaps.png)

## 9. License summary

| license_label | docs | tokens | % tokens |
|---|---|---|---|
| Apache-2.0 / ODC-By 1.0 (FineWeb-Edu) | 121,731 | 146,303,440 | 86.4 |
| CC BY-SA 4.0 | 9,449 | 11,187,867 | 6.6 |
| CC0 1.0 (arXiv metadata) | 29,966 | 9,891,514 | 5.8 |
| NASA (US gov, no copyright) | 2,272 | 1,929,526 | 1.1 |
| NASA (US gov, no copyright) [third-party notice] | 15 | 23,228 | 0.0 |

NASA pages with a third-party copyright notice are listed separately (`third_party_flag`); review or drop them before redistribution.

![licenses](figures/09_licenses.png)

## 10. Random examples (5 per source, seed 42, truncated to 350 chars)

### wikipedia

- `wikipedia-46524bf0f026c9e2` **Perturbation (astronomy)**: In astronomy, perturbation is the complex motion of a massive body subjected to forces other than the gravitational attraction of a single other massive body. The other forces can include a third (fourth, fifth, etc.) body, resistance, as from an atmosphere, and the off-center attraction of an oblate or otherwise misshapen body. Introduction The st…
- `wikipedia-9ff98787cd920e9c` **Expanding nozzle**: The expanding nozzle is a type of rocket nozzle that, unlike traditional designs, maintains its efficiency at a wide range of altitudes. It is a member of the class of altitude compensating nozzles, a class that also includes the plug nozzle and aerospike. While the expanding nozzle is the least technically advanced and simplest to understand from …
- `wikipedia-3fbd3f3daf4c9acd` **Richard B. Dunn Solar Telescope**: The Dunn Solar Telescope, also known as the Richard B. Dunn Solar Telescope, was a vertical-axis solar telescope that specialized in high-resolution imaging and spectroscopy. It is located at Sacramento Peak in Sunspot, New Mexico. It was the main telescope at the Sunspot Solar Observatory, operated by New Mexico State University in partnership wit…
- `wikipedia-d9a633c3fbc866cf` **Artificial satellites in retrograde orbit**: Artificial satellites in low inclination orbits are rarely placed in retrograde orbit. This is partly due to the extra velocity (and propellant) required to launch into orbit against the direction of the Earth's rotation. Most commercial Earth-observing satellites use retrograde Sun-synchronous orbits to ensure that observations are performed at th…
- `wikipedia-58d0169501c2fe7f` **83 Leonis Bb**: 83 Leonis Bb, also catalogued as HD 99492 b or abbreviated 83 Leo Bb, is an extrasolar planet with a minimum mass of 1.5 Neptune mass. It is located approximately 59 light-years away in the constellation of Leo (the Lion). The planet was discovered in January 2005 by the California and Carnegie Planet Search team, who use the Doppler spectroscopy m…

### nasa

- `nasa-01fc4946ae042321` **Helene**: Helene Discovery Helene was discovered on March 1, 1980 during the Earth ring-plane crossing by J. Lecacheux and others. Overview Helene, a small and faint moon of Saturn, is referred to as a Trojan moon because it shares its orbit with another moon—Dione, a moon hundreds of times larger than Helene. This complex orbital arrangement is held steady …
- `nasa-5c6a7859894f23b1` **2014 Senior Review of Operating Missions**: 2014 Senior Review of Operating Missions NASA's Science Mission Directorate (SMD) periodically conducts comparative reviews of Mission Operations and Data Analysis (MO&DA) programs to maximize the scientific return from these programs within finite resources. The acronym "MO&DA" encompasses operating missions, data analysis from current and past mi…
- `nasa-54d8050135b3e654` **Caldwell 33**: Caldwell 33 Caldwell 33 is the eastern part of the Veil Nebula. Distance 2,000 light-years Apparent Magnitude 8.0 constellation Cygnus object type Nebula, Supernova Remnant Caldwell 33 is part of an extensive supernova remnant known as the Veil Nebula (or the Cygnus Loop). Caldwell 33 is often called the Eastern Veil, and includes regions also cata…
- `nasa-59461f739ed06119` **NASA Gravitational Wave-Electromagnetic Counterpart Task Force (2019)**: NASA Study The Gravitational Wave —Electromagnetic Counterpart Task Force Completed On 19 January 2019, NASA Headquarters Astrophysics Division announced creation of a task force to assess NASA's role in Gravitational Wave Electromagnetic Counterpart (GW-EM) astrophysics, particularly EM observations of LIGO sources, and the optimization thereof fo…
- `nasa-75ec1a048b938a9f` **ExEp Presentations**: Presentations A set of slides designed to help teachers and Subject Matter Experts explain complex topics in a fun way Collection of Interactive PowerPoint Slides to be Used in Public Engagement For students in Grades: 3rd to 12th - 12/2021 Author: Yasuhiro Hasegawa (JPL) Citi Program Management Awareness Week Exoplanets and Excellence, NASA’s Sear…

### arxiv

- `arxiv-dcb1ffa7a1c5c71a` **Limits of vacuum-template subtraction for LISA massive black hole binary sources in realistic environments**: Limits of vacuum-template subtraction for LISA massive black hole binary sources in realistic environments We investigate the impact of gravitational wave (GW) dephasing due to gas accretion on the subtraction of massive black hole (MBH) binary signals over 4 yr of LISA data in the context of the global-fit. Based on state of the art predictions fo…
- `arxiv-48268c68b0c7fb56` **Dense Dump Codec: Error-Controlled, Random-Access Compression of GRMHD Time Series for Slow-Light Radiative Transfer**: Dense Dump Codec: Error-Controlled, Random-Access Compression of GRMHD Time Series for Slow-Light Radiative Transfer Black-hole movies provide a unique venue to study the time evolution of accreting plasma. Modeling this evolution with slow-light radiative transfer requires closely spaced simulation outputs, because the plasma changes as light prop…
- `arxiv-345bec9000566aab` **Laboratory Characterization of a Ge-CCD Prototype for Future Near-Infrared Astronomical Instrumentation**: Laboratory Characterization of a Ge-CCD Prototype for Future Near-Infrared Astronomical Instrumentation Germanium charge-coupled devices (Ge-CCDs) extend CCD imaging beyond the silicon cutoff and are candidate detectors for the near-infrared channel of future astronomical instruments, in particular the spectrographs of next-generation wide-field su…
- `arxiv-f53de5eeb93b1799` **Scalar-Induced Gravitational Waves from self-resonant preheating in $\alpha$-attractor models**: Scalar-Induced Gravitational Waves from self-resonant preheating in $\alpha$-attractor models After the inflationary phase, the universe enters the preheating phase, during which the inflaton field rolls down its potential and oscillates. When the potential significantly deviates from a parabolic shape at its minimum, these oscillations trigger an …
- `arxiv-f6bd858c2392e2fe` **X-ray and optical decline of the intermediate mass black hole HLX-1**: X-ray and optical decline of the intermediate mass black hole HLX-1 HLX-1 is a prominent intermediate-mass black hole (IMBH) candidate, historically exhibiting recurrent X-ray outbursts with spectral state transitions analogous to those observed in stellar-mass black holes. Here, we present new Hubble Space Telescope, Chandra, and Swift observation…

### orbit

- `orbit-6c7df338efedbd05` **(no title)**: September 5, 1977, was the day NASA launched the second of the Voyager series, Voyager 1. Although Voyager 2 was launched two weeks earlier, Voyager 1 would be the first to its destination. The plan behind the Voyager mission was to take advantage of the alignment of the outer planets of the Solar System. This alignment, which happens every 176 yea…
- `orbit-bfc624a57264e04b` **(no title)**: Over 4 billion miles (6.7 billion km) from the Sun, the Kuiper Belt is a vast zone of frozen worlds we still know very little about. Image: Johns Hopkins University Applied Physics Laboratory/Southwest Research Institute (JHUAPL/SwRI) Today marks the 20th anniversary of the discovery of the first Kuiper Belt Object, 1992QB1. KBOs are distant and mo…
- `orbit-66b2db8356c2c234` **(no title)**: Think the weather is nasty this winter here on Earth? Try vacationing on the brown dwarf Luhman 16B sometime. Two studies out this week from the Max Planck Institute for Astronomy based at Heidelberg, Germany offer the first look at the atmospheric features of a brown dwarf. A brown dwarf is a substellar object which bridges the gap between at high…
- `orbit-7db305f82c5762f7` **(no title)**: Astronomy is a subject in science. Our important supply of details about celestial our bodies and other objects is visible light , or extra generally electromagnetic radiation 45 Observational astronomy may be categorized in keeping with the corresponding area of the electromagnetic spectrum on which the observations are made. Our solar system cons…
- `orbit-8ffdb880cbf30056` **(no title)**: From a combination of astrophysical, biochemical, and geological circumstances, living systems developed on Earth. The origin of terrestrial life is still highly uncertain, but is fundamental to Astrobiology. This course will provide a basic understanding of what life is and associated biochemical/biophysical processes. It will present the most cur…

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
