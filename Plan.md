# Quasar: Astronomy Small Language Model, Build Plan

> Status: **data collection and cleaning are done (release v1).** This document covers everything from here to the final demo and PPT.

---

## 1. What we're building

An **offline astronomy assistant** that answers questions about planets, stars, missions, tonight's sky, telescopes and astrophotography, and is small enough to run on a laptop or phone.

It has three parts:

```
User question
     │
     ▼
Fine-tuned small model (Qwen3.5, GGUF Q4)
     │  decides which path to take
     ├── Fact question     → RAG: search our cleaned corpus (FAISS)
     ├── "Tonight's sky"   → tool: sky_now(lat, lon, datetime)  [Skyfield]
     ├── Telescope maths   → tool: scope_calc(...)
     ├── Object lookup     → tool: catalog("M42")
     └── "What's that?"    → tool: identify(alt, az, lat, lon)  [Point & Ask]
     │
     ▼
Grounded answer + sources, or "I'm not sure"
```

**Design principle:** the model is too small to memorise facts reliably, and research shows RAG beats fine-tuning for injecting knowledge. So **retrieval handles facts, tools handle anything computed, and fine-tuning teaches behaviour**: beginner-friendly explanations, when to call a tool, and when to say "I don't know".

---

## 2. Two models, one comparison

We train **two sizes on the same data with the same settings**, so the only difference is model size. That gives us a clean size-vs-accuracy-vs-speed comparison for the judges.

| | **Quasar-Mini** | **Quasar** |
|---|---|---|
| Base model | `Qwen/Qwen3.5-0.8B` | `Qwen/Qwen3.5-2B` |
| Target devices | **Phone + PC** | **PC** |
| Expected GGUF size (Q4_K_M) | ~0.6 GB | ~1.5 GB |
| LoRA training VRAM (bf16/fp16 LoRA, Unsloth) | ~3 GB | ~5 GB |
| Where it trains | **Kaggle T4 (16 GB)** | **Kaggle T4 (16 GB)** |

### Hardware notes (important)

- **Both models train on Kaggle T4** (2×T4, ~30 GPU-h/week) with identical settings. Local GPUs are for **smoke tests and running GGUFs only**: 4 GB can't fit the 2B (bf16 LoRA ≈ 5 GB), and **QLoRA (4-bit) is not recommended for Qwen3.5** because of higher quantization error.
- **RTX 20-series and T4 (Turing) have no bf16 support.** For Qwen3.5, Unsloth then trains in **float32** instead of fp16 (fp16 gives NaN gradients in Qwen3.5's GDN layers), which needs more memory and is slower. On a 30-series card (Ampere), training uses **bf16**. Unsloth picks this automatically if we use `bf16=is_bf16_supported(), fp16=not is_bf16_supported()`.
- Local smoke tests on 4 GB (0.8B only): batch size 1, gradient accumulation 16, `use_gradient_checkpointing="unsloth"`. If a smoke test runs out of memory, lower its sequence length (1024) and note it. Real runs never use smaller settings.
- Qwen3.5 needs **transformers v5**. The first training steps on T4/Turing can look slow while Qwen3.5's custom kernels compile. That's normal.
- If Unsloth won't install natively on Windows, use **WSL2**.

---

## 3. What we already have (data release v1)

| Item | Count |
|---|---|
| Clean corpus (`corpus_clean.jsonl`) | **163,433 docs, ~169.3M tokens** |
| ↳ ORBIT (filtered FineWeb-Edu astronomy) | 121,731 docs (86% of tokens) |
| ↳ Wikipedia | 9,449 |
| ↳ arXiv astro-ph abstracts (2020+) | 29,966 |
| ↳ NASA science pages | 2,287 |
| General chat mix (smol-smoltalk) | 1,000 conversations |
| Bright stars (mag ≤ 3.5, HYG) | 291 (189 named) |
| Deep-sky objects (OpenNGC) | 520 (109 Messier + 410 NGC) |
| Eval: Astro-QA (scored) | 2,727 items with answer keys |
| Eval: Astrobench | 3,846 (no public answer key → decontamination only) |
| Eval fingerprints | 262,295 hashes (1,275 docs removed for overlap) |

**EDA findings that drive the plan:**
1. Only **9.1% of docs are beginner level** → training data must be **rewritten for beginners**, not copied in the source's tone.
2. **ORBIT is 86% of tokens** → cap it at **≤50%** of the documents used to generate training data.
3. **Astrophotography is under-covered (1.6%)** → **oversample** it when generating training data.
4. Recommended RAG chunking: **512 tokens with 64 overlap**.

All decisions and their reasons are in `DECISIONS.md`. Read it before changing anything about the data.

---

## 4. Ground rules for everyone

1. **Everyone uses data release v1.** Don't re-fetch or re-clean. If something in the data looks wrong, report it, and we'll fix it once and publish v2.
2. **Eval data stays isolated.** `v1_eval` is only opened by whoever runs evaluation. Nobody generating training data should have the eval questions open. Any generated training data gets checked against `eval_fingerprints.json` before training.
3. **Same SFT data and same hyperparameters for both models.** Otherwise the comparison means nothing.
4. **Commit code, never data or model weights.** Weights and datasets go to the team's private Hugging Face repos, versioned (`v1`, `v2`…), never overwritten.
5. **Every result needs a number and the command that produced it.** "It works better" isn't a result.
6. **Log every training run**: config, data version, git commit, final loss, eval scores. A simple `runs.md` table is enough.

---

## 5. The pipeline, step by step

### Step 1: RAG index (shared by both models)

- Build a **deployable index of ~100–150k chunks**, not all 163k docs:
  - all of NASA, Wikipedia and arXiv, plus the highest-quality ORBIT docs, prioritising beginner/intermediate reading levels.
- Chunk at **512 tokens, 64 overlap**.
- Embed with a **small embedding model** (bge-small class) and store vectors as **float16** in FAISS. Target index size **~100–200 MB**, so it can honestly be called phone-sized.
- Ship `chunks.jsonl` (id, text, source, url, license) next to the index, so every answer can cite its source.
- **Check retrieval quality:** 50 hand-written questions → is the right chunk in the top 5? Report recall@5.

**Output:** `index.faiss`, `chunks.jsonl`, `retrieve(query, k)`.

### Step 2: Tools

Each tool has a fixed JSON input and output schema, frozen as `tools_v1` in `CONTRACTS.md` (single copy: `contracts/tools_v1.json`). Training and inference use exactly that file.

| Tool | What it does | Data |
|---|---|---|
| `sky_now(lat, lon, datetime?)` | Sun, Moon phase and position, visible planets, bright stars above the horizon | Skyfield + de421 |
| `scope_calc(aperture_mm, focal_length_mm, eyepiece_mm?, crop_factor?)` | Magnification, true field of view, exit pupil, limiting magnitude, max useful magnification, "500 rule" exposure time | Formulas |
| `catalog(name)` | Facts and position for Messier/NGC objects and named stars (planets go to `sky_now`) | OpenNGC + HYG |
| `identify(alt_deg, az_deg, lat, lon)` | Nearest Moon, planets, bright stars and deep-sky objects to where the phone points, right now (Point & Ask) | Skyfield + de421 + HYG + OpenNGC |

Tools must be **deterministic and unit-tested**. These are the answers we can guarantee are correct.

### Step 3: SFT training data (one shared dataset)

**Target: 5,000–8,000 conversations**, in Qwen's chat `messages` format.

| Type | Share | What it teaches |
|---|---|---|
| Grounded Q&A | ~60% | Answer from a retrieved chunk, **in beginner language**, citing the source |
| Tool-call conversations | ~20% | When and how to call `sky_now` / `scope_calc` / `catalog` / `identify`, using **Qwen3.5's native XML tool-call format** with real tool outputs (format: `CONTRACTS.md`) |
| Multi-turn follow-ups | ~10% | Carrying context ("Can I see *it* tonight?") over 2–3 turns |
| "I don't know" | ~10% | Saying so when the context doesn't contain the answer, which lowers hallucination |
| + General chat | ~500–1,000 rows of smol-smoltalk | Protects normal chat ability (naive domain fine-tuning has made earlier astronomy models *worse* than their base) |

Rules for generating it:
- Choose seed docs with the `reading_level` and `topic_bucket` fields. **ORBIT ≤ 50% of seeds; oversample astrophotography, observing and telescopes.**
- The teacher model must be **open-licensed so its outputs can be used for training** (e.g. a larger Qwen3.5, Apache 2.0). Run it on Kaggle/Colab with vLLM, since 4 GB isn't enough to run a good teacher quickly. Don't use a commercial API whose terms forbid training on its outputs.
- Every generated example records which chunk it came from.
- **Quality pass:** dedupe, drop malformed tool calls, drop answers that contradict their source chunk, then run the **decontamination check** against `eval_fingerprints.json`.
- Hold out **5% as a validation split** (watched during training).
- Publish as `sft_v1` (train + val). Both models train on exactly this.

### Step 4: Baselines (before any training)

Run the eval on **untouched** Qwen3.5-0.8B and Qwen3.5-2B. Without a baseline, we can't show that fine-tuning helped.

### Step 5: Fine-tuning

Same settings for both models. Only the base model and the precision (bf16, or float32 on T4, depending on GPU) differ.

| Setting | Value |
|---|---|
| Method | **LoRA in bf16/fp16 (not QLoRA)** with Unsloth |
| LoRA rank / alpha / dropout | r = 16, alpha = 16, dropout = 0 |
| Target modules | q, k, v, o, gate, up, down projections |
| Learning rate | 2e-4, cosine schedule, ~3% warmup |
| Epochs | 2 (stop early if validation loss rises) |
| Effective batch | 16 (batch 1 × gradient accumulation 16) |
| Max sequence length | 2048 (the 1024 fallback is for local smoke tests only; real runs that hit memory limits move to Kaggle) |
| Loss | **On assistant tokens only** (don't train on the user/tool text) |
| Thinking mode | Off (Qwen3.5 small models default to off; keep it that way) |
| Checkpoints | Every ~200 steps, pushed to the HF model repo (Kaggle sessions can disconnect) |

**After training, sanity-check before anything else:** chat with it for 10 minutes. Does it still say hello normally? Does it call tools? Does it say "I'm not sure" when it should?

### Step 6: Export and quantization

- Merge LoRA → full model → convert to **GGUF** with llama.cpp: **Q4_K_M** (deployment) and **Q8_0** (reference).
- Measure the **accuracy loss from quantization** (Q8 vs Q4 on the same eval). This goes on the size/speed slide.
- Quasar-Mini Q4_K_M is the **phone model**.

### Step 7: Evaluation

Run the same eval for **both models** in every configuration:

| Configuration | Astro-QA single-choice (SMC4+SMC5) | Astro-QA true/false + multi-choice | SkyBench | Hallucination rate | Tool-call accuracy |
|---|---|---|---|---|---|
| Base | | | | | |
| + Fine-tune | | | | | |
| + Fine-tune + RAG | | | | | |
| + Fine-tune + RAG + tools (**full system**) | | | | | |

- **SkyBench** is our own ~200-question set: beginner, observing and telescope questions. The "tonight's sky" answers are **checked automatically against Skyfield**, so they have exact ground truth.
- **Hallucination rate:** split each answer into claims and check each claim against the retrieved context / tool output.
- **Tool-call accuracy:** did it call the right tool with valid arguments?
- Optional reference row: AstroSage-8B (a published 8B astronomy model) on the same questions, so we can say "X% of an 8B specialist's score at 1/10th the size".
- Collect **5 answers it gets right and 5 it gets wrong, with a short reason for each.** The judges asked for this explicitly.

### Step 8: Size and speed benchmarks

| | Quasar-Mini (0.8B) | Quasar (2B) |
|---|---|---|
| GGUF size (Q4_K_M / Q8_0) | | |
| Peak RAM | | |
| Time to first token | | |
| Tokens/sec: PC GPU (4 GB RTX) | | |
| Tokens/sec: PC CPU only | | |
| Tokens/sec: **Android phone** | | — |
| RAG index size | | |

Phone numbers: run the 0.8B GGUF with llama.cpp on an Android phone (e.g. via Termux) and record tokens/sec. Note the phone model and RAM.

### Step 9: App and deployment

```
React + Vite (Vercel)  ──SSE──►  FastAPI  ──►  RAG / tools
                                    │
                                    └──►  llama-server (GGUF, --jinja --reasoning off)
```

- **Backend:** FastAPI handles retrieval and tool calls and streams tokens to the frontend. The model runs in `llama-server` (OpenAI-compatible API, parses Qwen's tool calls with `--jinja`; use `--reasoning off` to avoid a known issue where tool calls land in the reasoning field).
- **Frontend:** chat UI with streamed answers, a sources panel, and ✅/⚠️ trust badges (claims backed by a source/tool vs not).
- **Hosting for the demo:** run the Docker image on a team laptop and expose it with a free Cloudflare Tunnel (gives HTTPS, which phone sensors need). Frontend on Vercel.
- **Model switch:** the backend can serve either Quasar-Mini or Quasar, so we can show both live.
- **Point & Ask (the headline feature):** on a phone browser, read compass heading + tilt (DeviceOrientation API) and location → `identify` tool → the model explains the object. Include a **one-tap calibration** ("point at the Moon and tap") to correct compass error. Measure: correct identifications out of 20 bright objects.
- **Phone story:** Quasar-Mini runs **on the phone itself** (llama.cpp), which proves the "runs on a phone" claim. The website is the convenient demo for everything else.

### Step 10: PPT and demo

Slides, each backed by a number from the steps above:
1. Problem → 2. Solution and architecture → 3. Data (sources, licenses, cleaning funnel, decontamination) → 4. Training data design → 5. Two-model training → 6. Evaluation table + right/wrong examples → 7. Size and speed table → 8. Point & Ask → 9. Live demo / video → 10. Limitations and next steps.

**Record a backup demo video** (Point & Ask on a phone + chat on PC) in case the live demo fails.

---

## 6. Timeline

Adjust the dates to our actual deadline. The order matters more than the exact hours.

| When | Milestone | Done when… |
|---|---|---|
| **Tonight** | RAG index built; tools working and tested; `CONTRACTS.md` written; baselines run on both base models; SFT generation started on Kaggle/Colab | recall@5 reported; baseline scores in `runs.md` |
| **Day 2, morning** | `sft_v1` finished, quality-checked, decontaminated, published | row counts + decontamination report |
| **Day 2, daytime** | **Both models training in parallel on Kaggle** (two accounts or two sessions); FastAPI + React skeleton running against the *base* GGUF | training loss curves; app answers a question end to end |
| **Day 2, evening** | GGUF exports (Q4/Q8); swap fine-tuned models into the app; Point & Ask working | app runs on the fine-tuned models |
| **Day 3, morning** | Full eval table for both models; size/speed benchmarks incl. phone | all tables filled |
| **Day 3, midday** | **Feature freeze.** Only fixes from here | — |
| **Day 3, afternoon** | PPT, right/wrong examples, backup demo video | PPT submitted |

---

## 7. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Out of memory | Local smoke test: lower max sequence length to 1024 → LoRA rank 8. Real run: move to Kaggle T4, never to smaller settings (both models must share settings) |
| Kaggle session disconnects mid-training | Checkpoints every ~200 steps, pushed to the HF model repo; resume from the last one |
| SFT generation too slow | Ship with ~3,000 high-quality examples instead of 8,000; quality matters more than volume for LoRA |
| Fine-tuned model is worse than base on general chat | More smol-smoltalk in the mix, fewer epochs, lower learning rate |
| Tool calls not parsed by llama-server | Check `--jinja` and `--reasoning off`; confirm training used Qwen3.5's native XML tool format |
| Phone too slow / crashes with the 0.8B | Report the numbers honestly; demo on PC and show the phone benchmark |
| Compass inaccurate for Point & Ask | Calibration step; restrict to bright objects; show the 20-object accuracy |
| Live demo fails | Backup video |

---

## 8. Final deliverables checklist

- [ ] `index.faiss` + `chunks.jsonl` + retrieval recall@5
- [ ] Tools + unit tests + `CONTRACTS.md`
- [ ] `sft_v1` (train/val) + generation report + decontamination check
- [ ] Quasar-Mini (0.8B) and Quasar (2B): LoRA adapters, merged models, GGUF Q4_K_M + Q8_0
- [ ] `runs.md` with every training run
- [ ] Eval table (both models × 4 configurations) + 5 right / 5 wrong examples
- [ ] Size/speed table incl. phone
- [ ] Working app (web + Point & Ask on phone), Docker image
- [ ] PPT + backup demo video
- [ ] README with how to reproduce everything, plus `DATA_CARD.md` and `DECISIONS.md`
