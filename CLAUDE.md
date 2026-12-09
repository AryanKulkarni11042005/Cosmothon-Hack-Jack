# CLAUDE.md — Quasar (astronomy small language model)

Context for Claude Code. Read this, `Plan.md`, `DECISIONS.md` and `astro-data/DATA_CARD.md` before doing anything.

## Project in one paragraph
Quasar is an offline astronomy assistant for beginners (planets, stars, missions, tonight's sky, telescopes,
astrophotography) built for a hackathon. Architecture: a small fine-tuned Qwen3.5 model + RAG over our cleaned
corpus (FAISS) + deterministic tools (Skyfield). Retrieval handles facts, tools handle anything computed,
fine-tuning teaches behaviour (beginner-friendly answers, when to call a tool, when to say "I don't know").
We train TWO sizes on IDENTICAL data and settings so the only variable is model size:
- **Quasar-Mini** = `Qwen/Qwen3.5-0.8B` (phone + PC)
- **Quasar** = `Qwen/Qwen3.5-2B` (PC)

## Status
- DONE: data collection, cleaning, dedupe, decontamination, EDA → data release **v1** on Hugging Face.
- NEXT: (1) SFT dataset `sft_v1` (shared by both models) → (2) fine-tuning notebooks on Kaggle → (3) GGUF export
  → (4) eval → (5) app. See `Plan.md` for the full pipeline.

## Where things live
| What | Location | Status |
|---|---|---|
| Code | this git repo | |
| Data release v1 (corpus, catalogs, general chat, eval_fingerprints) | HF dataset `AryanKulkarni1104/quasar-astro-data` (private), folder `v1/` | exists |
| Eval package (`v1_eval`) | HF dataset `AryanKulkarni1104/quasar-astro-data-eval` (private). **Do not download on training machines** | exists |
| SFT dataset | HF dataset `AryanKulkarni1104/quasar-sft` (private), `v1/train.jsonl`, `v1/val.jsonl` | not created yet |
| Trained models | HF models `AryanKulkarni1104/quasar-mini-0.8b`, `AryanKulkarni1104/quasar-2b` (private) | not created yet |

Data release v1 key numbers (source of truth: `v1/MANIFEST.json` + `v1/data/clean_stats.json`): **163,433** clean
docs, **~169.3M tokens** (Wikipedia 9,449 · NASA 2,287 · arXiv 29,966 · ORBIT 121,731 = 86% of tokens), 1,000
smol-smoltalk chats, 291 bright stars (HYG), 520 deep-sky objects (OpenNGC), 262,295 eval fingerprint hashes. Each
corpus record has `reading_level` (beginner/intermediate/research), `topic_bucket` and `topic_buckets`.

## Hard rules
1. **Never re-fetch or re-clean data.** Use release v1. Problems → report, don't patch silently.
2. **Eval isolation.** Never download or open the eval package on training/data-generation machines. Every SFT
   example must pass the decontamination check against `eval_fingerprints.json` before training.
3. **Both models: same `sft_v1`, same hyperparameters.** Only base model (and the precision forced by the GPU) differ.
4. **Secrets:** HF token comes from Kaggle Secrets (`UserSecretsClient`) or an env var. Never write a token
   into a file, notebook output or commit.
5. **Commit code, never data or weights.** Weights/datasets go to the private HF repos, versioned, never overwritten.
6. **Inspect before assuming.** Check real schemas, library versions and APIs before writing code against them.
   No placeholder/mock data, no `except: pass`. If something fails, stop and report the exact error.
7. Every result needs a number and the command/notebook cell that produced it. Log runs in `runs.md`.
8. **Real training runs happen on Kaggle T4 with the shared settings.** Local GPUs are for smoke tests and running
   GGUFs only. The 1024 seq-len / LoRA rank-8 fallback is for local smoke tests only; a real run that hits memory
   limits moves to Kaggle, never to smaller settings.

## Training facts (verified Dec 2026 — re-check Unsloth's Qwen3.5 docs if anything errors)
- Use **Unsloth** with **16-bit LoRA** (`load_in_4bit=False`, `load_in_16bit=True`).
  **QLoRA / 4-bit training is NOT recommended for Qwen3.5** (higher quantization error).
- Qwen3.5 needs **transformers v5**.
- VRAM for 16-bit LoRA: 0.8B ≈ 3 GB, 2B ≈ 5 GB → train on Kaggle **T4** (16 GB).
- T4 and RTX 20-series are Turing → **no bf16**. We pass `bf16=is_bf16_supported(), fp16=not is_bf16_supported()`, but for
  Qwen3.5 Unsloth then **forces float32** (its GDN layers give NaN gradients in fp16), so T4 runs are float32: more memory
  and slower than bf16. Ampere cards (e.g. the local RTX 3050) train in bf16. To confirm on the first Kaggle run (DECISIONS D33).
- First steps on T4 can be slow while Qwen3.5's custom Triton kernels compile — normal.
- Qwen3.5 small models have thinking mode off by default — keep it off.
- Tool calls use **Qwen3.5's native XML tool-call format** (`<tool_call><function=NAME><parameter=ARG>…`), produced by
  rendering with the tokenizer's chat template and `tools=`. Tool-call `arguments` are JSON objects, not strings.
  llama.cpp (`llama-server --jinja --reasoning off`) parses them at inference. Full format: `CONTRACTS.md`.
- System message (CONTRACTS v1.1): fixed prompt + `Current local time: <ISO with offset>` (always) + `User location: ...`
  (only when known). Sky questions without a known location must ask for it, never guess.
- **Training and inference use the exact same tool definitions:** `contracts/tools_v1.json` (checksum in
  `CONTRACTS.md` §4), passed as `tools=` when rendering training data and as `tools` in every llama-server request.

## Shared hyperparameters (both models)
LoRA r=16, alpha=16, dropout=0, targets q/k/v/o/gate/up/down · lr 2e-4 cosine, warmup ~3% · 2 epochs (early stop
if val loss rises) · batch 1 × grad-accum 16 · max_seq_len **3072 or 2048, decided by the Kaggle memory probe
(DECISIONS D34), same for both** · loss on assistant tokens only ·
checkpoint every ~200 steps pushed to HF.

## Kaggle notes
- Accelerator: **GPU T4 x2** (Unsloth uses one GPU; fine). Not P100. Internet ON (phone-verified account).
- Sessions cap at ~12 h. For long runs use **Save & Run All (Commit)** so it runs without the browser.
- `/kaggle/working` only persists on commit → push adapters/checkpoints to HF from inside the notebook.
- 30 GPU-hours per account per week.
