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
- NEXT: (1) SFT dataset `sft_v1` (shared by both models) → (2) fine-tuning (2B on a GCP L4 VM, 0.8B on the local
  RTX 3050; `notebooks/train_quasar.ipynb`) → (3) GGUF export
  → (4) eval → (5) app. See `Plan.md` for the full pipeline.

## Where things live
| What | Location | Status |
|---|---|---|
| Code | this git repo | |
| Data release v1 (corpus, catalogs, general chat, eval_fingerprints) | HF dataset `AryanKulkarni1104/quasar-astro-data` (private), folder `v1/` | exists |
| Eval package (`v1_eval`) | HF dataset `AryanKulkarni1104/quasar-astro-data-eval` (private). **Do not download on training machines** | exists |
| SFT dataset | HF dataset `AryanKulkarni1104/quasar-sft` (private), `v1/train.jsonl`, `v1/val.jsonl` | not created yet |
| Quasar-Mini v1 | HF model `AryanKulkarni1104/quasar-mini-0.8b`, `v1/` (adapter, merged_16bit, gguf Q4_K_M + Q8_0, checkpoints); trained on the GCP L4 | exists (**repo is currently PUBLIC**, plan says private: team to decide) |
| Quasar v1 (2B) | HF model `AryanKulkarni1104/quasar-2b` (private) | not created yet |
| Evals | `eval/run_astroqa.py` → `eval/RESULTS.md`; runs only on the eval machine, eval data only in the HF cache (D38) | |

Data release v1 key numbers (source of truth: `v1/MANIFEST.json` + `v1/data/clean_stats.json`): **163,433** clean
docs, **~169.3M tokens** (Wikipedia 9,449 · NASA 2,287 · arXiv 29,966 · ORBIT 121,731 = 86% of tokens), 1,000
smol-smoltalk chats, 291 bright stars (HYG), 520 deep-sky objects (OpenNGC), 262,295 eval fingerprint hashes. Each
corpus record has `reading_level` (beginner/intermediate/research), `topic_bucket` and `topic_buckets`.

## Hard rules
1. **Never re-fetch or re-clean data.** Use release v1. Problems → report, don't patch silently.
2. **Eval isolation.** Never download or open the eval package on training/data-generation machines. Every SFT
   example must pass the decontamination check against `eval_fingerprints.json` before training.
3. **Both models: same `sft_v1`, same hyperparameters, same precision (bf16).** Only the base model (and the GPU) differ.
4. **Secrets:** HF token comes from an env var (`read -s HF_TOKEN && export HF_TOKEN` on the VM) or Kaggle Secrets
   (`UserSecretsClient`). Never write a token
   into a file, notebook output or commit.
5. **Commit code, never data or weights.** Weights/datasets go to the private HF repos, versioned, never overwritten.
6. **Inspect before assuming.** Check real schemas, library versions and APIs before writing code against them.
   No placeholder/mock data, no `except: pass`. If something fails, stop and report the exact error.
7. Every result needs a number and the command/notebook cell that produced it. Log runs in `runs.md`.
8. **Real training runs use the shared settings on the planned hardware (DECISIONS D36):** the 2B on the GCP L4 VM,
   the 0.8B on the local RTX 3050, both bf16. The 1024 seq-len / LoRA rank-8 fallback is for smoke tests only; a
   real run that hits memory limits moves to the L4 (the 0.8B too), never to smaller settings. Kaggle T4 is a
   fallback only (it runs Qwen3.5 in float32, D33).

## Training facts (verified Dec 2026 — re-check Unsloth's Qwen3.5 docs if anything errors)
- Use **Unsloth** with **16-bit LoRA** (`load_in_4bit=False`, `load_in_16bit=True`).
  **QLoRA / 4-bit training is NOT recommended for Qwen3.5** (higher quantization error).
- Qwen3.5 needs **transformers v5**.
- VRAM for 16-bit LoRA: 0.8B ≈ 3 GB, 2B ≈ 5 GB (Unsloth). The 2B trains on the **L4 (24 GB)**; the 0.8B fits the
  local **RTX 3050 (4 GB)**: measured 2.37 GB reserved at 3072 tokens (runs.md).
- Both training GPUs support **bf16** (L4 is Ada, RTX 3050 is Ampere); we pass `bf16=is_bf16_supported(),
  fp16=not is_bf16_supported()`. Only on Turing GPUs (Kaggle T4 fallback, RTX 20-series) would Unsloth **force float32**
  for Qwen3.5 (its GDN layers give NaN gradients in fp16), D33.
- First steps can be slow while Qwen3.5's custom Triton kernels compile — normal (measured: first step 54 s vs 41 s after,
  RTX 3050).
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
if val loss rises) · batch 1 × grad-accum 16 · max_seq_len **3072 or 2048, decided by the memory probe on the GCP L4
(DECISIONS D34), same for both** · bf16 · loss on assistant tokens only ·
checkpoint every ~200 steps pushed to HF.

## Training hardware (DECISIONS D36)
- **Quasar (2B): GCP Compute Engine VM** `instance-20261209-182822`, g2-standard-4 with 1× NVIDIA L4 (24 GB, bf16),
  zone asia-southeast1-c (quota: 1 L4), 100 GB disk, image "Deep Learning on Linux, PyTorch + CUDA 12". Kept stopped
  when not in use; every session sets a `sudo shutdown -h +240` safety timer. Run headless with
  `training/gcp/run_train.sh --model 2b --mode {smoke,probe,full} [--push] [--shutdown]`; guide: `training/gcp/README.md`.
  Code branch: **`aryan-branch`**. The script installs with **uv** (pip only if uv can't be installed) into
  `.venv-train` (`--system-site-packages`), keeps the image's torch via constraints, and installs
  `training/requirements-train.txt`.
- **Quasar (2B) on a local Windows/Linux PC** with a bf16 NVIDIA GPU (RTX 30/40/50, ≥ 8 GB; 12 GB+ recommended):
  `training/train_2b.ipynb` (D40). Same settings as the 0.8B v1 run, checked automatically; `MAX_SEQ_LEN` must be
  confirmed first.
- **Quasar-Mini (0.8B): local RTX 3050 4 GB**, bf16, `training/.venv`, at the shared max_seq_len (accepted 1.92 GB headroom
  exception at 3072, D34); if a real run runs out of memory it resumes on the L4.
- A GPU VM bills while it runs: set a budget alert, use `--shutdown` for long runs, delete the VM when done.

## Kaggle (fallback only)
- Accelerator **GPU T4 x2** (Unsloth uses one GPU), Internet ON (phone-verified account). The T4 has no bf16, so
  Qwen3.5 trains in **float32** there (D33): a run on Kaggle would not match the bf16 runs above.
- Sessions cap at ~12 h; use **Save & Run All (Commit)** for long runs. `/kaggle/working` only persists on commit, so
  push adapters/checkpoints to HF from inside the notebook. 30 GPU-hours per account per week.
