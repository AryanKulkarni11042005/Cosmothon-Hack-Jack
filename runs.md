# Quasar Experiment & Benchmark Log

Log of dataset retrieval, SageMaker fine-tuning, GGUF export, evaluation matrix rows, and local GPU speed benchmarks.

## 1. Retrieval Recall@5

| Date | Index | Chunks | Index Size | Embed Model | Recall@5 (50 Qs) | Command |
|---|---|---|---|---|---|---|
| 2026-12-10 | `data/rag/index.faiss` | 140,000 | 376.34 MB (`index.faiss` 107.52 MB + `chunks.jsonl` 267.70 MB + `chunks.offsets.npy` 1.12 MB) | `BAAI/bge-small-en-v1.5` | `1.0000` (50/50 hits) | `uv run python -m quasar.rag.eval_recall --k 5` |

## 2. Training Runs (`Qwen/Qwen3.5-2B`)

| Run ID | Dataset | AWS Instance / Precision | Hyperparams | Train Loss | Val Loss | Steps / Time | Artifact Repo | Commit |
|---|---|---|---|---|---|---|---|---|
| SageMaker `quasar-2b` | `AryanKulkarni1104/quasar-sft` (`v1/`, 6,818 train / 359 val) | `ml.g5.xlarge` (`NVIDIA A10G`, `bf16` LoRA) | `r=16, alpha=16, dropout=0, lr=2e-4, eff_bs=16, max_len=2048, epochs=2` | `0.4444` | `0.4971` | `854 steps / 46m 04s` | [`TearCake/quasar-2b`](https://huggingface.co/TearCake/quasar-2b) | `1e2d7f1` |

## 3. Evaluation Matrix (`Q4_K_M` on RTX 2050 `Vulkan1`, `--limit 100` Astro-QA SMC + 18/18 SkyBench)

| Configuration | Astro-QA SMC4+SMC5 (`n=100`) | SkyBench (`n=18`) | Hallucination Rate | Tool-Call Accuracy | Command |
|---|---|---|---|---|---|
| Base (`Qwen3.5-2B-Q4_K_M.gguf`) | `0.2700` | `0.2222` (4/18) | — | — | `uv run python -m quasar.eval.run_eval --mode base --limit 100` |
| `+FT` (`quasar-2b-Q4_K_M.gguf`, no RAG/tools) | `0.1500` | `0.1111` (2/18) | — | — | `uv run python -m quasar.eval.run_eval --mode ft --limit 100` |
| `+FT+RAG+Tools` (`quasar-2b-Q4_K_M.gguf`) | `0.2200` | **`0.7222` (13/18)** | `0.2092` | **`0.8333` (15/18)** | `uv run python -m quasar.eval.run_eval --mode ft_rag_tools --limit 100` |

> **Notes:** Without RAG context, the fine-tuned model conservatively abstains (`"I'm not sure..."`) per SFT IDK training. Additionally, `extract_choice_letters` in `quasar/eval/metrics.py` missed replies prefixed with an empty `<think>\n\n</think>\n\nA` tag in this run.

## 4. Size & Speed Benchmarks (`NVIDIA GeForce RTX 2050`, `Vulkan1`)

| Metric | Value | Notes |
|---|---|---|
| GGUF size (`Q4_K_M` / `Q8_0`) | `1322.98 MB` / `2076.67 MB` | Exported from Unsloth `bf16` LoRA |
| LoRA adapter size (`final_adapter`) | `43.68 MB` (`adapter_model.safetensors`) | Plus tokenizer/config files |
| RAG index size (`index.faiss` + `chunks.jsonl` + offsets) | `376.34 MB` | 140k float16 vectors |
| TTFT (`ttft_ms_mean`) | **`84.6 ms`** | `uv run python -m quasar.export.benchmark_speed` |
| Tokens/sec (`tokens_per_sec_mean`, GPU) | **`64.4 tok/s`** | `quasar-2b-Q4_K_M.gguf` on RTX 2050 (`Vulkan1`) |

## 5. Quasar-Mini training runs (`Qwen/Qwen3.5-0.8B`, from aryan-branch)

Every training run, smoke tests included (CLAUDE.md rule 7). Rows come from the last cell of
`notebooks/train_quasar.ipynb`. Smoke runs use the 52-conversation smoke set (`data: smoke`) and say nothing about
model quality.

| date | model | data | commit | steps | train loss | val loss | runtime | GPU | notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-09 | unsloth/Qwen3.5-0.8B | smoke | 3e581f4 | 10 | 0.6067 | 0.3214 | 2.7 min | NVIDIA GeForce RTX 3050 4GB Laptop GPU (bf16) | **smoke**, local; seq 2048, peak 2.10 GB; GGUF Q4_K_M 547 MB, Q8_0 834 MB; notebook built from uncommitted code on top of 3e581f4 |
| 2026-12-09 | unsloth/Qwen3.5-0.8B | smoke | 3e581f4 | 10 | 0.5693 | 0.2814 | 3.1 min | NVIDIA GeForce RTX 3050 4GB Laptop GPU (bf16) | **smoke**, local, CONTRACTS v1.1 data (54 conv.); seq 3072 (examples ≤ 1,480 tokens); peak 1.96 GB alloc / 2.14 GB reserved; sanity: sky_now used the location line and today's date; "no location" still guessed coordinates (needs ask-for-location examples in sft_v1); uncommitted code on top of 3e581f4 |
| 2026-12-09 | unsloth/Qwen3.5-0.8B | memory probe | 3e581f4 | 3 | 0.9148 | – | 2.3 min | NVIDIA GeForce RTX 3050 4GB Laptop GPU (bf16) | **local probe-code test only** (the max_seq_len decision needs the 2B on a T4); seq 3072, 16 full-length sequences; peak 2.15 GB alloc / 2.37 GB reserved, headroom 1.92 GB of 4.29 GB; first step 53.9 s (compile), then 41.4 s/step; uncommitted code on top of 3e581f4 |
| 2026-12-10 | unsloth/Qwen3.5-0.8B | smoke | 7d8d96f | 10 | 0.5681 | 0.2808 | 2.9 min | NVIDIA GeForce RTX 3050 4GB Laptop GPU (bf16) | **smoke**, local, after the GCP changes (setup-cell rewrite, requirements-train.txt); seq 3072; peak 1.96 GB alloc / 2.14 GB reserved; exports OK; uncommitted code on top of 7d8d96f |
| 2026-12-10 | unsloth/Qwen3.5-0.8B | smoke | e9cec22 | 10 | 0.5687 | 0.2805 | 2.5 min | NVIDIA GeForce RTX 3050 4GB Laptop GPU (bf16) | **smoke**, local, after the uv changes; seq 3072; peak 1.96 GB alloc / 2.14 GB reserved; exports OK |
