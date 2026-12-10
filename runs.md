# Quasar Experiment & Benchmark Log

Log every baseline, training run, GGUF export, eval matrix row, and speed benchmark with exact commands and git commit hashes.

## 1. Retrieval Recall@5

| Date | Index | Chunks | Index Size | Embed Model | Recall@5 (50 Qs) | Command |
|---|---|---|---|---|---|---|
| | | | | | | |

## 2. Training Runs (`Qwen/Qwen3.5-2B`)

| Run ID | Data Version | AWS Instance / Precision | Hyperparams | Train Loss | Val Loss | Steps / Time | Artifact Path | Commit |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

## 3. Evaluation Matrix (`Qwen/Qwen3.5-2B`)

| Configuration | Astro-QA SMC4+SMC5 | Astro-QA TF+MMC | SkyBench | Hallucination Rate | Tool-Call Accuracy | Command |
|---|---|---|---|---|---|---|
| Base (`Qwen/Qwen3.5-2B`) | | | | | | |
| + Fine-tune (`sft_v1`) | | | | | | |
| + Fine-tune + RAG | | | | | | |
| + Fine-tune + RAG + Tools (Full) | | | | | | |
| Full GGUF `Q8_0` | | | | | | |
| Full GGUF `Q4_K_M` | | | | | | |

## 4. Size, Speed & Point-and-Ask Benchmarks

| Metric | Value | Notes |
|---|---|---|
| GGUF size (`Q4_K_M` / `Q8_0`) | | |
| RAG index size (`index.faiss` + `chunks.jsonl`) | | |
| Peak RAM / VRAM | | |
| TTFT (ms) | | |
| Tokens/sec (GPU) | | |
| Tokens/sec (CPU) | | |
| Point & Ask accuracy (20 objects) | | |
