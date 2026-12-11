# Quasar Live Benchmarks & Evaluation Results

Observed evaluation and inference speed results for **`quasar-2b`** (`Qwen/Qwen3.5-2B`, 2-epoch `bf16` LoRA on `AryanKulkarni1104/quasar-sft/v1`) vs. the un-tuned base `Qwen/Qwen3.5-2B`.

---

## 1. Accuracy & Tool Grounding (`Base` vs `+FT` vs `+FT+RAG+Tools`)

- **Inference runtime:** `llama-server` (`--device Vulkan1 --jinja --reasoning off -c 4096 -ngl all`) on **NVIDIA GeForce RTX 2050** (4 GB VRAM)
- **Dataset scope:** First `n=100` answer-key rows from `astro-data/data/v1_eval/astroqa_en.jsonl` (single-choice SMC4/5) + all **18/18** SkyBench interactive astronomy/optics/catalog tasks

| Configuration | Model GGUF | Astro-QA SMC (`n=100`) | SkyBench (`n=18`) | Tool-Call Accuracy | Hallucination Rate |
|---|---|---:|---:|---:|---:|
| **Base** | `Qwen3.5-2B-Q4_K_M.gguf` | `0.2700` (27%) | `0.2222` (4/18) | — | — |
| **`+FT` (no RAG/tools)** | `quasar-2b-Q4_K_M.gguf` | `0.1500` (15%) | `0.1111` (2/18) | — | — |
| **`+FT+RAG+Tools` (Full)** | `quasar-2b-Q4_K_M.gguf` | `0.2200` (22%) | **`0.7222` (13/18)** | **`0.8333` (15/18)** | **`0.2092`** |

### Observations
- **+50.0 pp SkyBench gain:** Adding fine-tuning + FAISS RAG + deterministic Skyfield/optics tools lifts practical astronomy/calculation accuracy from **22.2% (`4/18`)** to **72.2% (`13/18`)** with **83.3% (`15/18`)** exact tool-call accuracy.
- **Conservative IDK behavior without RAG:** On closed-book prompts (`+FT` without RAG), `quasar-2b` frequently abstains (`"I'm not sure. The information I have here doesn't cover that..."`) because of the SFT IDK training examples.
- **MCQ parser note:** In `quasar/eval/metrics.py`, `extract_choice_letters` scored `null` on some valid responses prefixed with an empty `<think>\n\n</think>\n\nA` block.

---

## 2. Retrieval Recall@5

| Index | Chunks | Index Size | Embed Model | Recall@5 (50 Qs) |
|---|---:|---:|---|---:|
| `data/rag/index.faiss` | 140,000 | `376.34 MB` (`index.faiss`: `107.52 MB`, `chunks.jsonl`: `267.70 MB`, `chunks.offsets.npy`: `1.12 MB`) | `BAAI/bge-small-en-v1.5` | **`1.0000`** (`50/50`) |

---

## 3. Inference Speed & Artifact Sizes

Measured via `uv run python -m quasar.export.benchmark_speed` on **NVIDIA GeForce RTX 2050 (`Vulkan1`)**:

| Metric | Value | Notes |
|---|---:|---|
| **Mean TTFT** (`ttft_ms_mean`) | **`84.6 ms`** | `quasar-2b-Q4_K_M.gguf` |
| **Mean Decode Speed** (`tokens_per_sec_mean`) | **`64.4 tok/s`** | `quasar-2b-Q4_K_M.gguf` (`Vulkan1`) |
| **GGUF (`Q4_K_M` / `Q8_0`)** | `1322.98 MB` / `2076.67 MB` | [`TearCake/quasar-2b`](https://huggingface.co/TearCake/quasar-2b) |
| **LoRA Adapter (`final_adapter`)** | `43.68 MB` (`adapter_model.safetensors`) | Plus tokenizer & template configs |
| **RAG Index Bundle** | `376.34 MB` | Float16 FAISS + chunk store |

---

## 4. Training Summary (AWS SageMaker `ml.g5.xlarge`)

- **Dataset:** [`AryanKulkarni1104/quasar-sft`](https://huggingface.co/datasets/AryanKulkarni1104/quasar-sft) (`v1/`: `6,818` train / `359` validation)
- **Setup:** Unsloth `bf16` LoRA (`r=16`, `lora_alpha=16`, `lora_dropout=0`, `lr=2e-4`, effective batch size `16`, `max_seq_length=2048`, `2` epochs)
- **Final Loss:** `train_loss = 0.4444`, `eval_loss = 0.4971` (`854` steps in `46m 04s` on NVIDIA A10G)

---

## Reproduce

```powershell
# With llama-server running on http://127.0.0.1:8080/v1:
uv run python -m quasar.export.benchmark_speed --base-url http://127.0.0.1:8080/v1
uv run python -m quasar.eval.run_eval --mode ft_rag_tools --base-url http://127.0.0.1:8080/v1 --limit 100
```
