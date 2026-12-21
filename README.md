<p align="center">
  <img src="frontend/public/quasar-logo.jpg" alt="Quasar Logo" width="112" />
</p>

# Quasar · Hack_Jack

**Team:** Aryan Kulkarni · Aditya Chavan · Harshal Bangar · Yash Kasle

**Quasar** (**Q**uite **U**nhinged **A**nswers about **S**tars, **A**steroids & **R**ocks) is an offline-first astronomy assistant powered by a fine-tuned **`Qwen/Qwen3.5-2B`** model (`bf16` LoRA), a **`BAAI/bge-small-en-v1.5` + FAISS** RAG index (~140k astronomy passages), **deterministic Skyfield & optics tools**, sentence-level claim verification, and a ChatGPT/Claude-style web interface with persistent chat history.

---

## Published Artifacts

- **Fine-tuned Model (`Q4_K_M` / `Q8_0` GGUFs + LoRA adapter):** [`TearCake/quasar-2b`](https://huggingface.co/TearCake/quasar-2b)
- **SFT Dataset (`v1/`, 6,818 train / 359 val):** [`AryanKulkarni1104/quasar-sft`](https://huggingface.co/datasets/AryanKulkarni1104/quasar-sft)
- **Team Artifact Store (RAG index + checkpoints, private):** `TearCake/quasar-artifacts`

---

## Repository Structure

| Path | Purpose |
|---|---|
| [`quasar/tools/`](quasar/tools/) | Deterministic tools: `sky_now`, `scope_calc`, `catalog`, `identify`, plus OpenAI/Qwen XML parsing |
| [`quasar/rag/`](quasar/rag/) | Chunking, float16 FAISS index builder (`build_index.py`), `Retriever`, and recall@k eval |
| [`quasar/sft/`](quasar/sft/) | Teacher SFT generation, deduplication/quality filter (`quality.py`), and 13-gram decontamination |
| [`quasar/train/`](quasar/train/) | Unsloth `bf16` LoRA fine-tuning script (`train_sft.py`) for `Qwen/Qwen3.5-2B` |
| [`quasar/export/`](quasar/export/) | LoRA-to-GGUF export (`to_gguf.py`) and `llama-server` throughput benchmark |
| [`quasar/eval/`](quasar/eval/) | Astro-QA + SkyBench evaluation (`run_eval.py`) and claim-grounding verifier (`metrics.py`) |
| [`quasar/backend/`](quasar/backend/) | FastAPI SSE server (`app.py`), OpenAI-compatible `LLMClient`, and SQLite `ChatStore` (`chat_store.py`) |
| [`frontend/`](frontend/) | React + Vite app: Ask Sky chat + history sidebar + Evidence Drawer, Point & Ask sky reticle, Tools |
| [`aws/`](aws/) | SageMaker Training Job launcher (`sagemaker_launch.py`), CloudWatch log watcher, and GPU pipeline |
| [`astro-data/`](astro-data/) | Phase 1 corpus acquisition, cleaning, decontamination, and EDA (`DATA_CARD.md`, `EDA_REPORT.md`) |
| [`tests/`](tests/) | Unit tests covering backend APIs, chat persistence, RAG, tools, SageMaker config, and SFT/eval |

Related docs: [`CONTRACTS.md`](CONTRACTS.md) · [`BENCHMARKS.md`](BENCHMARKS.md) · [`Plan.md`](Plan.md) · [`DECISIONS.md`](DECISIONS.md) · [`aws/README.md`](aws/README.md) · [`runs.md`](runs.md)

From `aryan-branch` (merged): [`CLAUDE.md`](CLAUDE.md) (project rules, repo ids, shared training settings) ·
[`training/`](training/) (SFT generation, smoke data, contract checks, Quasar-Mini 0.8B and 2B notebooks) ·
[`training/gcp/README.md`](training/gcp/README.md) (2B on a GCP L4 VM) · [`app/README.md`](app/README.md) (the earlier
Gradio demo for Quasar-Mini) · [`eval/run_astroqa.py`](eval/run_astroqa.py) (Astro-QA harness).

---

## Quick Start (Local Demo App)

### 1. Prerequisites
- Python **3.12+** managed with [`uv`](https://docs.astral.sh/uv/)
- **Node.js 18+** (only needed to rebuild `frontend/dist`)
- **`llama-server`** (from `llama.cpp`, e.g. `winget install ggml.llamacpp` on Windows) for local 2B inference; without it, FastAPI automatically serves tool + RAG fallback responses.

### 2. Install Python dependencies
```powershell
uv sync
```

### 3. Download the fine-tuned model & RAG index
```powershell
# Public fine-tuned 2B GGUF (~1.32 GB)
uv run hf download TearCake/quasar-2b quasar-2b-Q4_K_M.gguf --local-dir data/models/gguf

# Quasar Mini 0.8B GGUF (~547 MB; private, needs HF login): same sft_v1 data, faster
uv run hf download AryanKulkarni1104/quasar-mini-0.8b --include "v1/gguf/*Q4_K_M*" --local-dir data/models/quasar-mini

# Private team RAG index (~376 MB; requires HF login / HF_TOKEN for TearCake/quasar-artifacts)
uv run python -m quasar.sync_hf pull --kind rag --repo TearCake/quasar-artifacts

# BM25 keyword index for hybrid retrieval (~20 s, ~126 MB, built from data/rag/chunks.jsonl)
uv run python -m quasar.rag.bm25
```

### 4. (Optional) Build the React frontend
`frontend/dist` is built when you run Vite build; if missing or after UI edits:
```powershell
Set-Location frontend
npm install
npm run build
Set-Location ..
```

### 5. Launch `llama-server` + FastAPI + UI
Windows (starts both models and the backend):
```powershell
powershell -ExecutionPolicy Bypass -File run_demo.ps1
```
macOS / Linux (three terminals):
```bash
llama-server -m data/models/gguf/quasar-2b-Q4_K_M.gguf --port 8080 --alias quasar-2b --jinja --reasoning off -c 8192
llama-server -m data/models/quasar-mini/v1/gguf/quasar-mini-0.8b-v1.Q4_K_M.gguf --port 8081 --alias quasar-mini-0.8b --jinja --reasoning off -c 8192
uv run uvicorn quasar.backend.app:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** and pick **Quasar 2B** or **Quasar Mini 0.8B** in the chat header. A model whose
server is not running shows as offline. Ports/URLs/security env vars: `QUASAR_LLM_URL` (2B, default `:8080`),
`QUASAR_MINI_LLM_URL` (0.8B, default `:8081`), `QUASAR_DEFAULT_MODEL` (`2b`), `QUASAR_HOST` (default `127.0.0.1` in
`run_demo.ps1`; set `0.0.0.0` for LAN/phone testing), `QUASAR_ALLOWED_ORIGINS` (comma-separated CORS origins),
`QUASAR_RAG_MIN_SCORE` (`0.70`), and `QUASAR_RAG_BM25_MIN_SCORE` (`9.0`).

**How a chat turn works (both models).** The backend sends exactly the training format (`CONTRACTS.md` v1.1, built by
`quasar/contract.py` and checked against `training/sft_checks.py` in the tests): the frozen `contracts/tools_v1.json`,
the local time with UTC offset, `User location: <name>, <lat>, <lon>`, and up to 3 hybrid-retrieved passages
(FAISS + BM25, RRF) when the best one scores >= 0.70. Greetings skip retrieval and tools. Because `sft_v1` never mixes
passages with tool calls, the backend first asks the model for a few tokens without passages: if it starts
`sky_now`, `identify` or `scope_calc`, the turn runs as a tool turn without passages. If the model ends a tool turn
without text, the final answer is generated from the tool results passed as extra context passages.

---

## Web App Features

1. **Ask Sky (`ChatView`)**
   - Collapsible **Chat History Sidebar** (`data/chats.db` via SQLite): time-grouped conversations (**Pinned**, **Today**, **Yesterday**, **Previous 7 Days**, **Older**), live search (`GET /api/chats?q=...`), pin/unpin, inline rename, delete, and automatic Evidence restoration.
   - **Evidence & Citations Drawer:** displays tool JSON results, numbered RAG passages (`[1]`, `[2]`, ...), and sentence-level **Verified / Caution** grounding badges.
2. **Point & Ask (`PointAndAsk`)**
   - Interactive altitude/azimuth sky reticle + GPS coordinates calling `identify`, `catalog`, RAG (relevance-gated), and `2B` explanation, with an **Ask Quasar** handoff into a fresh chat.
3. **Astronomy Tools (`ToolsView`, currently hidden in `frontend/src/App.jsx`)**
   - Polished UI forms rendering shared `ToolCard` components for **`sky_now`**, **`scope_calc`**, and **`catalog`**. Currently hidden from sidebar navigation while chat renders tool cards inline.

---

## Training Pipeline (AWS SageMaker)

Training runs inside an AWS SageMaker GPU job (`ml.g5.xlarge` / `ml.g5.2xlarge`, `ap-south-1`) with CloudWatch log streaming (`Qwen/Qwen3.5-2B`, 2 epochs `bf16` LoRA `r=16, alpha=16` on `AryanKulkarni1104/quasar-sft/v1` -> `train_loss=0.4444`, `eval_loss=0.4971` -> `Q8_0` & `Q4_K_M` GGUFs).

See [`aws/README.md`](aws/README.md) for dry-run, launch, Spot, and log commands:
```powershell
uv run python -m aws.sagemaker_launch --dry-run
uv run python -m aws.sagemaker_launch --follow
```

---

## Evaluation, Tests & Linting

Live `Q4_K_M` results on **NVIDIA RTX 2050 (`Vulkan1`)** (see [`BENCHMARKS.md`](BENCHMARKS.md) and [`runs.md`](runs.md) for full details):
- **SkyBench (`18/18`):** `0.2222` (Base) -> **`0.7222`** (`+FT+RAG+Tools`), **`0.8333` tool-call accuracy**, **`0.2092` hallucination rate**
- **RAG Recall@5:** **`1.0000`** (`50/50`, 140k chunks, `376.34 MB`)
- **Speed (`quasar-2b-Q4_K_M.gguf`):** **`84.6 ms`** mean TTFT, **`64.4 tok/s`** mean decode

```powershell
# Code quality & unit tests
uv run ruff check quasar aws tests
uv run pytest -v

# With llama-server running on http://127.0.0.1:8080/v1:
uv run python -m quasar.eval.run_eval --mode base --base-url http://127.0.0.1:8080/v1
uv run python -m quasar.eval.run_eval --mode ft_rag_tools --base-url http://127.0.0.1:8080/v1
uv run python -m quasar.export.benchmark_speed --base-url http://127.0.0.1:8080/v1
```

---

## Phase 1 Data Pipeline (`astro-data/`)

Corpus collection, cleaning, 13-gram decontamination, and frozen `v1` / `v1_eval` releases live in [`astro-data/`](astro-data/). See [`astro-data/DATA_CARD.md`](astro-data/DATA_CARD.md) and [`astro-data/reports/EDA_REPORT.md`](astro-data/reports/EDA_REPORT.md) for dataset provenance, licenses, and filtering details.
