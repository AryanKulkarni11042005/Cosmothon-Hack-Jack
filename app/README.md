# Quasar demo UI (Gradio)

A local chat UI for the fine-tuned model. The model runs in **llama-server** (llama.cpp); the Gradio app sends it
the exact prompt format it was trained on (`CONTRACTS.md` v1.1: same system message, same `contracts/tools_v1.json`),
runs the tools locally (`app/tools.py`: Skyfield, OpenNGC, HYG, telescope formulas) and shows every tool call and
the speed in a side panel.

## 1. Install (once)

```bash
brew install llama.cpp                     # gives the llama-server command (Mac; Linux/Windows: see llama.cpp releases)
cd Cosmothon-Hack-Jack
uv venv --python 3.12 .venv-app && source .venv-app/bin/activate
uv pip install -r app/requirements.txt
hf auth login                              # paste your HF token (the model and catalogs are private)
```

## 2. Download the model (once)

```bash
hf download AryanKulkarni1104/quasar-mini-0.8b --include "v1/gguf/*Q4_K_M*" --local-dir models
```

## 3. Build the RAG index (once: ~5-10 min on an M-series Mac, ~22 min on an RTX 3050)

```bash
hf download AryanKulkarni1104/quasar-astro-data v1/data/corpus_clean.jsonl --repo-type dataset --local-dir /tmp/qad
mkdir -p astro-data/data/processed && mv /tmp/qad/v1/data/corpus_clean.jsonl astro-data/data/processed/
python app/build_index.py      # -> app/data/index.faiss + chunks.jsonl + bm25/ + index_meta.json
python app/build_index.py --bm25-only   # only (re)build the BM25 index from an existing chunks.jsonl (~12 s)
```
Embedding runs on an NVIDIA GPU (CUDA) if torch sees one, else Apple Silicon (MPS), else CPU (much slower). On
Windows/Linux, pip's default torch is CPU-only: install the CUDA build first, e.g.
`uv pip install torch --index-url https://download.pytorch.org/whl/cu130`.
Never download the `-eval` repo. Docs: Wikipedia + NASA (beginner/intermediate) + ORBIT (beginner), chunked to
~1,900 characters on sentence boundaries with ~200 characters overlap (same size and text normalisation as the
training passages), embedded with `BAAI/bge-small-en-v1.5` (normalised) into a FAISS `IndexFlatIP`, plus a BM25 index (`bm25s`) over
"title. text" of the same chunks (lowercased, bm25s `en_plus` stopwords, PyStemmer English stemming). Without the
index the app still runs, with RAG off (the trace panel says so); without `bm25/` it falls back to vector-only.

## 4. Run (two terminals)

Terminal 1, the model:
```bash
/d/tools/llama.cpp-b13145-cuda12.4/llama-server.exe -m models/v1/gguf/quasar-mini-0.8b-v1.Q8_0.gguf -ngl 99 --jinja --reasoning off -c 4096 --port 8080
```
`--jinja` makes it use the model's own chat template and parse its tool calls; `--reasoning off` keeps thinking mode
off (as in training) and stops tool calls landing in the reasoning field.


Terminal 2, the UI:
```bash
source .venv-app/bin/activate
python app/app.py
```
Open http://127.0.0.1:7860 (it also prints a temporary public gradio.live link: `share=True`). The first sky question downloads the JPL ephemeris (`de421.bsp`, ~17 MB) into `app/data/`.

## Things to try
- "What is a nebula?" → plain answer, no tool
- "Which planets can I see tonight at 9 pm?" → `sky_now` with your location and tonight's date
- Untick "Share location" and ask the same → it should ask where you are
- "130 mm aperture, 900 mm focal length, 10 mm eyepiece: magnification?" → `scope_calc`
- "Tell me about M42." → `catalog`

## Notes
- **RAG (hybrid)**: each message (plus the previous user message, for follow-ups) is searched twice: FAISS top 20
  (query embedded with bge's instruction "Represent this sentence for searching relevant passages: ") and BM25 top 20
  (raw query). The two lists are merged with reciprocal rank fusion (k = 60) and the top 3 go into the system message
  as the `# Context` block (`CONTRACTS.md` §3). `QUASAR_RETRIEVAL=vector` switches to vector-only for comparison.
- **Passage gate**: passages are sent if the best vector score ≥ `QUASAR_RAG_THRESHOLD` (default **0.68**) **or** the
  best BM25 score ≥ `QUASAR_BM25_THRESHOLD` (default **9.0**). Picked with `python app/compare_retrieval.py
  --thresholds` (20 astronomy vs 16 off-topic queries): at 0.68 all astronomy queries pass (lowest "Tell me about M42",
  0.689) and three off-topic ones get through (photosynthesis, "hi", weather). Raw BM25 scores don't separate
  astronomy from off-topic (off-topic median 5.19 > astronomy 4.68, because words like "bread" are rare in this corpus),
  so the BM25 gate sits just above the highest off-topic score (8.85) and only fires on unusually strong word matches.
- **Trace panel**: for each passage, title, source, vector rank (cosine), BM25 rank (score) and fused score, so you can
  see which retriever found it; plus the gate decision and retrieval time. ORBIT web pages have no titles and show as
  "web". The answer lists the `[n]` sources (cited ones in bold).
- **Comparison**: `python app/compare_retrieval.py --retest` runs eight test questions through the app in both modes
  (needs llama-server) and prints retrieved titles with ranks, answers, retrieval latency and tok/s.
- **Tool vs context routing**: in `sft_v1`, tool-call examples never have a `# Context` block and context examples never
  call a tool, so with passages attached the model answers "I'm not sure" to sky questions instead of calling
  `sky_now`. When passages pass the threshold, the app first asks the model for **one token without context**: if it
  starts a `<tool_call>`, the turn runs without passages (as in training); otherwise it runs with them. If every tool
  call in a round is a `catalog` lookup that finds nothing (the model also tries it for planets/exoplanets), the app
  retries once with the passages.
- Speed (tok/s) is shown per model call in the side panel: useful numbers for the size/speed slide.
- Use another model or port with `QUASAR_SERVER=http://127.0.0.1:8081/v1 python app/app.py`.