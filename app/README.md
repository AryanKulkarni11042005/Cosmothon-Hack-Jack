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

## 3. Run (two terminals)

Terminal 1, the model:
```bash
llama-server -m models/v1/gguf/quasar-mini-0.8b-v1.Q4_K_M.gguf --jinja --reasoning off -c 4096 --port 8080
```
`--jinja` makes it use the model's own chat template and parse its tool calls; `--reasoning off` keeps thinking mode
off (as in training) and stops tool calls landing in the reasoning field.

Terminal 2, the UI:
```bash
source .venv-app/bin/activate
python app/app.py
```
Open http://127.0.0.1:7860. The first sky question downloads the JPL ephemeris (`de421.bsp`, ~17 MB) into `app/data/`.

## Things to try
- "What is a nebula?" → plain answer, no tool
- "Which planets can I see tonight at 9 pm?" → `sky_now` with your location and tonight's date
- Untick "Share location" and ask the same → it should ask where you are
- "130 mm aperture, 900 mm focal length, 10 mm eyepiece: magnification?" → `scope_calc`
- "Tell me about M42." → `catalog`

## Notes
- **No RAG yet**: the model was trained to cite `[n]` passages, but this demo doesn't send any, so fact answers come from
  the model alone. Adding the FAISS index over the corpus is the next step.
- Speed (tok/s) is shown per model call in the side panel: useful numbers for the size/speed slide.
- Use another model or port with `QUASAR_SERVER=http://127.0.0.1:8081/v1 python app/app.py`.