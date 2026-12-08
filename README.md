### Hack_Jack Cosmothon V.1 Prototype


Team Members:


1. Aryan Kulkarni
2. Aditya Chavan
3. Harshal Bangar
4. Yash Kasle

---

## Quasar (V0)

**Q**uite **U**nhinged **A**nswers about **S**tars, **A**steroids & **R**ocks: an offline astronomy assistant
(Qwen3.5-2B + bf16 LoRA, FAISS RAG, Skyfield tools). *Name subject to change.*

### Current phase: data acquisition + EDA (`astro-data/`)

#### 1. Install uv (once per machine)

Windows (PowerShell):
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
macOS / Linux:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Restart the terminal, then check: `uv --version`

#### 2. Install Python 3.12 via uv
```powershell
uv python install 3.12
```
uv manages its own Python, so your system Python version doesn't matter.

#### 3. Create the environment and install dependencies
```powershell
cd astro-data
uv venv --python 3.12
uv pip install -r requirements.txt
```
This creates `astro-data/.venv/` (git-ignored).

#### 4. Verify
```powershell
uv run python -c "import datasets, transformers, skyfield, datasketch, trafilatura, textstat; print('ok')"
```

#### 5. (Optional) Hugging Face login, only needed if a dataset/model is gated
```powershell
uv run hf auth login
```
(Older `huggingface_hub` versions: `uv run huggingface-cli login`.)

#### 6. (Optional) Register the Jupyter kernel for `notebooks/eda.ipynb`
```powershell
uv run python -m ipykernel install --user --name quasar-data --display-name "Quasar data (py3.12)"
```

#### Troubleshooting
- **`fasttext-wheel` fails to install (common on Windows):** delete that line from `requirements.txt` and rerun
  step 3. The language filter falls back to `langdetect`.
- **Qwen3.5 tokenizer fails to load:** upgrade transformers: `uv pip install -U transformers`.
- **Running scripts:** always use `uv run python ...` from inside `astro-data/` (or activate
  `.venv\Scripts\activate` on Windows / `source .venv/bin/activate` on macOS/Linux).

#### Notes
- `astro-data/data/` (raw downloads, processed corpora, locked eval sets) is git-ignored. Each member
  regenerates it locally by running the fetchers.
- `data/eval_locked/` must **never** be used for training.
