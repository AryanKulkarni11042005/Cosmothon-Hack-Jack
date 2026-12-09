# Hack_Jack · Cosmothon V.1 Prototype

**Team:** Aryan Kulkarni · Aditya Chavan · Harshal Bangar · Yash Kasle

## Quasar (V0)

**Q**uite **U**nhinged **A**nswers about **S**tars, **A**steroids & **R**ocks: an offline astronomy assistant for
beginners (Qwen3.5-2B + bf16 LoRA, FAISS RAG, Skyfield tools). *Name subject to change.*

**Current phase:** data acquisition and EDA, in [`astro-data/`](astro-data/).

| Document | What it covers |
|---|---|
| [`Plan.md`](Plan.md) | The build plan from data to demo: RAG, tools, SFT data, training, eval, app |
| [`CLAUDE.md`](CLAUDE.md) | Project context, hard rules, repo ids and shared training settings |
| [`CONTRACTS.md`](CONTRACTS.md) | SFT conversation format, tool definitions (`tools_v1`), token budget |
| [`training/gcp/README.md`](training/gcp/README.md) | Training the 2B on a GCP L4 VM, step by step |
| [`astro-data/DATA_CARD.md`](astro-data/DATA_CARD.md) | What is in the corpus: sources, licenses, counts, known limitations |
| [`astro-data/reports/EDA_REPORT.md`](astro-data/reports/EDA_REPORT.md) | The analysis: lengths, topics, reading level, duplicates, contamination, findings, recommendations |
| [`DECISIONS.md`](DECISIONS.md) | Every data decision and the reason for it |
| [`astro-data/notebooks/eda.ipynb`](astro-data/notebooks/eda.ipynb) | Interactive version of the EDA |

---

## Setup

### 1. Install uv (once per machine)

Windows (PowerShell):
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
macOS / Linux:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Restart the terminal, then check with `uv --version`.

### 2. Create the environment
```powershell
cd astro-data
uv sync
```
This installs Python 3.12 (if needed) and the exact locked versions from `uv.lock` into `astro-data/.venv/`
(git-ignored). Without uv's lock file you can use `uv venv --python 3.12` then `uv pip install -r requirements.txt`.

### 3. Check it works
```powershell
uv run python -c "import datasets, transformers, skyfield, datasketch, trafilatura, textstat; print('ok')"
```

### 4. Local config (needed to fetch web sources)
Create `astro-data/config.local.yaml` (git-ignored) with your contact email, which goes into the crawler's
User-Agent:
```yaml
http:
  contact_email: "you@example.com"
```

Optional:
- Hugging Face login, only if a dataset becomes gated: `uv run hf auth login`
- Jupyter kernel for the notebook:
  `uv run python -m ipykernel install --user --name quasar-data --display-name "Quasar data (py3.12)"`

---

## Running the pipeline

Run everything from inside `astro-data/`. Every step is resumable: rerunning skips finished work.

**1. Sample mode first** (small slices of every source, written to `data/**/_sample/`):
```powershell
./run_sample.ps1
```

**2. Full fetch** (each fetcher also accepts `--sample`):

| Step | Command | Time |
|---|---|---|
| Eval sets + fingerprints | `uv run python -m src.fetch.eval_astrobench`, `...eval_astroqa`, `...eval_fingerprints` | minutes |
| Catalogs | `uv run python -m src.fetch.catalogs_hyg`, `...catalogs_openngc` | minutes |
| General chat | `uv run python -m src.fetch.general_chat` | ~5 min (1.9 GB download) |
| ORBIT | `uv run python -m src.fetch.orbit` | ~1 h |
| arXiv | `uv run python -m src.fetch.arxiv` | ~10 min |
| NASA | `uv run python -m src.fetch.nasa` | ~1 h (1 req/s) |
| Wikipedia | `uv run python -m src.fetch.wikipedia` | ~3.5 h (1 req/s) |

**3. Clean, analyse, document:**
```powershell
uv run python -m src.clean.run_clean --workers 2     # filters, dedupe, decontamination
uv run python -m src.eda.make_report                 # reports/EDA_REPORT.md + figures
uv run python -m src.eda.build_notebook --execute    # notebooks/eda.ipynb
uv run python -m src.eda.data_card                   # DATA_CARD.md
```

**4. Release** (after a clean commit):
```powershell
uv run python -m src.release.export_release --dry-run   # show what would be packaged
uv run python -m src.release.export_release             # build releases/v{N}/ and v{N}_eval/
uv run python -m src.release.export_release --verify releases/v1
```
Push a verified release to Hugging Face (creates **private** repos; reads `HF_TOKEN` from the environment):
```powershell
uv run python -m src.release.export_release --push-existing releases/v1 --push-hf <user>/quasar-astro-data
```
The eval package goes to a separate private repo (`<repo_id>-eval` by default).

---

## Outputs

All data lives in `astro-data/data/` (git-ignored); share it through releases, not git. Release v1 is on Hugging Face
as the private dataset `AryanKulkarni1104/quasar-astro-data` (load with `load_dataset("AryanKulkarni1104/quasar-astro-data", "corpus")`).

| Path | Contents |
|---|---|
| `data/processed/corpus_clean.jsonl` | **The corpus to use**: cleaned Wikipedia, NASA, arXiv and ORBIT docs |
| `data/processed/{source}.jsonl` | Per-source files as fetched (before cleaning) |
| `data/processed/general_chat.jsonl` | 1,000 general chat conversations (smol-smoltalk) |
| `data/processed/bright_stars.csv`, `deep_sky.csv` | Star and deep-sky catalogs for the Skyfield tools |
| `data/eval_locked/` | Eval sets. **Never train on these.** |

Each corpus record has `id, source, url, title, text, license, attribution, fetched_at, n_chars, n_tokens, meta`,
plus `reading_level` (beginner / intermediate / research), `topic_bucket` and `topic_buckets` for filtering.

---

## Troubleshooting

- **`fasttext-wheel` fails to install (common on Windows):** remove it from `requirements.txt` and reinstall.
  Language detection falls back to `langdetect`.
- **Qwen3.5 tokenizer fails to load:** upgrade transformers with `uv pip install -U transformers`.
- **A fetcher stops with "contact_email is still the placeholder":** create `config.local.yaml` (Setup, step 4).
- **Running scripts:** always use `uv run python ...` from inside `astro-data/`, or activate `.venv` first.
