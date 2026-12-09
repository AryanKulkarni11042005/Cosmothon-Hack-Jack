"""Build notebooks/eda.ipynb: it loads the same features/numbers the report uses and re-renders the figures.

  uv run python -m src.eda.build_notebook [--execute]
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import nbformat as nbf

from ..common.config import ROOT


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    nb.cells = [
        md("# Quasar (V0): corpus EDA notebook\n\nInteractive companion to `reports/EDA_REPORT.md`. It reads the "
           "per-doc features (`data/processed/eda/doc_features.parquet`) and the computed numbers "
           "(`reports/eda_numbers.json`) produced by `src/eda/make_report.py`, so numbers here match the report."),
        code("import json, sys\nfrom pathlib import Path\nimport pandas as pd\n"
             "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
             "sys.path.insert(0, str(ROOT))\n"
             "from src.eda import plots\nfrom src.eda.metrics import BUCKET_NAMES\n"
             "df = pd.read_parquet(ROOT / 'data/processed/eda/doc_features.parquet')\n"
             "N = json.loads((ROOT / 'reports/eda_numbers.json').read_text(encoding='utf-8'))\n"
             "print(f\"{len(df):,} docs, {df.n_tokens.sum():,} tokens\")\ndf.head()"),
        md("## 1. Cleaning funnel"),
        code("pd.DataFrame(N['funnel'])"),
        md("## 2. Token lengths"),
        code("display(pd.DataFrame(N['tokens']).T.round(0))\n"
             "from IPython.display import Image\n"
             "plots.token_hist(df, ROOT / 'reports/figures/02_token_lengths.png'); "
             "Image(str(ROOT / 'reports/figures/02_token_lengths.png'))"),
        md("## 3. Topic buckets: docs with >= 2 hits (% of source)"),
        code("in_b = pd.DataFrame({b: df[f'hits_{b}'] >= 2 for b in BUCKET_NAMES}); in_b['source'] = df.source\n"
             "(in_b.groupby('source')[BUCKET_NAMES].mean() * 100).round(1)"),
        md("## 4. Reading level"),
        code("(df.groupby('source')['level'].value_counts(normalize=True).unstack() * 100).round(1)"),
        md("## 5. Duplicates and contamination"),
        code("display(pd.DataFrame(N['duplicates']).T)\npd.DataFrame(N['top_dup_clusters']).head(20)"),
        code("N['contamination']"),
        md("## 8. Coverage gaps"),
        code("pd.DataFrame(N['gaps']).T"),
        md("## 9. Licenses"),
        code("pd.DataFrame(N['licenses']).T"),
        md("## Explore: the lowest-reading-level docs about observing (good beginner RAG material)"),
        code("df[(df.hits_observing_sky >= 2)].nsmallest(10, 'fk_grade')[['id', 'source', 'fk_grade', 'n_tokens']]"),
    ]
    nb.metadata["kernelspec"] = {"name": "quasar-data", "display_name": "Quasar data (py3.12)", "language": "python"}
    return nb


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    out = ROOT / "notebooks" / "eda.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build(), out)
    print(f"wrote {out}")
    if args.execute:
        subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.kernel_name=python3", "--ExecutePreprocessor.timeout=600", str(out)],
                       check=True, cwd=str(ROOT / "notebooks"))
        print("executed in place")


if __name__ == "__main__":
    main()
