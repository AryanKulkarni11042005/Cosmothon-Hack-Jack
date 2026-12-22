"""Package a versioned data release (run only after the full pipeline + EDA have succeeded).

  uv run python -m src.release.export_release --dry-run            # show what would be released
  uv run python -m src.release.export_release                      # write releases/v{N}/ and releases/v{N}_eval/
  uv run python -m src.release.export_release --push-hf ORG/quasar-data [--push-hf-eval ORG/quasar-eval]
  uv run python -m src.release.export_release --verify releases/v3 # teammates: check a copy against its manifest

Main release releases/v{N}/: data/processed/* (not _sample/), eval_fingerprints.json, DATA_CARD.md,
DECISIONS.md, reports/EDA_REPORT.md (+ reports/figures/), MANIFEST.json.
Eval package releases/v{N}_eval/: data/eval_locked/* except the fingerprints (shared only with the eval owner).
MANIFEST.json: per file -> rows, bytes, sha256; plus the git commit of the code that produced it.
Versions are never overwritten. --push-hf uploads to PRIVATE HF dataset repos; the token is read from the
HF_TOKEN environment variable and never written anywhere.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from ..common.config import ROOT, load_config, path
from ..common.io import now_iso

REPO_ROOT = ROOT.parent
CODE_PATHS = ["astro-data/src", "astro-data/config.yaml", "astro-data/pyproject.toml", "astro-data/uv.lock"]
REQUIRED_PROCESSED = ["orbit.jsonl", "nasa.jsonl", "wikipedia.jsonl", "arxiv.jsonl", "corpus_clean.jsonl",
                      "general_chat.jsonl", "bright_stars.csv", "deep_sky.csv"]
FINGERPRINTS = "eval_fingerprints.json"
# Tools and caches are never data: model weights, ephemerides, checkpoints, temp files.
EXCLUDE_SUFFIXES = {".bin", ".ftz", ".bsp", ".safetensors", ".pt", ".onnx", ".tmp", ".part", ".lock", ".log"}  # tools, partial files, run logs
EXCLUDE_NAMES = {"lid.176.bin", "lid.176.ftz"}


def is_tool_file(p: Path) -> bool:
    return p.suffix.lower() in EXCLUDE_SUFFIXES or p.name in EXCLUDE_NAMES or p.name.startswith(".")


class ReleaseError(RuntimeError):
    pass


# ----------------------------------------------------------------------------- helpers
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_rows(p: Path) -> int | None:
    if p.suffix == ".jsonl":
        with open(p, "rb") as f:
            return sum(1 for line in f if line.strip())
    if p.suffix == ".csv":
        with open(p, encoding="utf-8", newline="") as f:
            return max(sum(1 for _ in csv.reader(f)) - 1, 0)
    if p.name == FINGERPRINTS:
        return len(json.loads(p.read_text(encoding="utf-8"))["hashes"])
    return None


def describe(root: Path, files: list[Path]) -> dict:
    return {str(f.relative_to(root)).replace("\\", "/"): {"rows": count_rows(f), "bytes": f.stat().st_size,
                                                          "sha256": sha256(f)} for f in files}


def git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(REPO_ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()


def git_info() -> dict:
    dirty = git("status", "--porcelain", "--", *CODE_PATHS)
    return {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "code_dirty": bool(dirty), "dirty_files": dirty.splitlines()}


def next_version(releases: Path) -> int:
    nums = [int(m.group(1)) for d in releases.glob("v*") if (m := re.fullmatch(r"v(\d+)", d.name))]
    return max(nums, default=0) + 1


# ----------------------------------------------------------------------------- plan
def plan(cfg: dict, sample: bool) -> dict:
    sub = "_sample" if sample else ""
    processed = path(cfg, "processed") / sub
    eval_dir = path(cfg, "eval_locked") / sub
    reports = path(cfg, "reports")
    problems = []
    for name in ([] if sample else REQUIRED_PROCESSED):
        if not (processed / name).exists():
            problems.append(f"missing data/processed/{name}")
    for doc in (ROOT / "DATA_CARD.md", REPO_ROOT / "DECISIONS.md", reports / "EDA_REPORT.md"):
        if not doc.exists():
            problems.append(f"missing {doc.relative_to(REPO_ROOT)}")
    if not (eval_dir / FINGERPRINTS).exists():
        problems.append(f"missing {(eval_dir / FINGERPRINTS).relative_to(REPO_ROOT)}")
    main_files = sorted(p for p in processed.iterdir() if p.is_file() and not is_tool_file(p)) \
        if processed.exists() else []
    eval_files = sorted(p for p in eval_dir.iterdir()
                        if p.is_file() and p.name != FINGERPRINTS and not is_tool_file(p)) \
        if eval_dir.exists() else []
    skipped = sorted(p.name for d in (processed, eval_dir) if d.exists() for p in d.iterdir()
                     if p.is_file() and is_tool_file(p))
    if skipped:
        print(f"excluded as tools/caches (not data): {skipped}")
    if not eval_files:
        problems.append("no eval files in data/eval_locked/")
    extras = {"DATA_CARD.md": ROOT / "DATA_CARD.md", "DECISIONS.md": REPO_ROOT / "DECISIONS.md",
              "reports/EDA_REPORT.md": reports / "EDA_REPORT.md", FINGERPRINTS: eval_dir / FINGERPRINTS}
    figs = sorted((reports / "figures").glob("*.png")) if (reports / "figures").exists() else []
    for f in figs:
        extras[f"reports/figures/{f.name}"] = f
    return {"processed": processed, "main_files": main_files, "eval_files": eval_files, "extras": extras,
            "problems": problems}


def copy_into(dst: Path, items: dict[str, Path]) -> list[Path]:
    out = []
    for rel, src in items.items():
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        out.append(target)
    return out


def write_manifest(dst: Path, kind: str, version: str, gi: dict, extra: dict | None = None) -> dict:
    files = sorted(p for p in dst.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    m = {"release": version, "kind": kind, "created_at": now_iso(), "git": gi, "files": describe(dst, files),
         **(extra or {})}
    (dst / "MANIFEST.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


# ----------------------------------------------------------------------------- verify
def verify(rel_dir: Path) -> int:
    m = json.loads((rel_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    bad = 0
    on_disk = {str(p.relative_to(rel_dir)).replace("\\", "/") for p in rel_dir.rglob("*")
               if p.is_file() and p.name != "MANIFEST.json"}
    for rel, exp in m["files"].items():
        p = rel_dir / rel
        if not p.exists():
            print(f"MISSING   {rel}")
            bad += 1
            continue
        got = {"rows": count_rows(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
        diffs = [k for k in ("bytes", "rows", "sha256") if got[k] != exp[k]]
        print(f"{'OK       ' if not diffs else 'MISMATCH '} {rel}  rows={got['rows']} sha256={got['sha256'][:12]}"
              + (f"  differs in {diffs} (expected rows={exp['rows']} sha256={exp['sha256'][:12]})" if diffs else ""))
        bad += bool(diffs)
    for rel in sorted(on_disk - set(m["files"])):
        print(f"EXTRA     {rel} (not in manifest)")
        bad += 1
    print(f"\n{rel_dir}: release {m['release']} ({m['kind']}), code commit {m['git']['commit'][:12]}"
          f"{' (code was DIRTY)' if m['git']['code_dirty'] else ''} -> {'VERIFIED' if not bad else f'{bad} PROBLEM(S)'}")
    return 0 if not bad else 1


# ----------------------------------------------------------------------------- push
def push(local: Path, repo_id: str, dry_run: bool) -> None:
    token = os.environ.get("HF_TOKEN")
    if dry_run:
        print(f"[dry-run] would upload {local} -> https://huggingface.co/datasets/{repo_id} (private=True); "
              f"HF_TOKEN {'is' if token else 'is NOT'} set")
        return
    if not token:
        raise ReleaseError("HF_TOKEN is not set in the environment")
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise ReleaseError(f"{repo_id} exists and is PUBLIC; refusing to upload")
    api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(local), path_in_repo=local.name,
                      commit_message=f"Add release {local.name}")
    api.upload_file(path_or_fileobj=hub_readme(local, repo_id).encode("utf-8"), path_in_repo="README.md",
                    repo_id=repo_id, repo_type="dataset", commit_message=f"README for {local.name}")
    print(f"uploaded {local} -> datasets/{repo_id}/{local.name} (private)")


def hub_readme(local: Path, repo_id: str) -> str:
    """Root README for the HF repo: load_dataset configs point at the latest uploaded version's files."""
    v = local.name
    if v.endswith("_eval"):
        return (f"# Quasar eval sets ({v})\n\n**Evaluation data. NEVER use for training. Do not redistribute.**\n\n"
                f"Files are in `{v}/`; checksums in `{v}/MANIFEST.json`.\n")
    return f"""---
configs:
- config_name: corpus
  data_files: "{v}/data/corpus_clean.jsonl"
  default: true
- config_name: general_chat
  data_files: "{v}/data/general_chat.jsonl"
---
# Quasar (V0) astronomy corpus ({v})

Private dataset for the Quasar astronomy assistant. Full description: `{v}/DATA_CARD.md`; analysis:
`{v}/reports/EDA_REPORT.md`; checksums: `{v}/MANIFEST.json`.

```python
from datasets import load_dataset
corpus = load_dataset("{repo_id}", "corpus", split="train")        # cleaned RAG / SFT source docs
chat = load_dataset("{repo_id}", "general_chat", split="train")    # 1,000 smol-smoltalk conversations
beginner = corpus.filter(lambda r: r["reading_level"] == "beginner")
```

On Colab or Kaggle, log in first (the repo is private): `from huggingface_hub import login; login()`.
Catalogs (`bright_stars.csv`, `deep_sky.csv`) and per-source files are in `{v}/data/`; fetch one with
`huggingface_hub.hf_hub_download("{repo_id}", "{v}/data/deep_sky.csv", repo_type="dataset")`.
"""


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="print the plan; write/upload nothing")
    ap.add_argument("--verify", type=Path, metavar="RELEASE_DIR", help="check a release against its MANIFEST.json")
    ap.add_argument("--push-hf", metavar="REPO_ID", help="upload main release to this PRIVATE HF dataset repo")
    ap.add_argument("--push-hf-eval", metavar="REPO_ID", help="private repo for the eval package "
                                                               "(default: <push-hf>-eval)")
    ap.add_argument("--push-existing", type=Path, metavar="RELEASE_DIR",
                    help="verify an already-built release (and its _eval sibling) and upload it; needs --push-hf")
    ap.add_argument("--allow-dirty", action="store_true", help="release even if code paths have uncommitted changes")
    ap.add_argument("--sample", action="store_true", help="package the _sample/ outputs (testing only; requires "
                                                          "--dry-run or --out-root)")
    ap.add_argument("--out-root", type=Path, help="write releases here instead of astro-data/releases (testing)")
    args = ap.parse_args()

    if args.verify:
        return verify(args.verify)
    if args.push_existing:
        if not args.push_hf:
            raise ReleaseError("--push-existing needs --push-hf <repo_id>")
        main_dir = args.push_existing
        eval_dir = main_dir.parent / f"{main_dir.name}_eval"
        if verify(main_dir) or verify(eval_dir):
            raise ReleaseError("release failed verification; not uploading")
        push(main_dir, args.push_hf, dry_run=args.dry_run)
        push(eval_dir, args.push_hf_eval or f"{args.push_hf}-eval", dry_run=args.dry_run)
        return 0
    if args.sample and not (args.dry_run or args.out_root):
        raise ReleaseError("--sample releases are for testing: use with --dry-run or --out-root")

    cfg = load_config()
    p = plan(cfg, args.sample)
    gi = git_info()
    releases = args.out_root or (ROOT / "releases")
    n = next_version(releases) if releases.exists() else 1
    version = f"{'sample-' if args.sample else ''}v{n}"
    main_dir, eval_dir = releases / version, releases / f"{version}_eval"

    print(f"release  : {version}\nmain     : {main_dir}\neval pkg : {eval_dir}")
    print(f"code     : commit {gi['commit'][:12]} on {gi['branch']}"
          f"{'  (DIRTY: ' + ', '.join(gi['dirty_files']) + ')' if gi['code_dirty'] else '  (clean)'}")
    print("\nMAIN RELEASE")
    tot = 0
    for f in p["main_files"]:
        r = count_rows(f)
        tot += f.stat().st_size
        print(f"   {f.stat().st_size / 1e6:>10.2f} MB  rows={r!s:<8} data/{f.name}")
    for rel, src in p["extras"].items():
        if src.exists():
            tot += src.stat().st_size
            print(f"   {src.stat().st_size / 1e6:>10.2f} MB  rows={count_rows(src)!s:<8} {rel}")
        else:
            print(f"   {'MISSING':>13}  {rel}")
    print(f"   total {tot / 1e6:.2f} MB")
    print("\nEVAL PACKAGE (shared only with the eval owner; never in the main release)")
    for f in p["eval_files"]:
        print(f"   {f.stat().st_size / 1e6:>10.2f} MB  rows={count_rows(f)!s:<8} {f.name}")
    if args.push_hf:
        print()
        push(main_dir, args.push_hf, dry_run=True)
        push(eval_dir, args.push_hf_eval or f"{args.push_hf}-eval", dry_run=True)

    blockers = list(p["problems"])
    if gi["code_dirty"] and not args.allow_dirty:
        blockers.append("code paths have uncommitted changes (commit them, or pass --allow-dirty)")
    if main_dir.exists() or eval_dir.exists():
        blockers.append(f"{version} already exists; versions are never overwritten")
    if blockers:
        print("\nBLOCKERS (a real export would stop here):\n   - " + "\n   - ".join(blockers))
    if args.dry_run:
        print("\n[dry-run] nothing written.")
        return 0
    if blockers:
        raise ReleaseError("; ".join(blockers))

    main_dir.mkdir(parents=True)
    eval_dir.mkdir(parents=True)
    copy_into(main_dir, {f"data/{f.name}": f for f in p["main_files"]})
    copy_into(main_dir, {rel: src for rel, src in p["extras"].items()})
    copy_into(eval_dir, {f.name: f for f in p["eval_files"]})
    write_manifest(main_dir, "main", version, gi, {"eval_package": eval_dir.name})
    write_manifest(eval_dir, "eval_locked", version, gi,
                   {"warning": "Evaluation data. NEVER use for training. Do not redistribute."})
    print(f"\nwrote {main_dir} and {eval_dir}")
    if verify(main_dir) or verify(eval_dir):
        raise ReleaseError("post-write verification failed")
    if args.push_hf:
        push(main_dir, args.push_hf, dry_run=False)
        push(eval_dir, args.push_hf_eval or f"{args.push_hf}-eval", dry_run=False)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ReleaseError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)
