"""Private Hugging Face Hub sync helper for AWS <-> local artifact transfer."""
from __future__ import annotations

import argparse
import gzip
import os
import shutil
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

from huggingface_hub import HfApi, get_token, snapshot_download

from .config import DATA_V1_DIR, EVAL_V1_DIR, MODELS_DIR, RAG_DIR, REPO_ROOT, SFT_DIR

KIND_DIRS = {
    "rag": RAG_DIR,
    "sft": SFT_DIR / "sft_v1",
    "lora": MODELS_DIR / "quasar-2b-lora",
    "model": MODELS_DIR,
    "data_v1": DATA_V1_DIR.parent,
    "data_aws": DATA_V1_DIR.parent,
    "eval_v1": EVAL_V1_DIR,
}

_AWS_V1_DATA_FILES = (
    "general_chat.jsonl",
    "bright_stars.csv",
    "deep_sky.csv",
)


def resolve_token() -> str:
    tok = os.environ.get("HF_TOKEN") or get_token()
    if not tok:
        raise RuntimeError("No Hugging Face token found. Set HF_TOKEN or run `uv run hf auth login`.")
    return tok


def ensure_private_repo(api: HfApi, repo_id: str, repo_type: str = "dataset") -> None:
    api.create_repo(repo_id, repo_type=repo_type, private=True, exist_ok=True)
    info = api.repo_info(repo_id, repo_type=repo_type)
    if not info.private:
        raise RuntimeError(f"Refusing to upload to PUBLIC repo {repo_id!r}; repo must be private.")


def prepare_data_aws_bundle(v1_dir: Path, stage_dir: Path) -> Path:
    """Create a lean compressed bundle (~330 MB vs 1.95 GB) with only files needed on AWS."""
    data_src = v1_dir / "data"
    data_dst = stage_dir / "data"
    data_dst.mkdir(parents=True, exist_ok=True)

    corpus_src = data_src / "corpus_clean.jsonl"
    corpus_gz = data_dst / "corpus_clean.jsonl.gz"
    if not corpus_gz.exists() or corpus_gz.stat().st_mtime < corpus_src.stat().st_mtime:
        print(f"Compressing {corpus_src.name} for fast upload...")
        tmp_gz = data_dst / "corpus_clean.jsonl.gz.tmp"
        with open(corpus_src, "rb") as fin, gzip.open(tmp_gz, "wb", compresslevel=1) as fout:
            shutil.copyfileobj(fin, fout, length=1 << 20)
        tmp_gz.replace(corpus_gz)

    for fn in _AWS_V1_DATA_FILES:
        src = data_src / fn
        if src.exists():
            shutil.copy2(src, data_dst / fn)

    fp_src = v1_dir / "eval_fingerprints.json"
    if fp_src.exists():
        shutil.copy2(fp_src, stage_dir / "eval_fingerprints.json")
    return stage_dir


def unpack_data_aws_bundle(stage_dir: Path, v1_dir: Path) -> Path:
    """Decompress v1_aws bundle back into standard astro-data/data/v1/ layout."""
    data_src = stage_dir / "data"
    data_dst = v1_dir / "data"
    data_dst.mkdir(parents=True, exist_ok=True)

    corpus_gz = data_src / "corpus_clean.jsonl.gz"
    corpus_dst = data_dst / "corpus_clean.jsonl"
    if corpus_gz.exists() and not corpus_dst.exists():
        print(f"Extracting {corpus_gz.name} -> {corpus_dst}...")
        with gzip.open(corpus_gz, "rb") as fin, open(corpus_dst, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=1 << 20)

    for fn in _AWS_V1_DATA_FILES:
        src = data_src / fn
        if src.exists() and not (data_dst / fn).exists():
            shutil.copy2(src, data_dst / fn)

    fp_src = stage_dir / "eval_fingerprints.json"
    fp_dst = v1_dir / "eval_fingerprints.json"
    if fp_src.exists() and not fp_dst.exists():
        shutil.copy2(fp_src, fp_dst)
    return v1_dir


def push_kind(kind: str, repo_id: str, *, local_dir: Path | None = None, repo_type: str = "dataset") -> str:
    src = Path(local_dir or KIND_DIRS[kind])
    if not src.exists():
        raise FileNotFoundError(f"Local directory does not exist: {src}")

    if kind == "data_aws":
        stage_dir = REPO_ROOT / "data" / ".cache" / "v1_aws"
        upload_src = prepare_data_aws_bundle(src, stage_dir)
        subpath = "v1_aws"
    else:
        upload_src = src
        subpath = src.name

    api = HfApi(token=resolve_token())
    ensure_private_repo(api, repo_id, repo_type=repo_type)
    api.upload_folder(
        repo_id=repo_id,
        repo_type=repo_type,
        folder_path=str(upload_src),
        path_in_repo=subpath,
        commit_message=f"Upload {kind} ({subpath}) artifacts",
    )
    return f"datasets/{repo_id}/{subpath}" if repo_type == "dataset" else f"{repo_id}/{subpath}"


def pull_kind(
    kind: str,
    repo_id: str,
    *,
    local_dir: Path | None = None,
    repo_type: str = "dataset",
    subpath: str | None = None,
) -> Path:
    dst = Path(local_dir or KIND_DIRS[kind])
    dst.mkdir(parents=True, exist_ok=True)
    tok = resolve_token()

    if kind == "data_aws":
        cache_parent = REPO_ROOT / "data" / ".cache"
        cache_parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            token=tok,
            allow_patterns=["v1_aws/**"],
            local_dir=str(cache_parent),
        )
        return unpack_data_aws_bundle(cache_parent / "v1_aws", dst)

    remote_subpath = (subpath or dst.name).strip("/")
    allow_patterns = (
        ["quasar-2b-lora/final_adapter/**"]
        if kind == "lora" and not subpath
        else [f"{remote_subpath}/**"]
    )
    if remote_subpath != dst.name:
        stage_root = REPO_ROOT / "data" / ".cache" / f"hf_{kind}_{remote_subpath.replace('/', '_')}"
        stage_root.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            repo_type=repo_type,
            token=tok,
            allow_patterns=allow_patterns,
            local_dir=str(stage_root),
        )
        shutil.copytree(stage_root / remote_subpath, dst, dirs_exist_ok=True)
        return dst

    snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        token=tok,
        allow_patterns=allow_patterns,
        local_dir=str(dst.parent),
    )
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--kind", choices=list(KIND_DIRS), required=True)
    ap.add_argument("--repo", required=True, help="HF repo id, e.g. TearCake/quasar-artifacts")
    ap.add_argument("--repo-type", choices=["dataset", "model"], default="dataset")
    ap.add_argument("--subpath", default=None, help="Override remote folder name when pulling (e.g. 'v1')")
    ap.add_argument("--local-dir", type=Path, default=None)
    args = ap.parse_args()

    if args.action == "push":
        dest = push_kind(args.kind, args.repo, local_dir=args.local_dir, repo_type=args.repo_type)
        print(f"Uploaded {args.kind} -> {dest} (private)")
    else:
        out = pull_kind(
            args.kind, args.repo, local_dir=args.local_dir, repo_type=args.repo_type, subpath=args.subpath
        )
        print(f"Downloaded {args.kind} -> {out}")


if __name__ == "__main__":
    main()
