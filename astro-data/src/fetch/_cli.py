"""Shared CLI scaffolding for fetchers: --sample flag, logging, output locations."""
from __future__ import annotations

import argparse
import logging
import os
import warnings
from pathlib import Path

from ..common.config import load_config, path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", message=".*SOCKS support.*")


def parse(description: str, extra=None) -> tuple[argparse.Namespace, dict]:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--sample", action="store_true", help="tiny run (<2 min); writes to */_sample/")
    if extra:
        extra(ap)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "urllib3", "huggingface_hub", "fsspec", "filelock", "datasets", "trafilatura",
                  "htmldate", "courlan", "charset_normalizer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return args, load_config()


def out_dir(cfg: dict, key: str, sample: bool) -> Path:
    """data/processed or data/eval_locked (or their _sample/ subfolder)."""
    p = path(cfg, key) / ("_sample" if sample else "")
    p.mkdir(parents=True, exist_ok=True)
    return p


def raw_dir(cfg: dict, source: str) -> Path:
    p = path(cfg, "raw") / source
    p.mkdir(parents=True, exist_ok=True)
    return p


def state_path(cfg: dict, source: str, sample: bool) -> Path:
    return raw_dir(cfg, source) / "_state" / ("sample.json" if sample else "full.json")
