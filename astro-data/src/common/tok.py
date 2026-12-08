"""Qwen tokenizer wrapper for n_tokens."""
from __future__ import annotations

import os
from functools import lru_cache

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")


@lru_cache(maxsize=1)
def get_tokenizer(name: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def count_tokens(texts: list[str], name: str) -> list[int]:
    if not texts:
        return []
    tok = get_tokenizer(name)
    enc = tok(texts, add_special_tokens=False, return_attention_mask=False)
    return [len(ids) for ids in enc["input_ids"]]
