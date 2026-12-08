"""JSONL helpers, atomic writes, and checkpoint state for resumable fetchers."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Iterator


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def iter_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                # A truncated final line can happen if a run was killed mid-write; anything else is real corruption.
                raise ValueError(f"{path}:{i}: invalid JSON ({e}); if this is the last line, delete it and rerun") from e


def append_jsonl(path: Path, records: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
        f.flush()
        os.fsync(f.fileno())
    return n


def count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path, "rb") as f:
        return sum(1 for _ in f)


class Checkpoint:
    """Small JSON state file. Call save() after the corresponding output has been flushed."""

    def __init__(self, path: Path, default: dict | None = None):
        self.path = path
        self.state: dict = read_json(path, None) or dict(default or {})

    def __getitem__(self, k):
        return self.state[k]

    def get(self, k, d=None):
        return self.state.get(k, d)

    def __setitem__(self, k, v):
        self.state[k] = v

    def save(self) -> None:
        self.state["updated_at"] = now_iso()
        write_json(self.path, self.state)
