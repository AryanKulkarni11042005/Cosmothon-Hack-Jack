"""The prompt format both models were fine-tuned on (CONTRACTS.md v1.1), for the chat backend.

Both Quasar (2B) and Quasar-Mini (0.8B) were trained on sft_v1, rendered with:
  - the frozen tool list contracts/tools_v1.json (checksum below), and
  - the system message from training/sft_checks.py: fixed prompt, "Current local time: <ISO with UTC offset>",
    optional "User location: <name>, <lat>, <lon>", optional "# Context" block of [n] (source: title) passages.
Inference must send exactly the same, so this mirrors training/sft_checks.py (the Docker image ships only quasar/;
tests/test_contract.py checks the two stay identical).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import REPO_ROOT

TOOLS_V1_PATH = REPO_ROOT / "contracts" / "tools_v1.json"
TOOLS_V1_SHA256 = "013f112c12324d612fe605551082010ed4fc9c0920cd09c28f62287b24381468"
SYSTEM_PROMPT_V1 = (
    "You are Quasar, a friendly astronomy assistant for beginners. Explain things simply and accurately. Use the "
    "context passages when they are relevant and cite them like [1]. Use a tool for anything that must be calculated "
    "(sky positions, telescope maths, object lookups). If you are not sure, say so.")


def tools_checksum(tools: list) -> str:
    return hashlib.sha256(json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def load_tools_v1(path: Path = TOOLS_V1_PATH) -> list:
    tools = json.loads(Path(path).read_text(encoding="utf-8"))
    got = tools_checksum(tools)
    if got != TOOLS_V1_SHA256:
        raise ValueError(f"{path} is not tools_v1: checksum {got} != {TOOLS_V1_SHA256}")
    return tools


TOOLS_V1 = load_tools_v1()


def passage_tuple(src: dict) -> tuple[str, str, str]:
    """A retrieved chunk as (source, title, text); untitled ORBIT pages are "web", as in sft_v1."""
    title = (src.get("title") or "").strip() or "web"
    text = " ".join((src.get("text") or "").split())
    return (src.get("source") or "corpus", title, text)


def system_message(now_iso: str, location: tuple[str, float, float] | None = None,
                   passages: list[tuple[str, str, str]] | None = None) -> str:
    """Same text as training/sft_checks.system_message (returns the content string)."""
    lines = [SYSTEM_PROMPT_V1, "", f"Current local time: {now_iso}"]
    if location:
        name, lat, lon = location
        lines.append(f"User location: {name}, {lat}, {lon}")
    if passages:
        lines += ["", "# Context"] + [f"[{i}] ({s}: {t}) {x}" for i, (s, t, x) in enumerate(passages, 1)]
    return "\n".join(lines)
