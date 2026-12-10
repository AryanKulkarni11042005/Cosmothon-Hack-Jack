"""Quality pass for sft_v1: validate XML tool calls, dedupe, decontaminate, mix general_chat, split train/val."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from ..config import FINGERPRINTS_PATH, GENERAL_CHAT_PATH, SFT_DIR
from ..tools import TOOLS, parse_xml_tool_calls
from .decontaminate import Decontaminator, normalize


def _valid_messages(msgs: list[dict]) -> bool:
    if not isinstance(msgs, list) or len(msgs) < 2:
        return False
    for m in msgs:
        if m.get("role") not in ("system", "user", "assistant", "tool"):
            return False
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            return False
        if m["role"] == "assistant" and "<tool_call>" in m["content"]:
            calls = parse_xml_tool_calls(m["content"])
            if not calls or any(c["name"] not in TOOLS for c in calls):
                return False
    return any(m["role"] == "assistant" for m in msgs)


def build_sft_v1(
    raw_path: Path = SFT_DIR / "sft_raw.jsonl",
    out_dir: Path = SFT_DIR / "sft_v1",
    *,
    general_chat_path: Path = GENERAL_CHAT_PATH,
    fingerprints_path: Path = FINGERPRINTS_PATH,
    max_general_chat: int = 800,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    decontam = Decontaminator(fingerprints_path)
    seen_keys: set[str] = set()
    stats = Counter()
    kept: list[dict] = []

    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            stats["raw_in"] += 1
            rec = json.loads(line)
            msgs = rec.get("messages") or []
            if not _valid_messages(msgs):
                stats["dropped_invalid"] += 1
                continue
            u = next((m["content"] for m in msgs if m["role"] == "user"), "")
            a = [m["content"] for m in msgs if m["role"] == "assistant"][-1]
            dedupe_key = normalize(u) + "||" + normalize(a)
            if dedupe_key in seen_keys:
                stats["dropped_dup"] += 1
                continue
            if decontam.is_contaminated_messages(msgs):
                stats["dropped_decontam"] += 1
                continue
            seen_keys.add(dedupe_key)
            kept.append({"messages": msgs, "kind": rec.get("kind", "astro"), "chunk_id": rec.get("chunk_id")})
            stats[f"kept_{rec.get('kind', 'astro')}"] += 1

    if general_chat_path.exists() and max_general_chat > 0:
        gc_rows = []
        with open(general_chat_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    gc_rows.append(json.loads(line))
        random.Random(seed).shuffle(gc_rows)
        for gc in gc_rows[:max_general_chat]:
            msgs = gc.get("messages") or []
            if _valid_messages(msgs) and not decontam.is_contaminated_messages(msgs):
                kept.append({"messages": msgs, "kind": "general_chat", "chunk_id": gc.get("id")})
                stats["kept_general_chat"] += 1

    rng = random.Random(seed)
    rng.shuffle(kept)
    n_val = max(1, int(len(kept) * val_ratio)) if len(kept) > 1 else 0
    val_rows, train_rows = kept[:n_val], kept[n_val:]

    for name, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        with open(out_dir / name, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    report = {**dict(stats), "total_kept": len(kept), "train_rows": len(train_rows), "val_rows": len(val_rows)}
    (out_dir / "sft_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", type=Path, default=SFT_DIR / "sft_raw.jsonl")
    ap.add_argument("--out-dir", type=Path, default=SFT_DIR / "sft_v1")
    ap.add_argument("--max-general-chat", type=int, default=800)
    args = ap.parse_args()
    rep = build_sft_v1(args.raw, args.out_dir, max_general_chat=args.max_general_chat)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
