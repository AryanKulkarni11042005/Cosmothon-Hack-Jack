"""Speed of the running llama-server on the app's real prompt shapes: time-to-first-token and decode tok/s.

    python app/bench_speed.py --label gpu          # llama-server must be running (QUASAR_SERVER, default :8080)

Three prompt shapes, all with tools_v1 and the CONTRACTS v1.1 system message (location Mumbai), temperature 0:
  passage  3 retrieved passages (hybrid RAG) + "How hot is Venus?"      -> a grounded answer
  toolcall "Which planets can I see tonight at 9 pm?", no passages     -> the sky_now tool call
  toolans  the same, after the tool call and a real sky_now result     -> the final answer
Each shape: 1 warm-up, then the median of 3 runs. Prompt caching is off (cache_prompt=false), so every run processes
the whole prompt. TTFT = request sent -> first streamed token (content or tool call). Decode tok/s and prompt tok/s come
from llama-server's own timings.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx   # comes with openai/gradio

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "training"))
sys.path.insert(0, str(HERE))
from sft_checks import load_tools_v1, system_message  # noqa: E402

SERVER = os.environ.get("QUASAR_SERVER", "http://127.0.0.1:8080/v1")
TOOLS = load_tools_v1(str(HERE.parent / "contracts" / "tools_v1.json"))
MUMBAI = ("Mumbai", 19.08, 72.88)


def run(messages: list, max_tokens: int = 300) -> dict:
    body = {"model": "quasar", "messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": max_tokens,
            "stream": True, "cache_prompt": False, "stream_options": {"include_usage": True}}
    t0 = time.time()
    ttft, timings, text = None, None, []
    with httpx.stream("POST", f"{SERVER}/chat/completions", json=body, timeout=300) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("timings"):
                timings = chunk["timings"]
            for ch in chunk.get("choices") or []:
                d = ch.get("delta") or {}
                if (d.get("content") or d.get("tool_calls")) and ttft is None:
                    ttft = time.time() - t0
                if d.get("content"):
                    text.append(d["content"])
    if timings is None:
        raise RuntimeError("llama-server sent no timings")
    return {"ttft_ms": ttft * 1000 if ttft else None, "total_s": time.time() - t0,
            "prompt_tokens": timings["prompt_n"], "prompt_tok_s": timings["prompt_per_second"],
            "out_tokens": timings["predicted_n"], "decode_tok_s": timings["predicted_per_second"], "text": "".join(text)}


def shapes() -> dict:
    import tools
    from rag import Retriever

    now = datetime.now().astimezone().isoformat(timespec="seconds")
    ret = Retriever().search("How hot is Venus?", 3, mode="hybrid")
    passages = [(h["chunk"]["source"], h["chunk"]["title"], h["chunk"]["text"]) for h in ret["hits"]]
    q_sky = "Which planets can I see tonight at 9 pm?"
    args = {"lat": MUMBAI[1], "lon": MUMBAI[2], "datetime": now[:10] + "T21:00:00" + now[19:]}
    tools.ensure_data()
    sky = tools.run_tool("sky_now", args)
    return {
        "passage": [system_message(now, MUMBAI, passages), {"role": "user", "content": "How hot is Venus?"}],
        "toolcall": [system_message(now, MUMBAI), {"role": "user", "content": q_sky}],
        "toolans": [system_message(now, MUMBAI), {"role": "user", "content": q_sky},
                    {"role": "assistant", "content": "", "tool_calls": [
                        {"id": "call_0", "type": "function", "function": {"name": "sky_now", "arguments": json.dumps(args)}}]},
                    {"role": "tool", "tool_call_id": "call_0", "name": "sky_now",
                     "content": json.dumps(sky, separators=(",", ":"))}],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True, help="e.g. gpu or cpu (goes into the output)")
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    props = httpx.get(SERVER.removesuffix("/v1") + "/props", timeout=10).json()
    print(f"server {SERVER} | model {props.get('model_path')} | build {props.get('build_info')} | label {a.label}")
    rows = []
    for name, msgs in shapes().items():
        run(msgs)   # warm-up
        rs = [run(msgs) for _ in range(a.runs)]
        med = {k: statistics.median(r[k] for r in rs) for k in ("ttft_ms", "total_s", "prompt_tokens", "prompt_tok_s",
                                                               "out_tokens", "decode_tok_s")}
        rows.append((name, med))
    print(f"\n| {a.label} | prompt tokens | TTFT (ms) | prompt tok/s | output tokens | decode tok/s | total (s) |")
    print("|---|---|---|---|---|---|---|")
    for name, m in rows:
        print(f"| {name} | {m['prompt_tokens']:.0f} | {m['ttft_ms']:.0f} | {m['prompt_tok_s']:.0f} | "
              f"{m['out_tokens']:.0f} | {m['decode_tok_s']:.1f} | {m['total_s']:.2f} |")


if __name__ == "__main__":
    main()
