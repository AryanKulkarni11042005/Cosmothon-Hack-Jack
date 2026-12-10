"""Quasar demo UI (Gradio). Talks to a local llama-server running the fine-tuned GGUF.

    llama-server -m models/v1/gguf/quasar-mini-0.8b-v1.Q4_K_M.gguf --jinja --reasoning off -c 4096 --port 8080
    python app/app.py            # then open http://127.0.0.1:7860

Prompt format is the one the model was trained on (CONTRACTS.md v1.1): the same system message builder and the same
frozen tools_v1 definitions (checksum-checked) as training. Tool calls are executed locally (app/tools.py) and fed
back until the model gives a final answer. The side panel shows every tool call, its JSON result and the speed.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
from openai import OpenAI

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_checks import load_tools_v1, system_message  # noqa: E402  (same builder as training)
import tools  # noqa: E402

TOOLS = load_tools_v1(str(REPO / "contracts" / "tools_v1.json"))
SERVER = os.environ.get("QUASAR_SERVER", "http://127.0.0.1:8080/v1")
client = OpenAI(base_url=SERVER, api_key="not-needed")
MAX_TOOL_ROUNDS = 4

# Fallback parser for Qwen3.5's native XML tool calls, in case the server returns them as plain text
TC_RE = re.compile(r"<tool_call>\s*<function=([\w_]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([\w_]+)>\s*(.*?)\s*</parameter>", re.S)


def _coerce(v: str):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def parse_text_tool_calls(text: str) -> list[dict]:
    calls = []
    for i, (name, body) in enumerate(TC_RE.findall(text or "")):
        args = {k: _coerce(v) for k, v in PARAM_RE.findall(body)}
        calls.append({"id": f"call_text_{i}", "name": name, "arguments": args})
    return calls


def clean(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    return TC_RE.sub("", text).strip()


def respond(user_msg, history, city, lat, lon, use_location):
    """One user turn: model -> (tool calls -> tools -> model)* -> answer. Yields (history, trace)."""
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    location = None
    if use_location and lat is not None and lon is not None:
        location = (city.strip() or "My location", round(float(lat), 2), round(float(lon), 2))
    msgs = [system_message(now, location)]
    for m in history:   # previous turns: plain user/assistant text only
        if m["role"] in ("user", "assistant") and isinstance(m.get("content"), str):
            msgs.append({"role": m["role"], "content": m["content"]})
    msgs.append({"role": "user", "content": user_msg})

    history = history + [{"role": "user", "content": user_msg}]
    trace = [f"**Time sent to model:** `{now}`  \n**Location line:** "
             + (f"`{location[0]}, {location[1]}, {location[2]}`" if location else "_none (model should ask)_")]
    yield history, "\n\n".join(trace)

    answer, t_start, n_out = "", time.time(), 0
    for _round in range(MAX_TOOL_ROUNDS + 1):
        t0 = time.time()
        try:
            r = client.chat.completions.create(model="quasar", messages=msgs, tools=TOOLS, temperature=0.2,
                                               max_tokens=700)
        except Exception as e:  # server not running / crashed: show it in the UI instead of a stack trace
            answer = f"⚠️ Couldn't reach llama-server at {SERVER}: {type(e).__name__}: {e}"
            break
        dt = time.time() - t0
        msg = r.choices[0].message
        if r.usage:
            n_out += r.usage.completion_tokens or 0
            trace.append(f"_model call {_round + 1}: {r.usage.prompt_tokens} prompt + "
                         f"{r.usage.completion_tokens} output tokens in {dt:.1f}s "
                         f"({(r.usage.completion_tokens or 0) / max(dt, 1e-6):.1f} tok/s)_")
        calls = [{"id": tc.id, "name": tc.function.name, "arguments": json.loads(tc.function.arguments or "{}")}
                 for tc in (msg.tool_calls or [])] or parse_text_tool_calls(msg.content)
        if not calls:
            answer = clean(msg.content)
            break
        msgs.append({"role": "assistant", "content": clean(msg.content),
                     "tool_calls": [{"id": c["id"], "type": "function",
                                     "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                    for c in calls]})
        for c in calls:
            out = tools.run_tool(c["name"], c["arguments"])
            msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"],
                         "content": json.dumps(out, separators=(",", ":"))})
            trace.append(f"🔧 **{c['name']}**(`{json.dumps(c['arguments'])}`)\n```json\n{json.dumps(out, indent=1)[:2500]}\n```")
        yield history + [{"role": "assistant", "content": f"_using {', '.join(c['name'] for c in calls)}…_"}], \
            "\n\n".join(trace)
    else:
        answer = answer or "I couldn't finish that (too many tool calls)."

    total = time.time() - t_start
    trace.append(f"**Total:** {total:.1f}s, {n_out} output tokens")
    yield history + [{"role": "assistant", "content": answer}], "\n\n".join(trace)


EXAMPLES = ["What is a nebula?", "Which planets can I see tonight at 9 pm?",
            "My telescope is 130 mm aperture, 900 mm focal length. What magnification with a 10 mm eyepiece?",
            "Tell me about M42.", "How long can I expose with a 24 mm lens on a crop 1.5 camera before stars trail?",
            "I'm pointing my phone at altitude 35°, azimuth 120°. What's that bright dot?"]

with gr.Blocks(title="Quasar: offline astronomy assistant") as demo:
    gr.Markdown("# 🔭 Quasar\nSmall offline astronomy assistant (fine-tuned Qwen3.5 + tools). "
                "Set your location for sky questions, or leave it off and the model should ask.")
    with gr.Row():
        with gr.Column(scale=3):
            chat = gr.Chatbot(height=520, label="Quasar")
            box = gr.Textbox(placeholder="Ask about planets, stars, tonight's sky, telescopes…", show_label=False)
            gr.Examples(EXAMPLES, inputs=box)
        with gr.Column(scale=2):
            with gr.Accordion("Location (sent as the 'User location' line)", open=True):
                use_loc = gr.Checkbox(value=True, label="Share location with the model")
                city = gr.Textbox(value="Mumbai", label="City")
                with gr.Row():
                    lat = gr.Number(value=19.08, label="Latitude (N +)")
                    lon = gr.Number(value=72.88, label="Longitude (E +)")
            trace = gr.Markdown("Tool calls and speed appear here.", label="Trace")
            clear = gr.Button("Clear chat")

    def submit(msg, hist, c, la, lo, use):
        if not msg.strip():
            yield hist, gr.update(), ""
            return
        for h, t in respond(msg, hist or [], c, la, lo, use):
            yield h, t, ""

    box.submit(submit, [box, chat, city, lat, lon, use_loc], [chat, trace, box])
    clear.click(lambda: ([], "Tool calls and speed appear here."), None, [chat, trace])

if __name__ == "__main__":
    tools.ensure_data()
    demo.queue().launch()