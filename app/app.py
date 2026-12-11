"""Quasar demo UI (Gradio). Talks to a local llama-server running the fine-tuned GGUF.

    llama-server -m models/v1/gguf/quasar-mini-0.8b-v1.Q4_K_M.gguf --jinja --reasoning off -c 4096 --port 8080
    python app/app.py            # then open http://127.0.0.1:7860

Prompt format is the one the model was trained on (CONTRACTS.md v1.1): the same system message builder and the same
frozen tools_v1 definitions (checksum-checked) as training. Tool calls are executed locally (app/tools.py) and fed
back until the model gives a final answer. The side panel shows every tool call, its JSON result and the speed.
RAG (app/rag.py, index from app/build_index.py): hybrid search (bge-small/FAISS + BM25, reciprocal rank fusion); the
top-3 passages go in the system message's # Context block when the best vector score passes RAG_THRESHOLD or the best
BM25 score passes BM25_THRESHOLD; tool-vs-context routing is explained in app/README.md.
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
from dates import fix_sky_datetime  # noqa: E402  (D39: the app, not the model, resolves the day)
from rag import DATA as RAG_DATA, Retriever  # noqa: E402

TOOLS = load_tools_v1(str(REPO / "contracts" / "tools_v1.json"))
SERVER = os.environ.get("QUASAR_SERVER", "http://127.0.0.1:8080/v1")
client = OpenAI(base_url=SERVER, api_key="not-needed")
MAX_TOOL_ROUNDS = 4

# RAG (CONTRACTS.md §3): k = 3 passages. Retrieval mode: "hybrid" (vector + BM25, RRF) or "vector" (comparison).
RAG_K = 3
RETRIEVAL_MODE = os.environ.get("QUASAR_RETRIEVAL", "hybrid")
# Passage gate: send passages if EITHER the best vector (cosine) score OR the best BM25 score passes its threshold.
# Picked with `python app/compare_retrieval.py --thresholds` (20 astronomy vs 16 off-topic queries, 62,773-chunk index):
# - vector 0.68: all 20 astronomy queries pass (lowest: "Tell me about M42" 0.689); off-topic passing: photosynthesis
#   0.836, "hi" 0.746, weather 0.702 (same three as at 0.70); next off-topic below is "thanks" 0.672
# - BM25 9.0: raw BM25 does NOT separate the groups (off-topic median 5.19 > astronomy median 4.68: rare non-astronomy
#   words like "bread" score high), so it is set just above the highest off-topic score (8.85) and only opens the gate
#   on unusually strong lexical matches. Retriever agreement didn't separate them either (8/16 off-topic agree).
RAG_THRESHOLD = float(os.environ.get("QUASAR_RAG_THRESHOLD", "0.68"))
BM25_THRESHOLD = float(os.environ.get("QUASAR_BM25_THRESHOLD", "9.0"))
LAST_TURN: dict = {}   # last respond() call's retrieval + speed numbers (read by app/compare_retrieval.py)
SOURCES_SEP = "\n\n---\n**Sources**"   # appended to shown answers; stripped before history goes back to the model
RETRIEVER: Retriever | None = None
RAG_STATUS = "not loaded"


def load_retriever() -> None:
    global RETRIEVER, RAG_STATUS
    if not (RAG_DATA / "index.faiss").exists():
        RAG_STATUS = f"off: {RAG_DATA / 'index.faiss'} missing (run python app/build_index.py)"
        print(f"RAG {RAG_STATUS}")
        return
    RETRIEVER = Retriever()
    mode = RETRIEVAL_MODE if RETRIEVER.has_bm25 else "vector (no app/data/bm25: run python app/build_index.py --bm25-only)"
    RAG_STATUS = (f"on: {RETRIEVER.index.ntotal} chunks, {mode}, gate vector >= {RAG_THRESHOLD}"
                  + (f" or BM25 >= {BM25_THRESHOLD}" if RETRIEVER.has_bm25 and RETRIEVAL_MODE == "hybrid" else ""))
    print(f"RAG {RAG_STATUS}")


def retrieve(user_msg: str, history: list) -> tuple[list[tuple[str, str, str]], list[str], str]:
    """Top-k passages for this message (plus the previous user message, for follow-ups).
    Returns (passages for system_message, trace lines, query used)."""
    if RETRIEVER is None:
        return [], [f"**RAG:** {RAG_STATUS}"], user_msg
    prev = next((m["content"] for m in reversed(history) if m["role"] == "user" and isinstance(m.get("content"), str)),
                None)
    query = f"{prev}\n{user_msg}" if prev else user_msg
    res = RETRIEVER.search(query, RAG_K, mode=RETRIEVAL_MODE)
    vec_ok = res["best_vec"] is not None and res["best_vec"] >= RAG_THRESHOLD
    bm25_ok = res["best_bm25"] is not None and res["best_bm25"] >= BM25_THRESHOLD
    used = bool(res["hits"]) and (vec_ok or bm25_ok)
    ms = res["ms"]
    gate = f"best vector {res['best_vec']:.3f} {'≥' if vec_ok else '<'} {RAG_THRESHOLD}"
    if res["mode"] == "hybrid":
        gate += f" · best BM25 {res['best_bm25']:.2f} {'≥' if bm25_ok else '<'} {BM25_THRESHOLD}"
    lines = [f"**RAG {res['mode']}** ({ms['total']:.0f} ms: vector {ms['vector']:.0f}, BM25 {ms['bm25']:.0f}): {gate} → "
             + ("passages sent" if used else "no passages sent")]
    for i, h in enumerate(res["hits"], 1):
        c = h["chunk"]
        vec = f"vector #{h['vec_rank']} ({h['vec_score']:.3f})" if h["vec_rank"] else "vector –"
        bm = f"BM25 #{h['bm25_rank']} ({h['bm25_score']:.2f})" if h["bm25_rank"] else "BM25 –"
        lines.append(f"{'[' + str(i) + ']' if used else '·'} **{c['title']}** ({c['source']}) · {vec} · {bm} · "
                     f"fused {h['fused']:.4f}")
    for d in res.get("dropped", []):
        lines.append(f"· skipped near-duplicate of [{d['dup_of']}] (containment {d['containment']:.2f}, "
                     f"Jaccard {d['jaccard']:.2f}) `{d['chunk_id']}`")
    passages = [(h["chunk"]["source"], h["chunk"]["title"], h["chunk"]["text"]) for h in res["hits"]] if used else []
    LAST_TURN["retrieval"] = {**res, "used": used, "vec_ok": vec_ok, "bm25_ok": bm25_ok, "query": query}
    return passages, ["  \n".join(lines)], query


def sources_block(answer: str, passages: list[tuple[str, str, str]]) -> str:
    if not passages:
        return ""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    rows = [f"{'**' if i in cited else ''}[{i}] {src}: {title}{'**' if i in cited else ''}"
            for i, (src, title, _) in enumerate(passages, 1)]
    note = "" if cited else " _(context sent, none cited)_"
    return SOURCES_SEP + note + "\n" + "\n".join(f"- {r}" for r in rows)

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
    LAST_TURN.clear()
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    location = None
    if use_location and lat is not None and lon is not None:
        location = (city.strip() or "My location", round(float(lat), 2), round(float(lon), 2))
    passages, rag_trace, _query = retrieve(user_msg, history)
    retrieved = passages   # kept for the catalog-miss fallback below
    turns = []
    for m in history:   # previous turns: plain user/assistant text only (without the sources list we appended)
        if m["role"] in ("user", "assistant") and isinstance(m.get("content"), str):
            turns.append({"role": m["role"], "content": m["content"].split(SOURCES_SEP)[0]})
    turns.append({"role": "user", "content": user_msg})

    if passages:
        # In sft_v1, tool-call examples never have a # Context block and context examples never call a tool, so with
        # passages attached the model answers from them (or says it isn't sure) instead of calling sky_now etc.
        # Probe one token without context: if the model starts a tool call, go the tool route without passages.
        try:
            probe = client.chat.completions.create(model="quasar", messages=[system_message(now, location)] + turns,
                                                   tools=TOOLS, temperature=0, max_tokens=1)
            first = probe.choices[0].message.content or ""
            if probe.choices[0].message.tool_calls or first.lstrip().startswith("<tool_call>"):
                passages = []
                rag_trace.append("**RAG:** model starts a tool call without context → passages dropped "
                                 "(tool examples in training have no context)")
        except Exception as e:  # server down: the main call below reports it in the chat
            rag_trace.append(f"**RAG probe failed:** {type(e).__name__}: {e}")
    msgs = [system_message(now, location, passages or None)] + turns

    history = history + [{"role": "user", "content": user_msg}]
    trace = [f"**Time sent to model:** `{now}`  \n**Location line:** "
             + (f"`{location[0]}, {location[1]}, {location[2]}`" if location else "_none (model should ask)_")]
    trace += rag_trace
    yield history, "\n\n".join(trace)

    answer, t_start, n_out = "", time.time(), 0
    LAST_TURN["calls"], LAST_TURN["tools"] = [], []
    for _round in range(MAX_TOOL_ROUNDS + 1):
        t0 = time.time()
        try:
            r = client.chat.completions.create(model="quasar", messages=msgs, tools=TOOLS, temperature=0,
                                               max_tokens=700)
        except Exception as e:  # server not running / crashed: show it in the UI instead of a stack trace
            answer = f"⚠️ Couldn't reach llama-server at {SERVER}: {type(e).__name__}: {e}"
            break
        dt = time.time() - t0
        msg = r.choices[0].message
        if r.usage:
            n_out += r.usage.completion_tokens or 0
            LAST_TURN["calls"].append({"prompt": r.usage.prompt_tokens, "out": r.usage.completion_tokens, "s": dt})
            trace.append(f"_model call {_round + 1}: {r.usage.prompt_tokens} prompt + "
                         f"{r.usage.completion_tokens} output tokens in {dt:.1f}s "
                         f"({(r.usage.completion_tokens or 0) / max(dt, 1e-6):.1f} tok/s)_")
        calls = [{"id": tc.id, "name": tc.function.name, "arguments": json.loads(tc.function.arguments or "{}")}
                 for tc in (msg.tool_calls or [])] or parse_text_tool_calls(msg.content)
        if not calls:
            answer = clean(msg.content)
            break
        for c in calls:   # sft_v1 never taught "tomorrow"/weekdays/dates: fix the day deterministically (D39)
            if c["name"] == "sky_now":
                c["arguments"], note = fix_sky_datetime(c["arguments"], user_msg, datetime.fromisoformat(now))
                if note:
                    trace.append(f"📅 _{note}_")
                    LAST_TURN.setdefault("date_notes", []).append(note)
        msgs.append({"role": "assistant", "content": clean(msg.content),
                     "tool_calls": [{"id": c["id"], "type": "function",
                                     "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                    for c in calls]})
        outs = []
        for c in calls:
            out = tools.run_tool(c["name"], c["arguments"])
            outs.append(out)
            LAST_TURN["tools"].append({"name": c["name"], "arguments": c["arguments"]})
            msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"],
                         "content": json.dumps(out, separators=(",", ":"))})
            trace.append(f"🔧 **{c['name']}**(`{json.dumps(c['arguments'])}`)\n```json\n{json.dumps(out, indent=1)[:2500]}\n```")
        if retrieved and not passages and all(c["name"] == "catalog" for c in calls) \
                and all(o.get("found") is False for o in outs):
            # catalog has only deep-sky objects and named stars; the model also tries it for planets/exoplanets.
            # Nothing found -> answer the question from the retrieved passages instead (a grounded_qa-style turn).
            passages = retrieved
            msgs = [system_message(now, location, passages)] + turns
            trace.append("**RAG:** catalog found nothing → retrying with the retrieved passages")
        yield history + [{"role": "assistant", "content": f"_using {', '.join(c['name'] for c in calls)}…_"}], \
            "\n\n".join(trace)
    else:
        answer = answer or "I couldn't finish that (too many tool calls)."

    total = time.time() - t_start
    trace.append(f"**Total:** {total:.1f}s, {n_out} output tokens")
    LAST_TURN.update(answer=answer, total_s=total, passages_sent=bool(passages))
    yield history + [{"role": "assistant", "content": answer + sources_block(answer, passages)}], "\n\n".join(trace)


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
    load_retriever()
    demo.queue().launch(share=True)