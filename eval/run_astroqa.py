"""Astro-QA single-choice eval (SMC(4) + SMC(5), 1,699 questions with answer keys) for Quasar-Mini.

    python eval/run_astroqa.py --limit 50                 # dry run: 50 questions (seed 42), all configurations
    python eval/run_astroqa.py                            # full run, all configurations -> eval/RESULTS.md
    python eval/run_astroqa.py --configs b c --limit 50   # a subset of configurations
    (reruns resume: questions already in eval/results/<config>.jsonl are skipped; --fresh starts over)

Configurations (temperature 0, answer letter only):
    a  base Qwen3.5-0.8B Q8_0 (unsloth/Qwen3.5-0.8B-GGUF)   no RAG
    b  fine-tuned Quasar-Mini Q4_K_M                       no RAG
    c  fine-tuned Quasar-Mini Q4_K_M                       hybrid RAG
    d  fine-tuned Quasar-Mini Q8_0                         hybrid RAG
    e  fine-tuned Quasar-Mini Q8_0                         no RAG     (base vs fine-tuned at the same precision)

Eval data comes from the private HF dataset AryanKulkarni1104/quasar-astro-data-eval into the HF cache. It is never
copied into this repo or any training folder; predictions in eval/results/ (git-ignored) hold question ids, not text.
Prompt = the app's (CONTRACTS.md v1.1 system message, tools_v1, no location), with a fixed timestamp. RAG configs use
the app's hybrid retrieval and passage gate (app/rag.py, app/app.py) on the user message; no tool is executed (a tool
call instead of a letter counts as unparsed = wrong). The script starts its own CUDA llama-server per model
(QUASAR_LLAMA_SERVER = path to llama-server, port 8090).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "training"))
sys.path.insert(0, str(REPO / "app"))
from sft_checks import load_tools_v1, system_message  # noqa: E402

EVAL_REPO = "AryanKulkarni1104/quasar-astro-data-eval"
EVAL_FILE = "v1_eval/astroqa_en.jsonl"
TYPES = ("single_choice_4", "single_choice_5")
MODELS = {"base_q8": REPO / "models/base/Qwen3.5-0.8B-Q8_0.gguf",
          "ft_q4": REPO / "models/v1/gguf/quasar-mini-0.8b-v1.Q4_K_M.gguf",
          "ft_q8": REPO / "models/v1/gguf/quasar-mini-0.8b-v1.Q8_0.gguf"}
CONFIGS = {"a": ("base_q8", False, "base Qwen3.5-0.8B Q8_0, no RAG"),
           "b": ("ft_q4", False, "fine-tuned Quasar-Mini Q4_K_M, no RAG"),
           "c": ("ft_q4", True, "fine-tuned Quasar-Mini Q4_K_M + hybrid RAG"),
           "d": ("ft_q8", True, "fine-tuned Quasar-Mini Q8_0 + hybrid RAG"),
           "e": ("ft_q8", False, "fine-tuned Quasar-Mini Q8_0, no RAG")}
NOW = "2026-12-10T12:00:00+05:30"   # fixed "Current local time" line, for reproducibility
PORT = 8090
INSTRUCTION = "Answer with the letter of the correct option only."
MAX_TOKENS = 256   # room for models that reason before the letter; the parser takes the last explicit answer
TOOLS = load_tools_v1(str(REPO / "contracts" / "tools_v1.json"))
RESULTS = REPO / "eval" / "results"


# ----------------------------------------------------------------------------- data
def load_questions(limit: int | None, seed: int) -> list[dict]:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(EVAL_REPO, EVAL_FILE, repo_type="dataset")   # HF cache only
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    qs = [r for r in rows if r["question_type"] in TYPES and r.get("answer_key_available")]
    if limit:
        qs = random.Random(seed).sample(qs, limit)
    return qs


def user_message(q: dict) -> str:
    opts = "\n".join(f"{k}. {v}" for k, v in q["options"].items())
    return f"{q['question']}\n\n{opts}\n\n{INSTRUCTION}"


# ----------------------------------------------------------------------------- parsing
def parse_letter(text: str, options: dict) -> tuple[str | None, str]:
    """(letter or None, rule). Same rules for every configuration; only letters that are options count."""
    t = (text or "").strip()
    valid = set(options)
    m = re.match(r"^\W*\(?([A-E])(?:[.):,]|$)", t)   # "B", "B.", "(B)", "B) text"; not the article in "A nebula"
    if m and m.group(1) in valid:
        return m.group(1), "leading letter"
    found = [x for x in re.findall(r"answer\s*(?:is|would be|:)?\s*[*_`(\[]*([A-E])(?![A-Za-z])", t, flags=re.I)
             if x in valid]
    if found:   # the last explicit statement wins (reasoning first, conclusion last)
        return found[-1], "'answer is X'"
    bold = {x for x in re.findall(r"\*\*\(?([A-E])[.):]?(?:\*\*|\s)", t) if x in valid}
    if len(bold) == 1:
        return bold.pop(), "bold letter"
    norm = lambda s: " " + re.sub(r"\W+", " ", str(s)).strip().lower() + " "
    hits = [k for k, v in options.items() if len(norm(v).strip()) >= 3 and norm(v) in norm(t)]
    if len(hits) == 1:
        return hits[0], "option text"
    if re.match(r"^(i'?m not (sure|certain)|i (don'?t|do not) know|i can'?t)", t, flags=re.I):
        return None, "abstained"
    return None, "unparsed"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# ----------------------------------------------------------------------------- server
class Server:
    def __init__(self, model: Path):
        exe = os.environ.get("QUASAR_LLAMA_SERVER")
        if not exe or not Path(exe).exists():
            raise SystemExit("set QUASAR_LLAMA_SERVER to the CUDA llama-server executable")
        if not model.exists():
            raise SystemExit(f"missing model {model}")
        if self._alive():
            raise SystemExit(f"something is already listening on port {PORT}; stop it first")
        self.log = open(RESULTS / f"llama_server_{model.stem}.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen([exe, "-m", str(model), "-ngl", "99", "--jinja", "--reasoning", "off",
                                      "-c", "4096", "--port", str(PORT)], stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(120):
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server exited with {self.proc.returncode}; see {self.log.name}")
            if self._alive():
                break
            time.sleep(1)
        else:
            raise SystemExit("llama-server did not become healthy in 120 s")
        self.build = httpx.get(f"http://127.0.0.1:{PORT}/props", timeout=10).json().get("build_info")

    @staticmethod
    def _alive() -> bool:
        try:
            return httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).json().get("status") == "ok"
        except httpx.HTTPError:
            return False

    def chat(self, messages: list) -> dict:
        body = {"model": "quasar", "messages": messages, "tools": TOOLS, "temperature": 0, "max_tokens": MAX_TOKENS}
        r = httpx.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", json=body, timeout=120)
        r.raise_for_status()
        return r.json()

    def stop(self) -> None:
        self.proc.terminate()
        self.proc.wait(timeout=30)
        self.log.close()


# ----------------------------------------------------------------------------- run
def run_config(name: str, server: Server, questions: list[dict], retriever, out: Path, fresh: bool) -> list[dict]:
    model_key, use_rag, desc = CONFIGS[name]
    import app   # the app's gate thresholds (RAG_THRESHOLD, BM25_THRESHOLD)
    done: dict[str, dict] = {}
    if out.exists() and not fresh:   # resume: keep answers already written (one JSON line per question)
        with open(out, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        p = json.loads(line)
                    except json.JSONDecodeError:   # a line cut off by a crash: answer that question again
                        print(f"  [{name}] skipping a truncated line in {out.name}")
                        continue
                    done[p["id"]] = p
        wanted = {q["id"] for q in questions}
        done = {k: v for k, v in done.items() if k in wanted}
        print(f"  [{name}] resuming: {len(done)} of {len(questions)} already answered")
    preds = []
    with open(out, "w" if fresh or not done else "a", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            if q["id"] in done:
                preds.append(done[q["id"]])
                continue
            um = user_message(q)
            passages, gate = None, None
            if use_rag:
                res = retriever.search(um, 3, mode="hybrid")
                vec_ok = res["best_vec"] >= app.RAG_THRESHOLD
                bm25_ok = res["best_bm25"] is not None and res["best_bm25"] >= app.BM25_THRESHOLD
                gate = {"best_vec": round(res["best_vec"], 4), "best_bm25": round(res["best_bm25"] or 0, 3),
                        "passed": vec_ok or bm25_ok, "chunk_ids": [h["chunk"]["id"] for h in res["hits"]]}
                if gate["passed"]:
                    passages = [(h["chunk"]["source"], h["chunk"]["title"], h["chunk"]["text"]) for h in res["hits"]]
            t0 = time.time()
            r = server.chat([system_message(NOW, None, passages), {"role": "user", "content": um}])
            msg = r["choices"][0]["message"]
            raw = msg.get("content") or ""
            if msg.get("tool_calls"):
                pred, rule = None, "tool call: " + ",".join(tc["function"]["name"] for tc in msg["tool_calls"])
            else:
                pred, rule = parse_letter(raw, q["options"])
            p = {"id": q["id"], "question_type": q["question_type"], "gold": q["answer"], "pred": pred,
                 "correct": pred == q["answer"], "rule": rule, "raw": raw[:200], "rag": gate,
                 "prompt_tokens": r.get("usage", {}).get("prompt_tokens"), "seconds": round(time.time() - t0, 3)}
            preds.append(p)
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
            f.flush()   # every answer is on disk as soon as it exists (a crash loses nothing)
            if i % 100 == 0:
                acc = sum(x["correct"] for x in preds) / len(preds)
                print(f"  [{name}] {i}/{len(questions)} acc so far {acc:.3f}", flush=True)
    return preds


def summarise(all_preds: dict[str, list[dict]], meta: dict) -> str:
    lines = [f"# Astro-QA single-choice results ({meta['n']} questions{', DRY RUN' if meta['dry'] else ''})", "",
             f"Generated {meta['generated']} by `eval/run_astroqa.py` (llama-server {meta['build']}, CUDA, -ngl 99, "
             f"temperature 0, answer letter only, max {MAX_TOKENS} tokens). Sets: Astro-QA SMC(4) + SMC(5) with answer keys "
             f"(`{EVAL_REPO}`, `{EVAL_FILE}`). Chance: 25% (4 options), 20% (5 options). 95% CI: Wilson.", "",
             "**Accuracy** counts every question (abstentions, unparsed replies and tool calls are wrong): the main number. "
             "**Answered-only** accuracy uses only replies that gave a letter.", "",
             "| config | model | RAG | accuracy | 95% CI | answered-only | abstention rate | SMC(4) | SMC(5) | unparsed | "
             "tool calls | RAG gate passed |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    letters = "ABCDE"
    dist_rows = []
    for name, preds in all_preds.items():
        model_key, use_rag, desc = CONFIGS[name]
        n = len(preds)
        k = sum(p["correct"] for p in preds)
        lo, hi = wilson(k, n)
        answered = [p for p in preds if p["pred"] is not None]
        ka = sum(p["correct"] for p in answered)
        la, ha = wilson(ka, len(answered))
        by = {}
        for t in TYPES:
            sub = [p for p in preds if p["question_type"] == t]
            kk = sum(p["correct"] for p in sub)
            l2, h2 = wilson(kk, len(sub))
            by[t] = f"{kk / len(sub):.1%} [{l2:.1%}, {h2:.1%}] (n={len(sub)})" if sub else "–"
        abstained = sum(p["rule"] == "abstained" for p in preds)
        unparsed = sum(p["rule"] == "unparsed" for p in preds)
        tools_n = sum(p["rule"].startswith("tool") for p in preds)
        gate = f"{sum(p['rag']['passed'] for p in preds if p['rag']) / n:.0%}" if use_rag else "–"
        ans = f"{ka / len(answered):.1%} [{la:.1%}, {ha:.1%}] (n={len(answered)})" if answered else "–"
        lines.append(f"| ({name}) | {MODELS[model_key].name} | {'hybrid' if use_rag else 'no'} | **{k / n:.1%}** ({k}/{n}) | "
                     f"[{lo:.1%}, {hi:.1%}] | {ans} | {abstained / n:.1%} ({abstained}) | {by[TYPES[0]]} | "
                     f"{by[TYPES[1]]} | {unparsed} | {tools_n} | {gate} |")
        cnt = {L: sum(p["pred"] == L for p in preds) for L in letters}
        cnt["none"] = sum(p["pred"] is None for p in preds)
        dist_rows.append(f"| ({name}) predicted | " + " | ".join(f"{cnt[c] / n:.1%}" for c in [*letters, "none"]) + " |")
    any_preds = next(iter(all_preds.values()))
    n = len(any_preds)
    key = {L: sum(p["gold"] == L for p in any_preds) for L in letters}
    lines += ["", "**Letter distribution**: how often each letter is predicted vs how often it is the correct answer "
              "(a model that favours one letter shows up here).", "",
              "| | A | B | C | D | E | no letter |", "|---|---|---|---|---|---|---|",
              "| answer key | " + " | ".join(f"{key[c] / n:.1%}" for c in letters) + " | – |", *dist_rows]
    lines += ["", "Parse rules, in order: leading letter; last explicit \"answer is X\"; a single bold option label; the "
              "full text of exactly one option. Replies starting \"I'm not sure / I don't know\" are abstentions.",
              "Predictions (question ids, model output, parse rule, retrieved chunk ids): `eval/results/<config>.jsonl` "
              "(git-ignored)."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--limit", type=int, help="random sample of N questions (dry run)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fresh", action="store_true", help="ignore existing results files and start over")
    a = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    questions = load_questions(a.limit, a.seed)
    print(f"{len(questions)} questions | configs {a.configs}")
    retriever = None
    if any(CONFIGS[c][1] for c in a.configs):
        from rag import Retriever
        retriever = Retriever()
    tag = f"dryrun{a.limit}_" if a.limit else ""
    all_preds, build = {}, None
    for model_key in dict.fromkeys(CONFIGS[c][0] for c in a.configs):   # one server start per model
        server = Server(MODELS[model_key])
        build = server.build
        try:
            for c in [c for c in a.configs if CONFIGS[c][0] == model_key]:
                print(f"== ({c}) {CONFIGS[c][2]} | {MODELS[model_key].name} | llama-server {build}")
                all_preds[c] = run_config(c, server, questions, retriever, RESULTS / f"{tag}{c}.jsonl", a.fresh)
        finally:
            server.stop()
    all_preds = {c: all_preds[c] for c in a.configs}
    md = summarise(all_preds, {"n": len(questions), "dry": bool(a.limit), "build": build,
                               "generated": datetime.now().astimezone().isoformat(timespec="seconds")})
    target = RESULTS / f"{tag}RESULTS.md" if a.limit else REPO / "eval" / "RESULTS.md"
    target.write_text(md, encoding="utf-8")
    print("\n" + md + f"\nwrote {target}")


if __name__ == "__main__":
    main()
