"""Run Quasar evaluation across Base / +FT / +FT+RAG / +FT+RAG+Tools on Astro-QA & SkyBench."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import httpx

from ..config import EVAL_OUT_DIR, EVAL_V1_DIR, LLM_BASE_URL, RAG_DIR
from ..rag.retriever import Retriever
from ..tools import execute_tool, parse_xml_tool_calls
from .metrics import (
    extract_bool,
    extract_choice_letters,
    hallucination_rate,
    score_tool_call,
)
from .skybench import build_skybench

SYSTEM_BASE = (
    "You are Quasar, a helpful astronomy assistant. Be concise, accurate, and say when you are unsure."
)


def _chat(client: httpx.Client, base_url: str, model: str, messages: list[dict], max_tokens: int = 350) -> str:
    resp = client.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json={"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens},
        timeout=120.0,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _load_astroqa(eval_dir: Path, limit: int | None = None) -> list[dict]:
    rows = []
    with open(eval_dir / "astroqa_en.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("answer_key_available"):
                rows.append(r)
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def run_evaluation(
    *,
    mode: str,
    base_url: str = LLM_BASE_URL,
    model: str = "quasar-2b",
    eval_dir: Path = EVAL_V1_DIR,
    rag_dir: Path = RAG_DIR,
    out_dir: Path = EVAL_OUT_DIR,
    limit: int | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    use_rag = "rag" in mode
    use_tools = "tools" in mode
    retriever = Retriever(rag_dir) if use_rag and (rag_dir / "index.faiss").exists() else None
    client = httpx.Client()

    # 1. Astro-QA MCQ / TF
    qa_rows = _load_astroqa(eval_dir, limit=limit)
    smc_ok = smc_tot = tf_mmc_ok = tf_mmc_tot = 0
    right_examples, wrong_examples = [], []

    for r in qa_rows:
        qt = r["question_type"]
        if qt not in ("single_choice_4", "single_choice_5", "multi_choice", "true_false"):
            continue
        q_text = r["question"]
        if r.get("options"):
            opts_str = "\n".join(f"{k}. {v}" for k, v in r["options"].items())
            prompt = f"{q_text}\n\nOptions:\n{opts_str}\n\nReply with the correct option letter(s) first."
        else:
            prompt = f"True or False: {q_text}\nReply with True or False first."

        if retriever:
            ctx = "\n".join(c["text"] for c in retriever.retrieve(q_text, k=3))
            prompt = f"Reference:\n{ctx}\n\n{prompt}"

        ans = _chat(client, base_url, model, [{"role": "system", "content": SYSTEM_BASE}, {"role": "user", "content": prompt}], max_tokens=128)
        if qt in ("single_choice_4", "single_choice_5"):
            pred = extract_choice_letters(ans, set(r["options"]))
            ok = pred == str(r["answer"]).strip().upper()
            smc_ok += int(ok)
            smc_tot += 1
        elif qt == "multi_choice":
            pred = extract_choice_letters(ans, set(r["options"]))
            gold = "".join(sorted(re.findall(r"[A-E]", str(r["answer"]).upper())))
            ok = pred == gold
            tf_mmc_ok += int(ok)
            tf_mmc_tot += 1
        else:
            pred = extract_bool(ans)
            ok = pred == bool(r["answer"])
            tf_mmc_ok += int(ok)
            tf_mmc_tot += 1

        sample_rec = {"id": r["id"], "type": qt, "question": q_text, "gold": r["answer"], "pred": pred, "raw": ans[:240]}
        if ok and len(right_examples) < 5:
            right_examples.append(sample_rec)
        elif not ok and len(wrong_examples) < 5:
            wrong_examples.append(sample_rec)

    # 2. SkyBench + tool accuracy + hallucination rate
    sky_items = build_skybench()
    if limit is not None:
        sky_items = sky_items[: max(1, min(limit, len(sky_items)))]
    sky_ok = tool_ok = 0
    halluc_rates: list[float] = []

    for item in sky_items:
        evidence: list[str] = []
        msgs = [{"role": "system", "content": SYSTEM_BASE}, {"role": "user", "content": item["question"]}]
        if retriever:
            chunks = retriever.retrieve(item["question"], k=3)
            evidence.extend(c["text"] for c in chunks)
            msgs[-1]["content"] = "Reference:\n" + "\n".join(evidence) + "\n\nQuestion: " + item["question"]

        first_reply = _chat(client, base_url, model, msgs, max_tokens=300)
        final_reply = first_reply
        if use_tools:
            name_ok, args_ok = score_tool_call(first_reply, item["expected_tool"], item["expected_args"])
            tool_ok += int(name_ok and args_ok)
            calls = parse_xml_tool_calls(first_reply)
            if calls:
                t_res = execute_tool(calls[0]["name"], calls[0]["arguments"])
                t_json = json.dumps(t_res, ensure_ascii=False)
                evidence.append(t_json)
                msgs.extend([
                    {"role": "assistant", "content": first_reply},
                    {"role": "tool", "name": calls[0]["name"], "content": t_json},
                ])
                final_reply = _chat(client, base_url, model, msgs, max_tokens=300)

        low = final_reply.lower()
        sky_hit = all(tok.lower() in low for tok in item["required_tokens"])
        sky_ok += int(sky_hit)
        if evidence:
            halluc_rates.append(hallucination_rate(final_reply, evidence))

    summary = {
        "mode": mode,
        "model": model,
        "astroqa_smc_acc": round(smc_ok / max(smc_tot, 1), 4),
        "astroqa_smc_n": smc_tot,
        "astroqa_tf_mmc_acc": round(tf_mmc_ok / max(tf_mmc_tot, 1), 4),
        "astroqa_tf_mmc_n": tf_mmc_tot,
        "skybench_acc": round(sky_ok / max(len(sky_items), 1), 4),
        "skybench_n": len(sky_items),
        "tool_call_acc": round(tool_ok / max(len(sky_items), 1), 4) if use_tools else None,
        "hallucination_rate": round(sum(halluc_rates) / max(len(halluc_rates), 1), 4) if halluc_rates else None,
        "right_examples": right_examples,
        "wrong_examples": wrong_examples,
    }
    (out_dir / f"eval_{mode}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["base", "ft", "ft_rag", "ft_rag_tools"], required=True)
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default="quasar-2b")
    ap.add_argument("--eval-dir", type=Path, default=EVAL_V1_DIR)
    ap.add_argument("--rag-dir", type=Path, default=RAG_DIR)
    ap.add_argument("--out-dir", type=Path, default=EVAL_OUT_DIR)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    res = run_evaluation(
        mode=args.mode,
        base_url=args.base_url,
        model=args.model,
        eval_dir=args.eval_dir,
        rag_dir=args.rag_dir,
        out_dir=args.out_dir,
        limit=args.limit,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
