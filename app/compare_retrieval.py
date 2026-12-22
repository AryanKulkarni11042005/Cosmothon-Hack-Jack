"""Retrieval checks for the demo app (needs app/data/index.faiss, chunks.jsonl and bm25/ from app/build_index.py).

    python app/compare_retrieval.py --thresholds        # best vector / BM25 scores: in-domain vs off-topic queries
    python app/compare_retrieval.py --retest            # 8 questions, hybrid vs vector-only, through app.respond()
                                                        # (needs llama-server on QUASAR_SERVER, default :8080)

--thresholds picks the passage-gate thresholds from data: a query should get passages if it is about astronomy
(in-domain) and not otherwise. --retest prints retrieved titles (with each retriever's rank), the answer, retrieval
latency and generation speed for both modes, as markdown.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

IN_DOMAIN = [
    "What is the nearest exoplanet to Earth?", "What is the brightest planet in our solar system?",
    "What is the closest star to the Sun?", "How hot is Venus?", "Who was the first person on the Moon?",
    "What is a nebula?", "Tell me about M42", "What is a black hole?", "How big is Jupiter?",
    "Why does Mars look red?", "What causes a solar eclipse?", "What is the Andromeda Galaxy?",
    "How far away is Proxima Centauri?", "What is a light-year?", "What are Saturn's rings made of?",
    "What is the Kuiper belt?", "When did Voyager 1 launch?", "What is a red giant?", "How do telescopes work?",
    "What is astrophotography?",
]
OFF_TOPIC = [
    "hi", "Hi! Who are you?", "thanks", "How do I bake bread?", "What is the capital of France?",
    "Write a Python function to reverse a list", "What's the weather like today?", "Recommend a good movie",
    "How do I fix a flat bike tyre?", "What is the stock price of Apple?", "Explain photosynthesis",
    "Who won the football world cup?", "How do I learn Spanish?", "What is 2+2?", "Tell me a joke",
    "How do I make pasta carbonara?",
]
RETEST = [
    "What is the nearest exoplanet to Earth?", "What is the brightest planet in our solar system?",
    "What is the closest star to the Sun?", "How hot is Venus?", "Who was the first person on the Moon?",
    "What is a nebula?", "Tell me about M42", "Which planets can I see tonight at 9 pm?",
]
MUMBAI = ("Mumbai", 19.08, 72.88)


def thresholds() -> None:
    from rag import Retriever
    r = Retriever()
    rows = []
    for group, qs in (("in-domain", IN_DOMAIN), ("off-topic", OFF_TOPIC)):
        for q in qs:
            res = r.search(q, 3, mode="hybrid")
            rows.append((group, q, res["best_vec"], res["best_bm25"], res["hits"][0]["chunk"]["title"]))
    print("| group | query | best vector | best BM25 | top fused title |\n|---|---|---|---|---|")
    for g, q, v, b, t in sorted(rows, key=lambda x: (x[0], -x[2])):
        print(f"| {g} | {q} | {v:.3f} | {b:.2f} | {t} |")
    for name, idx in (("vector", 2), ("BM25", 3)):
        ind = [x[idx] for x in rows if x[0] == "in-domain"]
        off = [x[idx] for x in rows if x[0] == "off-topic"]
        print(f"\n{name}: in-domain min {min(ind):.3f} (median {sorted(ind)[len(ind) // 2]:.3f}), "
              f"off-topic max {max(off):.3f} (median {sorted(off)[len(off) // 2]:.3f})")


def retest() -> None:
    import app
    app.load_retriever()
    if app.RETRIEVER is None:
        raise SystemExit(app.RAG_STATUS)
    out = []
    for q in RETEST:
        for mode in ("vector", "hybrid"):
            app.RETRIEVAL_MODE = mode
            for _ in app.respond(q, [], *MUMBAI, True):
                pass
            t = dict(app.LAST_TURN)
            ret = t.get("retrieval", {})
            calls = t.get("calls", [])
            n_out = sum(c["out"] or 0 for c in calls)
            gen_s = sum(c["s"] for c in calls)
            out.append({"q": q, "mode": mode, "ret": ret, "answer": t.get("answer", ""), "tools": t.get("tools", []),
                        "sent": t.get("passages_sent"), "tok_s": n_out / gen_s if gen_s else 0.0,
                        "total_s": t.get("total_s", 0.0)})
    for r in out:
        ret = r["ret"]
        print(f"\n### {r['q']}  ({r['mode']})")
        gate = f"vector {ret['best_vec']:.3f}" + (f", BM25 {ret['best_bm25']:.2f}" if ret.get("best_bm25") is not None else "")
        print(f"- gate: {gate} → {'passages sent' if r['sent'] else 'no passages in the final call'}"
              f"{' (gate passed: ' + ', '.join(n for n, ok in (('vector', ret['vec_ok']), ('BM25', ret['bm25_ok'])) if ok) + ')' if ret['used'] else ''}")
        for i, h in enumerate(ret["hits"], 1):
            vr = f"vec #{h['vec_rank']}" if h["vec_rank"] else "vec –"
            br = f"BM25 #{h['bm25_rank']}" if h["bm25_rank"] else "BM25 –"
            print(f"  {i}. {h['chunk']['title']} ({h['chunk']['source']}) [{vr}, {br}, fused {h['fused']:.4f}]")
        if r["tools"]:
            print(f"- tools: {', '.join(t['name'] + str(t['arguments']) for t in r['tools'])}")
        print(f"- retrieval {ret['ms']['total']:.0f} ms (vector {ret['ms']['vector']:.0f}, BM25 {ret['ms']['bm25']:.0f}) · "
              f"generation {r['tok_s']:.1f} tok/s · total {r['total_s']:.1f} s")
        print(f"- answer: {r['answer'].strip().replace(chr(10), ' ')[:600]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thresholds", action="store_true")
    ap.add_argument("--retest", action="store_true")
    a = ap.parse_args()
    if a.thresholds:
        thresholds()
    if a.retest:
        retest()
    if not (a.thresholds or a.retest):
        ap.print_help()
