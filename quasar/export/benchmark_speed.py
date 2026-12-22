"""Measure TTFT, tokens/sec, and artifact sizes against a running llama-server."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import httpx

from ..config import LLM_BASE_URL, RAG_DIR

BENCH_PROMPTS = [
    "Explain why Mars looks red to a 12-year-old beginner in 3 sentences.",
    "What is the difference between a refractor and a Dobsonian reflector telescope?",
    "How does the 500 rule help astrophotographers avoid star trails?",
]


def measure_llama_server(base_url: str = LLM_BASE_URL, model: str = "quasar-2b", rag_dir: Path = RAG_DIR) -> dict:
    latencies_ttft: list[float] = []
    speeds: list[float] = []

    with httpx.Client(timeout=120.0) as client:
        for prompt in BENCH_PROMPTS:
            t0 = time.perf_counter()
            ttft = None
            n_chunks = 0
            with client.stream(
                "POST",
                f"{base_url.rstrip('/')}/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": True,
                    "max_tokens": 180,
                    "temperature": 0.2,
                },
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    data = json.loads(line[6:])
                    delta = data["choices"][0]["delta"].get("content") or ""
                    if delta:
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000.0
                        n_chunks += 1
            elapsed = max(time.perf_counter() - t0 - ((ttft or 0.0) / 1000.0), 1e-6)
            latencies_ttft.append(ttft or 0.0)
            speeds.append(n_chunks / elapsed)

    rag_bytes = sum(
        (rag_dir / fn).stat().st_size for fn in ("index.faiss", "chunks.jsonl", "chunks.offsets.npy") if (rag_dir / fn).exists()
    )
    return {
        "ttft_ms_mean": round(sum(latencies_ttft) / len(latencies_ttft), 1),
        "tokens_per_sec_mean": round(sum(speeds) / len(speeds), 1),
        "rag_total_mb": round(rag_bytes / 1e6, 2),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default="quasar-2b")
    ap.add_argument("--rag-dir", type=Path, default=RAG_DIR)
    args = ap.parse_args()
    print(json.dumps(measure_llama_server(args.base_url, args.model, args.rag_dir), indent=2))


if __name__ == "__main__":
    main()
