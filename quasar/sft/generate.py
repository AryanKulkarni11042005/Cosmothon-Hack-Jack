"""Generate sft_v1 conversations on AWS using an open-licensed vLLM teacher + real tools/ outputs."""
from __future__ import annotations

import argparse
import json
import logging
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from tqdm import tqdm

from ..config import CORPUS_CLEAN_PATH, RAG_DIR, SFT_DIR
from ..tools import execute_tool, format_xml_tool_call

log = logging.getLogger("sft.generate")

SYSTEM_PROMPT = (
    "You are Quasar, a friendly astronomy assistant for beginners. Explain concepts clearly in plain language, "
    "ground factual answers in provided context with citations, call astronomy tools when computation or live sky "
    "data is needed, and honestly say when you are unsure."
)

LOCATIONS = [
    ("Pune", 18.5204, 73.8567),
    ("London", 51.5072, -0.1276),
    ("New York", 40.7128, -74.0060),
    ("Tokyo", 35.6762, 139.6503),
    ("Sydney", -33.8688, 151.2093),
]
OBJECTS = ["M42", "M31", "M45", "M1", "M57", "Sirius", "Vega", "Polaris", "Jupiter", "Saturn", "Mars"]


def _weighted_seed_pool(chunks_path: Path, n_seeds: int, seed: int = 42) -> list[dict]:
    """Sample seed chunks with ORBIT <= 50%, oversampling astrophotography/observing/telescopes."""
    rng = random.Random(seed)
    curated, orbit = [], []
    with open(chunks_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ch = json.loads(line)
            if ch.get("source") == "arxiv" and ch.get("reading_level") == "research":
                continue
            weight = 1
            if ch.get("topic_bucket") == "astrophotography":
                weight = 3
            elif ch.get("topic_bucket") in ("observing_sky", "telescopes_equipment", "stars", "galaxies"):
                weight = 2
            bucket = orbit if ch.get("source") == "orbit" else curated
            for _ in range(weight):
                bucket.append(ch)

    max_orbit = n_seeds // 2
    n_curated = min(len(curated), n_seeds - min(len(orbit), max_orbit))
    n_orbit = min(len(orbit), n_seeds - n_curated)
    chosen = rng.sample(curated, n_curated) + rng.sample(orbit, n_orbit)
    rng.shuffle(chosen)
    return chosen


def _chat_completion(client: httpx.Client, base_url: str, model: str, messages: list[dict], temp: float = 0.4) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temp,
        "max_tokens": 700,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, timeout=120.0)
    if resp.status_code == 400:
        payload.pop("chat_template_kwargs", None)
        resp = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload, timeout=120.0)
    resp.raise_for_status()
    text = resp.json()["choices"][0]["message"]["content"].strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[-1].strip()
    return text


def _make_grounded_qa(client: httpx.Client, base_url: str, model: str, chunk: dict) -> dict | None:
    prompt = (
        "Given the astronomy passage below, write ONE realistic beginner astronomy question and a clear, "
        "beginner-friendly answer grounded ONLY in the passage. Cite the source title or URL at the end.\n"
        f"Title: {chunk.get('title') or chunk.get('source')}\nURL: {chunk.get('url')}\nPassage:\n{chunk['text']}\n\n"
        'Return JSON: {"question": "...", "answer": "..."}'
    )
    raw = _chat_completion(client, base_url, model, [{"role": "user", "content": prompt}])
    try:
        qa = json.loads(raw[raw.find("{") : raw.rfind("}") + 1])
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    if not qa.get("question") or not qa.get("answer"):
        return None
    ctx = f"[Source: {chunk.get('title') or chunk['source']} | {chunk.get('url')}]\n{chunk['text']}"
    return {
        "kind": "grounded_qa",
        "chunk_id": chunk.get("chunk_id") or chunk["id"],
        "source": chunk["source"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {qa['question']}"},
            {"role": "assistant", "content": qa["answer"]},
        ],
    }


def _make_abstention(client: httpx.Client, base_url: str, model: str, q_chunk: dict, wrong_chunk: dict) -> dict | None:
    q_prompt = (
        f"Write ONE short factual beginner question whose answer is inside this passage:\n{q_chunk['text']}\n"
        "Output ONLY the question text."
    )
    question = _chat_completion(client, base_url, model, [{"role": "user", "content": q_prompt}], temp=0.5)
    ctx = f"[Source: {wrong_chunk.get('title') or wrong_chunk['source']}]\n{wrong_chunk['text']}"
    return {
        "kind": "abstention",
        "chunk_id": wrong_chunk.get("chunk_id") or wrong_chunk["id"],
        "source": wrong_chunk["source"],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{ctx}\n\nQuestion: {question}"},
            {
                "role": "assistant",
                "content": (
                    "I'm not sure based on the reference context provided here—it doesn't contain information "
                    "to answer that question reliably."
                ),
            },
        ],
    }


def _make_tool_trace(client: httpx.Client, base_url: str, model: str, rng: random.Random) -> dict:
    choice = rng.choice(["sky_now", "scope_calc", "catalog", "identify"])
    if choice == "sky_now":
        city, lat, lon = rng.choice(LOCATIONS)
        dt, day_label = rng.choice([
            ("2026-12-09T20:00:00Z", "tonight (2026-12-09)"),
            ("2026-12-10T21:00:00Z", "tomorrow (2026-12-10)"),
            ("2026-12-15T22:30:00Z", "next Tuesday (2026-12-15)"),
            ("2027-01-10T19:00:00Z", "on 2027-01-10"),
        ])
        args = {"lat": lat, "lon": lon, "datetime": dt}
        user_q = f"What planets and bright stars can I see from {city} (lat {lat}, lon {lon}) {day_label} at {dt[11:16]} UTC?"
    elif choice == "scope_calc":
        ap = rng.choice([70, 114, 150, 200, 254])
        fl = rng.choice([500, 750, 1000, 1200])
        ep = rng.choice([10, 15, 25, 32])
        args = {"aperture_mm": ap, "focal_length_mm": fl, "eyepiece_mm": ep}
        user_q = f"I have a {ap}mm aperture, {fl}mm focal length telescope with a {ep}mm eyepiece. What magnification and field of view do I get?"
    elif choice == "catalog":
        obj = rng.choice(OBJECTS)
        args = {"name": obj}
        user_q = f"Look up catalog details and coordinates for {obj} for me."
    else:
        city, lat, lon = rng.choice(LOCATIONS)
        alt = round(rng.uniform(15, 75), 1)
        az = round(rng.uniform(10, 350), 1)
        args = {"alt_deg": alt, "az_deg": az, "lat": lat, "lon": lon, "datetime": "2026-12-09T20:00:00Z"}
        user_q = f"I'm pointing my phone at altitude {alt} deg, azimuth {az} deg from {city} ({lat}, {lon}). What am I looking at?"

    tool_out = execute_tool(choice, args)
    xml_call = format_xml_tool_call(choice, args)
    verbal_prompt = (
        "Summarize this astronomy tool JSON output clearly for a beginner, citing only exact numbers/objects present:\n"
        + json.dumps(tool_out, ensure_ascii=False)
    )
    final_ans = _chat_completion(client, base_url, model, [{"role": "user", "content": verbal_prompt}], temp=0.2)
    return {
        "kind": "tool_call",
        "chunk_id": f"tool:{choice}",
        "source": "tools",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_q},
            {"role": "assistant", "content": xml_call},
            {"role": "tool", "name": choice, "content": json.dumps(tool_out, ensure_ascii=False)},
            {"role": "assistant", "content": final_ans},
        ],
    }


_TL = threading.local()


def _thread_client() -> httpx.Client:
    c = getattr(_TL, "client", None)
    if c is None:
        c = httpx.Client()
        _TL.client = c
    return c


def generate_dataset(
    *,
    chunks_path: Path = RAG_DIR / "chunks.jsonl",
    out_path: Path = SFT_DIR / "sft_raw.jsonl",
    teacher_url: str = "http://127.0.0.1:8000/v1",
    teacher_model: str = "Qwen/Qwen3.5-9B",
    total_examples: int = 6000,
    idk_ratio: float = 0.05,
    workers: int = 8,
    seed: int = 42,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src_path = chunks_path if chunks_path.exists() else CORPUS_CLEAN_PATH
    clamped_idk = max(0.0, min(0.30, idk_ratio))
    n_tools = int(total_examples * 0.20)
    n_idk = int(total_examples * clamped_idk)
    n_multi = int(total_examples * 0.10)
    n_qa = max(0, total_examples - n_tools - n_idk - n_multi)

    seeds = _weighted_seed_pool(src_path, n_qa + n_idk * 2 + n_multi, seed=seed)
    tasks: list[tuple[str, int, object]] = []
    for i, ch in enumerate(seeds[:n_qa]):
        tasks.append(("qa", i, ch))
    for i in range(n_tools):
        tasks.append(("tool", i, None))
    for i in range(n_idk):
        q_ch = seeds[n_qa + i]
        w_ch = seeds[(n_qa + n_idk + i) % len(seeds)]
        if q_ch.get("topic_bucket") != w_ch.get("topic_bucket"):
            tasks.append(("idk", i, (q_ch, w_ch)))
    for i in range(n_multi):
        ch = seeds[(n_qa + 2 * n_idk + i) % len(seeds)]
        tasks.append(("multi", i, ch))

    def _run_task(task: tuple[str, int, object]) -> dict | None:
        kind, idx, payload = task
        client = _thread_client()
        local_rng = random.Random(seed + idx * 97 + hash(kind) % 1000)
        try:
            if kind == "qa":
                return _make_grounded_qa(client, teacher_url, teacher_model, payload)
            if kind == "tool":
                return _make_tool_trace(client, teacher_url, teacher_model, local_rng)
            if kind == "idk":
                q_ch, w_ch = payload
                return _make_abstention(client, teacher_url, teacher_model, q_ch, w_ch)
            qa = _make_grounded_qa(client, teacher_url, teacher_model, payload)
            tt = _make_tool_trace(client, teacher_url, teacher_model, local_rng)
            if qa and tt:
                return {
                    "kind": "multi_turn",
                    "chunk_id": payload.get("chunk_id") or payload["id"],
                    "source": payload["source"],
                    "messages": qa["messages"] + tt["messages"][1:],
                }
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            log.warning("Skipping %s #%d after error: %s", kind, idx, exc)
        return None

    written = 0
    with open(out_path, "w", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futures = [ex.submit(_run_task, t) for t in tasks]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Generating SFT conversations"):
            rec = fut.result()
            if rec:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1

    log.info("Wrote %d raw SFT conversations -> %s", written, out_path)
    return out_path


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chunks", type=Path, default=RAG_DIR / "chunks.jsonl")
    ap.add_argument("--out", type=Path, default=SFT_DIR / "sft_raw.jsonl")
    ap.add_argument("--teacher-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--teacher-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--total", type=int, default=6000)
    ap.add_argument("--idk-ratio", type=float, default=0.05, help="fraction of abstention examples (v1 used 0.10; lowered for v2)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    generate_dataset(
        chunks_path=args.chunks,
        out_path=args.out,
        teacher_url=args.teacher_url,
        teacher_model=args.teacher_model,
        total_examples=args.total,
        idk_ratio=args.idk_ratio,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
