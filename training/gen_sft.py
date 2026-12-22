"""Generate sft_v1 (CONTRACTS.md v1.1): the real SFT set for both models, written by an open-licensed teacher.

Run on the GCP L4 VM from the repo root, in its OWN venv (vLLM brings its own torch; keep it apart from .venv-train):

    uv venv --python 3.12 .venv-gen && source .venv-gen/bin/activate
    uv pip install vllm skyfield huggingface_hub
    read -s HF_TOKEN && export HF_TOKEN
    python training/gen_sft.py --n 60              # quick test (~5 min): read the samples it prints
    python training/gen_sft.py --n 6500 --push     # the real run (~30-60 min on an L4)

What it builds (Plan.md step 3 mix), every record in the exact sft_v1 format and checked before writing:
  grounded_qa  ~55%  teacher writes a beginner question + answer from 1 of 3 passages, citing it as [n]
  multi_turn   ~10%  teacher writes a 2-turn conversation from the passages; plus template "ask for location" chats
  idk          ~10%  teacher writes a question about a passage that is NOT in the context; templated "I'm not sure"
  tool_call    ~20%  real tool outputs (scope_calc formulas, OpenNGC/HYG catalog rows, Skyfield sky_now/identify);
                     scope_calc/catalog answers by the teacher with a numbers-must-come-from-the-tool check,
                     sky_now/identify answers from the deterministic templates in make_smoke_data.py
  general_chat ~5%   real smol-smoltalk rows from release v1
Passages come from release v1 corpus_clean.jsonl: beginner/intermediate first, ORBIT capped at 50% of seed docs,
astrophotography / observing / telescopes oversampled (EDA findings). Every record passes validate_record and the
eval-fingerprint decontamination check, or it is dropped and counted. Nothing is truncated.

Teacher: Qwen/Qwen3.5-9B (Apache-2.0, outputs may be used for training) with FP8 weights so it fits the L4 with room
for batching. Fallback: --teacher Qwen/Qwen3.5-4B --quantization none.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "astro-data" / "data"
OUT_DIR = DATA / "sft" / "v1"
DATA_REPO = "AryanKulkarni1104/quasar-astro-data"
SFT_REPO = "AryanKulkarni1104/quasar-sft"
SEED = 42

# release v1 files this script needs -> local paths make_smoke_data.py expects
RELEASE_FILES = {
    "v1/data/corpus_clean.jsonl": DATA / "processed" / "corpus_clean.jsonl",
    "v1/data/general_chat.jsonl": DATA / "processed" / "general_chat.jsonl",
    "v1/data/bright_stars.csv": DATA / "processed" / "bright_stars.csv",
    "v1/data/deep_sky.csv": DATA / "processed" / "deep_sky.csv",
    "v1/eval_fingerprints.json": DATA / "sft" / "eval_fingerprints.json",
}

MIX = {"grounded_qa": 0.55, "multi_turn_teacher": 0.07, "ask_location": 0.03, "idk": 0.10,
       "scope_calc": 0.06, "catalog": 0.05, "sky_now": 0.06, "identify": 0.02, "two_calls": 0.01,
       "general_chat": 0.05}
OVERGEN = 1.25           # teacher prompts per wanted example (parse/check failures are dropped)
VAL_FRACTION = 0.05

# Extra places: India-heavy (our users) plus a world spread; real coordinates + IANA time zones
PLACES_EXTRA = [("Mumbai", 19.08, 72.88, "Asia/Kolkata"), ("Delhi", 28.61, 77.21, "Asia/Kolkata"),
                ("Chennai", 13.08, 80.27, "Asia/Kolkata"), ("Kolkata", 22.57, 88.36, "Asia/Kolkata"),
                ("Hyderabad", 17.39, 78.49, "Asia/Kolkata"), ("Jaipur", 26.91, 75.79, "Asia/Kolkata"),
                ("Leh", 34.15, 77.58, "Asia/Kolkata"), ("Ahmedabad", 23.02, 72.57, "Asia/Kolkata"),
                ("Singapore", 1.35, 103.82, "Asia/Singapore"), ("Dubai", 25.20, 55.27, "Asia/Dubai"),
                ("Berlin", 52.52, 13.40, "Europe/Berlin"), ("Cape Town", -33.92, 18.42, "Africa/Johannesburg"),
                ("Los Angeles", 34.05, -118.24, "America/Los_Angeles"), ("Toronto", 43.65, -79.38, "America/Toronto")]


# ----------------------------------------------------------------------------- setup
def fetch_release(token: str) -> None:
    for remote, local in RELEASE_FILES.items():
        if local.exists() and local.stat().st_size > 0:
            continue
        from huggingface_hub import hf_hub_download
        local.parent.mkdir(parents=True, exist_ok=True)
        p = hf_hub_download(DATA_REPO, remote, repo_type="dataset", token=token)
        shutil.copyfile(p, local)
        print(f"fetched {remote} -> {local} ({local.stat().st_size / 1e6:.1f} MB)")


def load_seed_docs(rng: random.Random, n_needed: int, passage_chars: int, passage_fn) -> list[dict]:
    """Seed docs for passages. Beginner/intermediate only; ORBIT <= 50%; key observing topics oversampled."""
    boost = {"astrophotography": 4.0, "observing_sky": 3.0, "telescopes_equipment": 3.0}
    by_src = defaultdict(list)
    with open(RELEASE_FILES["v1/data/corpus_clean.jsonl"], encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("reading_level") == "research" or r.get("n_tokens", 0) < 150:
                continue
            title = re.sub(r"\s+", " ", (r.get("title") or "").replace("NASA Science | ", "")).strip()
            if title.lower().startswith("list of"):
                continue
            by_src["orbit" if r["source"] == "orbit" else "other"].append(
                {"id": r["id"], "source": r["source"], "title": title or "web", "bucket": r.get("topic_bucket"),
                 "level": r.get("reading_level"), "text": r["text"]})

    def weighted_pick(pool, k):
        if k >= len(pool):
            return list(pool)
        # weighted sampling without replacement (Efraimidis-Spirakis keys: u ** (1 / weight), keep the largest)
        keyed = [(rng.random() ** (1.0 / (boost.get(d["bucket"], 1.0) * (1.3 if d["level"] == "beginner" else 1.0))), i)
                 for i, d in enumerate(pool)]
        keyed.sort(reverse=True)
        return [pool[i] for _, i in keyed[:k]]

    want = int(n_needed * 1.2) + 50
    other = weighted_pick(by_src["other"], min(len(by_src["other"]), want - want // 2))
    orbit = weighted_pick(by_src["orbit"], min(len(by_src["orbit"]), want - len(other), len(other)))  # ORBIT <= 50%
    docs = other + orbit
    rng.shuffle(docs)
    for d in docs:
        d["text"] = passage_fn(d["text"], passage_chars)
    docs = [d for d in docs if len(d["text"]) >= 300]
    print(f"seed docs: {len(docs)} (non-ORBIT {sum(d['source'] != 'orbit' for d in docs)}, "
          f"ORBIT {sum(d['source'] == 'orbit' for d in docs)}); buckets {Counter(d['bucket'] for d in docs).most_common(6)}")
    return docs


# ----------------------------------------------------------------------------- teacher
class Teacher:
    def __init__(self, model: str, quantization: str | None, max_model_len: int):
        from vllm import LLM, SamplingParams
        kw = dict(model=model, max_model_len=max_model_len, gpu_memory_utilization=0.90, seed=SEED,
                  trust_remote_code=False)
        if quantization:
            kw["quantization"] = quantization
        self.llm = LLM(**kw)
        self.params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=900, seed=SEED)
        self.model = model

    def run(self, prompts: list[list[dict]]) -> list[str]:
        if not prompts:
            return []
        t0 = time.time()
        try:
            outs = self.llm.chat(prompts, self.params, chat_template_kwargs={"enable_thinking": False},
                                 use_tqdm=True)
        except TypeError:  # older vLLM without chat_template_kwargs
            outs = self.llm.chat(prompts, self.params, use_tqdm=True)
        texts = [o.outputs[0].text for o in outs]
        n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        dt = time.time() - t0
        print(f"teacher: {len(prompts)} prompts, {n_tok:,} output tokens in {dt / 60:.1f} min ({n_tok / max(dt, 1):.0f} tok/s)")
        return texts


def parse_json(text: str) -> dict | None:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


STYLE = ("Write for a curious beginner: plain words, short sentences, explain any technical term in a few words. "
         "No markdown headings. Do not mention 'the passage' or 'the context' in the answer.")


def grounded_prompt(ps, n):
    ctx = "\n".join(f"[{i}] ({s}: {t}) {x}" for i, (s, t, x) in enumerate(ps, 1))
    return [{"role": "system", "content": "You create training data for a beginner astronomy assistant. Reply with JSON only."},
            {"role": "user", "content": f"Passages:\n{ctx}\n\nWrite ONE question a beginner might ask that passage [{n}] "
             f"answers, and the answer. The answer must use only facts stated in passage [{n}], be 2-5 sentences, and "
             f"end the sentence that uses those facts with the citation [{n}]. Vary the question style (what/why/how/"
             f"can I/is it true that). {STYLE}\n"
             'Return exactly: {"question": "...", "answer": "..."}'}]


def multi_prompt(ps, n):
    ctx = "\n".join(f"[{i}] ({s}: {t}) {x}" for i, (s, t, x) in enumerate(ps, 1))
    return [{"role": "system", "content": "You create training data for a beginner astronomy assistant. Reply with JSON only."},
            {"role": "user", "content": f"Passages:\n{ctx}\n\nWrite a short 2-turn conversation. Turn 1: a beginner "
             f"question answered by passage [{n}]. Turn 2: a natural follow-up that refers back with 'it', 'that' or "
             f"'them' (e.g. why, how big, how far, can I see it) and is ALSO answered by passage [{n}]. Each answer "
             f"2-4 sentences, only facts from passage [{n}], cite [{n}]. {STYLE}\n"
             'Return exactly: {"q1": "...", "a1": "...", "q2": "...", "a2": "..."}'}]


def question_prompt(title, text):
    return [{"role": "system", "content": "You write questions. Reply with JSON only."},
            {"role": "user", "content": f"Text about '{title}':\n{text}\n\nWrite ONE short, specific question a "
             'beginner might ask that this text answers. Return exactly: {"question": "..."}'}]


def tool_answer_prompt(question, tool, out):
    return [{"role": "system", "content": "You write answers for a beginner astronomy assistant. Reply with JSON only."},
            {"role": "user", "content": f"A user asked: {question}\nThe {tool} tool returned:\n{json.dumps(out)}\n\n"
             "Answer the user in 2-4 sentences using ONLY numbers that appear in the tool result or the question "
             "(you may round them). Explain what the most useful numbers mean in practice. Do not invent any other "
             f"numbers or facts. {STYLE}\n" 'Return exactly: {"answer": "..."}'}]


# ----------------------------------------------------------------------------- checks
NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?")


# constants from the formulas themselves (CONTRACTS §5): 500 rule, 50° eyepiece field, Dawes 116, 7.7 + 5 log10
FORMULA_CONSTANTS = [500.0, 50.0, 116.0, 7.7, 5.0, 360.0, 100.0, 1000.0]


def numbers_ok(answer: str, *sources) -> bool:
    """Every number in the answer must match a number in the tool output / question (rounding allowed)."""
    allowed = list(FORMULA_CONSTANTS)
    for s in sources:
        allowed += [float(x.replace(",", "")) for x in NUM_RE.findall(json.dumps(s) if not isinstance(s, str) else s)]
    for tok in NUM_RE.findall(answer):
        v = float(tok.replace(",", ""))
        if abs(v) <= 10 and v == int(v):          # small counts / ordinal words like "2 times", "1 degree"
            continue
        if not any(abs(v - a) <= max(0.051, 0.051 * abs(a)) for a in allowed):
            return False
    return True


def citations_ok(answer: str, n: int, k: int) -> bool:
    cited = {int(c) for c in re.findall(r"\[(\d+)\]", answer)}
    return n in cited and cited <= set(range(1, k + 1)) and cited == {n}


UNSURE = ["I'm not sure. The information I have here doesn't cover that, so I can't answer it reliably.",
          "I don't know the answer to that from the sources I have. I'd rather not guess.",
          "I'm not certain. None of my sources mention that, so I can't give you a reliable answer.",
          "Sorry, I don't have reliable information about that right now, so I won't guess."]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=6500, help="target number of records (train + val)")
    ap.add_argument("--teacher", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--quantization", default="fp8", help="vLLM quantization for the teacher; 'none' to disable")
    ap.add_argument("--passage-chars", type=int, default=1900,
                    help="~4.4 chars/token: 1900 ≈ 430 tokens (fits max_seq_len 3072 at k=3). Use 1000 for 2048")
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--version", choices=["v1", "v2"], default="v1",
                    help="sft version: v1 reproduces the frozen mix; v2 lowers IDK to 5% and adds varied sky dates")
    ap.add_argument("--idk-ratio", type=float, default=None,
                    help="override IDK fraction (defaults: 0.10 for v1, 0.05 for v2)")
    ap.add_argument("--varied-sky-dates", action="store_true",
                    help="include tomorrow / day-after-tomorrow / weekday / explicit-date sky_now prompts (on by default in v2)")
    ap.add_argument("--push", action="store_true", help=f"upload <version>/train.jsonl + <version>/val.jsonl to {SFT_REPO}")
    args = ap.parse_args()
    quant = None if args.quantization.lower() == "none" else args.quantization
    varied_dates = args.varied_sky_dates or args.version == "v2"
    if args.idk_ratio is not None:
        idk_rate = max(0.0, min(0.30, args.idk_ratio))
    else:
        idk_rate = 0.05 if args.version == "v2" else MIX["idk"]
    global OUT_DIR
    OUT_DIR = DATA / "sft" / args.version
    if idk_rate != MIX["idk"]:
        delta = MIX["idk"] - idk_rate
        MIX["idk"] = idk_rate
        MIX["grounded_qa"] = round(MIX["grounded_qa"] + delta, 4)

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set: read -s HF_TOKEN && export HF_TOKEN")
    fetch_release(token)

    sys.path.insert(0, str(REPO / "training"))
    sys.path.insert(0, str(REPO / "astro-data"))
    import make_smoke_data as smk   # real tool implementations + templates shared with the smoke set
    from sft_checks import Decontaminator, load_tools_v1, system_message, validate_record

    rng = random.Random(SEED)
    smk.rng.seed(SEED)
    load_tools_v1(str(REPO / "contracts" / "tools_v1.json"))      # checksum check: the frozen tools_v1
    decon = Decontaminator(str(RELEASE_FILES["v1/eval_fingerprints.json"]))
    places = smk.PLACES + PLACES_EXTRA
    gen_name = f"{args.teacher}" + (f" ({quant})" if quant else "") + " via vLLM; gen_sft.py"

    want = {k: max(1, round(args.n * v)) for k, v in MIX.items()}
    n_passage_examples = want["grounded_qa"] + want["multi_turn_teacher"] + want["idk"]
    docs = load_seed_docs(rng, int(n_passage_examples * OVERGEN) * 3, args.passage_chars, smk.passage)
    sky = smk.Sky()

    def iso(dt):
        return dt.isoformat(timespec="seconds")

    def rand_time(tz, lo=7, hi=23):
        d = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        return datetime(d.year, d.month, d.day, rng.randint(lo, hi), rng.choice([0, 15, 30, 45]), tzinfo=ZoneInfo(tz))

    def sysmsg(passages=None, now=None, place=None, with_location=None):
        place = place or rng.choice(places)
        now = now or rand_time(place[3])
        if with_location is None:
            with_location = rng.random() < 0.5
        return system_message(iso(now), (place[0], place[1], place[2]) if with_location else None, passages)

    def call(tool_name, **a):   # not "name": catalog's own argument is called name
        return {"type": "function", "function": {"name": tool_name, "arguments": a}}

    def tmsg(name, out):
        return {"role": "tool", "name": name, "content": json.dumps(out, separators=(",", ":"))}

    recs, drops = [], Counter()

    def add(typ, messages, source=None, note=""):
        recs.append({"id": "", "type": typ, "messages": messages, "source": source,
                     "meta": {"generator": gen_name, "smoke": False, "decontam_pass": None, "note": note}})

    # --- passage-based prompts ------------------------------------------------------------------
    di = iter(docs)

    def take_ctx(k=3):
        ps_docs = [next(di) for _ in range(k)]
        n = rng.randint(1, k)
        return ps_docs, [(d["source"], d["title"], d["text"]) for d in ps_docs], n

    jobs = []   # (kind, prompt, payload)
    try:
        for _ in range(int(want["grounded_qa"] * OVERGEN)):
            ds, ps, n = take_ctx()
            jobs.append(("grounded_qa", grounded_prompt(ps, n), (ds, ps, n)))
        for _ in range(int(want["multi_turn_teacher"] * OVERGEN)):
            ds, ps, n = take_ctx()
            jobs.append(("multi_turn", multi_prompt(ps, n), (ds, ps, n)))
        for _ in range(int(want["idk"] * OVERGEN)):
            target = next(di)
            ctx = [next(di) for _ in range(3)]
            if any(target["title"] != "web" and target["title"].lower() in c["text"].lower() for c in ctx):
                drops["idk_target_in_context"] += 1
                continue
            jobs.append(("idk", question_prompt(target["title"], target["text"]), (target, ctx)))
    except StopIteration:
        print("NOTE: ran out of seed docs; generating fewer passage examples")

    # --- tool examples with real outputs ---------------------------------------------------------
    import csv
    with open(RELEASE_FILES["v1/data/deep_sky.csv"], encoding="utf-8") as f:
        deep = [r for r in csv.DictReader(f)]
    messier = [r["messier"] for r in deep if r["messier"]]
    with open(RELEASE_FILES["v1/data/bright_stars.csv"], encoding="utf-8") as f:
        named_stars = [r["name"] for r in csv.DictReader(f) if r["name"]]

    SCOPE_Q = ["I have a {ap} mm telescope with a {fl} mm focal length. What magnification do I get with a {ep} mm eyepiece?",
               "My scope is {ap} mm aperture, {fl} mm focal length. How wide is the view with a {ep} mm eyepiece?",
               "{ap} mm telescope, {fl} mm focal length, {ep} mm eyepiece: is that too much magnification?",
               "With a {ap} mm, {fl} mm focal length telescope and a {ep} mm eyepiece, what's the exit pupil?",
               "What's the faintest star I could see with a {ap} mm telescope ({fl} mm focal length)?",
               "I want to photograph the night sky with a {fl} mm lens on a camera with crop factor {crop}. How long can I expose before stars trail?"]
    for _ in range(int(want["scope_calc"] * OVERGEN)):
        ap_ = rng.choice([60, 70, 80, 90, 102, 114, 127, 130, 150, 200, 254])
        qi = rng.randrange(len(SCOPE_Q))
        if qi == 5:
            fl, crop, ep = rng.choice([14, 18, 20, 24, 35, 50, 85]), rng.choice([1.0, 1.5, 1.6]), None
            ap_ = round(fl / rng.choice([1.8, 2.8, 4.0]))
        else:
            fl, crop = int(ap_ * rng.choice([4, 5, 6, 7, 8, 10, 12])), None
            ep = None if qi == 4 else rng.choice([6, 9, 10, 12, 15, 20, 25, 32])
        q = SCOPE_Q[qi].format(ap=ap_, fl=fl, ep=ep, crop=crop)
        a = {"aperture_mm": ap_, "focal_length_mm": fl}
        if ep:
            a["eyepiece_mm"] = ep
        if crop:
            a["crop_factor"] = crop
        out = smk.scope_calc(ap_, fl, ep, crop or 1.0)
        jobs.append(("scope_calc", tool_answer_prompt(q, "scope_calc", out), (q, a, out)))

    CAT_Q = ["Tell me about {x}.", "What kind of object is {x}?", "How bright is {x}?", "What is {x}?",
             "Which constellation is {x} in?", "Can I see {x} without a telescope?"]
    for _ in range(int(want["catalog"] * OVERGEN)):
        name = rng.choice(messier) if rng.random() < 0.7 else rng.choice(named_stars)
        out = smk.catalog_lookup(name)
        if not out["found"]:
            drops["catalog_not_found"] += 1
            continue
        q = rng.choice(CAT_Q).format(x=name)
        jobs.append(("catalog", tool_answer_prompt(q, "catalog", out), (q, name, out)))

    # --- run the teacher once over all prompts -----------------------------------------------------
    teacher = Teacher(args.teacher, quant, args.max_model_len)
    texts = teacher.run([j[1] for j in jobs])

    for (kind, _, payload), text in zip(jobs, texts):
        obj = parse_json(text)
        if obj is None:
            drops[f"{kind}_bad_json"] += 1
            continue
        if kind == "grounded_qa":
            ds, ps, n = payload
            q, a = str(obj.get("question", "")).strip(), str(obj.get("answer", "")).strip()
            if not q or not a or not citations_ok(a, n, len(ps)):
                drops["grounded_citation"] += 1
                continue
            add("grounded_qa", [sysmsg(ps), {"role": "user", "content": q}, {"role": "assistant", "content": a}],
                {"doc_ids": [d["id"] for d in ds], "chunk_ids": None})
        elif kind == "multi_turn":
            ds, ps, n = payload
            parts = [str(obj.get(k, "")).strip() for k in ("q1", "a1", "q2", "a2")]
            if not all(parts) or not citations_ok(parts[1], n, 3) or not citations_ok(parts[3], n, 3):
                drops["multi_citation"] += 1
                continue
            add("multi_turn", [sysmsg(ps), {"role": "user", "content": parts[0]}, {"role": "assistant", "content": parts[1]},
                               {"role": "user", "content": parts[2]}, {"role": "assistant", "content": parts[3]}],
                {"doc_ids": [d["id"] for d in ds], "chunk_ids": None})
        elif kind == "idk":
            target, ctx = payload
            q = str(obj.get("question", "")).strip()
            if not q:
                drops["idk_empty"] += 1
                continue
            add("idk", [sysmsg([(c["source"], c["title"], c["text"]) for c in ctx]), {"role": "user", "content": q},
                        {"role": "assistant", "content": rng.choice(UNSURE)}],
                {"doc_ids": [c["id"] for c in ctx], "chunk_ids": None}, note=f"question from {target['id']}, not in context")
        elif kind in ("scope_calc", "catalog"):
            q, a_or_name, out = payload
            ans = str(obj.get("answer", "")).strip()
            if not ans or not numbers_ok(ans, out, q):
                drops[f"{kind}_numbers"] += 1
                continue
            args_ = a_or_name if kind == "scope_calc" else {"name": a_or_name}
            add("tool_call", [sysmsg(), {"role": "user", "content": q},
                              {"role": "assistant", "content": "", "tool_calls": [call(kind, **args_)]},
                              tmsg(kind, out), {"role": "assistant", "content": ans}])

    # --- deterministic sky examples (templates; positions computed with Skyfield) ---------------
    def hour_words(h):
        return f"{h - 12} pm" if h > 12 else ("midnight" if h == 0 else f"{h} am")

    def night(place):
        d = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        return datetime(d.year, d.month, d.day, rng.choice([19, 20, 21, 22, 23]), rng.choice([0, 15, 30, 45]),
                        tzinfo=ZoneInfo(place[3]))

    SKY_Q_LINE = ["What planets can I see tonight at {h}?", "What's visible in the sky tonight at {h}?",
                  "Which planets will be up at {h} tonight?"]
    SKY_Q_CITY = ["I'm in {c}. What planets can I see tonight at {h}?", "What can I see from {c} tonight at {h}?"]
    SKY_Q_REL = {
        "tomorrow": (1, "What planets can I see tomorrow at {h}?", "at {h} tomorrow"),
        "day_after": (2, "What's visible the day after tomorrow at {h}?", "at {h} the day after tomorrow"),
        "weekday": (None, "Which planets will be up {wd_phrase} at {h}?", "at {h} {wd_phrase}"),
        "explicit": (None, "What planets can I see on {date_label} at {h}?", "at {h} on {date_label}"),
    }
    for i in range(want["sky_now"]):
        place = rng.choice(places)
        mode = rng.choice(["line", "line", "city", "now"])
        hour = rng.choice([19, 20, 21, 22, 23])
        tz = ZoneInfo(place[3])
        d = date(2026, 1, 1) + timedelta(days=rng.randrange(365))
        now = datetime(d.year, d.month, d.day, rng.randint(16, hour - 1), rng.choice([0, 10, 25, 40, 55]), tzinfo=tz)
        when = datetime(d.year, d.month, d.day, hour, 0, tzinfo=tz)
        if varied_dates and mode != "now" and rng.random() < 0.30:
            rel_kind = rng.choice(list(SKY_Q_REL))
            if rel_kind in ("tomorrow", "day_after"):
                offset, q_tpl, p_tpl = SKY_Q_REL[rel_kind]
                target_d = d + timedelta(days=offset)
                q = q_tpl.format(h=hour_words(hour))
                phrase = p_tpl.format(h=hour_words(hour))
            elif rel_kind == "weekday":
                offset = rng.randint(2, 6)
                target_d = d + timedelta(days=offset)
                wd_phrase = f"on {target_d.strftime('%A')}"
                q = SKY_Q_REL["weekday"][1].format(h=hour_words(hour), wd_phrase=wd_phrase)
                phrase = SKY_Q_REL["weekday"][2].format(h=hour_words(hour), wd_phrase=wd_phrase)
            else:
                offset = rng.randint(3, 45)
                target_d = d + timedelta(days=offset)
                date_label = target_d.strftime("%Y-%m-%d")
                q = SKY_Q_REL["explicit"][1].format(h=hour_words(hour), date_label=date_label)
                phrase = SKY_Q_REL["explicit"][2].format(h=hour_words(hour), date_label=date_label)
            when = datetime(target_d.year, target_d.month, target_d.day, hour, 0, tzinfo=tz)
            line = True
            a = dict(lat=place[1], lon=place[2], datetime=iso(when))
            mode = f"varied_{rel_kind}"
        elif mode == "now":
            now = when = night(place)
            q, a, phrase, line = "What's up in the sky right now?", dict(lat=place[1], lon=place[2]), "right now", True
        else:
            line = mode == "line"
            q = rng.choice(SKY_Q_LINE if line else SKY_Q_CITY).format(h=hour_words(hour), c=place[0])
            a, phrase = dict(lat=place[1], lon=place[2], datetime=iso(when)), f"at {hour_words(hour)} tonight"
        out = sky.sky_now(place[1], place[2], when)
        add("tool_call", [sysmsg(now=now, place=place, with_location=line), {"role": "user", "content": q},
                          {"role": "assistant", "content": "", "tool_calls": [call("sky_now", **a)]},
                          tmsg("sky_now", out), {"role": "assistant", "content": smk.sky_answer(out, place[0], phrase)}],
            note=f"sky_now ({mode})")

    ASK = ["I need your location to work that out. Which city are you in, or what are your latitude and longitude?",
           "To check that I need to know where you are. Which city are you in (or your coordinates)?",
           "Happy to check! Where are you? A city name or your latitude and longitude works."]
    SKY_ASK_Q = ["Which planets can I see right now?", "What's in the sky tonight?", "Can I see any planets now?",
                 "What bright objects are up right now?"]
    for j in range(want["ask_location"]):
        place = rng.choice(places)
        now = night(place)
        q, ask = rng.choice(SKY_ASK_Q), rng.choice(ASK)
        if j % 3 == 0:   # ask only (the conversation ends with the question)
            add("idk", [sysmsg(now=now, place=place, with_location=False),
                        {"role": "user", "content": q}, {"role": "assistant", "content": ask}],
                note="no location known: ask, don't guess")
            continue
        coords = j % 3 == 1
        reply = (f"I'm at {abs(place[1])}° {'N' if place[1] >= 0 else 'S'}, {abs(place[2])}° {'E' if place[2] >= 0 else 'W'}."
                 if coords else f"{place[0]}.")
        out = sky.sky_now(place[1], place[2], now)
        add("multi_turn", [sysmsg(now=now, place=place, with_location=False), {"role": "user", "content": q},
                           {"role": "assistant", "content": ask}, {"role": "user", "content": reply},
                           {"role": "assistant", "content": "", "tool_calls": [call("sky_now", lat=place[1], lon=place[2])]},
                           tmsg("sky_now", out),
                           {"role": "assistant", "content": smk.sky_answer(out, "your area" if coords else place[0], "right now")}],
            note="no location known: ask, then call")

    for _ in range(want["identify"]):
        place = rng.choice(places)
        for _try in range(100):
            now = night(place)
            s = sky.sky_now(place[1], place[2], now)
            tgt = min((p for p in s["planets"] if p["alt_deg"] > 10 and p["mag"] is not None and p["mag"] < 2),
                      key=lambda p: p["mag"], default=None)
            if tgt:
                break
        else:
            drops["identify_no_target"] += 1
            continue
        alt = round(tgt["alt_deg"] + rng.uniform(-3, 3), 1)
        az = round((tgt["az_deg"] + rng.uniform(-3, 3)) % 360, 1)
        out = sky.identify(alt, az, place[1], place[2], now)
        if not out["matches"]:
            drops["identify_empty"] += 1
            continue
        best = out["matches"][0]
        add("tool_call", [sysmsg(now=now, place=place, with_location=True),
                          {"role": "user", "content": f"What's that bright dot I'm pointing at? My phone says altitude {alt}°, azimuth {az}°."},
                          {"role": "assistant", "content": "", "tool_calls": [call("identify", alt_deg=alt, az_deg=az, lat=place[1], lon=place[2])]},
                          tmsg("identify", out),
                          {"role": "assistant", "content": f"That's most likely **{best['name']}**, about {best['separation_deg']}° from where you're pointing. "
                                                           f"It's {smk.height_words(best['alt_deg'])} in the {smk.dir_words(sky._dir(best['az_deg']))}."}])

    for _ in range(want["two_calls"]):
        place = rng.choice(places)
        name = rng.choice(["M42", "M45", "M31", "M44", "M13", "M8", "M7", "M6"])
        o1 = smk.catalog_lookup(name)
        if not o1["found"]:
            continue
        for _try in range(200):
            when = night(place)
            alt, az = sky.altaz_radec(o1["ra_deg"], o1["dec_deg"], place[1], place[2], when)
            if alt > 15:
                break
        else:
            drops["two_calls_never_up"] += 1
            continue
        now = when.replace(hour=max(16, when.hour - 2))
        o2 = sky.sky_now(place[1], place[2], when)
        nm = o1["common_names"][0] if o1["common_names"] else o1["name"]
        add("tool_call", [sysmsg(now=now, place=place, with_location=True),
                          {"role": "user", "content": f"Is {name} up tonight at {hour_words(when.hour)}, and what is it?"},
                          {"role": "assistant", "content": "", "tool_calls": [call("catalog", name=name),
                                                                               call("sky_now", lat=place[1], lon=place[2], datetime=iso(when))]},
                          tmsg("catalog", o1), tmsg("sky_now", o2),
                          {"role": "assistant", "content": f"{name} is {nm}, in the constellation {o1['constellation']} (magnitude {o1['mag']}). "
                                                           f"At {hour_words(when.hour)} tonight it's {smk.height_words(alt)} in the {smk.dir_words(sky._dir(az))}, "
                                                           f"about {round(alt)}° above the horizon, and the sky is {'dark' if o2['is_dark'] else 'not fully dark yet'}."}],
            note="two tool calls in one turn")

    # --- general chat (real smol-smoltalk rows) ---------------------------------------------------
    with open(RELEASE_FILES["v1/data/general_chat.jsonl"], encoding="utf-8") as f:
        chats = [json.loads(l) for l in f]
    rng.shuffle(chats)
    for c in chats:
        if sum(r["type"] == "general_chat" for r in recs) >= want["general_chat"]:
            break
        u = next((m["content"] for m in c["messages"] if m["role"] == "user"), None)
        a = next((m["content"] for m in c["messages"] if m["role"] == "assistant"), None)
        if u and a and len(u) + len(a) < 4000:
            add("general_chat", [sysmsg(), {"role": "user", "content": u}, {"role": "assistant", "content": a}],
                note=f"smol-smoltalk {c.get('id', '')}")

    # --- checks: decontamination + contract; ids; split ---------------------------------------
    clean = []
    for r in recs:
        hits = decon.record_hits(r)
        r["meta"]["decontam_pass"] = hits == 0
        if hits:
            drops["decontam"] += 1
            continue
        r["id"] = f"sft-{args.version}-{len(clean) + 1:06d}"
        v = validate_record(r, smoke=False)
        if v:
            drops["contract"] += 1
            if drops["contract"] <= 5:
                print("contract violation:", r["id"], v[:3])
            continue
        clean.append(r)

    by_type = defaultdict(list)
    for r in clean:
        by_type[r["type"]].append(r)
    train, val = [], []
    for typ, rs in by_type.items():
        rng.shuffle(rs)
        k = max(1, round(len(rs) * VAL_FRACTION)) if len(rs) > 10 else 0
        val += rs[:k]
        train += rs[k:]
    rng.shuffle(train)
    rng.shuffle(val)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(OUT_DIR / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {"teacher": gen_name, "target_n": args.n, "written": len(clean), "train": len(train), "val": len(val),
              "by_type": {t: len(v) for t, v in by_type.items()},
              "by_note": dict(Counter(r["meta"]["note"].split(" (")[0] for r in clean if r["meta"]["note"]).most_common(12)),
              "drops": dict(drops), "passage_chars": args.passage_chars,
              "with_location_line": sum("\nUser location: " in r["messages"][0]["content"] for r in clean),
              "seed_sources": dict(Counter(s.split("-")[0] for r in clean if r["source"] for s in r["source"]["doc_ids"]))}
    with open(OUT_DIR / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))

    # 3 samples per teacher-written type, for a human look
    for typ in ("grounded_qa", "multi_turn", "tool_call", "idk"):
        for r in [x for x in clean if x["type"] == typ][:2]:
            print(f"\n======== {r['id']} {typ} ========")
            for m in r["messages"][1:]:
                body = m.get("content") or json.dumps(m.get("tool_calls"))
                print(f"[{m['role']}] {body[:500]}")

    if args.push:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        api.create_repo(SFT_REPO, repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(SFT_REPO, repo_type="dataset").private:
            sys.exit(f"{SFT_REPO} is public; refusing to push")
        existing = [f for f in api.list_repo_files(SFT_REPO, repo_type="dataset") if f.startswith(f"{args.version}/")]
        if existing:
            sys.exit(f"{SFT_REPO}/{args.version} already exists ({len(existing)} files); versions are never overwritten. "
                     "Delete it on the Hub on purpose, or change the version.")
        for name in ("train.jsonl", "val.jsonl", "report.json"):
            api.upload_file(path_or_fileobj=str(OUT_DIR / name), path_in_repo=f"{args.version}/{name}", repo_id=SFT_REPO,
                            repo_type="dataset", commit_message=f"sft_{args.version}: {name}")
        print(f"pushed to https://huggingface.co/datasets/{SFT_REPO}/tree/main/{args.version}")


if __name__ == "__main__":
    main()