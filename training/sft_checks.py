"""Contract checks for SFT records (CONTRACTS.md v1.1). Pure Python: no torch, no repo imports.

Used by `training/make_smoke_data.py` and inlined into `notebooks/train_quasar.ipynb` by
`training/build_train_notebook.py`, so the notebook runs on Kaggle without this repo.

- load_tools_v1(path)        -> tools list, after verifying the canonical-JSON checksum (CONTRACTS.md §4)
- system_message(now, ...)   -> the system message (prompt v1 + time line + optional location + context), §3
- parse_system_message(text) -> its parts, or ValueError if the shape is wrong
- validate_record(rec)       -> list of contract violations (empty = OK)
- Decontaminator(fp_json)    -> .hits(text): eval-fingerprint hits, same rule as astro-data/src/clean/run_clean.py
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict

TOOLS_V1_SHA256 = "013f112c12324d612fe605551082010ed4fc9c0920cd09c28f62287b24381468"
TOOL_NAMES = ("sky_now", "scope_calc", "catalog", "identify")
TYPES = ("grounded_qa", "tool_call", "multi_turn", "idk", "general_chat")
SYSTEM_PROMPT_V1 = (
    "You are Quasar, a friendly astronomy assistant for beginners. Explain things simply and accurately. Use the "
    "context passages when they are relevant and cite them like [1]. Use a tool for anything that must be calculated "
    "(sky positions, telescope maths, object lookups). If you are not sure, say so.")
# CONTRACTS.md v1.1 §3: the time line is always present; the location line only when the app knows it.
TIME_RE = re.compile(r"^Current local time: (\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?[+-]\d{2}:\d{2})$")
LOC_RE = re.compile(r"^User location: ([^,\n]+), (-?\d{1,2}(?:\.\d+)?), (-?\d{1,3}(?:\.\d+)?)$")


def system_message(now_iso: str, location: tuple[str, float, float] | None = None,
                   passages: list[tuple[str, str, str]] | None = None) -> dict:
    """Build the system message. now_iso: ISO 8601 local time with UTC offset; location: (city, lat, lon);
    passages: [(source, title, text), ...] for the RAG context block."""
    lines = [SYSTEM_PROMPT_V1, "", f"Current local time: {now_iso}"]
    if location:
        city, lat, lon = location
        lines.append(f"User location: {city}, {lat}, {lon}")
    if passages:
        lines += ["", "# Context"] + [f"[{i}] ({src}: {title}) {txt}" for i, (src, title, txt) in enumerate(passages, 1)]
    content = "\n".join(lines)
    parse_system_message(content)  # never build a message the checker would reject
    return {"role": "system", "content": content}


def parse_system_message(text: str) -> dict:
    """Split a system message into {now, location, context}; ValueError if it breaks CONTRACTS.md §3."""
    if not text.startswith(SYSTEM_PROMPT_V1 + "\n\n"):
        raise ValueError("system message must start with SYSTEM_PROMPT_V1 followed by a blank line")
    head, _, context = text[len(SYSTEM_PROMPT_V1) + 2:].partition("\n\n")
    head_lines = head.split("\n")
    m = TIME_RE.match(head_lines[0])
    if not m:
        raise ValueError(f"line after the prompt must be 'Current local time: <ISO datetime with offset>', got {head_lines[0]!r}")
    location = None
    if len(head_lines) > 1:
        lm = LOC_RE.match(head_lines[1])
        if not lm or len(head_lines) > 2:
            raise ValueError(f"only an optional 'User location: <city>, <lat>, <lon>' line may follow the time, got {head_lines[1:]!r}")
        location = (lm.group(1), float(lm.group(2)), float(lm.group(3)))
    if context and not context.startswith("# Context\n[1] ("):
        raise ValueError("anything after the header must be the '# Context' block")
    return {"now": m.group(1), "location": location, "context": context or None}


def tools_checksum(tools: list) -> str:
    return hashlib.sha256(json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
                          .encode("utf-8")).hexdigest()


def load_tools_v1(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        tools = json.load(f)
    got = tools_checksum(tools)
    if got != TOOLS_V1_SHA256:
        raise ValueError(f"{path} is not tools_v1: checksum {got} != {TOOLS_V1_SHA256}")
    return tools


def validate_record(rec: dict, *, smoke: bool) -> list[str]:
    """Contract violations for one SFT record; empty list means it conforms."""
    err = []
    rid = rec.get("id", "")
    prefix = "smoke-" if smoke else "sft-v1-"
    if not rid.startswith(prefix):
        err.append(f"id {rid!r} must start with {prefix!r}")
    if rec.get("type") not in TYPES:
        err.append(f"type {rec.get('type')!r} not in {TYPES}")
    meta = rec.get("meta") or {}
    if bool(meta.get("smoke")) != smoke:
        err.append(f"meta.smoke must be {smoke}")
    if meta.get("decontam_pass") is not True:
        err.append("meta.decontam_pass must be true")
    msgs = rec.get("messages") or []
    if not msgs or msgs[0].get("role") != "system":
        err.append("first message must be the system message")
    else:
        try:
            parse_system_message(msgs[0].get("content", ""))
        except ValueError as e:
            err.append(f"system message: {e}")
    if not any(m.get("role") == "user" for m in msgs):
        err.append("no user message")
    if msgs and msgs[-1].get("role") != "assistant":
        err.append("last message must be an assistant answer")
    pending: list[str] = []
    for i, m in enumerate(msgs):
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            err.append(f"msg {i}: bad role {role!r}")
        if role == "system" and i:
            err.append(f"msg {i}: system message not first")
        if role == "assistant":
            if "<think>" in (m.get("content") or ""):
                err.append(f"msg {i}: thinking text in assistant content")
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                if fn.get("name") not in TOOL_NAMES:
                    err.append(f"msg {i}: unknown tool {fn.get('name')!r}")
                if not isinstance(fn.get("arguments"), dict):
                    err.append(f"msg {i}: tool-call arguments must be a JSON object, got {type(fn.get('arguments')).__name__}")
                pending.append(fn.get("name"))
        if role == "tool":
            if not pending:
                err.append(f"msg {i}: tool message without a preceding tool call")
            elif m.get("name") != pending.pop(0):
                err.append(f"msg {i}: tool result name does not match the call order")
            try:
                json.loads(m.get("content", ""))
            except (TypeError, json.JSONDecodeError) as e:
                err.append(f"msg {i}: tool content is not JSON ({e})")
    if pending:
        err.append(f"tool calls without results: {pending}")
    return err


# ----------------------------------------------------------------------------- decontamination
# Copy of astro-data/src/common/ngrams.normalize; make_smoke_data.py asserts the two agree.
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = _PUNCT.sub(" ", t)
    return _WS.sub(" ", t).strip()


def _h(s: str) -> str:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).hexdigest()


class Decontaminator:
    """Same rule as the corpus cleaning step (DECISIONS D21/D26): any normalised 13-gram that matches the eval
    fingerprints, or any exact 8-12-word eval phrase, is a hit."""

    def __init__(self, fingerprints_path: str):
        with open(fingerprints_path, encoding="utf-8") as f:
            fp = json.load(f)
        self.n = fp["n"]
        self.h13 = set(fp["hashes"])
        self.k = fp.get("short_min_words", 8)
        pre = defaultdict(list)
        for length, pairs in fp.get("short_hashes", {}).items():
            for p, h in pairs:
                pre[p].append((int(length), h))
        self.pre = dict(pre)

    def hits(self, text: str) -> int:
        words = normalize(text).split()
        n_hits = sum(_h(" ".join(words[i:i + self.n])) in self.h13 for i in range(len(words) - self.n + 1))
        for i in range(len(words) - self.k + 1):
            for length, full in self.pre.get(_h(" ".join(words[i:i + self.k])), ()):
                if i + length <= len(words) and _h(" ".join(words[i:i + length])) == full:
                    n_hits += 1
        return n_hits

    def record_hits(self, rec: dict) -> int:
        """Hits over every message's text and every tool-call argument value (the whole example is checked)."""
        parts = []
        for m in rec["messages"]:
            parts.append(m.get("content") or "")
            for tc in m.get("tool_calls") or []:
                parts.extend(str(v) for v in tc["function"]["arguments"].values())
        return sum(self.hits(p) for p in parts)
