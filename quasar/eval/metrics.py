"""Scoring metrics: MCQ/TF accuracy, tool-call accuracy, and claim-splitting hallucination/grounding checks."""
from __future__ import annotations

import re

from ..tools import TOOLS, parse_xml_tool_calls

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WORD_RE = re.compile(r"[a-zA-Z0-9]{3,}")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "you", "your",
    "can", "will", "about", "into", "their", "they", "them", "have", "has", "had", "not", "but",
    "also", "more", "than", "very", "such", "when", "where", "which", "what", "there", "these",
}
_FILLER_PREFIX = (
    "sure", "here is", "here's", "hello", "hi ", "i'm not sure", "i am not sure", "i don't know",
    "based on", "let me check", "happy stargazing",
)


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_CITE_RE = re.compile(r"\[\d+\]")
_OL_PREFIX_RE = re.compile(r"^\d+\.\s+")
_UNIT_VAL_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(mm|cm|m|km|arcsec|arcmin|deg(?:rees?)?|°)\b",
    re.IGNORECASE,
)
_NEG_RE = re.compile(
    r"\b(?:is\s+not|isn't|are\s+not|aren't|does\s+not|doesn't|do\s+not|don't|"
    r"cannot|can't|never|has\s+no|have\s+no|without)\b",
    re.IGNORECASE,
)


def _strip_think(text: str) -> str:
    cleaned = _THINK_RE.sub("", text or "")
    # Handle truncated/prefixed output where only a closing </think> tag appears
    if "</think>" in cleaned and "<think>" not in cleaned:
        cleaned = cleaned.split("</think>", 1)[1]
    return cleaned.strip()


def _expand_unit_nums(text: str) -> set[str]:
    """Return canonical numeric strings including common metric/angle unit conversions."""
    out: set[str] = {_canon_num(n) for n in _NUMBER_RE.findall(text)}
    for raw_val, raw_unit in _UNIT_VAL_RE.findall(text):
        try:
            val = float(raw_val)
        except ValueError:
            continue
        unit = raw_unit.lower()
        if unit == "mm":
            out.update({_canon_num(f"{val / 10:.6g}"), _canon_num(f"{val / 1000:.6g}")})
        elif unit == "cm":
            out.update({_canon_num(f"{val * 10:.6g}"), _canon_num(f"{val / 100:.6g}")})
        elif unit == "m":
            out.update({_canon_num(f"{val * 1000:.6g}"), _canon_num(f"{val * 100:.6g}"), _canon_num(f"{val / 1000:.6g}")})
        elif unit == "km":
            out.add(_canon_num(f"{val * 1000:.6g}"))
        elif unit == "arcsec":
            out.update({_canon_num(f"{val / 60:.6g}"), _canon_num(f"{val / 3600:.6g}")})
        elif unit == "arcmin":
            out.update({_canon_num(f"{val * 60:.6g}"), _canon_num(f"{val / 60:.6g}")})
        elif unit.startswith("deg") or unit == "°":
            out.update({_canon_num(f"{val * 60:.6g}"), _canon_num(f"{val * 3600:.6g}")})
    return out


def _canon_num(s: str) -> str:
    try:
        v = float(s)
        return str(int(v)) if v.is_integer() else f"{v:g}"
    except ValueError:
        return s


def extract_choice_letters(text: str, valid_keys: set[str]) -> str | None:
    """Extract single/multi MCQ letters (e.g. 'B' or 'AC') from model output."""
    t = _strip_think(text)
    t_plain = t.replace("**", "").strip()
    m = re.search(
        r"(?i)(?:answers?|choices?|options?)\s*(?:are|is|:)?\s*\(?([A-E](?:\s*(?:,|and|&)\s*[A-E]|\s*[A-E])*)\)?",
        t_plain,
    )
    if m:
        letters = "".join(sorted({c.upper() for c in m.group(1) if c.upper() in valid_keys}))
        if letters:
            return letters
    first_line = t_plain.splitlines()[0].strip() if t_plain else ""
    m2 = re.match(r"^\(?([A-E])\)?(?:[.):\s]|$)", first_line, re.IGNORECASE)
    if m2 and m2.group(1).upper() in valid_keys:
        return m2.group(1).upper()
    return None


def extract_bool(text: str) -> bool | None:
    t = _strip_think(text).lower()
    if re.search(r"\b(true|yes|correct)\b", t[:60]):
        return True
    if re.search(r"\b(false|no|incorrect)\b", t[:60]):
        return False
    return None


def split_claims(answer: str) -> list[str]:
    """Split an assistant answer into factual sentences/claims, dropping tool XML and conversational filler."""
    cleaned = re.sub(r"<tool_call>.*?</tool_call>", " ", _strip_think(answer), flags=re.DOTALL)
    claims: list[str] = []
    for seg in _SENT_SPLIT.split(cleaned):
        s = _OL_PREFIX_RE.sub("", seg.strip(" -*\t\r\n"))
        if len(s.split()) < 4:
            continue
        low = s.lower()
        if any(low.startswith(p) for p in _FILLER_PREFIX) and len(s.split()) < 10:
            continue
        claims.append(s)
    return claims


def verify_claims_against_evidence(answer: str, evidence_texts: list[str]) -> list[dict]:
    """Verify each factual claim in `answer` against retrieved chunks and tool outputs (`verified` vs `caution`)."""
    claims = split_claims(answer)
    ev_joined = " ".join(evidence_texts).lower()
    ev_words = set(_WORD_RE.findall(ev_joined)) - _STOPWORDS
    ev_nums = _expand_unit_nums(ev_joined)
    ev_sents = [
        (s_words, bool(_NEG_RE.search(sent)))
        for txt in evidence_texts
        for sent in _SENT_SPLIT.split(txt or "")
        if (s_words := (set(_WORD_RE.findall(sent.lower())) - _STOPWORDS))
    ]

    results: list[dict] = []
    for c in claims:
        c_no_cite = _CITE_RE.sub("", c).lower()
        c_words = set(_WORD_RE.findall(c_no_cite)) - _STOPWORDS
        c_nums = {_canon_num(n) for n in _NUMBER_RE.findall(c_no_cite)}
        c_neg = bool(_NEG_RE.search(c_no_cite))

        nums_ok = all(n in ev_nums for n in c_nums) if c_nums else True
        overlap = len(c_words & ev_words) / max(len(c_words), 1)
        neg_conflict = False
        if c_words and ev_sents:
            best_overlap, best_neg = max(
                ((len(c_words & sw) / len(c_words), s_neg) for sw, s_neg in ev_sents),
                key=lambda pair: pair[0],
            )
            if best_overlap >= 0.45 and c_neg != best_neg:
                neg_conflict = True
        grounded = bool(
            ev_joined.strip()
            and nums_ok
            and not neg_conflict
            and (overlap >= 0.35 or (bool(c_nums) and overlap >= 0.2))
        )
        results.append({
            "text": c,
            "grounded": grounded,
            "badge": "verified" if grounded else "caution",
            "overlap": round(overlap, 2),
        })
    return results


def hallucination_rate(answer: str, evidence_texts: list[str]) -> float:
    """Fraction of factual claims in `answer` not backed by `evidence_texts`."""
    checked = verify_claims_against_evidence(answer, evidence_texts)
    if not checked:
        return 0.0
    ungrounded = sum(1 for c in checked if not c["grounded"])
    return round(ungrounded / len(checked), 4)


def score_tool_call(raw_output: str, expected_tool: str, expected_args: dict) -> tuple[bool, bool]:
    """Return (tool_name_ok, args_ok) for an XML or structured tool invocation."""
    calls = parse_xml_tool_calls(raw_output)
    if not calls:
        return False, False
    c = calls[0]
    if c["name"] != expected_tool or c["name"] not in TOOLS:
        return False, False
    args = c.get("arguments") or {}
    for k, v in expected_args.items():
        if k not in args:
            return True, False
        if isinstance(v, (int, float)):
            try:
                if abs(float(args[k]) - float(v)) > 0.5:
                    return True, False
            except (TypeError, ValueError):
                return True, False
        elif str(args[k]).strip().lower() != str(v).strip().lower():
            return True, False
    return True, True
