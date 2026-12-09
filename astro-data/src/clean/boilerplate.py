"""Text normalisation + boilerplate-line stripping (deterministic; used by run_clean in both passes)."""
from __future__ import annotations

import re
import unicodedata

# Whole-line patterns (case-insensitive) that are navigation / sharing / cookie / ad remnants.
_LINE_PATTERNS = [
    r"share this( page| article| story)?:?.*",
    r".*\b(twitter|facebook|linkedin|pinterest|reddit|whatsapp)\b.*\b(twitter|facebook|linkedin|pinterest|reddit|whatsapp|email)\b.*",
    r"(advertisement|sponsored( content)?|ad)",
    r"(click|tap) here.*",
    r".*(subscribe|sign up).{0,40}(newsletter|updates|mailing list).*",
    r"(related|recommended|popular|trending) (articles|posts|stories|content|links):?",
    r"(read more|continue reading|see more|learn more)( »|\.\.\.|:)?",
    r"skip to (main )?(content|navigation)",
    r".*\bcookies?\b.{0,60}\b(policy|settings|consent|accept)\b.*",
    r"(all rights reserved\.?|print this page|email this( page)?|back to top|top of page)",
    r"(tweet|share|like|follow us|follow)",
    r"(https?://|www\.)\S+",
    r"page \d+ of \d+",
]
_LINE_RE = re.compile(r"^\s*(?:" + "|".join(_LINE_PATTERNS) + r")\s*$", re.IGNORECASE)
_SPACES = re.compile(r"[ \t  -​　]+")
_MANY_NL = re.compile(r"\n{3,}")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> tuple[str, int]:
    """NFKC, control chars removed, whitespace collapsed (paragraph breaks kept), boilerplate lines dropped.
    Returns (clean_text, n_boilerplate_lines_removed)."""
    t = unicodedata.normalize("NFKC", text).replace("\r\n", "\n").replace("\r", "\n")
    t = _CTRL.sub("", t)
    lines, removed = [], 0
    for line in t.split("\n"):
        line = _SPACES.sub(" ", line).strip()
        if line and len(line) <= 120 and _LINE_RE.match(line):
            removed += 1
            continue
        lines.append(line)
    t = _MANY_NL.sub("\n\n", "\n".join(lines)).strip()
    return t, removed
