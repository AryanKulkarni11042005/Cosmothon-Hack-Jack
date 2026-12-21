"""Decide whether retrieved passages should be sent to the model at all.

Without a gate the backend always sent the top passages, however poor the match. For "Hi" that means four papers
about HI (neutral hydrogen), and the model then treats hydrogen as the topic (and even fires tools) instead of
greeting back. Two checks:

1. Small talk (greetings, thanks, "who are you", ...) skips retrieval entirely.
2. Relevance gate: passages are only sent when the best one has a dense cosine >= RAG_MIN_SCORE.

RAG_MIN_SCORE = 0.70 was measured on the 140k-chunk index (bge-small): the team's 50 recall questions plus 4 tool
questions score 0.710-0.907 for their best passage; 18 small-talk/off-topic messages score 0.583-0.706 ("Hi" is the
top one at 0.706, which is why check 1 exists).
"""
from __future__ import annotations

import re

from ..config import RAG_BM25_MIN_SCORE, RAG_MIN_SCORE

_SMALL_TALK_RE = re.compile(
    r"^(?:(?:ok(?:ay)?|cool|nice|great|awesome)\s+)?"
    r"(?:"
    r"h+i+|h+e+l+o+|hey+|hiya|yo|sup|howdy|greetings|namaste|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"thanks?|thank\s+you|thx|ty|cheers|"
    r"bye|goodbye|see\s+you|good\s*bye|"
    r"ok(?:ay)?|cool|nice|great|awesome|got\s+it|"
    r"how\s+are\s+you|how's\s+it\s+going|what'?s\s+up|"
    r"who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|what\s+is\s+your\s+name|what's\s+your\s+name"
    r")"
    r"(?:\s+(?:there|quasar|bot|again|so\s+much|a\s+lot|very\s+much))?"
    r"(?:\s+(?:how\s+are\s+you|how's\s+it\s+going|what'?s\s+up))?$",
    re.IGNORECASE,
)


def is_small_talk(text: str) -> bool:
    """True for short greetings / thanks / identity questions or punctuation-only inputs needing no passages."""
    t = re.sub(r"[^\w\s']", " ", (text or "").strip().lower())
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return True
    return len(t.split()) <= 7 and bool(_SMALL_TALK_RE.match(t))


def relevant_passages(
    sources: list[dict],
    min_score: float = RAG_MIN_SCORE,
    bm25_min_score: float = RAG_BM25_MIN_SCORE,
) -> list[dict]:
    """Keep passages if the best dense cosine >= min_score OR the best BM25 score >= bm25_min_score.

    Hybrid exact-match queries (e.g. 'NGC 7000', 'HD 209458 b') can score strongly in BM25 while sitting
    below the dense cosine cutoff; the BM25 cutoff prevents weak lexical noise from slipping through.
    """
    if not sources:
        return []
    best_dense = max(float(s.get("score") or 0.0) for s in sources)
    best_bm25 = max(float(s.get("bm25_score") or 0.0) for s in sources)
    return sources if (best_dense >= min_score or best_bm25 >= bm25_min_score) else []
