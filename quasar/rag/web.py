"""Optional live web search via Tavily REST API with source confidence tiering."""
from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any, Literal
from urllib.parse import urlparse

import httpx

from ..config import (
    RAG_K,
    TAVILY_API_KEY,
    TAVILY_API_URL,
    TAVILY_MAX_RESULTS,
    TAVILY_TIMEOUT_S,
)

log = logging.getLogger("rag.web")

_ASTRO_CONTEXT_RE = re.compile(
    r"\b(astronomy|astrophysics|nasa|esa|jwst|telescope|spacecraft|skywatching|observatory)\b",
    re.IGNORECASE,
)

_ASTROLOGY_OR_UGC_RE = re.compile(
    r"\b(horoscope|zodiac|astrolog(?:y|er|ical)|tarot|psychic|seer)\b",
    re.IGNORECASE,
)

_ABSTENTION_RE = re.compile(
    r"(?:"
    r"i(?:'m|\s+am)\s+not\s+sure"
    r"|i\s+do\s+not\s+know|i\s+don't\s+know"
    r"|doesn't\s+cover\s+that|does\s+not\s+cover\s+that"
    r"|doesn't\s+have\s+(?:reliable\s+)?information|does\s+not\s+have\s+(?:reliable\s+)?information"
    r"|don't\s+have\s+(?:enough|reliable)\s+information"
    r"|can't\s+answer\s+(?:it\s+)?reliably|cannot\s+answer\s+(?:it\s+)?reliably"
    r"|couldn't\s+put\s+an\s+answer\s+together"
    r")",
    re.IGNORECASE,
)

HIGH_CONFIDENCE_DOMAINS: tuple[str, ...] = (
    "nasa.gov",
    "esa.int",
    "eso.org",
    "iau.org",
    "space.com",
    "earthsky.org",
    "skyandtelescope.org",
    "astronomy.com",
    "timeanddate.com",
    "in-the-sky.org",
    "planetary.org",
    "hubblesite.org",
    "webbtelescope.org",
    "adlerplanetarium.org",
    "rmg.co.uk",
    "britannica.com",
    "wikipedia.org",
    "arxiv.org",
    "sciencedaily.com",
    "phys.org",
    "universetoday.com",
    "skyatnightmagazine.com",
)

LOW_CONFIDENCE_DOMAINS: tuple[str, ...] = (
    "facebook.com",
    "fb.com",
    "instagram.com",
    "tiktok.com",
    "x.com",
    "twitter.com",
    "reddit.com",
    "pinterest.com",
    "youtube.com",
    "youtu.be",
    "quora.com",
    "threads.net",
    "medium.com",
    "substack.com",
    "astrology.com",
    "horoscope.com",
    "cafeastrology.com",
    "astrostyle.com",
    "sachitheseer.com",
)

_CONFIDENCE_RANK = {"high": 0, "medium": 1, "low": 2}


def is_abstention(text: str) -> bool:
    """Return True when the model's reply states it cannot answer reliably."""
    return bool(text and _ABSTENTION_RE.search(text))


def build_web_query(user_query: str, target_day: date | None = None) -> str:
    """Disambiguate astronomy queries and append an explicit calendar date for relative-day questions."""
    parts = [(user_query or "").strip()]
    if not parts[0]:
        return ""
    if not _ASTRO_CONTEXT_RE.search(parts[0]):
        parts.append("astronomy")
    if target_day is not None and str(target_day.year) not in parts[0]:
        parts.append(target_day.strftime("%B %d, %Y"))
    return " ".join(parts)


def _extract_domain(url: str) -> str:
    if not url:
        return ""
    host = urlparse(url).netloc.lower()
    return host.removeprefix("www.")


def _domain_matches(domain: str, suffixes: tuple[str, ...]) -> bool:
    return any(domain == s or domain.endswith(f".{s}") for s in suffixes)


def classify_confidence(domain: str, title: str, score: float) -> Literal["high", "medium", "low"]:
    """Classify a web search source into high, medium, or low confidence."""
    d = (domain or "").lower()
    if _domain_matches(d, LOW_CONFIDENCE_DOMAINS) or _ASTROLOGY_OR_UGC_RE.search(f"{d} {title}") or score < 0.40:
        return "low"
    if _domain_matches(d, HIGH_CONFIDENCE_DOMAINS) or d.endswith((".gov", ".edu")) or score >= 0.80:
        return "high"
    return "medium"


class TavilyClient:
    """Async Tavily search client returning chunks normalized and ranked by confidence."""

    def __init__(
        self,
        api_key: str = TAVILY_API_KEY,
        api_url: str = TAVILY_API_URL,
        timeout_s: float = TAVILY_TIMEOUT_S,
    ):
        self.api_key = (api_key or "").strip()
        self.api_url = api_url
        self.timeout_s = timeout_s

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    async def search(self, query: str, *, max_results: int = TAVILY_MAX_RESULTS) -> list[dict[str, Any]]:
        """Query Tavily asynchronously; returns [] when unconfigured, empty, or on network error."""
        q = (query or "").strip()
        if not self.is_configured or not q or max_results <= 0:
            return []

        payload = {
            "api_key": self.api_key,
            "query": q,
            "search_depth": "basic",
            "max_results": max(int(max_results), 5),
            "include_answer": "basic",
            "include_raw_content": False,
        }
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(self.api_url, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("Tavily search failed (%s: %s): continuing offline", type(exc).__name__, exc)
            return []

        raw_results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(raw_results, list):
            raw_results = []

        out: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        for idx, item in enumerate(raw_results):
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            if url and url in seen_urls:
                continue
            text = " ".join(str(item.get("content") or "").split())[:1200]
            if not text:
                continue
            if url:
                seen_urls.add(url)
            domain = _extract_domain(url)
            title = str(item.get("title") or "").strip() or domain or "Web result"
            try:
                score = round(float(item.get("score") if item.get("score") is not None else 0.8), 4)
            except (TypeError, ValueError):
                score = 0.8
            confidence = classify_confidence(domain, title, score)
            out.append({
                "chunk_id": f"tavily:{idx}",
                "source": "web",
                "domain": domain,
                "title": title,
                "url": url,
                "text": text,
                "score": score,
                "confidence": confidence,
                "retrieval": "tavily",
            })

        out.sort(key=lambda r: (_CONFIDENCE_RANK[r["confidence"]], -r["score"]))
        out = out[: int(max_results)]

        answer = " ".join(str(data.get("answer") or "").split())[:900] if isinstance(data, dict) else ""
        if answer:
            if out:
                out[0]["text"] = f"{answer} ({out[0]['text']})"[:1400]
            else:
                out.append({
                    "chunk_id": "tavily:summary",
                    "source": "web",
                    "domain": "tavily",
                    "title": "Live Web Summary",
                    "url": "",
                    "text": answer,
                    "score": 0.9,
                    "confidence": "medium",
                    "retrieval": "tavily",
                })
        return out


def merge_web_and_rag(
    web_sources: list[dict[str, Any]],
    rag_sources: list[dict[str, Any]],
    *,
    k: int = RAG_K,
) -> list[dict[str, Any]]:
    """Combine live Tavily results with local RAG passages up to `k` total without duplicates."""
    if not web_sources:
        return list(rag_sources[:k])
    if not rag_sources:
        return list(web_sources[:k])

    merged: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(item: dict[str, Any]) -> None:
        key = (item.get("url") or "").strip() or str(item.get("chunk_id") or item.get("title") or len(merged))
        if key in seen or len(merged) >= k:
            return
        seen.add(key)
        merged.append(item)

    web_cap = min(2, k - 1) if k > 1 else 1
    for item in web_sources[:web_cap]:
        _add(item)
    for item in rag_sources:
        _add(item)
    for item in web_sources[web_cap:]:
        _add(item)
    return merged
