"""Rule-based drops of low-value pages, applied as the first cleaning step (DECISIONS D27).

Rules work on url + title only, so every drop is explainable from the record itself:
  wikipedia  title starts with "List of minor planets"   (number-range tables; the largest near-dup clusters)
  nasa       event / community admin pages: a URL path with /community/, /meetings/ or /events/ or with
             seminar|webinar|workshop|meeting|kickoff|splinter|colloquium|town hall|symposium in it, or a title
             containing one of those words (or conference / agenda)
"""
from __future__ import annotations

import re

WIKI_LIST = re.compile(r"(?i)^list of minor planets")
NASA_URL = re.compile(r"(?i)/(community|meetings?|events?)/|seminar|webinar|workshop|meeting|kick-?off|splinter|"
                      r"colloquium|town-?hall|symposium")
NASA_TITLE = re.compile(r"(?i)\b(seminars?|webinars?|workshops?|meetings?|kick-?off|splinter|colloqui(?:um|a)|"
                        r"town-?hall|conferences?|agenda|symposium)\b")


def drop_reason(source: str, url: str | None, title: str | None) -> str | None:
    """Return why the doc is dropped, or None to keep it."""
    title = title or ""
    if source == "wikipedia" and WIKI_LIST.match(title):
        return "wikipedia minor-planet list page"
    if source == "nasa":
        path = (url or "").split("science.nasa.gov", 1)[-1]
        if NASA_URL.search(path) or NASA_TITLE.search(title.replace("NASA Science | ", "")):
            return "nasa event/community page"
    return None
