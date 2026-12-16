"""Deterministic day resolution for sky_now queries (ported from app/dates.py, DECISIONS D39)."""
from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
NUMBER_WORDS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
DEFAULT_EVENING = time(21, 0)


def _month(name: str) -> int:
    return MONTHS.index(name[:3]) + 1


def _future(d_month: int, d_day: int, today: date) -> date | None:
    for year in (today.year, today.year + 1):
        try:
            d = date(year, d_month, d_day)
        except ValueError:
            return None
        if d >= today - timedelta(days=1):
            return d
    return None


def resolve_day(text: str, today: date) -> tuple[date, str] | None:
    """Resolve the target calendar day from natural language, or return None."""
    t = (text or "").lower()
    m = re.search(r"\b(20\d\d)-(\d\d)-(\d\d)\b", t)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3])), m[0]
        except ValueError:
            pass
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}", t)
    if m:
        d = _future(_month(m[2]), int(m[1]), today)
        if d:
            return d, m[0].strip()
    m = re.search(rf"\b{_MON}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", t)
    if m:
        d = _future(_month(m[1]), int(m[2]), today)
        if d:
            return d, m[0].strip()
    if re.search(r"\bday after tomorrow\b", t):
        return today + timedelta(days=2), "day after tomorrow"
    m = re.search(r"\b(tomorrow|tomorow|tommorow|tmrw|tmr)\b", t)
    if m:
        return today + timedelta(days=1), m[1]
    m = re.search(r"\bin (\d+|a|one|two|three|four|five|six|seven) days?\b", t)
    if m:
        n = int(m[1]) if m[1].isdigit() else NUMBER_WORDS[m[1]]
        return today + timedelta(days=n), m[0]
    m = re.search(r"\b(next |this |on )?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", t)
    if m:
        ahead = (WEEKDAYS.index(m[2]) - today.weekday()) % 7
        if ahead == 0 and (m[1] or "").strip() == "next":
            ahead = 7
        return today + timedelta(days=ahead), m[0].strip()
    m = re.search(r"\b(tonight|today|this evening|this morning|now|right now)\b", t)
    if m:
        return today, m[1]
    return None


def fix_sky_datetime(args: dict, user_msg: str, now: datetime) -> tuple[dict, str | None]:
    """Correct the date part of a sky_now call to match the day named in user_msg."""
    found = resolve_day(user_msg, now.date())
    if found is None:
        return args, None
    day, phrase = found
    new = dict(args)
    sent = args.get("datetime")
    if sent:
        try:
            dt = datetime.fromisoformat(str(sent).strip())
        except ValueError:
            return args, f"date check: unreadable datetime {sent!r}; left unchanged"
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=now.tzinfo)
        target = day + timedelta(days=1) if phrase == "tonight" and dt.hour < 6 else day
        if dt.date() == target:
            return args, None
        fixed = datetime.combine(target, dt.timetz())
        new["datetime"] = fixed.isoformat(timespec="seconds")
        return new, f"date corrected ({phrase!r}): {sent} -> {new['datetime']}"
    if day == now.date():
        return args, None
    fixed = datetime.combine(day, DEFAULT_EVENING, tzinfo=now.tzinfo)
    new["datetime"] = fixed.isoformat(timespec="seconds")
    return new, f"date added ({phrase!r}): {new['datetime']}"


_SKY_OBSERVE_RE = re.compile(
    r"\b(sky|star|stars|planet|planets|moon|visible|see|spot|watch|look|"
    r"overhead|horizon|constellation|night|evening|tonight|sunrise|sunset|twilight)\b",
    re.IGNORECASE,
)
_SKY_RELATIVE_DAY_RE = re.compile(
    r"\b(tonight|today|this evening|this morning|now|right now|tomorrow|tomorow|tommorow|"
    r"tmrw|tmr|day after tomorrow|in \d+ days?|in (?:a|one|two|three|four|five|six|seven) days?|"
    r"(?:next |this )?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|20\d\d-\d\d-\d\d)\b",
    re.IGNORECASE,
)
_PAST_EVENT_RE = re.compile(r"\b(was|were|did|happened|last year|202[0-5])\b", re.IGNORECASE)
_NON_SKYFIELD_RE = re.compile(
    r"\b(alignment|conjunction|meteor(?:\s+shower)?|shower|supermoon|blood\s+moon|solstice|equinox|"
    r"occultation|opposition|transit|aurora|kp\s*index|solar\s+storm|geomagnetic|solar\s+flare|"
    r"launch(?:ed|ing)?|news|latest|article|mission|comet|eclipse)\b",
    re.IGNORECASE,
)


def is_sky_now_query(user_msg: str, today: date) -> bool:
    """True when user_msg asks about observable sky state on a specific/relative day (e.g. tomorrow's alignment)."""
    msg = (user_msg or "").strip()
    if not msg or _NON_SKYFIELD_RE.search(msg):
        return False
    if not _SKY_OBSERVE_RE.search(msg):
        return False
    if resolve_day(msg, today) is None:
        return False
    return not (_PAST_EVENT_RE.search(msg) and not _SKY_RELATIVE_DAY_RE.search(msg))


def target_sky_datetime(user_msg: str, now: datetime) -> str:
    """Resolve an ISO-8601 local timestamp for a sky_now query (e.g. tomorrow -> 21:00 local)."""
    found = resolve_day(user_msg, now.date())
    if found is None:
        return now.isoformat(timespec="seconds")
    day, phrase = found
    if day == now.date():
        if phrase in ("tonight", "this evening") and now.hour < 18:
            return datetime.combine(day, DEFAULT_EVENING, tzinfo=now.tzinfo).isoformat(timespec="seconds")
        return now.isoformat(timespec="seconds")
    return datetime.combine(day, DEFAULT_EVENING, tzinfo=now.tzinfo).isoformat(timespec="seconds")


