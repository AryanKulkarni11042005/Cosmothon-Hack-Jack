"""Deterministic day resolution for sky questions (DECISIONS D39).

sft_v1 only taught "tonight at <hour>" (same date as the Current local time line) and "right now", so the model copies
today's date even when the user says "tomorrow". Dates are computation, so the app fixes them here instead of trusting
the model: it reads the day the user asked about from their message and corrects only the date part of sky_now's
`datetime` (keeping the model's hour and offset), and says so in the trace.

    resolve_day(text, today)  -> (date, phrase) or None
    fix_sky_datetime(args, user_msg, now) -> (new_args, note or None)
"""
from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
NUMBER_WORDS = {"a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
_MON = r"(jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
DEFAULT_EVENING = time(21, 0)   # "tomorrow" with no time given: look at the evening sky


def _month(name: str) -> int:
    return MONTHS.index(name[:3]) + 1


def _future(d_month: int, d_day: int, today: date) -> date | None:
    """That month/day this year, or next year if it already passed (more than a day ago)."""
    for year in (today.year, today.year + 1):
        try:
            d = date(year, d_month, d_day)
        except ValueError:
            return None
        if d >= today - timedelta(days=1):
            return d
    return None


def resolve_day(text: str, today: date) -> tuple[date, str] | None:
    """The day a message asks about, or None if it names no day. Most specific expression wins."""
    t = text.lower()
    m = re.search(r"\b(20\d\d)-(\d\d)-(\d\d)\b", t)
    if m:
        try:
            return date(int(m[1]), int(m[2]), int(m[3])), m[0]
        except ValueError:
            pass
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON}", t) or None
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
    """Correct the date of a sky_now call to the day the user asked about. Returns (args, trace note or None)."""
    found = resolve_day(user_msg, now.date())
    if found is None:
        return args, None
    day, phrase = found
    new = dict(args)
    sent = args.get("datetime")
    if sent:
        try:
            dt = datetime.fromisoformat(sent)
        except ValueError:
            return args, f"date check: model sent an unreadable datetime {sent!r}; left as is"
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=now.tzinfo)
        target = day
        if phrase == "tonight" and dt.hour < 6:   # "tonight at 1 am" is after midnight, i.e. the next calendar day
            target = day + timedelta(days=1)
        if dt.date() == target:
            return args, f"date check: you said {phrase!r} → {target.isoformat()}; model's date is right"
        fixed = datetime.combine(target, dt.timetz())
        new["datetime"] = fixed.isoformat(timespec="seconds")
        return new, (f"date corrected: you said {phrase!r} → {target.isoformat()}; model sent {sent} → "
                     f"{new['datetime']}")
    if day == now.date():
        return args, None   # no datetime = now, which is today: nothing to fix
    fixed = datetime.combine(day, DEFAULT_EVENING, tzinfo=now.tzinfo)
    new["datetime"] = fixed.isoformat(timespec="seconds")
    return new, (f"date corrected: you said {phrase!r} → {day.isoformat()} but the model sent no time; "
                 f"using {new['datetime']} (21:00)")
