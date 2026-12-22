"""Tests for app/dates.py (no model needed):  python app/test_dates.py"""
from __future__ import annotations

import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dates import fix_sky_datetime, resolve_day  # noqa: E402

IST = timezone(timedelta(hours=5, minutes=30))
NOW = datetime(2026, 12, 10, 20, 15, tzinfo=IST)   # a Thursday
TODAY = NOW.date()

CASES = [
    ("Which planets can I see tonight at 9 pm?", date(2026, 12, 10)),
    ("Which planets can I see tomorrow at 9 pm?", date(2026, 12, 11)),
    ("what can i see tmrw", date(2026, 12, 11)),
    ("and the day after tomorrow?", date(2026, 12, 12)),
    ("What will be up in 3 days?", date(2026, 12, 13)),
    ("What can I see on Saturday?", date(2026, 12, 12)),
    ("What about this Thursday?", date(2026, 12, 10)),
    ("What about next Thursday?", date(2026, 12, 17)),
    ("Planets on 25 December?", date(2026, 12, 25)),
    ("Planets on Dec 25th at 8 pm?", date(2026, 12, 25)),
    ("What about Jan 3?", date(2027, 1, 3)),       # already passed this year -> next year
    ("On 2026-12-31 at 11 pm?", date(2026, 12, 31)),
    ("What's up right now?", date(2026, 12, 10)),
    ("What is a nebula?", None),
]


def main() -> None:
    fails = 0
    for text, want in CASES:
        got = resolve_day(text, TODAY)
        ok = (got is None and want is None) or (got is not None and got[0] == want)
        fails += not ok
        print(f"{'ok ' if ok else 'FAIL'} {text!r:48} -> {got}")
    sent = {"lat": 19.08, "lon": 72.88, "datetime": "2026-12-10T21:00:00+05:30"}
    checks = [
        ("Which planets can I see tomorrow at 9 pm?", sent, "2026-12-11T21:00:00+05:30"),   # the reported bug
        ("Which planets can I see tonight at 9 pm?", sent, "2026-12-10T21:00:00+05:30"),    # already right
        ("tonight at 1 am?", {**sent, "datetime": "2026-12-10T01:00:00+05:30"}, "2026-12-11T01:00:00+05:30"),
        ("what can I see tomorrow?", {"lat": 19.08, "lon": 72.88}, "2026-12-11T21:00:00+05:30"),  # no time given
        ("what's up right now?", {"lat": 19.08, "lon": 72.88}, None),                       # now: untouched
    ]
    for msg, args, want in checks:
        new, note = fix_sky_datetime(args, msg, NOW)
        ok = new.get("datetime") == want
        fails += not ok
        print(f"{'ok ' if ok else 'FAIL'} fix {msg!r:44} -> {new.get('datetime')} | {note}")
    print(f"\n{'ALL PASSED' if not fails else f'{fails} FAILED'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
