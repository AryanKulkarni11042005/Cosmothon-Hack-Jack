"""Re-export shim delegating to quasar.backend.dates so date logic stays in one place (DECISIONS D39)."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from quasar.backend.dates import (  # noqa: E402,F401
    DEFAULT_EVENING,
    MONTHS,
    NUMBER_WORDS,
    WEEKDAYS,
    fix_sky_datetime,
    is_sky_now_query,
    resolve_day,
    target_sky_datetime,
)

__all__ = [
    "DEFAULT_EVENING",
    "MONTHS",
    "NUMBER_WORDS",
    "WEEKDAYS",
    "fix_sky_datetime",
    "is_sky_now_query",
    "resolve_day",
    "target_sky_datetime",
]
