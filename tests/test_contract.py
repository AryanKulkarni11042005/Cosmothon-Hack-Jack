"""The backend must send exactly what both models were trained on (CONTRACTS.md v1.1)."""
from __future__ import annotations

import sys
from pathlib import Path

from quasar.contract import TOOLS_V1, TOOLS_V1_SHA256, system_message, tools_checksum

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
import sft_checks


def test_tools_v1_is_the_frozen_training_list():
    assert tools_checksum(TOOLS_V1) == TOOLS_V1_SHA256 == sft_checks.TOOLS_V1_SHA256
    assert [t["function"]["name"] for t in TOOLS_V1] == ["sky_now", "scope_calc", "catalog", "identify"]


def test_system_message_matches_training_builder():
    cases = [
        ("2026-12-11T21:00:00+05:30", None, None),
        ("2026-12-11T21:00:00+05:30", ("Mumbai", 19.08, 72.88), None),
        ("2026-03-14T19:45:00-04:00", ("My location", 40.71, -74.01),
         [("wikipedia", "Orion Nebula", "M42 is a diffuse nebula."), ("orbit", "web", "Some web text.")]),
    ]
    for now, loc, passages in cases:
        ours = system_message(now, loc, passages)
        theirs = sft_checks.system_message(now, loc, passages)["content"]
        assert ours == theirs
        sft_checks.parse_system_message(ours)  # the training-side checker accepts it
