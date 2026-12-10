"""Cached loaders and vectorized Skyfield Star objects for bright_stars.csv and deep_sky.csv."""
from __future__ import annotations

import csv
import re
from functools import lru_cache

from skyfield.api import Star

from ..config import BRIGHT_STARS_PATH, DEEP_SKY_PATH

_WS = re.compile(r"\s+")


def normalize_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def parse_hms_hours(hms: str) -> float | None:
    if not hms or not hms.strip():
        return None
    parts = hms.strip().split(":")
    h, m, s = float(parts[0]), float(parts[1]), float(parts[2])
    return h + m / 60.0 + s / 3600.0


def parse_dms_deg(dms: str) -> float | None:
    if not dms or not dms.strip():
        return None
    t = dms.strip()
    sign = -1.0 if t.startswith("-") else 1.0
    t = t.lstrip("+-")
    parts = t.split(":")
    d, m, s = float(parts[0]), float(parts[1]), float(parts[2])
    return sign * (d + m / 60.0 + s / 3600.0)


def _float_or_none(v: str) -> float | None:
    return float(v) if v not in ("", None) else None


def _int_or_none(v: str) -> int | None:
    if v in ("", None):
        return None
    return int(float(v))


@lru_cache(maxsize=1)
def load_bright_stars() -> tuple[list[dict], Star]:
    rows: list[dict] = []
    with open(BRIGHT_STARS_PATH, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "id": int(r["id"]),
                "name": r["name"].strip() or None,
                "hip": _int_or_none(r["hip"]),
                "hd": _int_or_none(r["hd"]),
                "hr": _int_or_none(r["hr"]),
                "bayer": r["bayer"].strip() or None,
                "flam": _int_or_none(r["flam"]),
                "con": r["con"].strip() or None,
                "ra_hours": float(r["ra_hours"]),
                "ra_deg": float(r["ra_deg"]),
                "dec_deg": float(r["dec_deg"]),
                "mag": float(r["mag"]),
                "absmag": _float_or_none(r["absmag"]),
                "dist_pc": _float_or_none(r["dist_pc"]),
                "spect": r["spect"].strip() or None,
                "ci": _float_or_none(r["ci"]),
                "var": r["var"].strip() or None,
            })
    vec = Star(
        ra_hours=[r["ra_hours"] for r in rows],
        dec_degrees=[r["dec_deg"] for r in rows],
    )
    return rows, vec


@lru_cache(maxsize=1)
def load_deep_sky() -> tuple[list[dict], Star]:
    rows: list[dict] = []
    with open(DEEP_SKY_PATH, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ra_h = parse_hms_hours(r["ra_hms"])
            dec_d = parse_dms_deg(r["dec_dms"])
            rows.append({
                "name": r["name"].strip(),
                "messier": r["messier"].strip() or None,
                "common_names": r["common_names"].strip() or None,
                "type": r["type"].strip(),
                "ra_hms": r["ra_hms"].strip(),
                "dec_dms": r["dec_dms"].strip(),
                "ra_hours": ra_h,
                "ra_deg": round(ra_h * 15.0, 6) if ra_h is not None else None,
                "dec_deg": round(dec_d, 6) if dec_d is not None else None,
                "constellation": r["constellation"].strip() or None,
                "mag": _float_or_none(r["mag"]),
                "mag_band": r["mag_band"].strip() or None,
                "v_mag": _float_or_none(r["v_mag"]),
                "b_mag": _float_or_none(r["b_mag"]),
                "maj_axis_arcmin": _float_or_none(r["maj_axis_arcmin"]),
                "min_axis_arcmin": _float_or_none(r["min_axis_arcmin"]),
                "identifiers": [x.strip() for x in r["identifiers"].split(",") if x.strip()],
                "catalog_file": r["catalog_file"].strip(),
                "selected_because": r["selected_because"].strip(),
            })
    vec = Star(
        ra_hours=[r["ra_hours"] or 0.0 for r in rows],
        dec_degrees=[r["dec_deg"] or 0.0 for r in rows],
    )
    return rows, vec
