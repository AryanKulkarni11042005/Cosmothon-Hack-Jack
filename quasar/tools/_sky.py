"""Shared Skyfield loader, time/coordinate helpers, and celestial utilities."""
from __future__ import annotations

import math
from datetime import UTC, datetime
from functools import lru_cache

from skyfield import almanac
from skyfield.api import Loader, wgs84

from ..config import EPHEMERIS_NAME, SKYFIELD_DIR

PLANET_TARGETS: tuple[tuple[str, str], ...] = (
    ("Mercury", "mercury"),
    ("Venus", "venus"),
    ("Mars", "mars"),
    ("Jupiter", "jupiter barycenter"),
    ("Saturn", "saturn barycenter"),
    ("Uranus", "uranus barycenter"),
    ("Neptune", "neptune barycenter"),
)

_COMPASS = (
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
)


@lru_cache(maxsize=1)
def get_ephemeris():
    SKYFIELD_DIR.mkdir(parents=True, exist_ok=True)
    loader = Loader(str(SKYFIELD_DIR), verbose=False)
    return loader(EPHEMERIS_NAME)


@lru_cache(maxsize=1)
def get_timescale():
    SKYFIELD_DIR.mkdir(parents=True, exist_ok=True)
    loader = Loader(str(SKYFIELD_DIR), verbose=False)
    return loader.timescale()


def parse_datetime_utc(dt_str: str | None) -> datetime:
    """Parse ISO-8601 string (or return current UTC datetime)."""
    if dt_str is None or not str(dt_str).strip():
        return datetime.now(UTC)
    s = str(dt_str).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def format_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_lat_lon(lat: float, lon: float) -> str | None:
    if not (math.isfinite(float(lat)) and -90.0 <= float(lat) <= 90.0):
        return f"lat must be between -90 and 90 (got {lat})"
    if not (math.isfinite(float(lon)) and -180.0 <= float(lon) <= 180.0):
        return f"lon must be between -180 and 180 (got {lon})"
    return None


def compass_direction(az_deg: float) -> str:
    idx = int(((az_deg % 360.0) + 11.25) // 22.5) % 16
    return _COMPASS[idx]


def twilight_phase(sun_alt_deg: float) -> str:
    if sun_alt_deg >= 0.0:
        return "daylight"
    if sun_alt_deg >= -6.0:
        return "civil_twilight"
    if sun_alt_deg >= -12.0:
        return "nautical_twilight"
    if sun_alt_deg >= -18.0:
        return "astronomical_twilight"
    return "astronomical_night"


def moon_phase_name(phase_deg: float) -> str:
    """Map ecliptic longitude difference [0, 360) to standard 8 phase names."""
    p = phase_deg % 360.0
    if p < 22.5 or p >= 337.5:
        return "New Moon"
    if p < 67.5:
        return "Waxing Crescent"
    if p < 112.5:
        return "First Quarter"
    if p < 157.5:
        return "Waxing Gibbous"
    if p < 202.5:
        return "Full Moon"
    if p < 247.5:
        return "Waning Gibbous"
    if p < 292.5:
        return "Last Quarter"
    return "Waning Crescent"


def moon_info(eph, ts, t, observer_earth) -> dict:
    moon = eph["moon"]
    alt, az, _ = observer_earth.at(t).observe(moon).apparent().altaz()
    phase_deg = float(almanac.moon_phase(eph, t).degrees)
    illum_pct = float(almanac.fraction_illuminated(eph, "moon", t) * 100.0)
    return {
        "phase_name": moon_phase_name(phase_deg),
        "phase_angle_deg": round(phase_deg, 1),
        "illumination_pct": round(illum_pct, 1),
        "alt_deg": round(float(alt.degrees), 2),
        "az_deg": round(float(az.degrees), 2),
        "direction": compass_direction(float(az.degrees)),
        "visible": float(alt.degrees) > 0.0,
    }


def make_observer(eph, lat: float, lon: float):
    return eph["earth"] + wgs84.latlon(float(lat), float(lon))


def angular_separation_deg(alt1: float, az1: float, alt2: float, az2: float) -> float:
    """Spherical angular distance between two horizontal (alt, az) coordinates in degrees."""
    a1, z1 = math.radians(alt1), math.radians(az1)
    a2, z2 = math.radians(alt2), math.radians(az2)
    cos_sep = math.sin(a1) * math.sin(a2) + math.cos(a1) * math.cos(a2) * math.cos(z1 - z2)
    cos_sep = max(-1.0, min(1.0, cos_sep))
    return math.degrees(math.acos(cos_sep))
