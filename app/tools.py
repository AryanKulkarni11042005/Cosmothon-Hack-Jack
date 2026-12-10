"""Quasar tools (tools_v1, CONTRACTS.md §4-§5) for the demo app.

Same logic and output shapes as the tool implementations used to build sft_v1 (training/make_smoke_data.py), so the
model sees at inference exactly the kind of JSON it saw in training. Data:
  bright_stars.csv (HYG) and deep_sky.csv (OpenNGC) from the private HF release AryanKulkarni1104/quasar-astro-data
  de421.bsp (JPL ephemeris) downloaded by Skyfield on first use
All stored in app/data/ (git-ignored).
"""
from __future__ import annotations

import csv
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
DATA_REPO = "AryanKulkarni1104/quasar-astro-data"
CATALOGS = {"v1/data/bright_stars.csv": DATA / "bright_stars.csv", "v1/data/deep_sky.csv": DATA / "deep_sky.csv"}


def ensure_data() -> None:
    """Download the two catalogs once (needs `hf auth login` or HF_TOKEN, since the dataset is private)."""
    DATA.mkdir(parents=True, exist_ok=True)
    for remote, local in CATALOGS.items():
        if local.exists() and local.stat().st_size > 0:
            continue
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(DATA_REPO, remote, repo_type="dataset", token=os.environ.get("HF_TOKEN"))
        shutil.copyfile(p, local)
        print(f"downloaded {remote} -> {local}")


# ----------------------------------------------------------------------------- sky_now / identify (Skyfield)
class Sky:
    PLANETS = {"Mercury": "mercury", "Venus": "venus", "Mars": "mars", "Jupiter": "jupiter barycenter",
               "Saturn": "saturn barycenter", "Uranus": "uranus barycenter", "Neptune": "neptune barycenter"}
    DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

    def __init__(self):
        from skyfield.api import Loader
        load = Loader(str(DATA))
        self.eph = load("de421.bsp")
        self.ts = load.timescale(builtin=True)
        with open(DATA / "bright_stars.csv", encoding="utf-8") as f:
            self.stars = [r for r in csv.DictReader(f) if r["name"] and float(r["mag"]) <= 1.5]

    def _dir(self, az):
        return self.DIRS[int((az + 11.25) // 22.5) % 16]

    def _altaz(self, loc, t, body):
        alt, az, _ = loc.at(t).observe(body).apparent().altaz()
        return float(round(float(alt.degrees), 1)), float(round(float(az.degrees), 1))

    def _setup(self, lat, lon, dt_local: datetime):
        from skyfield.api import wgs84
        t = self.ts.from_datetime(dt_local.astimezone(timezone.utc))
        return t, self.eph["earth"] + wgs84.latlon(lat, lon)

    def _planet_mag(self, loc, t, key):
        from skyfield.magnitudelib import planetary_magnitude
        try:
            return round(float(planetary_magnitude(loc.at(t).observe(self.eph[key]))), 1)
        except ValueError:
            return None

    def sky_now(self, lat, lon, dt_local):
        from skyfield import almanac
        from skyfield.api import Star
        t, loc = self._setup(lat, lon, dt_local)
        sun_alt, _ = self._altaz(loc, t, self.eph["sun"])
        dark = sun_alt < -12
        m_alt, m_az = self._altaz(loc, t, self.eph["moon"])
        phase = almanac.moon_phase(self.eph, t).degrees
        names = ["new moon", "waxing crescent", "first quarter", "waxing gibbous", "full moon", "waning gibbous",
                 "last quarter", "waning crescent"]
        illum = self.eph["earth"].at(t).observe(self.eph["moon"]).apparent().fraction_illuminated(self.eph["sun"])
        planets = []
        for name, key in self.PLANETS.items():
            alt, az = self._altaz(loc, t, self.eph[key])
            if alt <= 0:
                continue
            mag = self._planet_mag(loc, t, key)
            vis = alt > 5 and (mag is not None and mag <= 4.5) and (dark or (sun_alt < -6 and mag < 0))
            planets.append({"name": name, "alt_deg": alt, "az_deg": az, "direction": self._dir(az), "mag": mag,
                            "visible": bool(vis)})
        stars = []
        for s in self.stars:
            alt, az = self._altaz(loc, t, Star(ra_hours=float(s["ra_hours"]), dec_degrees=float(s["dec_deg"])))
            if alt > 10:
                stars.append({"name": s["name"], "alt_deg": alt, "az_deg": az, "mag": round(float(s["mag"]), 2)})
        stars.sort(key=lambda x: x["mag"])
        return {"datetime": dt_local.isoformat(), "location": {"lat": lat, "lon": lon},
                "sun": {"alt_deg": sun_alt, "is_up": sun_alt > 0}, "is_dark": dark,
                "moon": {"phase_name": names[int(((phase + 22.5) % 360) // 45)],
                         "illumination_pct": round(float(illum) * 100), "alt_deg": m_alt, "az_deg": m_az,
                         "is_up": m_alt > 0},
                "planets": planets, "bright_stars": stars[:5]}

    def identify(self, alt_deg, az_deg, lat, lon, dt_local):
        from skyfield.api import Star
        t, loc = self._setup(lat, lon, dt_local)
        cands = [("Moon", "moon", self.eph["moon"], -12.0)]
        cands += [(n, "planet", self.eph[k], self._planet_mag(loc, t, k)) for n, k in self.PLANETS.items()]
        cands += [(s["name"], "star", Star(ra_hours=float(s["ra_hours"]), dec_degrees=float(s["dec_deg"])),
                   float(s["mag"])) for s in self.stars]
        out = []
        for name, typ, body, mag in cands:
            a, z = self._altaz(loc, t, body)
            if a <= 0:
                continue
            sep = math.degrees(math.acos(max(-1.0, min(1.0,
                  math.sin(math.radians(a)) * math.sin(math.radians(alt_deg)) +
                  math.cos(math.radians(a)) * math.cos(math.radians(alt_deg)) * math.cos(math.radians(z - az_deg))))))
            if sep <= 10:
                out.append({"name": name, "type": typ, "alt_deg": a, "az_deg": z, "separation_deg": round(sep, 1),
                            "mag": None if mag is None else round(mag, 1)})
        out.sort(key=lambda x: x["separation_deg"])
        return {"datetime": dt_local.isoformat(), "matches": out[:5]}


# ----------------------------------------------------------------------------- scope_calc / catalog
def scope_calc(aperture_mm, focal_length_mm, eyepiece_mm=None, crop_factor=1.0):
    mag = focal_length_mm / eyepiece_mm if eyepiece_mm else None
    return {"magnification": round(mag, 1) if mag else None,
            "true_fov_deg": round(50 / mag, 2) if mag else None,
            "exit_pupil_mm": round(aperture_mm / mag, 2) if mag else None,
            "focal_ratio": round(focal_length_mm / aperture_mm, 1),
            "max_useful_magnification": round(2 * aperture_mm),
            "limiting_magnitude": round(7.7 + 5 * math.log10(aperture_mm / 10), 1),
            "dawes_limit_arcsec": round(116 / aperture_mm, 2),
            "rule_500_exposure_s": round(500 / (focal_length_mm * (crop_factor or 1.0)), 2)}


def _hms_to_deg(s, hours):
    sign = -1 if s.strip().startswith("-") else 1
    a, b, c = (abs(float(x)) for x in s.strip().lstrip("+-").split(":"))
    return round(sign * (a + b / 60 + c / 3600) * (15 if hours else 1), 4)


def catalog_lookup(name):
    q = name.replace(" ", "").upper()
    with open(DATA / "deep_sky.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if q in (r["name"].upper(), r["messier"].upper()):
                return {"found": True, "name": r["name"], "messier": r["messier"] or None,
                        "common_names": [c for c in r["common_names"].split(",") if c],
                        "type": r["type"], "constellation": r["constellation"],
                        "ra_deg": _hms_to_deg(r["ra_hms"], True), "dec_deg": _hms_to_deg(r["dec_dms"], False),
                        "mag": float(r["mag"]) if r["mag"] else None, "mag_band": r["mag_band"] or None,
                        "size_arcmin": [float(r["maj_axis_arcmin"] or 0), float(r["min_axis_arcmin"] or 0)],
                        "source": "OpenNGC"}
    with open(DATA / "bright_stars.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["name"] and r["name"].replace(" ", "").upper() == q:
                return {"found": True, "name": r["name"], "type": "star", "constellation": r["con"],
                        "ra_deg": round(float(r["ra_deg"]), 4), "dec_deg": round(float(r["dec_deg"]), 4),
                        "mag": float(r["mag"]), "spectral_type": r["spect"],
                        "distance_ly": round(float(r["dist_pc"]) * 3.2616) if r["dist_pc"] else None,
                        "source": "HYG"}
    return {"found": False, "name": name}


# ----------------------------------------------------------------------------- dispatcher
_SKY: Sky | None = None


def _sky() -> Sky:
    global _SKY
    if _SKY is None:
        _SKY = Sky()
    return _SKY


def _parse_dt(value: str | None) -> datetime:
    if not value:
        return datetime.now().astimezone()
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.astimezone()   # no offset given: treat as this computer's local time


def run_tool(name: str, args: dict) -> dict:
    """Execute one tool call. Bad input returns {"error": ...} (CONTRACTS §5), never raises."""
    try:
        if name == "sky_now":
            return _sky().sky_now(float(args["lat"]), float(args["lon"]), _parse_dt(args.get("datetime")))
        if name == "identify":
            return _sky().identify(float(args["alt_deg"]), float(args["az_deg"]), float(args["lat"]),
                                   float(args["lon"]), datetime.now().astimezone())
        if name == "scope_calc":
            return scope_calc(float(args["aperture_mm"]), float(args["focal_length_mm"]),
                              float(args["eyepiece_mm"]) if args.get("eyepiece_mm") else None,
                              float(args.get("crop_factor") or 1.0))
        if name == "catalog":
            return catalog_lookup(str(args["name"]))
        return {"error": f"unknown tool {name!r}"}
    except (KeyError, ValueError, TypeError, ZeroDivisionError) as e:
        return {"error": f"{type(e).__name__}: {e}"}