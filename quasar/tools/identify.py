"""identify tool (Point & Ask): match sky pointing (alt_deg, az_deg) to planets, Moon, stars, and Messier objects."""
from __future__ import annotations

import math

from ._catalog_data import load_bright_stars, load_deep_sky
from ._sky import (
    PLANET_TARGETS,
    angular_separation_deg,
    compass_direction,
    format_utc,
    get_ephemeris,
    get_timescale,
    make_observer,
    moon_info,
    parse_datetime_utc,
    validate_lat_lon,
)


def identify(
    alt_deg: float | None = None,
    az_deg: float | None = None,
    lat: float = 0.0,
    lon: float = 0.0,
    datetime: str | None = None,
    radius_deg: float = 15.0,
    limit: int = 5,
    *,
    alt: float | None = None,
    az: float | None = None,
) -> dict:
    """Identify the nearest bright astronomical objects near (alt_deg, az_deg) for Point & Ask."""
    alt_val = alt_deg if alt_deg is not None else alt
    az_val = az_deg if az_deg is not None else az
    if alt_val is None or az_val is None:
        return {"error": "alt_deg and az_deg are required"}
    if not math.isfinite(float(alt_val)) or not (-90.0 <= float(alt_val) <= 90.0):
        return {"error": f"alt_deg must be between -90 and 90 (got {alt_val})"}
    if not math.isfinite(float(az_val)):
        return {"error": f"az_deg must be a finite number (got {az_val})"}
    if not math.isfinite(float(radius_deg)) or float(radius_deg) <= 0:
        return {"error": f"radius_deg must be positive (got {radius_deg})"}
    err = validate_lat_lon(lat, lon)
    if err:
        return {"error": err}
    try:
        dt = parse_datetime_utc(datetime)
    except ValueError as exc:
        return {"error": f"invalid datetime {datetime!r}: {exc}"}

    alt_f = float(alt_val)
    az_f = float(az_val) % 360.0

    eph = get_ephemeris()
    ts = get_timescale()
    t = ts.from_datetime(dt)
    obs = make_observer(eph, lat, lon)
    obs_t = obs.at(t)

    candidates: list[dict] = []

    m = moon_info(eph, ts, t, obs)
    if m["alt_deg"] > -2.0:
        sep = angular_separation_deg(alt_f, az_f, m["alt_deg"], m["az_deg"])
        candidates.append({
            "name": f"Moon ({m['phase_name']})",
            "kind": "moon",
            "angular_separation_deg": round(sep, 2),
            "alt_deg": m["alt_deg"],
            "az_deg": m["az_deg"],
            "magnitude": -12.7 * (m["illumination_pct"] / 100.0),
            "constellation": None,
        })

    for name, target in PLANET_TARGETS:
        p_alt, p_az, _ = obs_t.observe(eph[target]).apparent().altaz()
        p_alt_d, p_az_d = float(p_alt.degrees), float(p_az.degrees)
        if p_alt_d > -2.0:
            sep = angular_separation_deg(alt_f, az_f, p_alt_d, p_az_d)
            candidates.append({
                "name": name,
                "kind": "planet",
                "angular_separation_deg": round(sep, 2),
                "alt_deg": round(p_alt_d, 2),
                "az_deg": round(p_az_d, 2),
                "magnitude": None,
                "constellation": None,
            })

    stars, star_vec = load_bright_stars()
    s_alt, s_az, _ = obs_t.observe(star_vec).apparent().altaz()
    for row, o_alt, o_az in zip(stars, s_alt.degrees, s_az.degrees):
        if o_alt > -2.0 and (row["name"] or row["mag"] <= 2.5):
            sep = angular_separation_deg(alt_f, az_f, float(o_alt), float(o_az))
            bayer_con = f"{row['bayer']} {row['con']}".strip() if row.get("bayer") and row.get("con") else (row.get("bayer") or "")
            star_name = row["name"] or bayer_con or (f"HIP {row['hip']}" if row.get("hip") is not None else f"HYG {row['id']}")
            candidates.append({
                "name": star_name,
                "kind": "star",
                "angular_separation_deg": round(sep, 2),
                "alt_deg": round(float(o_alt), 2),
                "az_deg": round(float(o_az), 2),
                "magnitude": row["mag"],
                "constellation": row["con"],
            })

    dsos, dso_vec = load_deep_sky()
    d_alt, d_az, _ = obs_t.observe(dso_vec).apparent().altaz()
    for row, o_alt, o_az in zip(dsos, d_alt.degrees, d_az.degrees):
        if row["type"] == "Dup" or not row["messier"]:
            continue
        if o_alt > -2.0:
            sep = angular_separation_deg(alt_f, az_f, float(o_alt), float(o_az))
            label = f"{row['messier']} ({row['common_names'].split(',')[0]})" if row["common_names"] else row["messier"]
            candidates.append({
                "name": label,
                "kind": "deep_sky",
                "angular_separation_deg": round(sep, 2),
                "alt_deg": round(float(o_alt), 2),
                "az_deg": round(float(o_az), 2),
                "magnitude": row["mag"],
                "constellation": row["constellation"],
            })

    in_radius = [c for c in candidates if c["angular_separation_deg"] <= float(radius_deg)]
    in_radius.sort(key=lambda c: (c["angular_separation_deg"], c["magnitude"] if c["magnitude"] is not None else 0.0))
    matches = in_radius[:max(1, int(limit))]

    return {
        "pointing": {
            "alt_deg": round(alt_f, 2),
            "az_deg": round(az_f, 2),
            "direction": compass_direction(az_f),
            "lat": float(lat),
            "lon": float(lon),
            "datetime_utc": format_utc(dt),
        },
        "best_match": matches[0] if matches else None,
        "matches": matches,
    }
