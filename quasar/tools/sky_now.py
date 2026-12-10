"""sky_now tool: visible planets, Moon phase, twilight status, bright stars, and Messier/DSO highlights."""
from __future__ import annotations

from ._catalog_data import load_bright_stars, load_deep_sky
from ._sky import (
    PLANET_TARGETS,
    compass_direction,
    format_utc,
    get_ephemeris,
    get_timescale,
    make_observer,
    moon_info,
    parse_datetime_utc,
    twilight_phase,
    validate_lat_lon,
)


def sky_now(
    lat: float,
    lon: float,
    datetime: str | None = None,
    *,
    max_stars: int = 12,
    max_dso: int = 10,
) -> dict:
    """Compute what is visible in the sky from (lat, lon) at an ISO-8601 datetime (default: now UTC)."""
    err = validate_lat_lon(lat, lon)
    if err:
        return {"error": err}
    try:
        dt = parse_datetime_utc(datetime)
    except ValueError as exc:
        return {"error": f"invalid datetime {datetime!r}: {exc}"}

    eph = get_ephemeris()
    ts = get_timescale()
    t = ts.from_datetime(dt)
    obs = make_observer(eph, lat, lon)
    obs_t = obs.at(t)

    sun_alt, sun_az, _ = obs_t.observe(eph["sun"]).apparent().altaz()
    sun_alt_d = float(sun_alt.degrees)
    sun_az_d = float(sun_az.degrees)

    planets = []
    for name, target in PLANET_TARGETS:
        alt, az, _ = obs_t.observe(eph[target]).apparent().altaz()
        alt_d, az_d = float(alt.degrees), float(az.degrees)
        planets.append({
            "name": name,
            "alt_deg": round(alt_d, 2),
            "az_deg": round(az_d, 2),
            "direction": compass_direction(az_d),
            "visible": alt_d > 0.0,
        })

    stars, star_vec = load_bright_stars()
    s_alt, s_az, _ = obs_t.observe(star_vec).apparent().altaz()
    visible_stars = []
    for row, alt_d, az_d in zip(stars, s_alt.degrees, s_az.degrees):
        if alt_d > 5.0 and row["name"]:
            visible_stars.append({
                "name": row["name"],
                "bayer": row["bayer"],
                "con": row["con"],
                "mag": row["mag"],
                "alt_deg": round(float(alt_d), 2),
                "az_deg": round(float(az_d), 2),
                "direction": compass_direction(float(az_d)),
            })
    visible_stars.sort(key=lambda r: r["mag"])

    dsos, dso_vec = load_deep_sky()
    d_alt, d_az, _ = obs_t.observe(dso_vec).apparent().altaz()
    visible_dso = []
    for row, alt_d, az_d in zip(dsos, d_alt.degrees, d_az.degrees):
        if row["type"] == "Dup" or row["mag"] is None:
            continue
        if alt_d > 10.0 and (row["messier"] or row["mag"] <= 6.5):
            visible_dso.append({
                "name": row["name"],
                "messier": row["messier"],
                "common_names": row["common_names"],
                "type": row["type"],
                "mag": row["mag"],
                "alt_deg": round(float(alt_d), 2),
                "az_deg": round(float(az_d), 2),
                "direction": compass_direction(float(az_d)),
            })
    visible_dso.sort(key=lambda r: r["mag"])

    return {
        "datetime_utc": format_utc(dt),
        "observer": {"lat": float(lat), "lon": float(lon)},
        "sun": {
            "alt_deg": round(sun_alt_d, 2),
            "az_deg": round(sun_az_d, 2),
            "is_daylight": sun_alt_d >= 0.0,
            "twilight_phase": twilight_phase(sun_alt_d),
        },
        "moon": moon_info(eph, ts, t, obs),
        "planets": planets,
        "bright_stars": visible_stars[:max_stars],
        "deep_sky_highlights": visible_dso[:max_dso],
    }
