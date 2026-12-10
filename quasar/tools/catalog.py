"""catalog tool: lookup planets, bright stars (HYG), and Messier/NGC deep-sky objects (OpenNGC)."""
from __future__ import annotations

import re

from ._catalog_data import load_bright_stars, load_deep_sky, normalize_id
from ._sky import PLANET_TARGETS

_SOLAR_SYSTEM = {
    "sun": ("Sun", "Star", "The central star of the Solar System (excluded from night-sky star catalog)."),
    "moon": ("Moon", "Natural Satellite", "Earth's natural satellite; use sky_now for current phase and altitude."),
    **{name.lower(): (name, "Planet", f"Solar System planet ({name}); use sky_now for tonight's position.")
       for name, _ in PLANET_TARGETS},
}

_MESSIER_RE = re.compile(r"^(?:messier\s*|m\s*)0*(\d{1,3})$", re.IGNORECASE)
_NGC_IC_RE = re.compile(r"^(ngc|ic)\s*0*(\d+)$", re.IGNORECASE)
_HIP_RE = re.compile(r"^hip\s*(\d+)$", re.IGNORECASE)


def _format_dso(row: dict, *, notes: str | None = None) -> dict:
    return {
        "found": True,
        "kind": "deep_sky",
        "canonical_name": row["name"],
        "messier": row["messier"],
        "common_names": row["common_names"],
        "object_type": row["type"],
        "constellation": row["constellation"],
        "ra_hms": row["ra_hms"],
        "dec_dms": row["dec_dms"],
        "ra_deg": row["ra_deg"],
        "dec_deg": row["dec_deg"],
        "magnitude": row["mag"],
        "mag_band": row["mag_band"],
        "maj_axis_arcmin": row["maj_axis_arcmin"],
        "min_axis_arcmin": row["min_axis_arcmin"],
        "distance_pc": None,
        "notes": notes,
    }


def _format_star(row: dict) -> dict:
    aliases = [x for x in (
        f"HIP {row['hip']}" if row["hip"] else None,
        f"HD {row['hd']}" if row["hd"] else None,
        f"{row['bayer']} {row['con']}" if row["bayer"] and row["con"] else None,
        f"{row['flam']} {row['con']}" if row["flam"] and row["con"] else None,
    ) if x]
    canonical = row["name"] or (f"HIP {row['hip']}" if row["hip"] is not None else f"HYG {row['id']}")
    return {
        "found": True,
        "kind": "star",
        "canonical_name": canonical,
        "messier": None,
        "common_names": ", ".join(aliases) if aliases else None,
        "object_type": f"Star ({row['spect']})" if row["spect"] else "Star",
        "constellation": row["con"],
        "ra_hms": None,
        "dec_dms": None,
        "ra_deg": round(row["ra_deg"], 4),
        "dec_deg": round(row["dec_deg"], 4),
        "magnitude": row["mag"],
        "mag_band": "V",
        "maj_axis_arcmin": None,
        "min_axis_arcmin": None,
        "distance_pc": row["dist_pc"],
        "notes": f"Absolute mag {row['absmag']}" if row["absmag"] is not None else None,
    }


def catalog(name: str) -> dict:
    """Look up an astronomical object by Messier/NGC/IC/HIP ID, proper name, or planet name."""
    raw = (name or "").strip()
    if not raw:
        return {"found": False, "query": name, "kind": "not_found", "notes": "empty query", "matches": []}
    q_low = raw.lower()
    q_norm = normalize_id(raw)

    if q_low in _SOLAR_SYSTEM:
        cname, obj_type, note = _SOLAR_SYSTEM[q_low]
        return {
            "found": True, "query": raw, "kind": "planet", "canonical_name": cname,
            "messier": None, "common_names": cname, "object_type": obj_type,
            "constellation": None, "ra_hms": None, "dec_dms": None, "ra_deg": None, "dec_deg": None,
            "magnitude": None, "mag_band": None, "maj_axis_arcmin": None, "min_axis_arcmin": None,
            "distance_pc": None, "notes": note, "matches": [],
        }

    dsos, _ = load_deep_sky()
    stars, _ = load_bright_stars()

    m_match = _MESSIER_RE.match(raw)
    if m_match:
        m_id = f"M{int(m_match.group(1))}"
        if m_id == "M102":
            return {
                "found": True, "query": raw, "kind": "ambiguous", "canonical_name": "M102 (Ambiguous / OpenNGC Dup -> M101)",
                "messier": "M101", "common_names": "Pinwheel Galaxy (M101) / Spindle Galaxy (NGC 5866)",
                "object_type": "Dup", "constellation": "UMa", "ra_hms": None, "dec_dms": None,
                "ra_deg": None, "dec_deg": None, "magnitude": None, "mag_band": None,
                "maj_axis_arcmin": None, "min_axis_arcmin": None, "distance_pc": None,
                "notes": "M102 is not uniquely assigned in OpenNGC: historically it is either a duplicate observation of M101 (NGC 5457) or NGC 5866.",
                "matches": [_format_dso(r) for r in dsos if r["messier"] == "M101" and r["type"] != "Dup"],
            }
        # Prefer canonical non-Dup rows (e.g., NGC5457 for M101 rather than M102 Dup row).
        hits = [r for r in dsos if r["messier"] == m_id]
        non_dup = [r for r in hits if r["type"] != "Dup"]
        chosen = (non_dup or hits)[0] if hits else None
        if chosen:
            return {**_format_dso(chosen), "query": raw, "matches": []}

    ngc_match = _NGC_IC_RE.match(raw)
    if ngc_match:
        target = f"{ngc_match.group(1).upper()}{int(ngc_match.group(2)):04d}"
        hits = [r for r in dsos if r["name"].upper() == target]
        if hits:
            return {**_format_dso(hits[0]), "query": raw, "matches": []}

    hip_match = _HIP_RE.match(raw)
    if hip_match:
        hip_id = int(hip_match.group(1))
        hits = [r for r in stars if r["hip"] == hip_id]
        if hits:
            return {**_format_star(hits[0]), "query": raw, "matches": []}

    # Exact match on star proper name or Bayer+Constellation
    for r in stars:
        if r["name"] and normalize_id(r["name"]) == q_norm:
            return {**_format_star(r), "query": raw, "matches": []}
        if r["bayer"] and r["con"] and normalize_id(f"{r['bayer']} {r['con']}") == q_norm:
            return {**_format_star(r), "query": raw, "matches": []}

    # Exact match on DSO common name or identifier
    for r in dsos:
        if r["type"] == "Dup":
            continue
        names = [x.strip() for x in (r["common_names"] or "").split(",") if x.strip()]
        if any(normalize_id(n) == q_norm for n in names):
            return {**_format_dso(r), "query": raw, "matches": []}
        if any(normalize_id(ident) == q_norm for ident in r["identifiers"]):
            return {**_format_dso(r), "query": raw, "matches": []}

    # Substring fallback across stars & DSOs
    candidates: list[dict] = []
    for r in stars:
        if r["name"] and q_low in r["name"].lower():
            candidates.append(_format_star(r))
    for r in dsos:
        if r["type"] == "Dup":
            continue
        hay = " ".join(x for x in (r["name"], r["messier"] or "", r["common_names"] or "") if x).lower()
        if q_low in hay:
            candidates.append(_format_dso(r))

    if len(candidates) == 1:
        return {**candidates[0], "query": raw, "matches": []}
    if candidates:
        candidates.sort(key=lambda c: (c["magnitude"] if c["magnitude"] is not None else 99.0))
        top = candidates[0]
        return {**top, "query": raw, "notes": f"Matched {len(candidates)} catalog candidates; showing brightest.", "matches": candidates[:5]}

    return {"found": False, "query": raw, "kind": "not_found", "notes": f"No catalog match for {raw!r}.", "matches": []}
