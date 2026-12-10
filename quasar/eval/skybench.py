"""SkyBench: beginner observing, telescope, catalog, and Skyfield-verified live-sky evaluation items."""
from __future__ import annotations

from ..tools import catalog, identify, scope_calc, sky_now


def build_skybench() -> list[dict]:
    """Build deterministic SkyBench benchmark items whose tool answers have exact Skyfield/math ground truth."""
    items: list[dict] = []

    sky_cases = [
        ("Pune", 18.5204, 73.8567, "2026-12-09T17:00:00Z"),
        ("London", 51.5072, -0.1276, "2026-12-15T21:00:00Z"),
        ("New York", 40.7128, -74.0060, "2027-01-10T01:00:00Z"),
        ("Tokyo", 35.6762, 139.6503, "2027-02-01T12:00:00Z"),
    ]
    for i, (city, lat, lon, dt) in enumerate(sky_cases):
        truth = sky_now(lat=lat, lon=lon, datetime=dt)
        items.append({
            "id": f"skybench-sky-{i}",
            "category": "sky_now",
            "question": f"What planets and Moon phase are visible in {city} (lat {lat}, lon {lon}) at {dt}?",
            "expected_tool": "sky_now",
            "expected_args": {"lat": lat, "lon": lon, "datetime": dt},
            "ground_truth": truth,
            "required_tokens": [truth["moon"]["phase_name"]] + [p["name"] for p in truth["planets"] if p["visible"]][:2],
        })

    scope_cases = [
        (200, 1200, 25, 52.0),
        (150, 750, 10, 68.0),
        (80, 400, 20, 50.0),
        (254, 1270, 15, 82.0),
    ]
    for i, (ap, fl, ep, afov) in enumerate(scope_cases):
        truth = scope_calc(aperture_mm=ap, focal_length_mm=fl, eyepiece_mm=ep, eyepiece_afov_deg=afov)
        items.append({
            "id": f"skybench-scope-{i}",
            "category": "scope_calc",
            "question": f"For a {ap}mm aperture, {fl}mm focal length telescope with a {ep}mm ({afov} deg AFOV) eyepiece, what is the magnification, focal ratio, and true field of view?",
            "expected_tool": "scope_calc",
            "expected_args": {"aperture_mm": ap, "focal_length_mm": fl, "eyepiece_mm": ep},
            "ground_truth": truth,
            "required_tokens": [str(int(truth["magnification"]) if truth["magnification"].is_integer() else truth["magnification"])],
        })

    for i, obj in enumerate(["M42", "M31", "M45", "Sirius", "Vega", "M101"]):
        truth = catalog(obj)
        items.append({
            "id": f"skybench-cat-{i}",
            "category": "catalog",
            "question": f"What constellation is {obj} in, and what is its canonical catalog ID and apparent magnitude?",
            "expected_tool": "catalog",
            "expected_args": {"name": obj},
            "ground_truth": truth,
            "required_tokens": [x for x in (truth.get("constellation"), truth.get("canonical_name")) if x],
        })

    # Point & Ask identify cases anchored to real bright stars from sky_now
    p_sky = sky_now(lat=18.5204, lon=73.8567, datetime="2026-12-09T17:00:00Z")
    for i, star in enumerate(p_sky["bright_stars"][:4]):
        truth = identify(alt_deg=star["alt_deg"], az_deg=star["az_deg"], lat=18.5204, lon=73.8567, datetime="2026-12-09T17:00:00Z")
        items.append({
            "id": f"skybench-ident-{i}",
            "category": "identify",
            "question": f"I am pointing at altitude {star['alt_deg']} deg, azimuth {star['az_deg']} deg from lat 18.5204, lon 73.8567 at 2026-12-09T17:00:00Z. What bright object is there?",
            "expected_tool": "identify",
            "expected_args": {"alt_deg": star["alt_deg"], "az_deg": star["az_deg"], "lat": 18.5204, "lon": 73.8567},
            "ground_truth": truth,
            "required_tokens": [star["name"]],
        })

    return items
