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
        ("Sydney", -33.8688, 151.2093, "2027-03-01T11:00:00Z"),
        ("Reykjavik", 64.1466, -21.9426, "2027-01-20T22:00:00Z"),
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
        (200, 1200, 25, 52.0, 1.0, 1.0),
        (150, 750, 10, 68.0, 1.0, 1.0),
        (80, 400, 20, 50.0, 1.0, 1.0),
        (254, 1270, 15, 82.0, 1.0, 1.0),
        (130, 650, 10, 52.0, 2.0, 1.0),
        (100, 500, 25, 60.0, 1.0, 1.5),
    ]
    for i, (ap, fl, ep, afov, barlow, crop) in enumerate(scope_cases):
        truth = scope_calc(
            aperture_mm=ap,
            focal_length_mm=fl,
            eyepiece_mm=ep,
            eyepiece_afov_deg=afov,
            barlow=barlow,
            crop_factor=crop,
        )
        extras = []
        if barlow != 1.0:
            extras.append(f"{barlow}x Barlow")
        if crop != 1.0:
            extras.append(f"{crop}x crop factor")
        extra_str = f" with {', '.join(extras)}" if extras else ""
        items.append({
            "id": f"skybench-scope-{i}",
            "category": "scope_calc",
            "question": f"For a {ap}mm aperture, {fl}mm focal length telescope with a {ep}mm ({afov} deg AFOV) eyepiece{extra_str}, what is the magnification, focal ratio, and true field of view?",
            "expected_tool": "scope_calc",
            "expected_args": {"aperture_mm": ap, "focal_length_mm": fl, "eyepiece_mm": ep},
            "ground_truth": truth,
            "required_tokens": [str(int(truth["magnification"]) if truth["magnification"].is_integer() else truth["magnification"])],
        })

    for i, obj in enumerate(["M42", "M31", "M45", "Sirius", "Vega", "M101", "NGC 7000", "Betelgeuse", "Polaris", "M102"]):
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
    ident_anchors = [
        (18.5204, 73.8567, "2026-12-09T17:00:00Z", 4),
        (51.5072, -0.1276, "2026-12-15T21:00:00Z", 2),
        (35.6762, 139.6503, "2027-02-01T12:00:00Z", 2),
    ]
    ident_idx = 0
    for lat, lon, dt, count in ident_anchors:
        anchor_sky = sky_now(lat=lat, lon=lon, datetime=dt)
        for star in anchor_sky["bright_stars"][:count]:
            truth = identify(alt_deg=star["alt_deg"], az_deg=star["az_deg"], lat=lat, lon=lon, datetime=dt)
            items.append({
                "id": f"skybench-ident-{ident_idx}",
                "category": "identify",
                "question": f"I am pointing at altitude {star['alt_deg']} deg, azimuth {star['az_deg']} deg from lat {lat}, lon {lon} at {dt}. What bright object is there?",
                "expected_tool": "identify",
                "expected_args": {"alt_deg": star["alt_deg"], "az_deg": star["az_deg"], "lat": lat, "lon": lon},
                "ground_truth": truth,
                "required_tokens": [star["name"]],
            })
            ident_idx += 1

    return items
