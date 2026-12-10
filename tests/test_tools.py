"""Deterministic unit tests for Quasar's 4 astronomy tools and XML registry."""
from __future__ import annotations

import math

from quasar.tools import (
    catalog,
    execute_tool,
    format_xml_tool_call,
    identify,
    parse_xml_tool_calls,
    scope_calc,
    sky_now,
)


def test_scope_calc_visual_and_photo():
    res = scope_calc(
        aperture_mm=200,
        focal_length_mm=1200,
        eyepiece_mm=25,
        eyepiece_afov_deg=52.0,
        barlow=1.0,
        sensor_focal_mm=50.0,
        crop_factor=1.5,
    )
    assert res["focal_ratio"] == 6.0
    assert res["magnification"] == 48.0
    assert res["max_useful_magnification"] == 400.0
    assert math.isclose(res["true_fov_deg"], 52.0 / 48.0, abs_tol=0.01)
    assert math.isclose(res["exit_pupil_mm"], 200.0 / 48.0, abs_tol=0.02)
    assert math.isclose(res["rule_500_max_exposure_s"], 500.0 / 75.0, abs_tol=0.02)


def test_scope_calc_rejects_invalid_inputs():
    assert "error" in scope_calc(aperture_mm=0, focal_length_mm=1000)
    assert "error" in scope_calc(aperture_mm=100, focal_length_mm=1000, eyepiece_mm=-5)


def test_catalog_messier_ngc_star_planet_and_m102_edge_case():
    m42 = catalog("M42")
    assert m42["found"] and m42["canonical_name"] == "NGC1976"
    assert m42["constellation"] == "Ori"

    # M101 must resolve to NGC5457 rather than OpenNGC's M102 Dup entry
    m101 = catalog("M101")
    assert m101["found"] and m101["canonical_name"] == "NGC5457"
    assert m101["object_type"] == "G"

    # M102 should surface ambiguity cleanly
    m102 = catalog("M102")
    assert m102["found"] and m102["kind"] == "ambiguous"
    assert m102["messier"] == "M101"

    sirius = catalog("Sirius")
    assert sirius["found"] and sirius["kind"] == "star"
    assert sirius["magnitude"] == -1.44

    jup = catalog("Jupiter")
    assert jup["found"] and jup["kind"] == "planet"

    missing = catalog("NotARealStarXYZ123")
    assert not missing["found"] and missing["kind"] == "not_found"


def test_sky_now_and_identify_round_trip():
    # Nighttime over Pune, India (18.52N, 73.86E) at 2026-12-09 22:30 IST (17:00 UTC)
    sky = sky_now(lat=18.5204, lon=73.8567, datetime="2026-12-09T17:00:00Z")
    assert "error" not in sky
    assert sky["sun"]["twilight_phase"] == "astronomical_night"
    assert len(sky["planets"]) == 7
    assert len(sky["bright_stars"]) > 0
    assert len(sky["deep_sky_highlights"]) > 0

    # Point directly at the brightest visible star returned by sky_now -> identify must recover it
    target = sky["bright_stars"][0]
    ident = identify(
        alt_deg=target["alt_deg"],
        az_deg=target["az_deg"],
        lat=18.5204,
        lon=73.8567,
        datetime="2026-12-09T17:00:00Z",
        radius_deg=5.0,
    )
    assert ident["best_match"] is not None
    assert ident["best_match"]["name"] == target["name"]
    assert ident["best_match"]["angular_separation_deg"] <= 0.1


def test_xml_tool_call_round_trip_and_dispatch():
    xml = format_xml_tool_call("catalog", {"name": "M31"})
    calls = parse_xml_tool_calls(xml)
    assert len(calls) == 1
    assert calls[0]["name"] == "catalog"
    assert calls[0]["arguments"] == {"name": "M31"}

    res = execute_tool(calls[0]["name"], calls[0]["arguments"])
    assert res["found"] and res["canonical_name"] == "NGC0224"
