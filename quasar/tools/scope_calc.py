"""scope_calc tool: deterministic telescope optics and 500-rule astrophotography calculator."""
from __future__ import annotations

import math


def scope_calc(
    aperture_mm: float,
    focal_length_mm: float,
    eyepiece_mm: float | None = None,
    eyepiece_afov_deg: float = 52.0,
    barlow: float = 1.0,
    sensor_focal_mm: float | None = None,
    crop_factor: float = 1.0,
) -> dict:
    """Compute focal ratio, Dawes limit, limiting magnitude, magnification, TFOV, exit pupil, and 500-rule time."""
    for name, val in (
        ("aperture_mm", aperture_mm),
        ("focal_length_mm", focal_length_mm),
        ("eyepiece_afov_deg", eyepiece_afov_deg),
        ("barlow", barlow),
        ("crop_factor", crop_factor),
    ):
        if not math.isfinite(float(val)):
            return {"error": f"{name} must be a finite number"}
    if aperture_mm <= 0 or focal_length_mm <= 0:
        return {"error": "aperture_mm and focal_length_mm must be positive numbers"}
    if barlow <= 0 or crop_factor <= 0:
        return {"error": "barlow and crop_factor must be positive numbers"}
    if eyepiece_mm is not None and (not math.isfinite(float(eyepiece_mm)) or eyepiece_mm <= 0):
        return {"error": "eyepiece_mm must be positive"}
    if sensor_focal_mm is not None and (not math.isfinite(float(sensor_focal_mm)) or sensor_focal_mm <= 0):
        return {"error": "sensor_focal_mm must be positive"}
    if eyepiece_afov_deg <= 0:
        return {"error": "eyepiece_afov_deg must be positive"}

    ap = float(aperture_mm)
    fl = float(focal_length_mm)
    eff_fl = (float(sensor_focal_mm) if sensor_focal_mm and sensor_focal_mm > 0 else fl) * float(barlow)

    out: dict = {
        "aperture_mm": round(ap, 2),
        "focal_length_mm": round(fl, 2),
        "focal_ratio": round(fl / ap, 2),
        "dawes_limit_arcsec": round(116.0 / ap, 2),
        "light_gathering_vs_eye": round((ap / 7.0) ** 2, 1),
        "limiting_magnitude": round(6.0 + 5.0 * math.log10(ap / 7.0), 2),
        "min_useful_magnification": round(ap / 7.0, 1),
        "max_useful_magnification": round(2.0 * ap, 1),
        "rule_500_max_exposure_s": round(500.0 / (eff_fl * float(crop_factor)), 2),
    }
    if eyepiece_mm is not None:
        mag = (fl * float(barlow)) / float(eyepiece_mm)
        out["magnification"] = round(mag, 1)
        out["true_fov_deg"] = round(float(eyepiece_afov_deg) / mag, 3)
        out["exit_pupil_mm"] = round(ap / mag, 2)
    return out
