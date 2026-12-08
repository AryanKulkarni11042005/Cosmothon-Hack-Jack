"""Star catalog for tools: HYG v4.1 (CC BY-SA 4.0) -> data/processed/bright_stars.csv (mag <= 3.5)
and the JPL DE421 ephemeris via Skyfield's loader -> data/raw/skyfield/de421.bsp.

HYG replaces Hipparcos (CDS /ftp/cats outage on 2026-12-08); it carries proper names, Bayer/Flamsteed ids,
HIP/HD/HR cross-ids. The Sun (HYG id 0, 'Sol') is excluded. --sample reads only the first 2 MB of the CSV.
"""
from __future__ import annotations

import io
import logging

import pandas as pd

from ..common.http import PoliteSession
from ..common.io import now_iso, write_json
from ._cli import out_dir, parse, raw_dir

log = logging.getLogger("hyg")
HYG_PATH = "hyg/CURRENT/hygdata_v41.csv"
KEEP = ["id", "proper", "hip", "hd", "hr", "bayer", "flam", "con", "ra", "dec", "mag", "absmag", "dist", "spect", "ci",
        "var"]


def main():
    args, cfg = parse(__doc__)
    c = cfg["sources"]["hyg"]
    sess = PoliteSession.from_config(cfg)
    raw = raw_dir(cfg, "hyg")
    url = f"https://raw.githubusercontent.com/{c['github_repo']}/main/{HYG_PATH}"
    if args.sample:
        data = sess.read_prefix(url, 2_000_000, respect_robots=False)
        data = data[: data.rfind(b"\n") + 1]  # drop partial last line
    else:
        data = sess.get(url, respect_robots=False, cache_dir=raw / "_cache").content
    df = pd.read_csv(io.BytesIO(data), low_memory=False)
    print("HYG schema (column: dtype, example from first star with a proper name):")
    ex = df[df["proper"].notna()].iloc[1] if df["proper"].notna().sum() > 1 else df.iloc[0]
    for col in df.columns:
        print(f"   {col:<14} {str(df[col].dtype):<8} {ex[col]!r}")
    missing = [k for k in KEEP if k not in df.columns]
    if missing:
        raise RuntimeError(f"HYG columns missing: {missing}")
    bright = df[(df["mag"] <= c["max_magnitude"]) & (df["id"] != 0)][KEEP].copy()
    bright = bright.rename(columns={"proper": "name", "ra": "ra_hours", "dec": "dec_deg", "dist": "dist_pc"})
    bright.insert(bright.columns.get_loc("ra_hours") + 1, "ra_deg", bright["ra_hours"] * 15.0)
    for col in ("hip", "hd", "hr", "flam"):
        bright[col] = bright[col].astype("Int64")
    bright = bright.sort_values("mag").reset_index(drop=True)
    out = out_dir(cfg, "processed", args.sample) / "bright_stars.csv"
    bright.to_csv(out, index=False)

    # DE421 ephemeris through Skyfield's own loader (cached; reruns skip the download).
    from skyfield.api import Loader
    eph_dir = raw_dir(cfg, "skyfield")
    eph = Loader(str(eph_dir), verbose=False)(cfg["sources"]["skyfield"]["ephemeris"])
    eph_file = eph_dir / cfg["sources"]["skyfield"]["ephemeris"]

    stats = {"fetched_at": now_iso(), "source_url": url, "rows_read": int(len(df)), "bright_rows": int(len(bright)),
             "with_proper_name": int(bright["name"].notna().sum()), "with_hip": int(bright["hip"].notna().sum()),
             "mag_range": [float(bright["mag"].min()), float(bright["mag"].max())] if len(bright) else None,
             "license": "CC BY-SA 4.0 (HYG v4.x)", "ephemeris": str(eph_file),
             "ephemeris_mb": round(eph_file.stat().st_size / 1e6, 1), "ephemeris_segments": len(eph.segments)}
    write_json(out.with_suffix(".stats.json"), stats)
    log.info("bright stars: %d (named %d) -> %s ; de421 %.1f MB", stats["bright_rows"], stats["with_proper_name"], out,
             stats["ephemeris_mb"])


if __name__ == "__main__":
    main()
