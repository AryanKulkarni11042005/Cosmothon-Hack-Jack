"""OpenNGC (CC BY-SA 4.0) -> data/processed/deep_sky.csv

Keeps: every Messier object (column `M` set, from NGC.csv and addendum.csv) + NGC objects with magnitude <= 10.
Magnitude = V-Mag, falling back to B-Mag when V is missing; `mag_band` records which (V/B/none).
Rows of Type 'Dup' (duplicate entry of another object) and 'NonEx' (non-existent) are excluded from the NGC
selection, but a Messier object is always kept (its catalog row is the canonical one).
Files are small (4 MB), so --sample runs the same selection and just writes to _sample/.
"""
from __future__ import annotations

import io
import logging

import pandas as pd

from ..common.http import PoliteSession
from ..common.io import now_iso, write_json
from ._cli import out_dir, parse, raw_dir

log = logging.getLogger("openngc")
FILES = ["database_files/NGC.csv", "database_files/addendum.csv"]


def main():
    args, cfg = parse(__doc__)
    c = cfg["sources"]["openngc"]
    sess = PoliteSession.from_config(cfg)
    raw = raw_dir(cfg, "openngc")
    frames = []
    for fp in FILES:
        url = f"https://raw.githubusercontent.com/{c['github_repo']}/master/{fp}"
        body = sess.get(url, respect_robots=False, cache_dir=raw / "_cache").content
        df = pd.read_csv(io.BytesIO(body), sep=";", dtype=str, keep_default_na=False)
        df["catalog_file"] = fp.split("/")[-1]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for col in ("V-Mag", "B-Mag"):
        df[col] = pd.to_numeric(df[col].replace("", None), errors="coerce")
    df["mag"] = df["V-Mag"].where(df["V-Mag"].notna(), df["B-Mag"])
    df["mag_band"] = df["V-Mag"].notna().map({True: "V", False: "B"})
    df.loc[df["mag"].isna(), "mag_band"] = "none"

    is_messier = df["M"].str.strip() != ""
    is_ngc = df["Name"].str.startswith("NGC")
    real = ~df["Type"].isin(["Dup", "NonEx"])
    keep = is_messier | (is_ngc & real & (df["mag"] <= c["ngc_max_magnitude"]))
    out_df = df[keep].copy()
    out_df["messier"] = out_df["M"].str.strip().map(lambda m: f"M{int(m)}" if m else "")
    out_df["selected_because"] = ["messier" if m else "ngc_mag<=10" for m in out_df["messier"]]
    out_df = out_df.rename(columns={"Name": "name", "Type": "type", "RA": "ra_hms", "Dec": "dec_dms",
                                    "Const": "constellation", "MajAx": "maj_axis_arcmin",
                                    "MinAx": "min_axis_arcmin", "Common names": "common_names",
                                    "Identifiers": "identifiers", "V-Mag": "v_mag", "B-Mag": "b_mag"})
    cols = ["name", "messier", "common_names", "type", "ra_hms", "dec_dms", "constellation", "mag", "mag_band",
            "v_mag", "b_mag", "maj_axis_arcmin", "min_axis_arcmin", "identifiers", "catalog_file", "selected_because"]
    out_df = out_df[cols].sort_values(["messier", "name"], key=lambda s: s.str.extract(r"(\d+)", expand=False)
                                      .astype(float) if s.name == "messier" else s).reset_index(drop=True)
    out = out_dir(cfg, "processed", args.sample) / "deep_sky.csv"
    out_df.to_csv(out, index=False)
    m = out_df[out_df["messier"] != ""]
    stats = {"fetched_at": now_iso(), "license": "CC BY-SA 4.0", "rows_total_catalog": int(len(df)),
             "rows_out": int(len(out_df)), "messier_rows": int(len(m)),
             "messier_unique": int(m["messier"].nunique()),
             "messier_missing": sorted(set(f"M{i}" for i in range(1, 111)) - set(m["messier"]),
                                       key=lambda x: int(x[1:])),
             "ngc_selected": int((out_df["selected_because"] == "ngc_mag<=10").sum()),
             "mag_band_counts": out_df["mag_band"].value_counts().to_dict()}
    write_json(out.with_suffix(".stats.json"), stats)
    log.info("deep sky: %d rows (%d Messier unique, %d NGC mag<=10); bands %s -> %s", stats["rows_out"],
             stats["messier_unique"], stats["ngc_selected"], stats["mag_band_counts"], out)


if __name__ == "__main__":
    main()
