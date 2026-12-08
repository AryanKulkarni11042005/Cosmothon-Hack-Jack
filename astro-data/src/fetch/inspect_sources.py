"""Step 1: inspect every source BEFORE writing fetchers. Never guess a schema.

For each source: list files/sizes, pull 3-5 real records, print field names + types.
Also checks the Qwen tokenizer loads. Writes a JSON summary to data/raw/_inspect/inspection.json.

Usage (from astro-data/):
    uv run python -m src.fetch.inspect_sources              # all sources
    uv run python -m src.fetch.inspect_sources --only orbit arxiv

Failures are recorded with the full traceback and the script exits non-zero; nothing is skipped
silently. NASA/Wikipedia inspections refuse to run until http.contact_email is set.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import logging
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path

from ..common.config import ConfigError, contact_is_set, load_config, path, require_contact
from ..common.http import PoliteSession

log = logging.getLogger("inspect")


# ---------------------------------------------------------------- helpers
def describe(rec: dict, maxlen: int) -> dict:
    out = {}
    for k, v in rec.items():
        t = type(v).__name__
        if isinstance(v, list):
            inner = type(v[0]).__name__ if v else "?"
            t = f"list[{inner}] (len={len(v)})"
        elif isinstance(v, dict):
            t = f"dict(keys={list(v)[:8]})"
        s = repr(v)
        out[k] = {"type": t, "value": s if len(s) <= maxlen else s[:maxlen] + "…"}
    return out


def show(title: str, recs: list[dict], maxlen: int) -> list[dict]:
    print(f"\n  -- {title}: {len(recs)} record(s)")
    described = []
    for i, r in enumerate(recs):
        d = describe(r, maxlen)
        described.append(d)
        print(f"  [{i}]")
        for k, info in d.items():
            print(f"     {k:<22} {info['type']:<28} {info['value']}")
    return described


def hf_files(repo: str, repo_type: str = "dataset") -> list[dict]:
    from huggingface_hub import HfApi
    files = []
    for item in HfApi().list_repo_tree(repo, repo_type=repo_type, recursive=True):
        size = getattr(item, "size", None)
        if size is not None:
            files.append({"path": item.path, "size_mb": round(size / 1e6, 2)})
    return files


def print_files(files: list[dict], limit: int = 25) -> None:
    total = sum(f["size_mb"] for f in files)
    print(f"  files: {len(files)}  total {total:,.1f} MB")
    for f in files[:limit]:
        print(f"     {f['size_mb']:>10,.2f} MB  {f['path']}")
    if len(files) > limit:
        print(f"     ... {len(files) - limit} more")


def hf_stream(repo: str, n: int, **kw) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset(repo, streaming=True, **kw)
    return [r for _, r in zip(range(n), ds)]


def datasets_server_size(sess: PoliteSession, repo: str) -> dict:
    r = sess.get("https://datasets-server.huggingface.co/size", {"dataset": repo}, respect_robots=False)
    d = r.json().get("size", {})
    return {"dataset": d.get("dataset"), "splits": d.get("splits")}


# ---------------------------------------------------------------- inspectors
def inspect_tokenizer(cfg, sess, n, maxlen):
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    name = cfg["tokenizer"]["name"]
    info = HfApi().model_info(name)
    print(f"  repo {name}: gated={info.gated} private={info.private} sha={info.sha[:10]}")
    tok = AutoTokenizer.from_pretrained(name)
    text = "Jupiter's moon Europa may hide a subsurface ocean beneath its icy crust."
    ids = tok(text)["input_ids"]
    print(f"  class={type(tok).__name__} vocab={len(tok)} fast={tok.is_fast}")
    print(f"  sample: {len(text)} chars -> {len(ids)} tokens  ({len(text) / len(ids):.2f} chars/token)")
    return {"repo": name, "gated": info.gated, "class": type(tok).__name__, "vocab": len(tok),
            "sample_chars": len(text), "sample_tokens": len(ids)}


def inspect_orbit(cfg, sess, n, maxlen):
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    c = cfg["sources"]["orbit"]
    files = hf_files(c["repo"])
    print_files(files)
    target = [f for f in files if f["path"] == c["file"]]
    if not target:
        raise FileNotFoundError(f"{c['file']} not in {c['repo']}: {[f['path'] for f in files]}")
    url = hf_hub_url(c["repo"], c["file"], repo_type="dataset")
    # Stream ~2 MB to see records and estimate avg bytes/doc; do NOT download the whole file.
    raw = sess.read_prefix(url, 2_000_000, headers=build_hf_headers(), respect_robots=False)
    lines = raw.split(b"\n")[:-1]  # last line may be truncated
    recs = [json.loads(l) for l in lines]
    avg = sum(len(l) + 1 for l in lines) / len(lines)
    est_docs = target[0]["size_mb"] * 1e6 / avg
    print(f"  streamed {len(raw) / 1e6:.1f} MB -> {len(lines)} lines, avg {avg:,.0f} bytes/doc, "
          f"est. ~{est_docs:,.0f} docs in file")
    keys = {}
    for r in recs:
        for k, v in r.items():
            keys.setdefault(k, set()).add(type(v).__name__)
    print(f"  field types across {len(recs)} docs: { {k: sorted(v) for k, v in keys.items()} }")
    return {"file_mb": target[0]["size_mb"], "avg_bytes_per_doc": avg, "est_docs": est_docs,
            "records": show("first records", recs[:n], maxlen)}


def inspect_arxiv(cfg, sess, n, maxlen):
    from datasets import load_dataset
    c = cfg["sources"]["arxiv"]
    files = hf_files(c["repo"])
    print_files(files)
    print("  datasets-server size:", json.dumps(datasets_server_size(sess, c["repo"]))[:400])
    recs = hf_stream(c["repo"], n, split="train")
    out = {"files": files, "records": show("first records (streaming)", recs, maxlen)}

    # Ordering / density probe: how many rows qualify in the first and last data file?
    data_files = [f["path"] for f in files if f["path"].endswith((".parquet", ".jsonl", ".json"))]
    probe = {}
    for label, fp in (("first_file", data_files[0]), ("last_file", data_files[-1])):
        ds = load_dataset(c["repo"], data_files=fp, split="train", streaming=True)
        tot = hit = 0
        dates = []
        for r in ds:
            tot += 1
            cats = str(r.get("categories", ""))
            ud = str(r.get("update_date", ""))
            dates.append(ud)
            if any(x.startswith(c["category_prefix"]) for x in cats.split()) and ud >= c["min_update_date"]:
                hit += 1
            if tot >= 5000:
                break
        probe[label] = {"file": fp, "rows_checked": tot, "qualifying": hit,
                        "update_date_min": min(dates), "update_date_max": max(dates)}
        print(f"  probe {label} {fp}: {hit}/{tot} qualify; update_date {min(dates)} .. {max(dates)}")
    out["probe"] = probe
    return out


def inspect_general_chat(cfg, sess, n, maxlen):
    c = cfg["sources"]["general_chat"]
    files = hf_files(c["repo"])
    print_files(files)
    print("  datasets-server size:", json.dumps(datasets_server_size(sess, c["repo"]))[:600])
    recs = hf_stream(c["repo"], 3, split="train")
    return {"files": files, "records": show("first records (streaming)", recs, maxlen)}


def inspect_astrobench(cfg, sess, n, maxlen):
    from datasets import get_dataset_split_names
    c = cfg["sources"]["astrobench"]
    files = hf_files(c["repo"])
    print_files(files)
    splits = get_dataset_split_names(c["repo"])
    print(f"  splits: {splits}")
    print("  datasets-server size:", json.dumps(datasets_server_size(sess, c["repo"]))[:400])
    from datasets import load_dataset_builder
    feats = load_dataset_builder(c["repo"]).info.features
    print(f"  declared features: {feats}")
    recs = hf_stream(c["repo"], n, split=splits[0])
    answer_cols = [k for k in recs[0] if k.lower() in ("answer", "answers", "label", "correct", "gold", "key")]
    print(f"  answer-like columns: {answer_cols or 'NONE FOUND'}")
    return {"files": files, "splits": splits, "features": str(feats), "answer_cols": answer_cols,
            "records": show(f"first records ({splits[0]})", recs, maxlen)}


def inspect_astroqa(cfg, sess, n, maxlen):
    import pandas as pd
    c = cfg["sources"]["astroqa"]
    raw_dir = path(cfg, "raw") / "astroqa"
    meta = sess.get(c["api_url"], respect_robots=False, cache_dir=raw_dir / "_api").json()
    print(f"  title: {meta.get('title')}")
    print(f"  license: {meta.get('license', {}).get('name')}  doi: {meta.get('doi')}")
    files = [{"name": f["name"], "size_mb": round(f["size"] / 1e6, 3), "download_url": f["download_url"]}
             for f in meta.get("files", [])]
    for f in files:
        print(f"     {f['size_mb']:>8.3f} MB  {f['name']}")
    en = [f for f in files if c["language_tag"].lower() in f["name"].lower() and f["name"].lower().endswith(".xlsx")]
    print(f"  EN xlsx candidates: {[f['name'] for f in en]}")
    out = {"license": meta.get("license"), "files": files, "en_files": [f["name"] for f in en], "sheets": {}}
    if not en:
        return out
    # Every EN file is tiny (<1 MB): download each (cached in data/raw/astroqa, reused by the fetcher).
    for f in en:
        if f["size_mb"] > cfg["inspect"]["max_eval_file_mb"]:
            raise RuntimeError(f"{f['name']} is {f['size_mb']} MB > inspect limit; not downloading")
        resp = sess.get(f["download_url"], respect_robots=False, cache_dir=raw_dir / "_files")
        sheets = pd.read_excel(io.BytesIO(resp.content), sheet_name=None)
        for sname, df in sheets.items():
            print(f"\n  file {f['name']} sheet {sname!r}: {df.shape[0]} rows x {df.shape[1]} cols")
            print(f"  dtypes: {dict(df.dtypes.astype(str))}")
            recs = df.head(3).to_dict(orient="records")
            out["sheets"][f"{f['name']}::{sname}"] = {"rows": int(df.shape[0]), "columns": list(map(str, df.columns)),
                                                      "records": show("first rows", recs, maxlen)}
    return out


def inspect_skyfield(cfg, sess, n, maxlen):
    from skyfield.api import Loader
    from skyfield.data import hipparcos
    from skyfield.named_stars import named_star_dict
    eph_url = Loader(str(path(cfg, "raw") / "skyfield")).build_url(cfg["sources"]["skyfield"]["ephemeris"])
    r = sess._request("HEAD", eph_url, allow_redirects=True)
    print(f"  ephemeris {eph_url}: HTTP {r.status_code}, {int(r.headers.get('Content-Length', 0)) / 1e6:.1f} MB")
    r2 = sess._request("HEAD", hipparcos.URL, allow_redirects=True)
    print(f"  hipparcos {hipparcos.URL}: HTTP {r2.status_code}, "
          f"{int(r2.headers.get('Content-Length', 0)) / 1e6:.1f} MB")
    head = sess.read_prefix(hipparcos.URL, 1500, respect_robots=False).decode("ascii", "replace")
    rows = head.splitlines()[:3]
    print("  first hip_main.dat rows (pipe-delimited, fixed format per CDS I/239 ReadMe):")
    for row in rows:
        print("     " + row[:160])
    print(f"  skyfield named_star_dict: {len(named_star_dict)} names, e.g. {list(named_star_dict.items())[:5]}")
    return {"ephemeris_url": eph_url, "ephemeris_mb": int(r.headers.get("Content-Length", 0)) / 1e6,
            "hipparcos_url": hipparcos.URL, "hipparcos_mb": int(r2.headers.get("Content-Length", 0)) / 1e6,
            "hip_rows_sample": rows, "named_stars": len(named_star_dict)}


def inspect_openngc(cfg, sess, n, maxlen):
    c = cfg["sources"]["openngc"]
    api = f"https://api.github.com/repos/{c['github_repo']}"
    repo = sess.get(api, respect_robots=False).json()
    print(f"  repo license: {(repo.get('license') or {}).get('spdx_id')}  default branch: {repo.get('default_branch')}")
    tree = sess.get(f"{api}/git/trees/{repo['default_branch']}", {"recursive": "1"}, respect_robots=False).json()
    lic_files = [t["path"] for t in tree["tree"] if t["type"] == "blob"
                 and ("licen" in t["path"].lower() or t["path"].lower() == "readme.md")]
    print(f"  license/readme files: {lic_files}")
    for lp in lic_files:
        txt = sess.read_prefix(f"https://raw.githubusercontent.com/{c['github_repo']}/{repo['default_branch']}/{lp}",
                               3000, respect_robots=False).decode("utf-8", "replace")
        hits = [l.strip() for l in txt.splitlines() if any(w in l.lower() for w in ("license", "cc-by", "cc by", "creative commons", "attribution"))]
        print(f"     {lp}: {hits[:6]}")
    csvs = [t for t in tree["tree"] if t["path"].lower().endswith(".csv")]
    for t in csvs:
        print(f"     {t.get('size', 0) / 1e6:>8.2f} MB  {t['path']}")
    out = {"license": (repo.get("license") or {}).get("spdx_id"), "csv_files": [t["path"] for t in csvs], "files": {}}
    for t in csvs:
        name = Path(t["path"]).name
        if name not in ("NGC.csv", "addendum.csv"):
            continue
        raw_url = f"https://raw.githubusercontent.com/{c['github_repo']}/{repo['default_branch']}/{t['path']}"
        text = sess.read_prefix(raw_url, 6000, respect_robots=False).decode("utf-8", "replace")
        lines = text.splitlines()[:-1]
        delim = csv.Sniffer().sniff(lines[0], delimiters=";,\t").delimiter
        rows = list(csv.DictReader(lines, delimiter=delim))
        print(f"\n  {t['path']}: delimiter {delim!r}, {len(rows[0])} columns")
        print(f"  columns: {list(rows[0].keys())}")
        out["files"][t["path"]] = {"url": raw_url, "delimiter": delim, "columns": list(rows[0].keys()),
                                   "records": show("first rows", rows[:3], maxlen)}
    return out


def inspect_wikipedia(cfg, sess, n, maxlen):
    require_contact(cfg)
    c = cfg["sources"]["wikipedia"]
    api = c["api_url"]
    allowed = sess.robots_allowed(api + "?action=query")
    print(f"  robots.txt allows api.php for our UA: {allowed} "
          "(MediaWiki API use is governed by the API etiquette, not robots.txt)")
    base = {"format": "json", "formatversion": "2", "maxlag": "5"}
    cm = sess.get(api, {**base, "action": "query", "list": "categorymembers", "cmtitle": "Category:Astronomy",
                        "cmtype": "page|subcat", "cmlimit": "10"}, respect_robots=False).json()
    members = cm["query"]["categorymembers"]
    print(f"  categorymembers keys: {list(members[0].keys())}; continue token present: {'continue' in cm}")
    for m in members[:n]:
        print(f"     ns={m['ns']} pageid={m['pageid']} {m['title']}")
    pages = [m["title"] for m in members if m["ns"] == 0][:2]
    ex = sess.get(api, {**base, "action": "query", "prop": "extracts|info|pageprops", "explaintext": "1",
                        "exsectionformat": "plain", "inprop": "url", "titles": "|".join(pages)},
                  respect_robots=False).json()
    print(f"  extracts response top-level keys: {list(ex.keys())}  warnings: {ex.get('warnings')}")
    recs = []
    for p in ex["query"]["pages"]:
        p = dict(p)
        if "extract" in p:
            p["extract_len"] = len(p["extract"])
        recs.append(p)
    return {"categorymembers_fields": list(members[0].keys()), "extract_warnings": ex.get("warnings"),
            "records": show("extract records", recs, maxlen)}


def inspect_nasa(cfg, sess, n, maxlen):
    import trafilatura
    require_contact(cfg)
    base = cfg["sources"]["nasa"]["base_url"]
    raw_dir = path(cfg, "raw") / "nasa"
    sess.robots_allowed(base + "/")
    rtxt = sess.robots_txt.get(base, "")
    sitemaps = [l.split(":", 1)[1].strip() for l in rtxt.splitlines() if l.lower().startswith("sitemap:")]
    print(f"  robots.txt sitemaps: {sitemaps}")
    print("  robots.txt disallow rules: " + str([l for l in rtxt.splitlines() if l.lower().startswith("disallow")][:15]))
    sm_url = sitemaps[0] if sitemaps else base + "/sitemap.xml"
    sm = sess.get(sm_url, cache_dir=raw_dir / "sitemaps")
    root = ET.fromstring(sm.content)
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    kind = root.tag.split("}")[-1]
    locs = [e.text for e in root.findall(".//sm:loc", ns)]
    print(f"  {sm_url}: <{kind}> with {len(locs)} <loc> entries")
    import re
    groups: dict[str, int] = {}
    for l in locs:
        g = re.sub(r"-\d+\.xml$", "", l.rsplit("/", 1)[-1])
        groups[g] = groups.get(g, 0) + 1
    print(f"  sub-sitemap groups (name: n files): {groups}")
    out = {"robots_sitemaps": sitemaps, "sitemap_kind": kind, "n_locs": len(locs), "first_locs": locs[:10]}
    page_urls = locs
    if kind == "sitemapindex":
        child = sess.get(locs[0], cache_dir=raw_dir / "sitemaps")
        croot = ET.fromstring(child.content)
        page_urls = [e.text for e in croot.findall(".//sm:loc", ns)]
        print(f"  child sitemap {locs[0]}: {len(page_urls)} urls; first: {page_urls[:n]}")
        out["child_first_urls"] = page_urls[:10]
    pick = next((u for u in page_urls if "/solar-system/" in u or "/exoplanets/" in u or "/sun/" in u), page_urls[0])
    html = sess.get(pick, cache_dir=raw_dir / "html").text
    doc = trafilatura.bare_extraction(html, url=pick, with_metadata=True, include_comments=False)
    d = doc.as_dict() if hasattr(doc, "as_dict") else dict(doc)
    d["text_len"] = len(d.get("text") or "")
    print(f"  trafilatura on {pick}")
    out["sample_page"] = pick
    out["records"] = show("trafilatura fields", [d], maxlen)
    return out


def inspect_hyg(cfg, sess, n, maxlen):
    c = cfg["sources"]["hyg"]
    api = f"https://api.github.com/repos/{c['github_repo']}"
    repo = sess.get(api, respect_robots=False).json()
    br = repo["default_branch"]
    print(f"  repo license (GitHub API): {(repo.get('license') or {}).get('spdx_id')}  default branch: {br}")
    tree = sess.get(f"{api}/git/trees/{br}", {"recursive": "1"}, respect_robots=False).json()
    blobs = [t for t in tree["tree"] if t["type"] == "blob"]
    for t in blobs:
        if t["path"].lower().endswith((".csv", ".gz", ".md", ".txt")) or "licen" in t["path"].lower():
            print(f"     {t.get('size', 0) / 1e6:>8.2f} MB  {t['path']}")
    out = {"license_api": (repo.get("license") or {}).get("spdx_id"), "branch": br,
           "files": [{"path": t["path"], "size_mb": t.get("size", 0) / 1e6} for t in blobs], "readmes": {}}
    for t in blobs:
        p = t["path"]
        if p.lower().endswith(".md") or "licen" in p.lower():
            txt = sess.get(f"https://raw.githubusercontent.com/{c['github_repo']}/{br}/{p}", respect_robots=False).text
            hits = [l.strip() for l in txt.splitlines()
                    if any(w in l.lower() for w in ("license", "licence", "cc by", "cc-by", "creative commons", "attribution", "sharealike"))]
            print(f"\n  {p} license lines: {hits[:10]}")
            out["readmes"][p] = hits[:20]
    return out


def inspect_wiki_dump(cfg, sess, n, maxlen):
    c = cfg["sources"]["wikipedia"]
    from huggingface_hub import HfApi
    files = [f for f in hf_files(c["dump_repo"]) if f["path"].startswith(c["dump_config"] + "/")]
    print(f"  config {c['dump_config']}:")
    print_files(files, limit=10)
    recs = hf_stream(c["dump_repo"], 3, name=c["dump_config"], split="train")
    for r in recs:
        r["text"] = r["text"][:300]
    info = HfApi().dataset_info(c["dump_repo"])
    return {"files": files, "total_mb": sum(f["size_mb"] for f in files),
            "card_license": (info.card_data or {}).get("license"),
            "records": show("first records (text truncated to 300)", recs, maxlen)}


INSPECTORS = {
    "hyg": inspect_hyg,
    "wiki_dump": inspect_wiki_dump,
    "tokenizer": inspect_tokenizer,
    "orbit": inspect_orbit,
    "nasa": inspect_nasa,
    "wikipedia": inspect_wikipedia,
    "arxiv": inspect_arxiv,
    "general_chat": inspect_general_chat,
    "skyfield": inspect_skyfield,
    "openngc": inspect_openngc,
    "astrobench": inspect_astrobench,
    "astroqa": inspect_astroqa,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(INSPECTORS), help="inspect only these sources")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "urllib3", "huggingface_hub", "fsspec", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_config()
    sess = PoliteSession.from_config(cfg)
    n, maxlen = cfg["inspect"]["n_records"], cfg["inspect"]["max_value_chars"]
    print(f"User-Agent: {sess.user_agent}")
    if not contact_is_set(cfg):
        print("NOTE: contact_email is the placeholder -> NASA and Wikipedia inspections will be refused.")

    results, status = {}, {}
    for name in args.only or INSPECTORS:
        print("\n" + "=" * 100 + f"\n{name.upper()}\n" + "=" * 100)
        t0 = time.time()
        try:
            results[name] = INSPECTORS[name](cfg, sess, n, maxlen)
            status[name] = "OK"
        except ConfigError as e:
            status[name] = f"BLOCKED: {e}"
            results[name] = {"error": str(e)}
            print(f"  BLOCKED: {e}")
        except Exception as e:  # record the exact error, keep inspecting the other sources, exit non-zero
            tb = traceback.format_exc()
            status[name] = f"FAILED: {type(e).__name__}: {e}"
            results[name] = {"error": f"{type(e).__name__}: {e}", "traceback": tb}
            print(f"  FAILED: {type(e).__name__}: {e}\n{tb}")
        print(f"  ({time.time() - t0:.1f}s)")

    out_dir = path(cfg, "raw") / "_inspect"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "inspection.json"
    merged = json.loads(out_file.read_text(encoding="utf-8")) if out_file.exists() else {"status": {}, "results": {}}
    merged["status"].update(status)   # --only reruns update their sources, keep the rest
    merged["results"].update(results)
    out_file.write_text(json.dumps(merged, indent=2, default=str), encoding="utf-8")
    print("\n" + "=" * 100 + "\nSUMMARY")
    for k, v in status.items():
        print(f"  {k:<14} {v[:200]}")
    print(f"\nFull JSON: {out_dir / 'inspection.json'}")
    return 0 if all(v == "OK" for v in status.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
