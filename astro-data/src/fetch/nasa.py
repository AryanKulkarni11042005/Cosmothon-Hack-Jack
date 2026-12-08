"""NASA Science (science.nasa.gov) pages -> data/processed/nasa.jsonl

URL discovery: robots.txt -> wp-sitemap.xml (sitemap index) -> wp-sitemap-posts-<type>-N.xml. Types are taken in
`group_priority` order (topic, mission, exoplanet, page, then post) with first-path-segment allow/deny rules,
until `max_pages` pages are fetched. Extraction: trafilatura (main text + metadata). Image/credit lines
("Credit: ...", figcaptions) are stored in meta.credits; `third_party_flag` is true when the page shows a
copyright notice (© / "copyright"), with the matching snippets in meta.third_party_notices.
Polite: robots.txt checked, 1 req/s, descriptive UA with contact, raw HTML cached (reruns never refetch).
Resumable: fetched/failed URLs are recorded in the checkpoint; output appended per page.
"""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET

from ..common.config import require_contact
from ..common.http import FetchError, PoliteSession, RobotsDisallowed
from ..common.io import Checkpoint, append_jsonl, write_json
from ..common.schema import fill_tokens, make_record, validate
from ._cli import out_dir, parse, raw_dir, state_path

log = logging.getLogger("nasa")
NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
CREDIT_RE = re.compile(r"(?:Image |Video |Photo )?Credits?\s*:\s*([^\n]{2,200})", re.IGNORECASE)
COPYRIGHT_RE = re.compile(r"[^\n]{0,80}(?:©|\(c\)\s*\d{4}|\bcopyright\b)[^\n]{0,80}", re.IGNORECASE)
LICENSE = "NASA content: generally not subject to US copyright (NASA media usage guidelines); third-party items flagged"


def url_ok(url: str, group: str, c: dict) -> bool:
    path = url.split("science.nasa.gov/", 1)[-1].strip("/")
    segs = [s for s in path.split("/") if s]
    if not segs:
        return False
    first = segs[0]
    if first in c["path_deny"]:
        return False
    if group in ("mission", "exoplanet"):
        return True
    return first in c["path_allow"] or (group in ("topic", "page") and len(segs) == 1)


def discover(cfg, sess, sample: bool) -> dict[str, list[str]]:
    c = cfg["sources"]["nasa"]
    cache = raw_dir(cfg, "nasa") / "sitemaps"
    sess.robots_allowed(c["base_url"] + "/")
    rtxt = sess.robots_txt.get(c["base_url"], "")
    maps = [l.split(":", 1)[1].strip() for l in rtxt.splitlines() if l.lower().startswith("sitemap:")]
    if not maps:
        raise RuntimeError("robots.txt lists no sitemap")
    index = [e.text for e in ET.fromstring(sess.get(maps[0], cache_dir=cache).content).findall(".//sm:loc", NS)]
    groups: dict[str, list[str]] = {}
    for g in c["group_priority"]:
        subs = sorted((u for u in index if re.search(rf"wp-sitemap-posts-{re.escape(g)}-\d+\.xml$", u)),
                      key=lambda u: int(re.search(r"-(\d+)\.xml$", u).group(1)))
        if sample:
            subs = subs[:1]
        urls = []
        for su in subs:
            urls += [e.text for e in ET.fromstring(sess.get(su, cache_dir=cache).content).findall(".//sm:loc", NS)]
        groups[g] = {"all": len(urls), "kept": [u for u in urls if url_ok(u, g, c)]}
        log.info("sitemap group %-10s %d sub-sitemaps, %d urls, %d pass path rules", g, len(subs), len(urls),
                 len(groups[g]["kept"]))
    return groups


def extract(html: str, url: str) -> dict | None:
    import trafilatura
    from lxml import html as lh
    doc = trafilatura.bare_extraction(html, url=url, with_metadata=True, include_comments=False,
                                      include_tables=False, favor_precision=True)
    if doc is None:
        return None
    d = doc.as_dict() if hasattr(doc, "as_dict") else dict(doc)
    tree = lh.fromstring(html)
    for bad in tree.xpath("//script|//style|//noscript|//footer|//header|//nav"):
        bad.drop_tree()
    visible = "\n".join(t.strip() for t in tree.itertext() if t.strip())
    captions = [" ".join(fc.text_content().split()) for fc in tree.xpath("//figcaption")]
    credits = sorted({m.strip() for m in CREDIT_RE.findall(visible)} |
                     {c for c in captions if re.search(r"credit", c, re.I)})
    notices = sorted({" ".join(m.split()) for m in COPYRIGHT_RE.findall(visible)})
    return {"text": (d.get("text") or "").strip(), "title": d.get("title"), "date": d.get("date"),
            "author": d.get("author"), "tags": d.get("tags") or [], "description": d.get("description"),
            "image": d.get("image"), "credits": credits[:50], "captions": captions[:50], "notices": notices[:20]}


def main():
    args, cfg = parse(__doc__)
    require_contact(cfg)
    c = cfg["sources"]["nasa"]
    sess = PoliteSession.from_config(cfg)
    cap = c["sample_pages"] if args.sample else c["max_pages"]
    out = out_dir(cfg, "processed", args.sample) / "nasa.jsonl"
    ck = Checkpoint(state_path(cfg, "nasa", args.sample),
                    {"fetched": [], "failed": {}, "empty": [], "kept": 0, "per_group": {}, "done": False})
    if ck["done"]:
        log.info("already done: %d pages", ck["kept"])
        return
    groups = discover(cfg, sess, args.sample)
    quota = dict(c.get("group_quota") or {})
    if args.sample and quota:  # scale quotas down proportionally for the sample cap
        tot = sum(quota.values())
        quota = {g: max(1, round(q * cap / tot)) for g, q in quota.items()}
    spill = c.get("spill_group", "topic")
    # Pass 1: each group up to its quota (dynamic: empty/failed pages don't count). Pass 2: spill to `spill`.
    plan = [(g, u, "quota") for g in c["group_priority"] for u in groups[g]["kept"]]
    plan += [(spill, u, "spill") for u in groups[spill]["kept"]]
    fetched, failed = set(ck["fetched"]), ck["failed"]
    html_cache = raw_dir(cfg, "nasa") / "html"
    tok_name = cfg["tokenizer"]["name"]
    for g, url, phase in plan:
        if ck["kept"] >= cap:
            break
        if quota and phase == "quota" and ck["per_group"].get(g, 0) >= quota.get(g, 0):
            continue
        if url in fetched or url in failed:
            continue
        try:
            html = sess.get(url, cache_dir=html_cache).text
        except (FetchError, RobotsDisallowed) as e:
            failed[url] = f"{type(e).__name__}: {e}"[:300]
            log.warning("FAILED %s: %s", url, failed[url])
            ck.save()
            continue
        ex = extract(html, url)
        fetched.add(url)
        ck["fetched"] = sorted(fetched)
        if ex is None or not ex["text"]:
            ck["empty"].append(url)
            ck.save()
            continue
        rec = make_record(
            "nasa", ex["text"], key=url, url=url, title=ex["title"], license=LICENSE,
            attribution=f"NASA Science, \"{ex['title']}\", {url}" + (f" ({ex['author']})" if ex["author"] else ""),
            third_party_flag=bool(ex["notices"]),
            meta={"sitemap_group": g, "date": ex["date"], "author": ex["author"], "tags": ex["tags"],
                  "description": ex["description"], "image": ex["image"], "credits": ex["credits"],
                  "third_party_notices": ex["notices"]})
        fill_tokens([rec], tok_name)
        validate(rec)
        append_jsonl(out, [rec])
        ck["kept"] += 1
        ck["per_group"][g] = ck["per_group"].get(g, 0) + 1
        ck.save()
        if ck["kept"] % 50 == 0:
            log.info("kept %d / cap %d; per group %s; failed %d", ck["kept"], cap, ck["per_group"], len(failed))
    ck["done"] = True
    ck.save()
    stats = {"kept": ck["kept"], "per_group": ck["per_group"], "quota": quota, "failed": len(failed),
             "empty": len(ck["empty"]),
             "candidates": {g: {"all": v["all"], "pass_rules": len(v["kept"])} for g, v in groups.items()},
             "third_party_flagged": None}
    from ..common.io import iter_jsonl
    stats["third_party_flagged"] = sum(r["third_party_flag"] for r in iter_jsonl(out))
    write_json(out.with_suffix(".stats.json"), stats)
    log.info("DONE: %s", stats)


if __name__ == "__main__":
    main()
