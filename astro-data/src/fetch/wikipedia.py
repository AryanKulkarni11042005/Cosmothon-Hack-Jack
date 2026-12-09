"""English Wikipedia -> data/processed/wikipedia.jsonl  (CC BY-SA 4.0)

Phase A (titles, MediaWiki API): breadth-first category crawl from the root categories down to `depth`, using
generator=categorymembers (gcmlimit=500) + prop=pageprops so disambiguation pages are dropped in the same
call. Keeps namespace 0 only. Output: data/raw/wikipedia/titles[_sample].jsonl (pageid, title, root, depth).

Phase B (text, TextExtracts API): one request per article (prop=extracts, explaintext; whole-article extracts
are limited to 1 page per request by the API), at <= 1 req/s. Text is cut at the first trailing reference-type
section (References, External links, See also, Further reading, Notes, Bibliography, ...); section headings are
kept as plain lines. Selection: round-robin across root categories (shallower depth first) until
`max_articles` articles with non-empty text are written.

Resumable: output + checkpoint are flushed every `checkpoint_every` (100) articles and on any exit; on restart,
page ids already in the output are skipped. maxlag errors back off and retry.
--sample: 3 roots at depth 0, 20 articles.
"""
from __future__ import annotations

import logging
import re
import time
from collections import OrderedDict, deque

from ..common.config import require_contact
from ..common.http import PoliteSession
from ..common.io import Checkpoint, append_jsonl, iter_jsonl, write_json
from ..common.schema import fill_tokens, make_record, validate
from ._cli import out_dir, parse, raw_dir, state_path

log = logging.getLogger("wikipedia")
TAIL_SECTIONS = {"references", "external links", "see also", "further reading", "notes", "bibliography",
                 "sources", "citations", "footnotes", "notes and references", "references and notes",
                 "works cited", "literature", "gallery"}
HEADING = re.compile(r"^(={2,6})\s*(.*?)\s*\1\s*$", re.MULTILINE)


def api_get(sess: PoliteSession, url: str, params: dict, max_lag_retries: int = 10) -> dict:
    for attempt in range(max_lag_retries):
        data = sess.get(url, params, respect_robots=False).json()
        err = data.get("error")
        if err and err.get("code") == "maxlag":
            wait = 5 * (attempt + 1)
            log.warning("maxlag (%s); sleeping %ds", err.get("info"), wait)
            time.sleep(wait)
            continue
        if err:
            raise RuntimeError(f"MediaWiki API error for {params}: {err}")
        return data
    raise RuntimeError(f"maxlag persisted after {max_lag_retries} retries for {params}")


def clean_extract(text: str) -> str:
    """Cut at the first trailing reference-type section; turn '== Heading ==' into 'Heading'."""
    for m in HEADING.finditer(text):
        if m.group(2).strip().lower() in TAIL_SECTIONS:
            text = text[:m.start()]
            break
    text = HEADING.sub(lambda m: m.group(2), text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ----------------------------------------------------------------------------- phase A
def crawl_titles(cfg, sess, sample: bool):
    c = cfg["sources"]["wikipedia"]
    raw = raw_dir(cfg, "wikipedia")
    out = raw / ("titles_sample.jsonl" if sample else "titles.jsonl")
    roots = c["root_categories"][:3] if sample else c["root_categories"]
    max_depth = 0 if sample else c["depth"]
    ck = Checkpoint(raw / "_state" / ("crawl_sample.json" if sample else "crawl_full.json"),
                    {"queue": [[f"Category:{r}", 0, r] for r in roots], "visited": [], "requests": 0,
                     "done": False})
    if ck["done"]:
        return out, ck
    seen_pages = {r["pageid"] for r in iter_jsonl(out)}
    visited = set(ck["visited"])
    queue = deque(ck["queue"])
    base = {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5",
            "generator": "categorymembers", "gcmtype": "page|subcat", "gcmlimit": "500",
            "gcmnamespace": "0|14", "prop": "pageprops", "ppprop": "disambiguation"}
    while queue:
        cat, depth, root = queue[0]
        if cat in visited:
            queue.popleft()
            continue
        params, pages_out, subcats = {**base, "gcmtitle": cat}, [], []
        while True:
            data = api_get(sess, c["api_url"], params)
            ck["requests"] += 1
            for p in data.get("query", {}).get("pages", []):
                if p.get("missing"):
                    continue
                if p["ns"] == 14:
                    subcats.append(p["title"])
                elif p["ns"] == 0 and "disambiguation" not in p.get("pageprops", {}) \
                        and p["pageid"] not in seen_pages:
                    seen_pages.add(p["pageid"])
                    pages_out.append({"pageid": p["pageid"], "title": p["title"], "root": root, "depth": depth,
                                      "category": cat})
            if "continue" not in data:
                break
            params = {**base, "gcmtitle": cat, **data["continue"]}
        append_jsonl(out, pages_out)
        if depth < max_depth:
            queue.extend([s, depth + 1, root] for s in subcats if s not in visited)
        visited.add(cat)
        queue.popleft()
        ck["visited"], ck["queue"] = sorted(visited), list(queue)
        ck.save()
        if ck["requests"] % 50 == 0:
            log.info("crawl: %d categories, %d pages, %d queued, %d requests", len(visited), len(seen_pages),
                     len(queue), ck["requests"])
    ck["done"] = True
    ck.save()
    return out, ck


def round_robin(titles: list[dict]) -> list[dict]:
    by_root: "OrderedDict[str, list]" = OrderedDict()
    seen: set[int] = set()
    for t in sorted(titles, key=lambda t: t["depth"]):  # stable: keeps discovery order within a depth
        if t["pageid"] in seen:  # a page listed under several roots/categories is fetched once
            continue
        seen.add(t["pageid"])
        by_root.setdefault(t["root"], []).append(t)
    iters = [deque(v) for v in by_root.values()]
    out = []
    while any(iters):
        for q in iters:
            if q:
                out.append(q.popleft())
    return out


# ----------------------------------------------------------------------------- phase B
def main():
    args, cfg = parse(__doc__)
    require_contact(cfg)
    c = cfg["sources"]["wikipedia"]
    sess = PoliteSession.from_config(cfg)
    cap = c["sample_articles"] if args.sample else c["max_articles"]
    every = c.get("checkpoint_every", 100)

    titles_file, crawl_ck = crawl_titles(cfg, sess, args.sample)
    titles = list(iter_jsonl(titles_file))
    log.info("phase A: %d candidate titles from %d categories (%d API requests)", len(titles),
             len(crawl_ck["visited"]), crawl_ck["requests"])

    out = out_dir(cfg, "processed", args.sample) / "wikipedia.jsonl"
    ck = Checkpoint(state_path(cfg, "wikipedia", args.sample),
                    {"method": "textextracts", "requests": 0, "empty": [], "missing": [], "kept": 0,
                     "done": False})
    if ck.get("method") != "textextracts":
        raise RuntimeError(f"{ck.path} is from a different method; delete it and {out} to restart")
    done_rows = [r["meta"]["pageid"] for r in iter_jsonl(out)]
    done_ids = set(done_rows)
    if len(done_rows) != len(done_ids):
        raise RuntimeError(f"{out} has {len(done_rows) - len(done_ids)} repeated pageids; dedupe it first")
    if ck["done"] and len(done_ids) >= cap:
        log.info("already done: %d articles", len(done_ids))
        return
    ck["done"] = False
    ck["kept"] = len(done_ids)
    if ck.get("dup_resolved") is None:
        ck["dup_resolved"] = []
    skip = set(ck["empty"]) | set(ck["missing"]) | set(ck["dup_resolved"])
    base = {"action": "query", "format": "json", "formatversion": "2", "maxlag": "5", "prop": "extracts|info",
            "explaintext": "1", "exsectionformat": "wiki", "inprop": "url", "redirects": "1"}
    tok_name = cfg["tokenizer"]["name"]
    buf: list[dict] = []

    def flush():
        if buf:
            fill_tokens(buf, tok_name)
            for r in buf:
                validate(r)
            append_jsonl(out, buf)
            ck["kept"] += len(buf)
            buf.clear()
        ck.save()

    t0, n_req0 = time.time(), ck["requests"]
    try:
        for t in round_robin(titles):
            if ck["kept"] + len(buf) >= cap:
                break
            if t["pageid"] in skip or t["pageid"] in done_ids:
                continue
            data = api_get(sess, c["api_url"], {**base, "pageids": str(t["pageid"])})
            ck["requests"] += 1
            pages = data.get("query", {}).get("pages", [])
            if not pages or pages[0].get("missing"):
                ck["missing"].append(t["pageid"])
                continue
            p = pages[0]
            if p["pageid"] in done_ids:  # redirect resolved to a page we already have
                ck["dup_resolved"].append(t["pageid"])
                continue
            text = clean_extract(p.get("extract") or "")
            if not text:
                ck["empty"].append(t["pageid"])
                continue
            url = p.get("canonicalurl") or p.get("fullurl")
            done_ids.add(p["pageid"])
            buf.append(make_record(
                "wikipedia", text, key=str(p["pageid"]), url=url, title=p["title"], license=c["license"],
                attribution=f'Wikipedia contributors, "{p["title"]}", English Wikipedia, '
                            f'revision {p.get("lastrevid")}, {url}',
                meta={"pageid": p["pageid"], "revid": p.get("lastrevid"), "touched": p.get("touched"),
                      "root_category": t["root"], "depth": t["depth"], "category": t["category"],
                      "api_title": t["title"]}))
            if len(buf) >= every:
                flush()
                rate = (ck["requests"] - n_req0) / max(time.time() - t0, 1e-9)
                log.info("kept %d / cap %d  (%.2f req/s, empty %d, missing %d)", ck["kept"], cap, rate,
                         len(ck["empty"]), len(ck["missing"]))
    finally:
        flush()  # never lose fetched articles on interrupt / error
    ck["done"] = True
    ck.save()
    roots: dict[str, int] = {}
    for r in iter_jsonl(out):
        roots[r["meta"]["root_category"]] = roots.get(r["meta"]["root_category"], 0) + 1
    stats = {"candidate_titles": len(titles), "categories_crawled": len(crawl_ck["visited"]),
             "crawl_requests": crawl_ck["requests"], "extract_requests": ck["requests"], "kept": ck["kept"],
             "empty_extracts": len(ck["empty"]), "missing_pages": len(ck["missing"]),
             "redirect_duplicates_skipped": len(ck["dup_resolved"]), "per_root": roots,
             "cap": cap, "cap_hit": ck["kept"] >= cap}
    write_json(out.with_suffix(".stats.json"), stats)
    log.info("DONE: %s", stats)


if __name__ == "__main__":
    main()
