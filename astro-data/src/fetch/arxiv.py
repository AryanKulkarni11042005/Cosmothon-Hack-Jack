"""arXiv astro-ph abstracts -> data/processed/arxiv.jsonl

Source: librarian-bots/arxiv-metadata-snapshot (11 parquet files, sorted by update_date DESCENDING).
Keep: any category starting with `astro-ph` AND first-version date versions[0].created >= 2020-01-01.
Text = title + "\n\n" + abstract.

Reads parquet row groups directly (pyarrow over HfFileSystem), only the needed columns, and counts the exact
compressed bytes read. Because rows are sorted by update_date desc and created <= update_date, it stops as soon
as a whole row group has update_date < min date (nothing older can qualify).
Resumable: checkpoint = (file index, row group index); output appended per row group, ids deduped on resume.
"""
from __future__ import annotations

import logging
import re
from email.utils import parsedate_to_datetime

from ..common.io import Checkpoint, append_jsonl, iter_jsonl, write_json
from ..common.schema import fill_tokens, make_record, validate
from ._cli import out_dir, parse, state_path

log = logging.getLogger("arxiv")
COLS = ["id", "title", "abstract", "categories", "versions", "update_date", "license", "authors", "doi"]
_WS = re.compile(r"\s+")


def first_created(versions) -> str | None:
    if not versions:
        return None
    return parsedate_to_datetime(versions[0]["created"]).strftime("%Y-%m-%d")


def main():
    args, cfg = parse(__doc__)
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    c = cfg["sources"]["arxiv"]
    cap = c["sample_docs"] if args.sample else c["max_docs"]
    out = out_dir(cfg, "processed", args.sample) / "arxiv.jsonl"
    ck = Checkpoint(state_path(cfg, "arxiv", args.sample),
                    {"file_idx": 0, "rg_idx": 0, "kept": 0, "rows_scanned": 0, "bytes_read": 0, "files_touched": [],
                     "done": False, "stop_reason": None})
    if ck["done"]:
        log.info("already done (%s): %d kept", ck["stop_reason"], ck["kept"])
        return
    seen = {r["id"] for r in iter_jsonl(out)}
    if len(seen) != ck["kept"]:
        log.warning("output has %d ids, checkpoint says %d; trusting output", len(seen), ck["kept"])
        ck["kept"] = len(seen)
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/{c['repo']}/data/*.parquet"))
    min_date = c["min_update_date"]
    tok_name = cfg["tokenizer"]["name"]
    max_bytes = float(c.get("max_transfer_gb", 2.5)) * 1e9
    stop = None
    for fi in range(ck["file_idx"], len(files)):
        with fs.open(files[fi], "rb") as fh:
            pf = pq.ParquetFile(fh)
            md = pf.metadata
            col_idx = [i for i in range(md.num_columns) if md.schema.column(i).name in COLS]
            if files[fi] not in ck["files_touched"]:
                ck["files_touched"].append(files[fi])
            start_rg = ck["rg_idx"] if fi == ck["file_idx"] else 0
            for rg in range(start_rg, md.num_row_groups):
                tbl = pf.read_row_group(rg, columns=COLS)
                ck["bytes_read"] += sum(md.row_group(rg).column(i).total_compressed_size for i in col_idx)
                rows = tbl.to_pylist()
                ck["rows_scanned"] += len(rows)
                batch = []
                for r in rows:
                    if r["id"] in seen:
                        continue
                    cats = (r["categories"] or "").split()
                    if not any(x.startswith(c["category_prefix"]) for x in cats):
                        continue
                    created = first_created(r["versions"])
                    if created is None or created < min_date:
                        continue
                    title = _WS.sub(" ", r["title"] or "").strip()
                    abstract = _WS.sub(" ", r["abstract"] or "").strip()
                    rec = make_record(
                        "arxiv", f"{title}\n\n{abstract}", key=r["id"], url=f"https://arxiv.org/abs/{r['id']}",
                        title=title, license=c["license"],
                        attribution=f"{(r['authors'] or '').strip()[:300]} (arXiv:{r['id']})",
                        meta={"arxiv_id": r["id"], "categories": cats, "first_created": created,
                              "update_date": str(r["update_date"])[:10], "paper_license": r["license"],
                              "doi": r["doi"]})
                    batch.append(rec)
                    seen.add(r["id"])
                    if ck["kept"] + len(batch) >= cap:
                        break
                if batch:
                    fill_tokens(batch, tok_name)
                    for b in batch:
                        validate(b)
                    append_jsonl(out, batch)
                    ck["kept"] += len(batch)
                ck["file_idx"], ck["rg_idx"] = fi, rg + 1
                ck.save()
                newest = max(str(x)[:10] for x in tbl.column("update_date").to_pylist())
                if ck["kept"] >= cap:
                    stop = f"cap {cap} reached"
                    break
                if newest < min_date:
                    stop = f"row group update_date max {newest} < {min_date}; no older row can qualify"
                    break
                if ck["bytes_read"] >= max_bytes:
                    stop = f"transfer ceiling {max_bytes / 1e9:.1f} GB reached before cap (kept {ck['kept']})"
                    break
                log.info("file %d/%d rg %d/%d: kept %d / scanned %d, %.1f MB read", fi + 1, len(files), rg + 1,
                         md.num_row_groups, ck["kept"], ck["rows_scanned"], ck["bytes_read"] / 1e6)
        if stop:
            break
        ck["file_idx"], ck["rg_idx"] = fi + 1, 0
        ck.save()
    ck["done"], ck["stop_reason"] = True, stop or "all files scanned"
    ck.save()
    stats = {k: ck[k] for k in ("kept", "rows_scanned", "bytes_read", "files_touched", "stop_reason")}
    stats["mb_read"] = round(ck["bytes_read"] / 1e6, 1)
    write_json(out.with_suffix(".stats.json"), stats)
    log.info("DONE: %s", stats)


if __name__ == "__main__":
    main()
