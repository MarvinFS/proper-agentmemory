#!/usr/bin/env python3
"""Score the last captured head per query against the fixture, using up to 20 results.
Use --db for labels from an indexable SQLite snapshot or --memory-only for a prefix filter.
Repeat --extra to merge supplemental labels. The fixture takes precedence.
With --strict, missing queries or ungraded results in the top K fail the run.
"""
import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures" / "queries.json"


def load_labels(fixture, extras=()):
    """Return (queries in fixture order, {query: {id: grade}}) with every judged id, 0 included."""
    fx = json.loads(Path(fixture).read_text(encoding="utf-8"))
    graded = {}
    for path in extras:
        for q, labels in json.loads(Path(path).read_text(encoding="utf-8"))["labels"].items():
            graded.setdefault(q, {}).update(labels)
    for item in fx["queries"]:
        graded.setdefault(item["query"], {}).update(item["labels"])
    return [item["query"] for item in fx["queries"]], graded


def keep_prefixes(graded, prefixes=("mem_",)):
    return {q: {i: g for i, g in labels.items() if i.startswith(prefixes)} for q, labels in graded.items()}


def keep_ids_in_db(graded, db):
    con = sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)
    try:
        ids = set()
        for key, raw in con.execute("SELECT key, value FROM kv WHERE scope = 'mem:memories'"):
            try:
                row = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if (isinstance(row, dict) and row.get("id") == key and key
                    and row.get("isLatest") is not False
                    and all(isinstance(row.get(k), str) and row[k] for k in ("title", "content"))
                    and all(row.get(k) is None or isinstance(row[k], list) for k in ("concepts", "files"))):
                ids.add(key)
    finally:
        con.close()
    return {q: {i: g for i, g in labels.items() if i in ids} for q, labels in graded.items()}


def filter_labels(queries, graded, memory_only, db):
    """Return (queries still scorable, filtered labels, report line)."""
    before = graded
    if memory_only:
        graded = keep_prefixes(graded)
    if db:
        graded = keep_ids_in_db(graded, db)
    total = sum(len(before[q]) for q in queries)
    kept = sum(len(graded[q]) for q in queries)
    total2 = sum(g == 2 for q in queries for g in before[q].values())
    kept2 = sum(g == 2 for q in queries for g in graded[q].values())
    scorable = [q for q in queries if any(graded[q].values())]
    no_answer = sum(1 for q in scorable if 2 not in graded[q].values())
    what = " + ".join(filter(None, ["memory-only" if memory_only else "", f"db {db}" if db else ""]))
    report = (f"filter {what}: dropped {total - kept}/{total} labels ({total2 - kept2}/{total2} grade-2), "
              f"{len(queries) - len(scorable)}/{len(queries)} queries (no positive label left); "
              f"{no_answer} kept queries have no grade-2 answer left")
    return scorable, graded, report


def load_pages(capture, point="head"):
    """Last record per query wins; chunk hits count for their parent."""
    pages = {}
    for line in Path(capture).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec["point"] == point:
                pages[rec["query"]] = list(dict.fromkeys(i.split("#", 1)[0] for i in rec["ids"]))
    return pages


def score_query(page, graded_q, k):
    labels = {i: g for i, g in graded_q.items() if g}
    top = page[:k]
    answers = {i for i, g in labels.items() if g == 2}
    dcg = sum((2 ** labels.get(i, 0) - 1) / math.log2(r + 2) for r, i in enumerate(top))
    ideal = sorted(labels.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(r + 2) for r, g in enumerate(ideal))
    first = next((r for r, i in enumerate(page[:20], 1) if i in answers), None)
    return dict(ndcg=dcg / idcg if idcg else 0.0, hits=[i for i in top if i in answers], n2=len(answers),
                rr=1 / first if first else 0.0, missing=[i for i in top if i not in graded_q])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("capture")
    ap.add_argument("k", nargs="?", type=int, default=10)
    ap.add_argument("fixture", nargs="?", type=Path, default=FIXTURE)
    ap.add_argument("--extra", action="append", type=Path, default=[])
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--memory-only", action="store_true")
    ap.add_argument("--db", type=Path)
    a = ap.parse_args()
    if not 1 <= a.k <= 20:
        ap.error("K must be between 1 and 20 for a head capture")
    k = a.k
    queries, graded = load_labels(a.fixture, a.extra)
    if a.memory_only or a.db:
        queries, graded, report = filter_labels(queries, graded, a.memory_only, a.db)
        print(report)
    pages = load_pages(a.capture)
    rows = {q: score_query(pages[q], graded[q], k) for q in queries if q in pages}
    n = len(rows)
    if n == 0:
        print("no captured queries matched the fixture")
        return 1
    unrun = len(queries) - n
    succ = sum(bool(r["hits"]) for r in rows.values())
    found = sum(len(r["hits"]) for r in rows.values())
    total2 = sum(r["n2"] for r in rows.values())
    ungraded = {q: r["missing"] for q, r in rows.items() if r["missing"]}
    print(f"queries {n}/{len(queries)}" + (f" ({unrun} not captured)" if unrun else ""))
    print(f"success@{k} {succ}/{n}   recall@{k} {found}/{total2} = {found / total2 if total2 else 0:.2f}   "
          f"nDCG@{k} {sum(r['ndcg'] for r in rows.values()) / n:.3f}   MRR {sum(r['rr'] for r in rows.values()) / n:.3f}")
    nmiss = sum(map(len, ungraded.values()))
    print(f"ungraded in top {k}: {nmiss} ids in {len(ungraded)} queries")
    if a.strict and (nmiss or unrun):
        if unrun:
            print(f"strict: {unrun} fixture queries not captured")
        if nmiss:
            print(json.dumps(ungraded, ensure_ascii=False, indent=1))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
