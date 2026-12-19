#!/usr/bin/env python3
"""Time the sample queries on a local daemon or the optional local embedding service."""
from pathlib import Path
import os
import argparse
import concurrent.futures as cf
import json
import statistics
import time
import urllib.request

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "queries.json"

def post(url, body, headers=None, timeout=300):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    t = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return (time.perf_counter() - t) * 1000, data


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def summary(name, xs):
    print(f"  {name}: n={len(xs)} p50={statistics.median(xs):.0f}ms p90={pct(xs, 90):.0f}ms "
          f"min={min(xs):.0f} max={max(xs):.0f}", flush=True)


def e2e():
    print(f"== E2E smart-search, limit {ARGS.limit}, {len(QUERIES)} queries x {ARGS.runs} runs", flush=True)
    secret = os.getenv("AGENTMEMORY_SECRET")
    hdr = {"Authorization": f"Bearer {secret}"} if secret else {}
    times = []
    for run in range(1, ARGS.runs + 1):
        for q in QUERIES:
            ms, data = post(f"http://127.0.0.1:{ARGS.port}/agentmemory/smart-search",
                            {"query": q, "limit": ARGS.limit}, hdr)
            n = len(data.get("results", [])) if isinstance(data, dict) else -1
            print(f"  run{run} {ms:7.0f}ms results={n}  {q[:50]}", flush=True)
            times.append(ms)
    summary("e2e", times)


def embed():
    print("== Embed leg, nano", flush=True)
    url = "http://127.0.0.1:8901/v1/embeddings"
    model = "voyage-4-nano"
    post(url, {"model": model, "input": ["warmup"]})
    qs = QUERIES[:6]
    single, conc, batch = [], [], []
    for _ in range(5):
        single.append(post(url, {"model": model, "input": [qs[0]]})[0])
        t = time.perf_counter()
        with cf.ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda q: post(url, {"model": model, "input": [q]}), qs))
        conc.append((time.perf_counter() - t) * 1000)
        batch.append(post(url, {"model": model, "input": qs})[0])
    summary("1 query", single)
    summary("6 concurrent singles (wall)", conc)
    summary("one 6-input batch", batch)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("what", nargs="?", default="e2e", choices=["e2e", "embed", "all"])
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--port", type=int, default=3111)
    ap.add_argument("--fixture", type=Path, default=FIXTURE)
    ARGS = ap.parse_args()
    QUERIES = [row["query"] for row in json.loads(ARGS.fixture.read_text(encoding="utf-8"))["queries"]]
    for name, fn in (("embed", embed), ("e2e", e2e)):
        if ARGS.what in (name, "all"):
            fn()
