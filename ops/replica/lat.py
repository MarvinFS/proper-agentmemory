# lat.py <label> <fixture.json> [--limit 10] [--port 3911]: warm pass, then 2 timed passes over the fixture queries.
import os
import argparse, json, statistics, time, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("label"); ap.add_argument("fixture")
ap.add_argument("--limit", type=int, default=10); ap.add_argument("--port", type=int, default=3911)
a = ap.parse_args()
token = os.getenv("AGENTMEMORY_SECRET")
auth = {"Authorization": f"Bearer {token}"} if token else {}
Q = [x["query"] for x in json.load(open(a.fixture, encoding="utf-8"))["queries"]]; ts = []
for run in range(3):
    for q in Q:
        r = urllib.request.Request(f"http://127.0.0.1:{a.port}/agentmemory/smart-search", data=json.dumps({"query": q, "limit": a.limit}).encode(),
            headers={"Content-Type": "application/json", **auth})
        t = time.perf_counter(); urllib.request.urlopen(r, timeout=300).read()
        if run: ts.append((time.perf_counter() - t) * 1000)
ts.sort(); print(f"{a.label} limit {a.limit}: p50 {statistics.median(ts):.0f} ms  p90 {ts[int(.9 * len(ts))]:.0f} ms  n={len(ts)}")
