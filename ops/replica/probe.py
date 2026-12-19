# probe.py <fixture.json> [--limit 20] [--port 3911]: send every fixture query to a replica's smart-search.
# The head capture is a fixed 20 rows whatever the limit; score the page size the client really asks for.
import os
import argparse, json, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("fixture")
ap.add_argument("--limit", type=int, default=20); ap.add_argument("--port", type=int, default=3911)
a = ap.parse_args()
token = os.getenv("AGENTMEMORY_SECRET")
auth = {"Authorization": f"Bearer {token}"} if token else {}
Q = [x["query"] for x in json.load(open(a.fixture, encoding="utf-8"))["queries"]]
for q in Q:
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/agentmemory/smart-search", data=json.dumps({"query": q, "limit": a.limit}).encode(),
        headers={"Content-Type": "application/json", **auth})
    urllib.request.urlopen(req, timeout=300).read()
print("probe done", len(Q))
