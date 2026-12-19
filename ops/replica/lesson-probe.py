# lesson-probe.py <fixture.json> <out.jsonl> [--limit 10] [--port 3911]: send every fixture query to a replica's
# smart-search and record the lesson list per query (probe.py discards the body and the head capture holds memory ids).
# A fixture is {"queries": [{"query": ..., "lessonId": optional source lesson}]}. One JSON line per query:
# {"query", "lessonId", "degraded", "lessons": [{"id", "score", "confidence", "similarity", "lexical"}]}, in rank order.
# Exits 1 when a query fails or comes back degraded: that arm measured an outage, not the gate.
import os
import argparse, json, sys, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("fixture"); ap.add_argument("out")
ap.add_argument("--limit", type=int, default=10); ap.add_argument("--port", type=int, default=3911)
a = ap.parse_args()
token = os.getenv("AGENTMEMORY_SECRET")
auth = {"Authorization": f"Bearer {token}"} if token else {}
queries = json.load(open(a.fixture, encoding="utf-8"))["queries"]
bad = 0
with open(a.out, "w", encoding="utf-8") as out:
    for x in queries:
        req = urllib.request.Request(f"http://127.0.0.1:{a.port}/agentmemory/smart-search",
            data=json.dumps({"query": x["query"], "limit": a.limit}).encode(),
            headers={"Content-Type": "application/json", **auth})
        r = json.load(urllib.request.urlopen(req, timeout=300))
        degraded = bool(r.get("lessonsDegraded"))
        bad += degraded
        out.write(json.dumps({"query": x["query"], "lessonId": x.get("lessonId"), "degraded": degraded, "lessons": [
            {k: l.get(k) for k in ("score", "confidence", "similarity")} | {"id": l["lessonId"], "lexical": bool(l.get("lexical"))}
            for l in r.get("lessons", [])]}) + "\n")
        out.flush()
print(f"lesson-probe {a.out}: {len(queries)} queries, {bad} degraded")
sys.exit(1 if bad else 0)
