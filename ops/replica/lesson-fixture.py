# lesson-fixture.py <db.sqlite> <exact.json> [--sample out.json --n 40 --seed 20261031]: read a snapshot copy, write the
# exact-wording fixture (one query per live lesson, its own content). Lesson text stays out of the repository, so the
# exact fixture is derived from the snapshot each time. --sample also draws a set stratified by age and confidence (each
# lesson with its age and confidence) for the paraphrase queries.
import argparse, json, random, sqlite3
from datetime import datetime, timezone
ap = argparse.ArgumentParser(); ap.add_argument("db"); ap.add_argument("exact")
ap.add_argument("--sample"); ap.add_argument("--n", type=int, default=40); ap.add_argument("--seed", type=int, default=20261031)
a = ap.parse_args()
con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
rows = [json.loads(v) for (v,) in con.execute("SELECT value FROM kv WHERE scope = 'mem:lessons' ORDER BY seq")]
live = [l for l in rows if not l.get("deleted")]
json.dump({"queries": [{"query": l["content"], "lessonId": l["id"]} for l in live]}, open(a.exact, "w", encoding="utf-8"))
print(f"exact: {len(live)} live lessons of {len(rows)} rows")
if a.sample:
    now = datetime.now(timezone.utc)
    age = lambda l: (now - datetime.fromisoformat(l["createdAt"].replace("Z", "+00:00"))).days
    strata = {}
    for l in live:
        key = (min(age(l) // 60, 3), "low" if l["confidence"] < 0.3 else "mid" if l["confidence"] < 0.7 else "high")
        strata.setdefault(key, []).append(l)
    rng = random.Random(a.seed)
    for group in strata.values():
        group.sort(key=lambda l: l["id"]); rng.shuffle(group)
    picked = []
    while len(picked) < a.n and any(strata.values()):
        for key in sorted(strata):
            if strata[key] and len(picked) < a.n:
                picked.append(strata[key].pop())
    json.dump({"lessons": [{"lessonId": l["id"], "content": l["content"], "context": l.get("context", ""),
                            "ageDays": age(l), "confidence": l["confidence"]} for l in picked]},
              open(a.sample, "w", encoding="utf-8"), indent=1)
    print(f"sample: {len(picked)} lessons from {len(strata)} strata")
