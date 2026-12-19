# Score a separate daemon capture for each gate configuration. Offline threshold
# changes cannot reproduce matches on combinations of rare query terms.
# A grades file is {"labels": {query: {lesson id: 0|1|2}}}: 2 answers the query, 1 useful context, 0 unrelated.
import argparse, json
from collections import defaultdict


def load(path):
    with open(path, encoding="utf-8") as capture:
        rows = [json.loads(line) for line in capture]
    if not rows:
        raise SystemExit(f"{path}: empty capture")
    degraded = sum(bool(r.get("degraded")) for r in rows)
    if degraded:
        raise SystemExit(f"{path}: {degraded} degraded rows, this capture measured an outage")
    return rows


def probe_stats(rows, grades, k, ungraded):
    n = {2: 0, 1: 0, 0: 0, None: 0}
    answering = shown = none = noise_only = 0
    for row in rows:
        top = row["lessons"][:k]
        shown += len(top)
        none += not top
        got = [grades.get(row["query"], {}).get(l["id"]) for l in top]
        for g in got:
            n[g] += 1
        answering += 2 in got
        noise_only += bool(top) and not any(got)
        for l, g in zip(top, got):
            if g is None:
                ungraded[row["query"]].add(l["id"])
    judged = n[2] + n[1] + n[0]
    return {"answering_queries": answering, "answers": n[2], "useful": n[1], "unrelated": n[0], "ungraded": n[None],
            "unrelated_share": round(n[0] / judged, 3) if judged else None,
            "shown_per_query": round(shown / len(rows), 2), "queries_none": none,
            "queries_only_unrelated": noise_only}


def retrieval(rows, k):
    found = 0
    misses = []
    for row in rows:
        ids = [l["id"] for l in row["lessons"][:k]]
        if row["lessonId"] in ids:
            found += 1
        else:
            misses.append(row["lessonId"])
    return found, len(rows), misses


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe"); ap.add_argument("--exact"); ap.add_argument("--para")
    ap.add_argument("--grades", action="append", default=[])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--ungraded")
    a = ap.parse_args()
    if a.k < 1 or not (a.probe or a.exact or a.para):
        ap.error("supply a capture and a positive K")
    grades = defaultdict(dict)
    for path in a.grades:
        with open(path, encoding="utf-8") as source:
            for q, labels in json.load(source)["labels"].items():
                grades[q].update(labels)
    probe = load(a.probe) if a.probe else None
    exact = load(a.exact) if a.exact else None
    para = load(a.para) if a.para else None
    ungraded = defaultdict(set)
    out = {}
    if probe:
        out["probe"] = probe_stats(probe, grades, a.k, ungraded)
    for name, rows in (("exact", exact), ("paraphrase", para)):
        if rows:
            found, total, misses = retrieval(rows, a.k)
            out[name] = {"found": found, "of": total, "misses": misses[:20]}
    print(json.dumps(out))
    if a.ungraded:
        with open(a.ungraded, "w", encoding="utf-8") as f:
            json.dump({q: sorted(ids) for q, ids in ungraded.items()}, f, indent=1)
        print(f"ungraded pairs: {sum(len(v) for v in ungraded.values())} -> {a.ungraded}")
