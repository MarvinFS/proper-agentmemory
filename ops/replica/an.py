# Compare ranked captures against the same SQLite snapshot and labels.
import argparse, importlib.util, sys
sys.dont_write_bytecode = True
from math import comb
from pathlib import Path
spec = importlib.util.spec_from_file_location("ps", Path(__file__).resolve().parents[1] / "probe1-score.py")
ps = importlib.util.module_from_spec(spec); spec.loader.exec_module(ps)


def sign_p(better, worse):
    n = better + worse
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(better, worse) + 1)) / 2 ** n)


def score(capture, k, point, Q, G):
    pages = ps.load_pages(capture, point)
    return {q: ps.score_query(pages[q], G[q], k) for q in Q if q in pages}


def line(name, rows, base=None):
    n = len(rows)
    if not n:
        return f"{name}: no scored queries"
    t = (f"{name:28s} nDCG {sum(r['ndcg'] for r in rows.values()) / n:.3f}  "
         f"recall {sum(len(r['hits']) for r in rows.values()) / max(1, sum(r['n2'] for r in rows.values())):.2f}  "
         f"success {sum(bool(r['hits']) for r in rows.values())}/{n}  MRR {sum(r['rr'] for r in rows.values()) / n:.3f}  "
         f"ungraded {sum(len(r['missing']) for r in rows.values())}")
    if base:
        b = sum(1 for q in rows if q in base and rows[q]["ndcg"] > base[q]["ndcg"] + 1e-9)
        w = sum(1 for q in rows if q in base and rows[q]["ndcg"] < base[q]["ndcg"] - 1e-9)
        lost = sum(len(set(base[q]["hits"]) - set(rows[q]["hits"])) for q in rows if q in base)
        t += f"  vs base +{b}/-{w} p={sign_p(b, w):.3f} lost2={lost}"
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("arms", nargs="*")
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--point", default="head")
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--fixture", type=Path, default=ps.FIXTURE)
    ap.add_argument("--extra", action="append", type=Path, default=[])
    a = ap.parse_args()
    if not 1 <= a.k <= 20:
        ap.error("K must be between 1 and 20 for a head capture")
    Q, G = ps.load_labels(a.fixture, a.extra)
    Q, G, report = ps.filter_labels(Q, G, False, a.db)
    print(report)
    if not Q:
        sys.exit("no eligible labels in snapshot")
    runs = [(Path(a.base).stem, score(a.base, a.k, a.point, Q, G))]
    print(line("base " + runs[0][0], runs[0][1]))
    for arm in a.arms:
        runs.append((Path(arm).stem, score(arm, a.k, a.point, Q, G)))
        print(line(runs[-1][0], runs[-1][1], runs[0][1]))
    bad = [n for n, rows in runs if len(rows) < len(Q) or any(r["missing"] for r in rows.values())]
    if bad:
        print("incomplete (ungraded ids or uncaptured queries), not a gate result:", ", ".join(bad))
        sys.exit(1)
