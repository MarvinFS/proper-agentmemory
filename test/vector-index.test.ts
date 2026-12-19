import { describe, it, expect, beforeEach } from "vitest";
import { VectorIndex, parentIdOf } from "../src/state/vector-index.js";

// Deterministic LCG so a failure reproduces.
function rng(seed: number) {
  let s = seed;
  return () => ((s = (s * 1103515245 + 12345) % 2147483648) / 2147483648) - 0.5;
}
function vec(r: () => number, d: number) {
  const v = new Float32Array(d);
  for (let i = 0; i < d; i++) v[i] = r();
  return v;
}

const v = (...xs: number[]) => new Float32Array(xs);

describe("VectorIndex", () => {
  it("fills the page even when one parent has 400 higher scoring chunks", () => {
    for (let i = 0; i < 400; i++) index.add("large#" + i, "memory", v(1, 0));
    for (let i = 1; i <= 30; i++) index.add("mem_" + i, "memory", v(1, i));
    expect(index.search(v(1, 0), 10).map(hit => hit.obsId)).toEqual([
      "large", ...Array.from({ length: 9 }, (_, i) => "mem_" + (i + 1)),
    ]);
  });

  it("matches the best score per parent and preserves the winning chunk session on ties", () => {
    index.add("a#0", "low", v(0, 1));
    index.add("b#0", "first", v(1, 0));
    index.add("a#1", "second", v(1, 0));
    index.add("a#2", "later", v(1, 0));
    expect(index.search(v(1, 0), 2)).toEqual([
      { obsId: "b", sessionId: "first", score: 1 },
      { obsId: "a", sessionId: "second", score: 1 },
    ]);
  });

  let index: VectorIndex;

  beforeEach(() => {
    index = new VectorIndex();
  });

  it("starts empty", () => {
    expect(index.size).toBe(0);
  });

  it("adds and retrieves vectors", () => {
    index.add("obs_1", "ses_1", new Float32Array([0.1, 0.2, 0.3]));
    expect(index.size).toBe(1);
  });

  it("removes a vector", () => {
    index.add("obs_1", "ses_1", new Float32Array([0.1, 0.2, 0.3]));
    index.remove("obs_1");
    expect(index.size).toBe(0);
  });

  it("returns empty array when searching empty index", () => {
    const results = index.search(new Float32Array([0.1, 0.2, 0.3]));
    expect(results).toEqual([]);
  });

  it("returns results sorted by cosine similarity", () => {
    index.add("obs_close", "ses_1", new Float32Array([1, 0, 0]));
    index.add("obs_far", "ses_1", new Float32Array([0, 1, 0]));
    index.add("obs_medium", "ses_1", new Float32Array([0.7, 0.7, 0]));

    const results = index.search(new Float32Array([1, 0, 0]));
    expect(results[0].obsId).toBe("obs_close");
    expect(results[0].score).toBeCloseTo(1.0, 5);
    expect(results[1].obsId).toBe("obs_medium");
    expect(results[2].obsId).toBe("obs_far");
    expect(results[2].score).toBeCloseTo(0.0, 5);
  });

  it("respects the limit parameter", () => {
    for (let i = 0; i < 10; i++) {
      index.add(`obs_${i}`, "ses_1", new Float32Array([i * 0.1, 0.5, 0.5]));
    }
    const results = index.search(new Float32Array([0.9, 0.5, 0.5]), 3);
    expect(results.length).toBe(3);
  });

  it("clears all vectors", () => {
    index.add("obs_1", "ses_1", new Float32Array([0.1, 0.2, 0.3]));
    index.add("obs_2", "ses_1", new Float32Array([0.4, 0.5, 0.6]));
    index.clear();
    expect(index.size).toBe(0);
    expect(index.search(new Float32Array([0.1, 0.2, 0.3]))).toEqual([]);
  });

  it("handles zero vectors without error", () => {
    index.add("obs_zero", "ses_1", new Float32Array([0, 0, 0]));
    const results = index.search(new Float32Array([1, 0, 0]));
    expect(results[0].score).toBe(0);
  });
});

describe("VectorIndex.search scoring", () => {
  // The pre-2026-09-26 single-loop cosine, kept here as the reference.
  function oldCosine(a: Float32Array, b: Float32Array) {
    if (a.length !== b.length) return 0;
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) {
      dot += a[i] * b[i];
      na += a[i] * a[i];
      nb += b[i] * b[i];
    }
    const denom = Math.sqrt(na) * Math.sqrt(nb);
    return denom === 0 ? 0 : dot / denom;
  }

  it("scores equal the old single-loop cosine bit for bit", () => {
    const r = rng(11);
    const idx = new VectorIndex();
    const stored: Array<[string, Float32Array]> = [];
    for (let i = 0; i < 50; i++) {
      const v = vec(r, 128);
      idx.add(`obs_${i}`, "ses", v);
      stored.push([`obs_${i}`, v]);
    }
    const qs = [vec(r, 128), vec(r, 128), vec(r, 128)];
    qs.forEach((q) => {
      const hits = idx.search(q, 50);
      expect(hits).toHaveLength(50);
      for (const hit of hits) {
        const v = stored.find(([id]) => id === hit.obsId)![1];
        expect(hit.score).toBe(oldCosine(q, v));
      }
    });
  });

  it("scores a dimension mismatch as 0 without reading past the vector", () => {
    const idx = new VectorIndex();
    idx.add("obs_a", "ses", new Float32Array([1, 0, 0]));
    idx.add("obs_b", "ses", new Float32Array([1, 0]));
    const hitsA = idx.search(new Float32Array([1, 0, 0]), 10);
    const hitsB = idx.search(new Float32Array([0, 1, 0]), 10);
    expect(hitsA.find((h) => h.obsId === "obs_b")!.score).toBe(0);
    expect(hitsB.find((h) => h.obsId === "obs_b")!.score).toBe(0);
    expect(hitsA.find((h) => h.obsId === "obs_a")!.score).toBe(1);
  });
});

describe("VectorIndex top-K tie order", () => {
  // Reference: the pre-2026-09-26 sort-per-replacement keeper verbatim.
  function oldKeeper(
    rows: Array<[string, Float32Array]>,
    q: Float32Array,
    limit: number,
    cos: (a: Float32Array, b: Float32Array) => number,
  ) {
    const results: Array<{ obsId: string; sessionId: string; score: number }> = [];
    let minScore = -Infinity;
    rows.forEach(([obsId, v], i) => {
      const score = cos(q, v);
      const sessionId = `ses_${i % 4}`;
      if (results.length < limit) {
        results.push({ obsId, sessionId, score });
        if (results.length === limit) {
          results.sort((a, b) => a.score - b.score);
          minScore = results[0].score;
        }
      } else if (score > minScore) {
        results[0] = { obsId, sessionId, score };
        results.sort((a, b) => a.score - b.score);
        minScore = results[0].score;
      }
    });
    results.sort((a, b) => b.score - a.score);
    return results.slice(0, limit);
  }
  const cos = (a: Float32Array, b: Float32Array) => {
    let d = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return d / (Math.sqrt(na) * Math.sqrt(nb));
  };

  it("matches the old sort-per-replacement keeper, ties included", () => {
    // Few distinct vectors, many duplicates: lots of exactly equal scores.
    const base = [
      [1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 1], [0.5, 0.2, 0.9],
    ].map((v) => new Float32Array(v));
    const idx = new VectorIndex();
    const rows: Array<[string, Float32Array]> = [];
    for (let i = 0; i < 120; i++) {
      const v = base[(i * 7) % base.length];
      idx.add(`obs_${i}`, `ses_${i % 4}`, v);
      rows.push([`obs_${i}`, v]);
    }
    const q = new Float32Array([0.9, 0.3, 0.4]);
    for (const limit of [1, 3, 7, 20]) {
      expect(idx.search(q, limit)).toEqual(oldKeeper(rows, q, limit, cos));
    }
  });

  // Distinct scores in arrival order force hundreds of mid-window
  // replacements, which the tie-heavy case above barely exercises.
  it("matches the old keeper when most rows replace into the window", () => {
    const r = rng(23);
    const idx = new VectorIndex();
    const rows: Array<[string, Float32Array]> = [];
    for (let i = 0; i < 600; i++) {
      const v = vec(r, 16);
      idx.add(`obs_${i}`, `ses_${i % 4}`, v);
      rows.push([`obs_${i}`, v]);
    }
    for (const q of [vec(r, 16), vec(r, 16), vec(r, 16)]) {
      for (const limit of [2, 10, 50, 150]) {
        expect(idx.search(q, limit)).toEqual(oldKeeper(rows, q, limit, cos));
      }
    }
  });
});

describe("VectorIndex chunk handling", () => {
  it("parentIdOf strips the chunk suffix and leaves bare ids alone", () => {
    expect(parentIdOf("mem_abc_123#7")).toBe("mem_abc_123");
    expect(parentIdOf("mem_abc_123")).toBe("mem_abc_123");
    expect(parentIdOf("obs_x#0")).toBe("obs_x");
  });

  it("collapses chunks to one row per parent carrying the best chunk score", () => {
    const idx = new VectorIndex();
    // Chunk 1 is the on-topic section; chunks 0 and 2 are off-topic.
    idx.add("mem_a#0", "memory", v(0, 1));
    idx.add("mem_a#1", "memory", v(1, 0));
    idx.add("mem_a#2", "memory", v(0, 1));
    idx.add("obs_b", "ses_1", v(0.7071, 0.7071));

    const hits = idx.search(v(1, 0), 10);

    expect(hits.map((h) => h.obsId)).toEqual(["mem_a", "obs_b"]);
    // Best chunk wins, not the average and not the last one seen.
    expect(hits[0].score).toBeCloseTo(1, 6);
  });

  it("remove(parent) drops every parent#* chunk", () => {
    const idx = new VectorIndex();
    idx.add("mem_a#0", "memory", v(1, 0));
    idx.add("mem_a#1", "memory", v(1, 0));
    idx.add("mem_b", "memory", v(1, 0));
    expect(idx.size).toBe(3);

    idx.remove("mem_a");

    expect(idx.size).toBe(1);
    expect(idx.search(v(1, 0), 10).map((h) => h.obsId)).toEqual(["mem_b"]);
  });

  it("a chunked index returns parent ids, never chunk ids", () => {
    const idx = new VectorIndex();
    idx.add("mem_a#0", "memory", v(0, 1));
    idx.add("mem_a#1", "memory", v(1, 0));

    const hits = idx.search(v(1, 0), 5);

    expect(hits).toHaveLength(1);
    expect(hits[0].obsId).toBe("mem_a");
    expect(hits[0].obsId).not.toContain("#");
  });

  it("re-adding a parent as a single vector drops its stale chunks", () => {
    const idx = new VectorIndex();
    idx.add("mem_a#0", "memory", v(1, 0));
    idx.add("mem_a#1", "memory", v(1, 0));
    expect(idx.size).toBe(2);

    idx.add("mem_a", "memory", v(0, 1)); // now a single-chunk document

    expect(idx.size).toBe(1);
    const hits = idx.search(v(1, 0), 5);
    // The stale chunks pointed at (1,0); if they survived they would win.
    expect(hits).toHaveLength(1);
    expect(hits[0].score).toBeCloseTo(0, 6);
  });

  it("keeps chunk bookkeeping when hydrated from persisted rows", () => {
    const restored = new VectorIndex();
    restored.hydrate([
      { id: "mem_a#0", sessionId: "memory", embedding: v(0, 1) },
      { id: "mem_a#1", sessionId: "memory", embedding: v(1, 0) },
    ]);

    expect(restored.search(v(1, 0), 5).map((h) => h.obsId)).toEqual(["mem_a"]);
    restored.remove("mem_a");
    expect(restored.size).toBe(0);
  });

  it("does not over-fetch or collapse when the index holds no chunks", () => {
    const idx = new VectorIndex();
    for (let i = 0; i < 10; i++) idx.add(`obs_${i}`, "ses_1", v(1, i / 100));

    const hits = idx.search(v(1, 0), 3);

    expect(hits).toHaveLength(3);
    expect(hits.every((h) => !h.obsId.includes("#"))).toBe(true);
  });
});

describe("VectorIndex.validateDimensions", () => {
  it("reports no mismatches and an empty dim set on an empty index", () => {
    const result = new VectorIndex().validateDimensions(384);
    expect(result.mismatches).toEqual([]);
    expect(Array.from(result.seenDimensions)).toEqual([]);
  });

  it("reports no mismatches when every vector matches the expected dimension", () => {
    const idx = new VectorIndex();
    idx.add("o1", "s1", new Float32Array(384));
    idx.add("o2", "s1", new Float32Array(384));
    const result = idx.validateDimensions(384);
    expect(result.mismatches).toEqual([]);
    expect(Array.from(result.seenDimensions)).toEqual([384]);
  });

  it("reports every wrong-dimension vector, not just the first", () => {
    const idx = new VectorIndex();
    idx.add("good1", "s1", new Float32Array(384));
    idx.add("bad1", "s1", new Float32Array(1536));
    idx.add("good2", "s1", new Float32Array(384));
    idx.add("bad2", "s1", new Float32Array(768));
    const result = idx.validateDimensions(384);
    expect(result.mismatches).toHaveLength(2);
    expect(result.mismatches.map((m) => m.obsId).sort()).toEqual(["bad1", "bad2"]);
    expect(Array.from(result.seenDimensions).sort((a, b) => a - b)).toEqual([
      384, 768, 1536,
    ]);
  });

  it("flags every entry when the entire index has the wrong dimension", () => {
    const idx = new VectorIndex();
    idx.add("o1", "s1", new Float32Array(384));
    idx.add("o2", "s1", new Float32Array(384));
    const result = idx.validateDimensions(1536);
    expect(result.mismatches).toHaveLength(2);
    expect(Array.from(result.seenDimensions)).toEqual([384]);
  });
});
