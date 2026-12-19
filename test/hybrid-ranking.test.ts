import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { HybridSearch } from "../src/state/hybrid-search.js";
import { SearchIndex } from "../src/state/search-index.js";
import { VectorIndex } from "../src/state/vector-index.js";
import { KV } from "../src/state/schema.js";
import type { CompressedObservation, EmbeddingProvider, Memory } from "../src/types.js";
import { makeMemory, mockKV } from "./helpers/mocks.js";

const KNOBS = [
  "AGENTMEMORY_FUSION_MODE",
  "AGENTMEMORY_RETRIEVAL_DEPTH",
  "AGENTMEMORY_RRF_K",
  "AGENTMEMORY_VECTOR_MIN_SIMILARITY",
] as const;

function obs(
  id: string,
  sessionId: string,
  narrative: string,
): CompressedObservation {
  return {
    id,
    sessionId,
    timestamp: new Date().toISOString(),
    title: id,
    facts: [],
    narrative,
    concepts: [],
    files: [],
  };
}

// Every search hit resolves through KV.memories only, so each indexed doc is
// backed by a memory row under the same id. The index doc keeps its own
// sessionId.
function backingMemory(doc: CompressedObservation): Memory {
  return makeMemory({
    id: doc.id,
    createdAt: doc.timestamp,
    updatedAt: doc.timestamp,
    title: doc.title,
    content: doc.narrative,
    sessionIds: doc.sessionId === "memory" ? [] : [doc.sessionId],
    strength: 7,
  });
}

// Deterministic 2-d embedder: the query and doc A point the same way,
// doc B is orthogonal. Lets the fused arithmetic be asserted exactly.
const embedder: EmbeddingProvider = {
  name: "test",
  dimensions: 2,
  embed: async () => new Float32Array([1, 0]),
  embedBatch: async (t: string[]) => t.map(() => new Float32Array([1, 0])),
};

describe("hybrid ranking knobs", () => {
  const saved: Record<string, string | undefined> = {};
  let kv: ReturnType<typeof mockKV>;

  beforeEach(() => {
    for (const k of KNOBS) {
      saved[k] = process.env[k];
      delete process.env[k];
    }
    kv = mockKV();
  });
  const put = (doc: CompressedObservation) =>
    kv.set(KV.memories, doc.id, backingMemory(doc));
  afterEach(() => {
    for (const k of KNOBS) {
      if (saved[k] === undefined) delete process.env[k];
      else process.env[k] = saved[k]!;
    }
  });

  // Two docs, both in BM25 and both in the vector index. Doc A wins BM25
  // (higher tf in a shorter doc); both are cosine-1 against the query.
  async function twoDocFixture() {
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();
    const a = obs("obs_a", "ses_1", "kappa kappa kappa");
    const b = obs("obs_b", "ses_2", "kappa lambda mu nu xi omicron pi rho");
    for (const o of [a, b]) {
      bm25.add(o);
      vector.add(o.id, o.sessionId, new Float32Array([1, 0]));
      await put(o);
    }
    return { bm25, vector };
  }

  it("CC is the default and fuses zero-anchored BM25 with anchored cosine", async () => {
    const { bm25, vector } = await twoDocFixture();
    const hybrid = new HybridSearch(bm25, vector, embedder, kv as never);
    const results = await hybrid.search("kappa", 10);

    expect(results.map((r) => r.observation.id)).toEqual(["obs_a", "obs_b"]);
    // obs_a is top in both legs: 0.4 * 1 + 0.6 * 1 = 1
    expect(results[0].combinedScore).toBeCloseTo(1.0, 12);
    // obs_b shares cosine=1.0 (vNorm=1) and scales BM25 proportionally to obs_a
    const expectedB = 0.4 * (results[1].bm25Score / results[0].bm25Score) + 0.6 * 1.0;
    expect(results[1].combinedScore).toBeCloseTo(expectedB, 12);
    expect(results[0].combinedScore).toBeGreaterThan(results[1].combinedScore);
  });

  it("AGENTMEMORY_FUSION_MODE=rrf uses K=60 by default", async () => {
    process.env.AGENTMEMORY_FUSION_MODE = "rrf";
    const { bm25, vector } = await twoDocFixture();
    const hybrid = new HybridSearch(bm25, vector, embedder, kv as never);
    const results = await hybrid.search("kappa", 10);

    expect(results.map((r) => r.observation.id)).toEqual(["obs_a", "obs_b"]);
    // rank 1 in both legs: 0.4/(60+1) + 0.6/(60+1) === 1/61
    expect(results[0].combinedScore).toBe(0.4 * (1 / 61) + 0.6 * (1 / 61));
    // rank 2 in BM25, rank 2 in vector (ties break on insertion order)
    expect(results[1].combinedScore).toBe(0.4 * (1 / 62) + 0.6 * (1 / 62));
  });

  it("AGENTMEMORY_RRF_K changes the rank constant in rrf mode", async () => {
    process.env.AGENTMEMORY_FUSION_MODE = "rrf";
    process.env.AGENTMEMORY_RRF_K = "10";
    const { bm25, vector } = await twoDocFixture();
    const hybrid = new HybridSearch(bm25, vector, embedder, kv as never);
    const results = await hybrid.search("kappa", 10);

    expect(results[0].combinedScore).toBe(0.4 * (1 / 11) + 0.6 * (1 / 11));
    // Smaller K sharpens the gap between adjacent ranks — that is the
    // whole point of exposing it.
    const gapK10 = results[0].combinedScore - results[1].combinedScore;
    expect(gapK10).toBeGreaterThan(1 / 61 - 1 / 62);
  });

  it("rejects unknown AGENTMEMORY_FUSION_MODE values", async () => {
    process.env.AGENTMEMORY_FUSION_MODE = "dbsf";
    const { bm25, vector } = await twoDocFixture();
    const hybrid = new HybridSearch(bm25, vector, embedder, kv as never);
    await expect(hybrid.search("kappa", 10)).rejects.toThrow(/AGENTMEMORY_FUSION_MODE/);
  });

  // 12 memories all sharing sessionId "memory" plus 30 observations
  // spread over 10 sessions.
  async function crowdedFixture() {
    const bm25 = new SearchIndex();
    for (let i = 0; i < 12; i++) {
      const m = obs(`mem_${i}`, "memory", "kappa kappa kappa kappa");
      bm25.add(m);
      await put(m);
    }
    for (let s = 0; s < 10; s++) {
      for (let i = 0; i < 3; i++) {
        const o = obs(`obs_${s}_${i}`, `ses_${s}`, "kappa lambda mu");
        bm25.add(o);
        await put(o);
      }
    }
    return bm25;
  }

  it("has no per-session cap: every strong memory makes the page", async () => {
    const bm25 = await crowdedFixture();
    const results = await new HybridSearch(bm25, null, null, kv as never)
      .search("kappa", 20);

    expect(results).toHaveLength(20);
    expect(results.filter((r) => r.sessionId === "memory")).toHaveLength(12);
  });

  it("returns results in descending combinedScore", async () => {
    const bm25 = await crowdedFixture();
    const results = await new HybridSearch(bm25, null, null, kv as never)
      .search("kappa", 25);

    for (let i = 1; i < results.length; i++) {
      expect(results[i - 1].combinedScore).toBeGreaterThanOrEqual(
        results[i].combinedScore,
      );
    }
  });

  it("finds a doc that is deep in the vector leg even at a small limit in cc mode", async () => {
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();
    for (let i = 0; i < 80; i++) {
      const o = obs(`obs_${i}`, `ses_${i}`, "lambda mu nu xi omicron");
      bm25.add(o);
      vector.add(o.id, o.sessionId, vecWithCosine(0.9 - i * 0.002));
      await put(o);
    }
    const target = obs("obs_target", "ses_target", "kappa kappa kappa");
    bm25.add(target);
    // Genuine semantic match sitting deep at vector rank 81 (outside limit*2=10).
    vector.add(target.id, target.sessionId, vecWithCosine(0.55));
    await put(target);

    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search("kappa", 5);
    expect(results.map((r) => r.observation.id)).toContain("obs_target");

    process.env.AGENTMEMORY_RETRIEVAL_DEPTH = "0";
    const shallow = await new HybridSearch(bm25, vector, embedder, kv as never).search("kappa", 5);
    expect(shallow.map((r) => r.observation.id)).not.toContain("obs_target");
  });

  it("finds a doc that is deep in the vector leg even at a small limit in rrf mode", async () => {
    process.env.AGENTMEMORY_FUSION_MODE = "rrf";
    // The defect: both legs were fetched at `limit * 2`, so a document strong
    // in BM25 but deep in the vector leg fell outside the vector fetch at
    // small limits. Under RRF that is unrecoverable — the vector term is
    // worth up to 0.6/61 while the entire BM25 term tops out at 0.4/61 — so
    // results were non-monotonic in `limit`: absent at 15, rank 5 at 60.
    // 80 filler docs, each a weaker BM25 match than the target and each
    // nearer in the vector leg. The target is the BEST lexical match but sits
    // at vector rank 81 — far outside `limit * 2` for a small limit.
    async function deepFixture() {
      const bm25 = new SearchIndex();
      const vector = new VectorIndex();
      for (let i = 0; i < 80; i++) {
        const o = obs(`obs_${i}`, `ses_${i}`, "lambda mu nu xi omicron");
        bm25.add(o);
        const angle = ((i + 1) / 400) * Math.PI;
        vector.add(o.id, o.sessionId, new Float32Array([Math.cos(angle), Math.sin(angle)]));
        await put(o);
      }
      const target = obs("obs_target", "ses_target", "kappa kappa kappa");
      bm25.add(target);
      // Orthogonal to the query — dead last in the vector leg.
      vector.add(target.id, target.sessionId, new Float32Array([0, 1]));
      await put(target);
      return { bm25, vector };
    }

    const { bm25, vector } = await deepFixture();
    const results = await new HybridSearch(
      bm25,
      vector,
      embedder,
      kv as never,
    ).search("kappa", 5);

    // Under the old `limit * 2` fetch the vector leg saw only the 10 nearest
    // vectors, so obs_target was absent from it and could not compete.
    expect(results.map((r) => r.observation.id)).toContain("obs_target");
  });

  it("AGENTMEMORY_RETRIEVAL_DEPTH=0 restores the limit*2 fetch in rrf mode", async () => {
    process.env.AGENTMEMORY_FUSION_MODE = "rrf";
    process.env.AGENTMEMORY_RETRIEVAL_DEPTH = "0";
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();
    for (let i = 0; i < 80; i++) {
      const o = obs(`obs_${i}`, `ses_${i}`, "lambda mu nu xi omicron");
      bm25.add(o);
      const angle = ((i + 1) / 400) * Math.PI;
      vector.add(o.id, o.sessionId, new Float32Array([Math.cos(angle), Math.sin(angle)]));
      await put(o);
    }
    const target = obs("obs_target", "ses_target", "kappa kappa kappa");
    bm25.add(target);
    vector.add(target.id, target.sessionId, new Float32Array([0, 1]));
    await put(target);

    const results = await new HybridSearch(bm25, vector, embedder, kv as never)
      .search("kappa", 5);

    // The defect, deliberately reproduced: the target is the best lexical
    // match but invisible to a 10-deep vector fetch.
    expect(results.map((r) => r.observation.id)).not.toContain("obs_target");
  });

  // Helper: unit vector in 2D with exact cosine similarity `sim` against [1, 0].
  function vecWithCosine(sim: number): Float32Array {
    return new Float32Array([sim, Math.sqrt(Math.max(0, 1 - sim * sim))]);
  }

  it("ranks an exact literal BM25 match #1 above weak vector-only noise (< 0.40) at limit=5", async () => {
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();
    for (let i = 0; i < 60; i++) {
      const o = obs(`noise_${i}`, `ses_${i}`, "unrelated prose about deployments and timers");
      bm25.add(o);
      // Weak cosine noise in [0.23, 0.35].
      vector.add(o.id, o.sessionId, vecWithCosine(0.35 - i * 0.002));
      await put(o);
    }
    const literal = obs("mem_literal", "memory", "catalog reports 46521 vs index 21005");
    bm25.add(literal);
    // Excluded from top-100 vectors (no vector or orthogonal), BM25-only hit.
    await put(literal);

    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search("46521", 5);
    expect(results).toHaveLength(5);
    expect(results[0].observation.id).toBe("mem_literal");
    expect(results[0].bm25Score).toBeGreaterThan(0);
    expect(results[0].combinedScore).toBeGreaterThan(results[1].combinedScore);
  });

  it("rescues a rare exact covering match ahead of mediocre vector-only hits (0.40-0.45) when no strong vector exists", async () => {
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();
    for (let i = 0; i < 10; i++) {
      const o = obs(`med_${i}`, `ses_${i}`, "general proximity cluster notes without the code");
      bm25.add(o);
      vector.add(o.id, o.sessionId, vecWithCosine(0.44 - i * 0.003));
      await put(o);
    }
    const literal = obs("mem_exact", "memory", "error code E46521 fixed on gateway");
    bm25.add(literal);
    await put(literal);

    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search("E46521", 5);
    expect(results[0].observation.id).toBe("mem_exact");
  });

  it("ranks partial non-covering BM25 hits above weak vector-only noise (< 0.40)", async () => {
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();
    for (let i = 0; i < 40; i++) {
      const o = obs(`noise_${i}`, `ses_${i}`, "unrelated garden tomatoes");
      bm25.add(o);
      vector.add(o.id, o.sessionId, vecWithCosine(0.36 - i * 0.002));
      await put(o);
    }
    const partial = obs("mem_partial", "memory", "alpha configuration note");
    bm25.add(partial);
    await put(partial);

    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search("alpha missingtoken", 5);
    expect(results[0].observation.id).toBe("mem_partial");
  });

  it("keeps strong semantic vector hits (>= 0.50) ranked properly when BM25 misses synonyms", async () => {
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();
    const sem1 = obs("mem_sem_1", "memory", "TLS certificate chain verification");
    const sem2 = obs("mem_sem_2", "memory", "X.509 trust store configuration");
    const weakLex = obs("mem_lex_weak", "memory", "check list for grocery store");
    for (const o of [sem1, sem2, weakLex]) {
      bm25.add(o);
      await put(o);
    }
    vector.add(sem1.id, sem1.sessionId, vecWithCosine(0.72));
    vector.add(sem2.id, sem2.sessionId, vecWithCosine(0.58));
    // weakLex has unrelated semantics (outside top-depth vector pool), matching only a common BM25 token.

    // Query shares only the common word "check" with weakLex, while sem1/sem2 are strong semantic matches.
    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search("check ssl handshake", 3);
    expect(results.map((r) => r.observation.id)).toEqual(["mem_sem_1", "mem_sem_2", "mem_lex_weak"]);
  });

  it("preserves vector rank order when BM25 has zero hits and all vectors are weak (< 0.40)", async () => {
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();
    for (let i = 0; i < 6; i++) {
      const o = obs(`vec_${i}`, `ses_${i}`, "completely disjoint vocabulary");
      bm25.add(o);
      vector.add(o.id, o.sessionId, vecWithCosine(0.35 - i * 0.02));
      await put(o);
    }

    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search("unmatchedterm", 5);
    expect(results.map((r) => r.observation.id)).toEqual(["vec_0", "vec_1", "vec_2", "vec_3", "vec_4"]);
  });

  it("AGENTMEMORY_VECTOR_MIN_SIMILARITY=0 restores pure rank-only RRF in rrf mode", async () => {
    process.env.AGENTMEMORY_FUSION_MODE = "rrf";
    process.env.AGENTMEMORY_VECTOR_MIN_SIMILARITY = "0";
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();
    for (let i = 0; i < 40; i++) {
      const o = obs(`noise_${i}`, `ses_${i}`, "unrelated prose");
      bm25.add(o);
      vector.add(o.id, o.sessionId, vecWithCosine(0.35 - i * 0.002));
      await put(o);
    }
    const literal = obs("mem_literal", "memory", "exact token 46521");
    bm25.add(literal);
    await put(literal);

    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search("46521", 5);
    expect(results.map((r) => r.observation.id)).not.toContain("mem_literal");
  });

  it("keeps both exact literal hits above weak vector noise in CC mode (2-hit BM25 trap)", async () => {
    // Naive per-query min-max collapses the #2 BM25 hit to 0.0 when only 2 docs
    // match and stretches 0.35 vector noise to 1.0, dropping #2 off the page.
    // Anchored CC keeps both exact matches at #1 and #2.
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();
    for (let i = 0; i < 20; i++) {
      const o = obs(`noise_${i}`, `ses_${i}`, "unrelated cluster housekeeping");
      bm25.add(o);
      vector.add(o.id, o.sessionId, vecWithCosine(0.35 - i * 0.003));
      await put(o);
    }
    const exact1 = obs("mem_exact_1", "memory", "ticket 46521 46521 fixed");
    const exact2 = obs("mem_exact_2", "memory", "deploy note referencing 46521 alongside other details");
    for (const o of [exact1, exact2]) {
      bm25.add(o);
      await put(o);
    }

    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search("46521", 5);
    expect(results.slice(0, 2).map((r) => r.observation.id)).toEqual(["mem_exact_1", "mem_exact_2"]);
  });

  it("preserves monotonic ordering for subfloor vectors (< 0.30) when BM25 has no hits", async () => {
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();
    for (let i = 0; i < 5; i++) {
      const o = obs(`sub_${i}`, `ses_${i}`, "disjoint vocabulary");
      bm25.add(o);
      vector.add(o.id, o.sessionId, vecWithCosine(0.28 - i * 0.04));
      await put(o);
    }

    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search("unmatchedterm", 5);
    expect(results.map((r) => r.observation.id)).toEqual(["sub_0", "sub_1", "sub_2", "sub_3", "sub_4"]);
    for (let i = 1; i < results.length; i++) {
      expect(results[i - 1].combinedScore).toBeGreaterThan(results[i].combinedScore);
    }
  });

  it("ranks exact BM25 #1 ahead of mediocre vector noise (0.46-0.48) sharing a generic word deep in BM25 when top-10 legs are disjoint", async () => {
    // BM25 top hits are all
    // Willow memories, while vector top-5 are unrelated benchmark/session docs
    // sitting deep in BM25 (> rank 20) with maxVectorScore ~0.48 and top10Overlap=0.
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();

    const target = obs(
      "mem_willow_target",
      "memory",
      "willow f00ba42 PR 314 session benchmark canvas render time",
    );
    bm25.add(target);
    await put(target);

    // 25 filler docs matching "session" and "benchmark" so the unrelated vector
    // hits land past BM25 rank 20 (matching only one generic word).
    for (let i = 0; i < 25; i++) {
      const o = obs(`mem_mid_${i}`, "memory", "willow session benchmark notes");
      bm25.add(o);
      await put(o);
    }

    // 5 unrelated docs sitting deep in BM25 (>20, sharing only "benchmark")
    // but occupying vector ranks 1..5 with mediocre cosine 0.45..0.48.
    for (let i = 0; i < 5; i++) {
      const o = obs(
        `mem_vec_noise_${i}`,
        "memory",
        `maple renderer browser test benchmark suite ${"padding ".repeat(30)}`,
      );
      bm25.add(o);
      vector.add(o.id, o.sessionId, vecWithCosine(0.479 - i * 0.007));
      await put(o);
    }

    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search(
      "willow f00ba42 PR #314 session benchmark",
      3,
    );
    expect(results).toHaveLength(3);
    expect(results[0].observation.id).toBe("mem_willow_target");
  });

  it("rescues multi-token rare lexical overlap when top-10 legs are disjoint and no doc covers every query word", async () => {
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();

    const target = obs("mem_willow_partial", "memory", "willow f00ba42 session latency notes");
    bm25.add(target);
    await put(target);

    for (let i = 0; i < 25; i++) {
      const o = obs(`mem_pad_${i}`, "memory", "session benchmark filler");
      bm25.add(o);
      await put(o);
    }

    for (let i = 0; i < 5; i++) {
      const o = obs(
        `mem_noise_${i}`,
        "memory",
        `unrelated browser benchmark ${"filler ".repeat(25)}`,
      );
      bm25.add(o);
      vector.add(o.id, o.sessionId, vecWithCosine(0.49 - i * 0.008));
      await put(o);
    }

    // "missingword" is absent from all docs, so coveringDocs is empty, but
    // target holds both rare tokens "willow" and "f00ba42".
    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search(
      "willow f00ba42 missingword benchmark",
      3,
    );
    expect(results[0].observation.id).toBe("mem_willow_partial");
  });

  it("attenuates mediocre (< 0.50) vectors past BM25 rank 20 in cc mode, keeping full weight for corroborated and strong vectors", async () => {
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();

    const strongVec = obs("mem_strong_vec", "memory", "completely disjoint vocabulary");
    const corroborated = obs("mem_corroborated", "memory", "alpha alpha alpha");
    for (let i = 0; i < 22; i++) {
      const o = obs(`mem_bm_${i}`, "memory", "alpha alpha");
      bm25.add(o);
      await put(o);
    }
    const deepNoise = obs("mem_deep_noise", "memory", `alpha ${"filler ".repeat(40)}`);

    for (const o of [strongVec, corroborated, deepNoise]) {
      bm25.add(o);
      await put(o);
    }
    vector.add(strongVec.id, strongVec.sessionId, vecWithCosine(0.55));
    vector.add(deepNoise.id, deepNoise.sessionId, vecWithCosine(0.45));
    vector.add(corroborated.id, corroborated.sessionId, vecWithCosine(0.45));

    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search("alpha", 30);
    const byId = new Map(results.map((r) => [r.observation.id, r]));

    // floor = 0.30, maxV = 0.55 -> span = 0.25; strongVec vNorm = 1.0 -> 0.6
    expect(byId.get("mem_strong_vec")!.combinedScore).toBeCloseTo(0.6, 7);
    // corroborated (bm25Rank=1 <= 20, cos=0.45): vNorm = 0.05 + 0.95*(0.15/0.25) = 0.62 -> 0.4 + 0.6*0.62 = 0.772
    expect(byId.get("mem_corroborated")!.combinedScore).toBeCloseTo(0.4 + 0.6 * 0.62, 6);
    // deepNoise (bm25Rank > 20, cos=0.45) is attenuated by 0.4375 on the vector term
    const deep = byId.get("mem_deep_noise")!;
    const maxBm25 = byId.get("mem_corroborated")!.bm25Score;
    const expectedDeep = 0.4 * (deep.bm25Score / maxBm25) + 0.6 * 0.62 * 0.4375;
    expect(deep.combinedScore).toBeCloseTo(expectedDeep, 6);
  });

  it("attenuates mediocre (< 0.50) vectors past BM25 rank 20 in rrf mode, keeping full weight for corroborated (<= 20) or strong (>= 0.50) vectors", async () => {
    process.env.AGENTMEMORY_FUSION_MODE = "rrf";
    const bm25 = new SearchIndex();
    const vector = new VectorIndex();

    // Strong semantic vector-only hit (>= 0.50) keeps full weight (0.6/61).
    const strongVec = obs("mem_strong_vec", "memory", "completely disjoint vocabulary");
    // Mediocre vector hit (0.45) corroborated in top-20 BM25 keeps full weight.
    const corroborated = obs("mem_corroborated", "memory", "alpha alpha alpha");
    // 22 docs with higher BM25 than deepNoise so deepNoise lands past BM25 rank 20.
    for (let i = 0; i < 22; i++) {
      const o = obs(`mem_bm_${i}`, "memory", "alpha alpha");
      bm25.add(o);
      await put(o);
    }
    const deepNoise = obs("mem_deep_noise", "memory", `alpha ${"filler ".repeat(40)}`);

    for (const o of [strongVec, corroborated, deepNoise]) {
      bm25.add(o);
      await put(o);
    }
    // Ranks in vector leg: 1=strongVec (0.55), 2=deepNoise (0.45), 3=corroborated (0.45)
    vector.add(strongVec.id, strongVec.sessionId, vecWithCosine(0.55));
    vector.add(deepNoise.id, deepNoise.sessionId, vecWithCosine(0.45));
    vector.add(corroborated.id, corroborated.sessionId, vecWithCosine(0.45));

    const results = await new HybridSearch(bm25, vector, embedder, kv as never).search("alpha", 30);
    const byId = new Map(results.map((r) => [r.observation.id, r]));

    // strongVec (>= 0.50, vectorRank=1, bm25Rank=Infinity) keeps exact full vector weight
    expect(byId.get("mem_strong_vec")!.combinedScore).toBeCloseTo(0.6 / 61, 12);
    // corroborated (bm25Rank=1 <= 20, vectorRank=3, cos=0.45) keeps full vector weight
    expect(byId.get("mem_corroborated")!.combinedScore).toBeCloseTo(0.4 / 61 + 0.6 / 63, 12);
    // deepNoise (bm25Rank=24 > 20, vectorRank=2, cos=0.45) is smoothly attenuated:
    // scale = 0.25 + 0.75 * ((0.45 - 0.40) / 0.10)^2 = 0.4375 (Float32 cosine precision)
    const expectedDeep = 0.4 / (60 + 24) + (0.6 / 62) * 0.4375;
    expect(byId.get("mem_deep_noise")!.combinedScore).toBeCloseTo(expectedDeep, 7);
  });
});
