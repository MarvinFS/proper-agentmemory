import { describe, it, expect, beforeEach, afterEach, vi as vitest } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { SqliteState } from "../src/runtime/state.js";
import { SqliteVectorStore } from "../src/runtime/vectors.js";
import { VectorIndex } from "../src/state/vector-index.js";
import { KV } from "../src/state/schema.js";
import { embedInputHash, memoryEmbedJobs } from "../src/state/index-corpus.js";
import { claimedNow, createIndexFill, getIndexState, watchEmbeddingRevision } from "../src/functions/index-fill.js";
import {
  setEmbeddingProvider,
  setVectorStore,
  setVectorIndex,
} from "../src/functions/search.js";
import type { EmbeddingProvider } from "../src/types.js";
import type { Memory } from "../src/types.js";
import { makeMemory } from "./helpers/mocks.js";

const v = (...xs: number[]) => new Float32Array(xs);

// The text the embedder is given for a short memory: one chunk under the
// title and concepts header.
const embedText = (m: Memory) => memoryEmbedJobs(m)[0].text;

// Deterministic 2-d provider: counts calls so the tests can assert what got
// embedded, and can be switched to fail to exercise the abort path.
function fakeProvider(): EmbeddingProvider & { calls: string[][]; failing: boolean } {
  const p = {
    name: "fake",
    dimensions: 2,
    calls: [] as string[][],
    failing: false,
    async embed(t: string) {
      return (await p.embedBatch([t]))[0];
    },
    async embedBatch(ts: string[]) {
      if (p.failing) throw new Error("provider down");
      p.calls.push(ts);
      return ts.map((t) => v(t.length % 7, 1));
    },
  };
  return p;
}

function vi_fn(impl: () => void = () => {}) {
  const f = Object.assign(() => {
    f.calls++;
    impl();
  }, { calls: 0 });
  return f;
}

describe("mem::index-fill-missing", () => {
  let dir: string;
  let state: SqliteState;
  let vectors: SqliteVectorStore;
  let vi: VectorIndex;
  let provider: ReturnType<typeof fakeProvider>;

  const rows = () =>
    state.db
      .prepare("SELECT id, input_hash, hash_state FROM vectors ORDER BY seq")
      .all() as Array<{ id: string; input_hash: string; hash_state: string }>;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "am-fill-"));
    state = new SqliteState(join(dir, "state.sqlite"));
    vectors = new SqliteVectorStore(state);
    vi = new VectorIndex();
    vi.attachStore(vectors);
    provider = fakeProvider();
    setVectorIndex(vi);
    setEmbeddingProvider(provider);
    setVectorStore(vectors);
  });

  afterEach(() => {
    setVectorStore(null);
    setEmbeddingProvider(null);
    setVectorIndex(null);
    state.close();
    rmSync(dir, { recursive: true, force: true });
  });

  it("embeds missing and stale rows, prunes orphans, and revalidates at apply time", async () => {
    const m1 = makeMemory({ id: "mem_1", content: "no vector yet" });
    const m2 = makeMemory({ id: "mem_2", content: "stale vector" });
    const m4 = makeMemory({ id: "mem_4", content: "already good" });
    for (const m of [m1, m2, m4]) state.set(KV.memories, m.id, m);
    // A legacy observation row an older daemon left behind is not content.
    state.set("mem:obs:s1", "obs_1", { id: "obs_1", sessionId: "s1", title: "title obs_1", narrative: "old observation" });

    // mem_2: verified row with a hash for older content -> stale.
    vi.add("mem_2", "memory", v(0, 1), "old-hash");
    // mem_4: verified and current.
    vi.add("mem_4", "memory", v(1, 0), embedInputHash(embedText(m4)));
    // Orphans: content gone, and content superseded.
    vi.add("mem_gone", "memory", v(1, 0), "h");
    state.set(KV.memories, "mem_super", makeMemory({ id: "mem_super", content: "superseded", isLatest: false }));
    vi.add("mem_super", "memory", v(1, 0), "h");
    vi.add("obs_gone", "s9", v(1, 0), "h");
    vi.add("obs_1", "s1", v(1, 0), "h");

    const fill = createIndexFill(state, vectors, vi);
    const r = await fill.run();

    expect(r).toMatchObject({ skipped: false, expected: 3, present: 1, missing: 2, embedded: 2, failed: 0, pruned: 4, aborted: false });
    expect(provider.calls.flat().sort()).toEqual([m1, m2].map(embedText).sort());
    const byId = new Map(rows().map((row) => [row.id, row]));
    expect([...byId.keys()].sort()).toEqual(["mem_1", "mem_2", "mem_4"]);
    expect(byId.get("mem_2")).toMatchObject({ hash_state: "verified", input_hash: embedInputHash(embedText(m2)) });
    expect(vi.size).toBe(3);
    expect(getIndexState()).toMatchObject({
      vector: { provider: "fake", dimensions: 2, rows: 3 },
      lastFill: { expected: 3, embedded: 2, pruned: 4, aborted: false },
    });

    // Second run: nothing to do.
    const again = await fill.run();
    expect(again).toMatchObject({ expected: 3, present: 3, missing: 0, embedded: 0, pruned: 0 });
    expect(provider.calls).toHaveLength(1);
  });

  it("prunes a stale bare-parent row without touching the memory's current chunk rows", async () => {
    // ~3000 chars against the default 1200-char chunk budget -> several chunks.
    const m = makeMemory({ id: "mem_c", content: Array.from({ length: 40 }, (_, i) => `Sentence number ${i} about chunked memories, long enough to need splitting.`).join(" ") });
    state.set(KV.memories, "mem_c", m);
    const jobs = memoryEmbedJobs(m);
    expect(jobs.length).toBeGreaterThan(1);
    // A stale whole-document row (older seq, so it hydrates first) plus the
    // current chunk rows.
    state.db
      .prepare("INSERT INTO vectors (id, session_id, dims, embedding, input_hash, hash_state) VALUES ('mem_c', 'memory', 2, ?, 'old', 'verified')")
      .run(Buffer.from(v(0, 1).buffer));
    vi.hydrate([{ id: "mem_c", sessionId: "memory", embedding: v(0, 1) }]);
    for (const job of jobs) vi.add(job.id, "memory", v(1, 0), embedInputHash(job.text));
    expect(vi.size).toBe(jobs.length + 1);
    expect(rows()).toHaveLength(jobs.length + 1);

    const r = await createIndexFill(state, vectors, vi).run();
    expect(r).toMatchObject({ expected: jobs.length, present: jobs.length, missing: 0, embedded: 0, pruned: 1 });
    expect(rows().map((row) => row.id).sort()).toEqual(jobs.map((j) => j.id).sort());
    expect(vi.size).toBe(jobs.length);
    expect(vi.search(v(1, 0), 5).map((h) => h.obsId)).toEqual(["mem_c"]);
    expect(provider.calls).toHaveLength(0);
  });

  it("claimedNow asks the current memory row whether it calls for the vector id", () => {
    state.set(KV.memories, "dup", makeMemory({ id: "dup", content: "superseded", isLatest: false }));
    expect(claimedNow(state, "dup")).toBe(false);
    state.set(KV.memories, "dup", makeMemory({ id: "dup", content: "latest again" }));
    expect(claimedNow(state, "dup")).toBe(true);
    // A single-chunk memory: a chunk id under it is not claimed.
    expect(claimedNow(state, "dup#0")).toBe(false);
    expect(claimedNow(state, "missing")).toBe(false);
    // An id that is not a memory claims nothing.
    state.set("mem:obs:s1", "obs_x", { id: "obs_x", sessionId: "s1", title: "t", narrative: "n" });
    expect(claimedNow(state, "obs_x")).toBe(false);
    // A row that cannot be evaluated is never pruned.
    state.db.prepare("INSERT INTO kv (scope, key, value, updated_at) VALUES (?, ?, ?, ?)").run(KV.memories, "broken", "{not json", 0);
    expect(claimedNow(state, "broken")).toBe(true);
  });

  it("drops a completion whose content changed mid-flight and is single-flight", async () => {
    state.set(KV.memories, "mem_r", makeMemory({ id: "mem_r", content: "first text" }));
    const fill = createIndexFill(state, vectors, vi);
    // Rewrite the content while the embed is in flight.
    const original = provider.embedBatch.bind(provider);
    provider.embedBatch = async (ts) => {
      state.set(KV.memories, "mem_r", makeMemory({ id: "mem_r", content: "second text" }));
      return original(ts);
    };
    const [r, second] = await Promise.all([fill.run(), fill.run()]);
    expect(second.skipped).toBe(true);
    expect(r).toMatchObject({ missing: 1, embedded: 0, failed: 1 });
    expect(rows()).toEqual([]);

    // The next run embeds the current text.
    provider.embedBatch = original;
    const r2 = await fill.run();
    expect(r2).toMatchObject({ missing: 1, embedded: 1 });
    const current = makeMemory({ id: "mem_r", content: "second text" });
    expect(rows()[0].input_hash).toBe(embedInputHash(embedText(current)));
  });

  it("rerun() chains one follow-up pass when a revision change or import lands mid-pass", async () => {
    state.set(KV.memories, "mem_1", makeMemory({ id: "mem_1", content: "first memory" }));
    const fill = createIndexFill(state, vectors, vi);
    const original = provider.embedBatch.bind(provider);
    let followUp: ReturnType<typeof fill.rerun> | undefined;
    provider.embedBatch = async (ts) => {
      const out = await original(ts);
      if (!followUp) {
        // Simulate an import arriving while the first pass is in flight.
        state.set(KV.memories, "mem_2", makeMemory({ id: "mem_2", content: "imported mid-pass" }));
        followUp = fill.rerun();
      }
      return out;
    };

    const first = await fill.run();
    expect(first).toMatchObject({ skipped: false, expected: 1, embedded: 1 });
    expect(followUp).toBeDefined();
    const second = await followUp!;
    expect(second).toMatchObject({ skipped: false, expected: 2, missing: 1, embedded: 1 });
    expect(rows().map((r) => r.id).sort()).toEqual(["mem_1", "mem_2"]);
  });

  it("memories with a non-string id or session list are not jobs, so they cannot starve the pass", async () => {
    for (let i = 0; i < 96; i++) {
      state.set(KV.memories, `mem_bad_${i}`, makeMemory({ id: i as never, content: `content number ${i}` }));
    }
    state.set(KV.memories, "mem_odd", makeMemory({ id: "mem_odd", content: "odd session list", sessionIds: "abc" as never }));
    state.set(KV.memories, "mem_ok", makeMemory({ id: "mem_ok", content: "fine" }));
    const r = await createIndexFill(state, vectors, vi).run();
    expect(r).toMatchObject({ expected: 2, embedded: 2, failed: 0, aborted: false });
    expect(rows().map((x) => x.id).sort()).toEqual(["mem_odd", "mem_ok"]);
    // A string where the array should be is not indexed one character at a time.
    expect(memoryEmbedJobs(makeMemory({ id: "mem_odd", content: "odd", sessionIds: "abc" as never }))[0].sessionId).toBe("memory");
    expect(memoryEmbedJobs(makeMemory({ id: 5 as never, content: "x" }))).toEqual([]);
  });

  it("aborts after three consecutive whole-batch failures and reports the remainder as failed", async () => {
    for (let i = 0; i < 130; i++) state.set(KV.memories, `mem_${i}`, makeMemory({ id: `mem_${i}`, content: `content number ${i}` }));
    provider.failing = true;
    const r = await createIndexFill(state, vectors, vi).run();
    expect(r).toMatchObject({ missing: 130, embedded: 0, failed: 130, aborted: true });
    expect(rows()).toEqual([]);
  });

  it("prunes multiple orphan vectors in a single SQLite transaction", async () => {
    const keep = makeMemory({ id: "mem_keep", content: "still here" });
    state.set(KV.memories, keep.id, keep);
    vi.add(keep.id, "memory", v(1, 0), embedInputHash(embedText(keep)));
    for (let i = 0; i < 5; i++) vi.add(`mem_orphan_${i}`, "memory", v(0, 1), "h");

    const exec = vitest.spyOn(state.db, "exec");
    const r = await createIndexFill(state, vectors, vi).run();

    expect(r).toMatchObject({ expected: 1, present: 1, missing: 0, pruned: 5 });
    expect(exec.mock.calls.filter((c: unknown[]) => c[0] === "COMMIT")).toHaveLength(1);
    expect(rows().map((row) => row.id)).toEqual(["mem_keep"]);
  });

  describe("embedding revision", () => {
    const hashes = () => rows().map((r) => r.input_hash);

    async function seeded() {
      for (const id of ["mem_a", "mem_b", "mem_c"]) state.set(KV.memories, id, makeMemory({ id: id, content: `content of ${id}` }));
      const fill = createIndexFill(state, vectors, vi);
      await fill.run();
      expect(rows()).toHaveLength(3);
      return fill;
    }

    it("adopts the first revision without re-embedding anything", async () => {
      await seeded();
      const refill = vi_fn();
      watchEmbeddingRevision(state, refill)("r1");
      expect(refill.calls).toBe(0);
      expect(hashes().every(Boolean)).toBe(true);
      expect(state.get(KV.embeddingMeta, "revision")).toMatchObject({ revision: "r1" });
    });

    it("a changed revision marks every row stale and the next pass re-embeds all of them", async () => {
      const fill = await seeded();
      const refill = vi_fn(() => void fill.run());
      const watch = watchEmbeddingRevision(state, refill);
      watch("r1");
      provider.calls.length = 0;

      watch("r2");
      expect(refill.calls).toBe(1);
      expect(hashes()).toEqual(["", "", ""]);
      expect(rows().every((r) => r.hash_state === "verified")).toBe(true);
      expect(state.get(KV.embeddingMeta, "revision")).toMatchObject({ revision: "r2" });

      await fill.run();
      expect(provider.calls.flat()).toHaveLength(3);
      expect(hashes().every(Boolean)).toBe(true);
      expect(rows().every((r) => r.hash_state === "verified")).toBe(true);
      expect(vi.size).toBe(3);

      watch("r2");
      expect(refill.calls).toBe(1);
    });

    it("a changed revision marks stored lesson vectors stale in the same transaction, other rows untouched", async () => {
      state.set(KV.lessonVectors, "lsn_a", { id: "lsn_a", hash: "h", vec: "AAAA" });
      state.set(KV.lessons, "lsn_a", { id: "lsn_a", hash: "keep" });
      const watch = watchEmbeddingRevision(state, () => {});
      watch("r1");
      expect(state.get(KV.lessonVectors, "lsn_a")).toEqual({ id: "lsn_a", hash: "h", vec: "AAAA" });

      watch("r2");
      expect(state.get(KV.lessonVectors, "lsn_a")).toEqual({ id: "lsn_a", hash: "", vec: "AAAA" });
      expect(state.get(KV.lessons, "lsn_a")).toEqual({ id: "lsn_a", hash: "keep" });
    });

    it("rows stay stale through an interrupted pass, so the next one resumes", async () => {
      const fill = await seeded();
      const watch = watchEmbeddingRevision(state, () => {});
      watch("r1");
      watch("r2");
      provider.failing = true;
      expect(await fill.run()).toMatchObject({ missing: 3, embedded: 0, failed: 3 });
      expect(hashes()).toEqual(["", "", ""]);

      provider.failing = false;
      expect(await fill.run()).toMatchObject({ missing: 3, embedded: 3, failed: 0 });
      expect(hashes().every(Boolean)).toBe(true);
    });

    it("remembers the adopted revision across a restart", async () => {
      await seeded();
      watchEmbeddingRevision(state, () => {})("r1");
      const refill = vi_fn();
      watchEmbeddingRevision(state, refill)("r1");
      expect(refill.calls).toBe(0);
      expect(hashes().every(Boolean)).toBe(true);
    });
  });
});
