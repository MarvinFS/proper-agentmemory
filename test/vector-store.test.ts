import { StateKV } from "../src/state/kv.js";
import { describe, it, expect, beforeEach, afterEach, vi as vitest } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { SqliteState } from "../src/runtime/state.js";
import { SqliteVectorStore } from "../src/runtime/vectors.js";
import { VectorIndex } from "../src/state/vector-index.js";
import { SearchIndex } from "../src/state/search-index.js";
import { KV } from "../src/state/schema.js";
import { embedInputHash, memoryEmbedJobs, type EmbedJob } from "../src/state/index-corpus.js";
import {
  deleteIndexed,
  getSearchIndex,
  setVectorStore,
  setVectorIndex,
} from "../src/functions/search.js";
import type { CompressedObservation, Memory } from "../src/types.js";
import { makeMemory } from "./helpers/mocks.js";

const v = (...xs: number[]) => new Float32Array(xs);

// The text the embedder is given for a short memory: one chunk under the
// title and concepts header.
const embedText = (m: Memory) => memoryEmbedJobs(m)[0].text;

function indexDoc(id: string, sessionId: string, narrative: string): CompressedObservation {
  return {
    id,
    sessionId,
    timestamp: "2026-09-07T00:00:00.000Z",
    title: "t",
    facts: [],
    narrative,
    concepts: [],
    files: [],
  };
}

describe("vector store", () => {
  let dir: string;
  let state: SqliteState;
  let store: SqliteVectorStore;
  let vi: VectorIndex;
  const savedEnv = { ...process.env };

  const rows = () =>
    state.db
      .prepare("SELECT id, session_id, dims, length(embedding) AS bytes, input_hash, hash_state FROM vectors ORDER BY seq")
      .all() as Array<{ id: string; session_id: string; dims: number; bytes: number; input_hash: string; hash_state: string }>;

  const commit = (job: EmbedJob, embedding: Float32Array) =>
    store.commitEmbeddings(vi, [{ job, embedding }])[0] === "committed";

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "am-vector-store-"));
    state = new SqliteState(join(dir, "state.sqlite"));
    store = new SqliteVectorStore(state);
    vi = new VectorIndex();
    vi.attachStore(store);
    delete process.env.AGENTMEMORY_CHUNK_MAX_CHARS;
  });

  afterEach(() => {
    setVectorStore(null);
    setVectorIndex(null);
    state.close();
    rmSync(dir, { recursive: true, force: true });
    process.env = { ...savedEnv };
  });

  it("commits an embedding only when the content row still calls for that text", () => {
    const mem = makeMemory({ id: "mem_a", content: "alpha content" });
    state.set(KV.memories, "mem_a", mem);
    const text = embedText(mem);

    expect(commit({ id: "mem_a", sessionId: "memory", text }, v(1, 0))).toBe(true);
    expect(vi.size).toBe(1);
    expect(rows()).toEqual([
      { id: "mem_a", session_id: "memory", dims: 2, bytes: 8, input_hash: embedInputHash(text), hash_state: "verified" },
    ]);

    // Content rewritten after the embed was requested: the old completion is stale.
    const revisedMem = makeMemory({ id: "mem_a", content: "alpha content, revised" });
    state.set(KV.memories, "mem_a", revisedMem);
    expect(commit({ id: "mem_a", sessionId: "memory", text }, v(0, 1))).toBe(false);
    expect(rows()[0].input_hash).toBe(embedInputHash(text));
    expect(vi.search(v(1, 0), 1)[0].score).toBeCloseTo(1, 6);

    // Superseded or deleted: nothing is written.
    state.set(KV.memories, "mem_a", { ...revisedMem, isLatest: false });
    const revised = embedText(revisedMem);
    expect(commit({ id: "mem_a", sessionId: "memory", text: revised }, v(0, 1))).toBe(false);
    state.delete(KV.memories, "mem_a");
    expect(commit({ id: "mem_a", sessionId: "memory", text: revised }, v(0, 1))).toBe(false);
    expect(rows()).toHaveLength(1);
  });

  it("resolves a job only through the memory row, never a legacy observation scope", () => {
    // A row an older daemon left under an observation scope is not content.
    state.set("mem:obs:ses_1", "obs_1", { id: "obs_1", sessionId: "ses_1", title: "t", narrative: "narrative one" });
    expect(commit({ id: "obs_1", sessionId: "ses_1", text: "t narrative one" }, v(1, 1))).toBe(false);
    // The job's sessionId is not where the row is looked up: the stored
    // vector takes the memory's own session.
    const mem = makeMemory({ id: "mem_s", content: "session content", sessionIds: ["ses_9"] });
    state.set(KV.memories, "mem_s", mem);
    expect(commit({ id: "mem_s", sessionId: "other", text: embedText(mem) }, v(1, 1))).toBe(true);
    expect(rows().map((r) => [r.id, r.session_id])).toEqual([["mem_s", "ses_9"]]);
  });

  describe("commitEmbeddings", () => {
    const commits = (exec: { mock: { calls: unknown[][] } }) => exec.mock.calls.filter((c) => c[0] === "COMMIT").length;

    // A memory of several chunks, and one embedding per chunk job.
    function chunkedJobs() {
      process.env.AGENTMEMORY_CHUNK_MAX_CHARS = "40";
      process.env.AGENTMEMORY_CHUNK_OVERLAP_CHARS = "0";
      const mem = makeMemory({ id: "mem_c", content: "first sentence about apples and pears. second sentence about ships and sails. third about mountains." });
      state.set(KV.memories, "mem_c", mem);
      const jobs = memoryEmbedJobs(mem);
      expect(jobs.length).toBeGreaterThan(2);
      return jobs;
    }

    it("commits every chunk of a memory in one transaction and reads the memory row once", () => {
      const jobs = chunkedJobs();
      const exec = vitest.spyOn(state.db, "exec");
      const get = vitest.spyOn(state, "get");

      const outcomes = store.commitEmbeddings(vi, jobs.map((job, i) => ({ job, embedding: v(i + 1, 1) })));

      expect(outcomes).toEqual(jobs.map(() => "committed"));
      expect(commits(exec)).toBe(1);
      expect(get.mock.calls.filter((c) => c[0] === KV.memories)).toHaveLength(1);
      expect(rows().map((r) => r.id)).toEqual(jobs.map((j) => j.id));
      expect(vi.size).toBe(jobs.length);
    });

    it("changes the in-memory index only after the transaction has committed", () => {
      const jobs = chunkedJobs();
      const realExec = state.db.exec.bind(state.db);
      let sizeAtCommit = -1;
      vitest.spyOn(state.db, "exec").mockImplementation((sql: string) => {
        if (sql === "COMMIT") sizeAtCommit = vi.size;
        return realExec(sql);
      });

      store.commitEmbeddings(vi, jobs.map((job) => ({ job, embedding: v(1, 0) })));

      expect(sizeAtCommit).toBe(0);
      expect(vi.size).toBe(jobs.length);
    });

    it("writes nothing and leaves the index alone when the commit itself fails", () => {
      const jobs = chunkedJobs();
      const realExec = state.db.exec.bind(state.db);
      vitest.spyOn(state.db, "exec").mockImplementation((sql: string) => {
        if (sql === "COMMIT") throw new Error("disk full");
        return realExec(sql);
      });

      expect(() => store.commitEmbeddings(vi, jobs.map((job) => ({ job, embedding: v(1, 0) })))).toThrow("disk full");

      expect(rows()).toEqual([]);
      expect(vi.size).toBe(0);
      expect(state.db.isTransaction).toBe(false);
    });

    it("drops a completion for changed content, or a row it cannot evaluate, and commits its siblings in order", () => {
      const ok = makeMemory({ id: "mem_ok", content: "ok content" });
      const changed = makeMemory({ id: "mem_changed", content: "content at embed time" });
      const odd = makeMemory({ id: "mem_odd", content: "odd content", concepts: "not a list" as never });
      const later = makeMemory({ id: "mem_later", content: "later content" });
      for (const m of [ok, odd, later]) state.set(KV.memories, m.id, m);
      state.set(KV.memories, "mem_changed", { ...changed, content: "content rewritten since" });
      const job = (m: Memory) => ({ id: m.id, sessionId: "memory", text: `${m.title}\n\n${m.content}` });

      const outcomes = store.commitEmbeddings(vi, [
        { job: job(ok), embedding: v(1, 0) },
        { job: job(changed), embedding: v(1, 0) },
        { job: job(odd), embedding: v(1, 0) },
        { job: job(later), embedding: v(0, 1) },
      ]);

      expect(outcomes[0]).toBe("committed");
      expect(outcomes[1]).toBe("stale");
      expect(outcomes[2]).toBeInstanceOf(Error);
      expect(outcomes[3]).toBe("committed");
      expect(rows().map((r) => r.id)).toEqual(["mem_ok", "mem_later"]);
      expect(vi.size).toBe(2);
    });
  });

  it("updates the in-memory map only after the enclosing transaction commits, never after a rollback", () => {
    state.transaction(() => {
      vi.add("mem_x", "memory", v(1, 0), "h");
      expect(vi.size).toBe(0);
    });
    expect(vi.size).toBe(1);

    expect(() =>
      state.transaction(() => {
        vi.add("mem_y", "memory", v(0, 1), "h");
        vi.remove("mem_x");
        throw new Error("boom");
      }),
    ).toThrow("boom");
    expect(vi.size).toBe(1);
    expect(vi.search(v(1, 0), 5).map((r) => r.obsId)).toEqual(["mem_x"]);
    expect(rows().map((r) => r.id)).toEqual(["mem_x"]);
  });

  it("persists chunk rows, hydrates parent-level search and parent deletion after a restart", () => {
    process.env.AGENTMEMORY_CHUNK_MAX_CHARS = "40";
    process.env.AGENTMEMORY_CHUNK_OVERLAP_CHARS = "0";
    const mem = makeMemory({ id: "mem_c", content: "first sentence about apples and pears. second sentence about ships and sails. third about mountains." });
    state.set(KV.memories, "mem_c", mem);
    const jobs = memoryEmbedJobs(mem);
    expect(jobs.length).toBeGreaterThan(1);
    jobs.forEach((job, i) => {
      expect(commit(job, i === 1 ? v(1, 0) : v(0, 1))).toBe(true);
    });
    vi.add("obs_solo", "ses_1", v(0.7, 0.7), "h");
    expect(rows().map((r) => r.id)).toEqual([...jobs.map((j) => j.id), "obs_solo"]);

    // Restart: a fresh index filled from rows, in seq order, without writes.
    const restarted = new VectorIndex();
    restarted.attachStore(store);
    expect(store.hydrate(restarted)).toBe(jobs.length + 1);
    expect(restarted.size).toBe(jobs.length + 1);
    const hits = restarted.search(v(1, 0), 10);
    expect(hits.map((h) => h.obsId)).toEqual(["mem_c", "obs_solo"]);
    expect(hits[0].score).toBeCloseTo(1, 6);

    // Parent delete after restart drops every chunk row and map entry.
    restarted.remove("mem_c");
    expect(restarted.size).toBe(1);
    expect(rows().map((r) => r.id)).toEqual(["obs_solo"]);

    // Re-adding the parent as a single vector drops stale chunk rows too.
    store.put({ id: "mem_c#0", sessionId: "memory", embedding: v(1, 0), inputHash: "" });
    restarted.add("mem_c", "memory", v(1, 0), "h");
    expect(rows().map((r) => r.id)).toEqual(["obs_solo", "mem_c"]);

    restarted.clear();
    expect(rows()).toEqual([]);
    expect(restarted.size).toBe(0);
  });

  it("keeps a row's seq on re-embed and refuses a blob that is not dims*4", () => {
    vi.add("a", "s", v(1, 0), "h1");
    vi.add("b", "s", v(0, 1), "h2");
    vi.add("a", "s", v(0.5, 0.5), "h3");
    expect(rows().map((r) => [r.id, r.input_hash])).toEqual([["a", "h3"], ["b", "h2"]]);

    state.db.exec("PRAGMA ignore_check_constraints = ON");
    state.db
      .prepare("INSERT INTO vectors (id, session_id, dims, embedding, input_hash, hash_state) VALUES ('bad', 's', 2, x'0000', '', 'verified')")
      .run();
    state.db.exec("PRAGMA ignore_check_constraints = OFF");
    expect(() => store.hydrate(new VectorIndex())).toThrow(/bad.*2 bytes/);
    expect(() =>
      state.db
        .prepare("INSERT INTO vectors (id, session_id, dims, embedding, input_hash, hash_state) VALUES ('bad2', 's', 2, x'0000', '', 'verified')")
        .run(),
    ).toThrow(/CHECK/);
  });

  it("deleteIndexed removes content, access log, vectors and the BM25 doc together", async () => {
    setVectorStore(store);
    setVectorIndex(vi);
    const bm25 = getSearchIndex();
    const mem = makeMemory({ id: "mem_d", content: "delete me please" });
    state.set(KV.memories, "mem_d", mem);
    state.set(KV.accessLog, "mem_d", { count: 3 });
    bm25.add({ ...indexDoc("mem_d", "memory", mem.content), title: mem.title });
    expect(commit({ id: "mem_d", sessionId: "memory", text: embedText(mem) }, v(1, 0))).toBe(true);

    expect(await deleteIndexed(new StateKV(state), "mem_d")).toBe(true);

    expect(state.get(KV.memories, "mem_d")).toBeNull();
    expect(state.get(KV.accessLog, "mem_d")).toBeNull();
    expect(rows()).toEqual([]);
    expect(vi.size).toBe(0);
    expect(bm25.has("mem_d")).toBe(false);
    // Idempotent on a missing id.
    expect(await deleteIndexed(new StateKV(state), "mem_d")).toBe(false);
  });

  it("deleteIndexed removes persisted vector rows without a vector map", async () => {
    setVectorStore(store);
    // No embedding provider: no VectorIndex, but the persisted rows still go.
    setVectorIndex(null);
    state.set(KV.memories, "mem_n", makeMemory({ id: "mem_n", content: "no provider" }));
    state.set(KV.accessLog, "mem_n", { count: 1 });
    state.db
      .prepare("INSERT INTO vectors (id, session_id, dims, embedding, input_hash, hash_state) VALUES ('mem_n', 'memory', 2, ?, '', 'verified')")
      .run(Buffer.from(v(1, 1).buffer));
    expect(await deleteIndexed(new StateKV(state), "mem_n")).toBe(true);
    expect(state.get(KV.memories, "mem_n")).toBeNull();
    expect(state.get(KV.accessLog, "mem_n")).toBeNull();
    expect(rows()).toEqual([]);
  });

  it("applies map mutations in commit order when a post-commit callback opens its own transaction", () => {
    state.transaction(() => {
      state.afterCommit(() => state.transaction(() => vi.remove("x")));
      vi.add("x", "s", v(1, 0), "h");
    });
    expect(rows()).toEqual([]);
    expect(vi.size).toBe(0);
    // A rollback inside a callback drops only its own callbacks.
    state.transaction(() => {
      state.afterCommit(() => {
        try {
          state.transaction(() => {
            vi.add("y", "s", v(1, 0), "h");
            throw new Error("boom");
          });
        } catch {}
      });
      vi.add("z", "s", v(0, 1), "h");
    });
    expect(rows().map((r) => r.id)).toEqual(["z"]);
    expect(vi.size).toBe(1);

    // A callback that mutates OUTSIDE a transaction while the queue drains
    // still lands behind the work committed before it.
    state.transaction(() => {
      state.afterCommit(() => vi.remove("w"));
      vi.add("w", "s", v(1, 0), "h");
    });
    expect(rows().map((r) => r.id)).toEqual(["z"]);
    expect(vi.size).toBe(1);
  });

  it("exact removal drops one row and leaves the parent's other chunks", () => {
    vi.add("p#0", "s", v(1, 0), "h");
    vi.add("p#1", "s", v(0, 1), "h");
    vi.add("q", "s", v(1, 1), "h");
    vi.remove("p#0", true);
    expect(rows().map((r) => r.id).sort()).toEqual(["p#1", "q"]);
    expect(vi.size).toBe(2);
    // Exact on a parent leaves its chunks; cascading takes them.
    vi.add("q#0", "s", v(1, 0), "h");
    vi.remove("q", true);
    expect(rows().map((r) => r.id).sort()).toEqual(["p#1", "q#0"]);
    vi.remove("q");
    expect(rows().map((r) => r.id)).toEqual(["p#1"]);
    expect(vi.size).toBe(1);
  });

  it("leaves a store-less VectorIndex untouched in behaviour", () => {
    const plain = new VectorIndex();
    plain.add("p#0", "s", v(1, 0));
    plain.add("p#1", "s", v(0, 1));
    plain.add("p", "s", v(1, 1));
    expect(plain.size).toBe(1);
    plain.remove("p");
    expect(plain.size).toBe(0);
    expect(SearchIndex).toBeDefined();
  });
});
