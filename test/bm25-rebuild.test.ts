import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { SqliteState } from "../src/runtime/state.js";
import { SqliteVectorStore } from "../src/runtime/vectors.js";
import { VectorIndex } from "../src/state/vector-index.js";
import { KV } from "../src/state/schema.js";
import { chunkText } from "../src/state/chunker.js";
import { enumerateIndexCorpus, memoryEmbedJobs, memoryIsIndexed } from "../src/state/index-corpus.js";
import {
  getSearchIndex,
  isMemoryIndexReady,
  rebuildBm25FromContent,
  setVectorStore,
  setVectorIndex,
} from "../src/functions/search.js";
import type { CompressedObservation, Memory } from "../src/types.js";
import { makeMemory } from "./helpers/mocks.js";

vi.mock("../src/state/chunker.js", async (importOriginal) => {
  const original = await importOriginal<typeof import("../src/state/chunker.js")>();
  return { ...original, chunkText: vi.fn(original.chunkText) };
});

const leftover: CompressedObservation = {
  id: "leftover",
  sessionId: "s",
  timestamp: "",
  title: "leftover",
  facts: [],
  narrative: "from a previous life",
  concepts: [],
  files: [],
};

const v = (...xs: number[]) => new Float32Array(xs);

describe("BM25 rebuild from content", () => {
  let dir: string;
  let state: SqliteState;
  const savedEnv = { ...process.env };

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "am-bm25-"));
    state = new SqliteState(join(dir, "state.sqlite"));
  });

  afterEach(() => {
    getSearchIndex().clear();
    setVectorStore(null);
    setVectorIndex(null);
    state.close();
    rmSync(dir, { recursive: true, force: true });
    process.env = { ...savedEnv };
  });

  function seed() {
    // Interleaved with rows of other scopes (including legacy observation and
    // session rows an older daemon left in the file): only memories are the
    // corpus, in seq order.
    state.set("mem:obs:ses_live", "obs_1", { id: "obs_1", title: "zebras observation", narrative: "zebras" });
    state.set(KV.memories, "mem_1", makeMemory({ id: "mem_1", content: "latest memory about zebras" }));
    state.set(KV.lessons, "lsn_1", { id: "lsn_1", content: "zebras lesson" });
    state.set(KV.memories, "mem_old", makeMemory({ id: "mem_old", content: "superseded memory", isLatest: false }));
    state.set(KV.memories, "mem_blank", makeMemory({ id: "mem_blank", content: "", title: "" }));
    state.set("mem:sessions", "ses_live", { id: "ses_live", title: "zebras session" });
    state.set(KV.memories, "mem_legacy", makeMemory({ id: "mem_legacy", content: "legacy row without isLatest", isLatest: undefined } as never));
    state.set(KV.memories, "mem_2", makeMemory({ id: "mem_2", content: "second latest memory about lions" }));
  }

  it("enumerates only memories, in seq order, with one eligibility rule", () => {
    seed();
    const items = Array.from(enumerateIndexCorpus(state.db));
    expect(items.map((i) => i.key)).toEqual(["mem_1", "mem_old", "mem_blank", "mem_legacy", "mem_2"]);
    expect(items.filter((i) => i.doc).map((i) => i.key)).toEqual(["mem_1", "mem_legacy", "mem_2"]);
    for (const i of items) expect(i.jobs.length > 0).toBe(i.doc !== null);
    const mem1 = items.find((i) => i.key === "mem_1")!;
    expect(mem1.doc!.sessionId).toBe("memory");
    expect(mem1.jobs[0]).toEqual({ id: "mem_1", sessionId: "memory", text: `${mem1.row.title}\n\n${mem1.row.content}` });
  });

  it("pages through more rows than one read returns", () => {
    // One transaction: 1203 separate commits made this test fail under full-suite disk contention.
    state.transaction(() => {
      for (let i = 0; i < 1203; i++) state.set(KV.memories, `mem_${i}`, makeMemory({ id: `mem_${i}`, content: `content ${i}` }));
    });
    const keys = Array.from(enumerateIndexCorpus(state.db)).map((i) => i.key);
    expect(keys).toHaveLength(1203);
    expect(keys[0]).toBe("mem_0");
    expect(keys[1202]).toBe("mem_1202");
    expect(new Set(keys).size).toBe(1203);
  });

  it("rebuilds BM25 from content and never touches the vector index", async () => {
    seed();
    const vectors = new SqliteVectorStore(state);
    const vi = new VectorIndex();
    vi.attachStore(vectors);
    vi.add("mem_1", "memory", v(1, 0), "h");
    vi.add("stale_orphan", "x", v(0, 1), "h");
    setVectorIndex(vi);
    setVectorStore(vectors);

    const idx = getSearchIndex();
    idx.add(leftover);
    const r = await rebuildBm25FromContent(state.db);

    expect(r.rows).toBe(5);
    expect(r.docs).toBe(3);
    expect(idx.size).toBe(3);
    expect(["mem_1", "mem_legacy", "mem_2"].every((id) => idx.has(id))).toBe(true);
    expect(["leftover", "mem_old", "mem_blank", "obs_1", "lsn_1", "ses_live"].some((id) => idx.has(id))).toBe(false);
    expect(idx.search("zebras", 10).map((h) => h.obsId)).toEqual(["mem_1"]);
    expect(isMemoryIndexReady()).toBe(true);
    // Vectors: same two entries, same rows, nothing re-embedded or cleared.
    expect(vi.size).toBe(2);
    expect(vectors.count()).toBe(2);
    expect(r.readMs).toBeGreaterThanOrEqual(0);
    expect(r.indexMs).toBeGreaterThanOrEqual(0);
  });

  it("skips malformed memory rows instead of failing the boot", async () => {
    seed();
    // Non-string fields where strings are expected: not indexable, not fatal.
    state.set(KV.memories, "mem_objtitle", makeMemory({ id: "mem_objtitle", content: "content", title: { toString: 0 } as never }));
    state.set(KV.memories, "mem_numcontent", makeMemory({ id: "mem_numcontent", content: 7 as never }));
    // Missing array fields default cleanly in both legs; a non-array files value is skipped.
    const { concepts: _c, files: _f, ...bare } = makeMemory({ id: "mem_bare", content: "bare zebras without arrays" });
    state.set(KV.memories, "mem_bare", bare);
    state.set(KV.memories, "mem_badfiles", makeMemory({ id: "mem_badfiles", content: "zebras bad files", files: "not-a-list" as never }));
    state.db.prepare("INSERT INTO kv (scope, key, value, updated_at) VALUES (?, ?, ?, ?)").run(KV.memories, "mem_badjson", "{not json", 0);
    const items = Array.from(enumerateIndexCorpus(state.db));
    expect(items.find((i) => i.key === "mem_objtitle")).toMatchObject({ doc: null, jobs: [] });
    expect(items.find((i) => i.key === "mem_numcontent")).toMatchObject({ doc: null, jobs: [] });
    expect(items.find((i) => i.key === "mem_badfiles")).toMatchObject({ doc: null, jobs: [], error: "memory.files must be an array" });
    expect(items.find((i) => i.key === "mem_bare")!.doc).not.toBeNull();
    expect(items.find((i) => i.key === "mem_bare")!.jobs).toHaveLength(1);
    expect(items.some((i) => i.key === "mem_badjson")).toBe(false);
    const r = await rebuildBm25FromContent(state.db);
    expect(r).toMatchObject({ docs: 4, rows: 9, skipped: 1 });
    expect(getSearchIndex().has("mem_objtitle")).toBe(false);
    expect(getSearchIndex().has("mem_badfiles")).toBe(false);
    expect(getSearchIndex().has("mem_bare")).toBe(true);
    expect(getSearchIndex().search("zebras", 10).map((h) => h.obsId).sort()).toEqual(["mem_1", "mem_bare"]);
    expect(isMemoryIndexReady()).toBe(true);
  });

  it("builds the BM25 documents without chunking, and the embed jobs only when they are read", async () => {
    seed();
    vi.mocked(chunkText).mockClear();

    await rebuildBm25FromContent(state.db);
    expect(chunkText).not.toHaveBeenCalled();

    const items = Array.from(enumerateIndexCorpus(state.db));
    expect(items.filter((i) => i.doc)).toHaveLength(3);
    expect(chunkText).not.toHaveBeenCalled();

    expect(items.flatMap((i) => i.jobs)).toHaveLength(3);
    expect(chunkText).toHaveBeenCalledTimes(3);
  });

  it("keeps out of both legs a row whose concepts is not a list, as when the jobs were built for every row", async () => {
    seed();
    state.set(KV.memories, "mem_strconcepts", makeMemory({ id: "mem_strconcepts", content: "zebras with a string concept", concepts: "zebra" as never }));

    const item = Array.from(enumerateIndexCorpus(state.db)).find((i) => i.key === "mem_strconcepts")!;
    expect(item.error).toMatch(/join is not a function/);
    expect(item.doc).toBeNull();
    expect(item.jobs).toEqual([]);

    const r = await rebuildBm25FromContent(state.db);
    expect(r).toMatchObject({ docs: 3, rows: 6, skipped: 1 });
    expect(getSearchIndex().has("mem_strconcepts")).toBe(false);
  });

  it("memoryIsIndexed gives memoryEmbedJobs' verdict, and throws where it throws, without chunking", () => {
    process.env.AGENTMEMORY_CHUNK_MAX_CHARS = "40";
    const shapes: Array<Record<string, unknown>> = [
      {},
      { content: "x".repeat(40) },
      { content: "x".repeat(41) },
      { content: " ".repeat(500) },
      { content: "line one\n\n\n\nline two ".repeat(20) },
      { content: "" },
      { title: "" },
      { title: 7 },
      { content: 7 },
      { isLatest: false },
      { isLatest: undefined },
      { concepts: undefined },
      { concepts: null },
      { concepts: [] },
      { concepts: ["a", "b"] },
      { concepts: "not a list" },
      { concepts: 5 },
      { files: undefined },
      { files: null },
      { files: [] },
      { files: ["src/a.ts"] },
      { files: "not a list" },
      { files: 5 },
      { sessionIds: ["ses_1"] },
      { sessionIds: "ses_1" },
      { id: "" },
      { id: 7 },
    ];
    for (const shape of shapes) {
      const memory = makeMemory({ id: "mem_shape", content: "some content", ...shape } as Partial<Memory>);
      vi.mocked(chunkText).mockClear();
      let verdict: boolean | string;
      try {
        verdict = memoryIsIndexed(memory);
      } catch (err) {
        verdict = (err as Error).message;
      }
      expect(chunkText).not.toHaveBeenCalled();
      let expected: boolean | string;
      try {
        expected = memoryEmbedJobs(memory).length > 0;
      } catch (err) {
        expected = (err as Error).message;
      }
      expect(verdict, JSON.stringify(shape)).toBe(expected);
    }
    expect(memoryIsIndexed(null)).toBe(false);
    expect(memoryIsIndexed(undefined)).toBe(false);
  });

  it("is idempotent and yields an empty index on an empty store", async () => {
    const r = await rebuildBm25FromContent(state.db);
    expect(r).toMatchObject({ docs: 0, rows: 0 });
    expect(getSearchIndex().size).toBe(0);
    seed();
    await rebuildBm25FromContent(state.db);
    await rebuildBm25FromContent(state.db);
    expect(getSearchIndex().size).toBe(3);
  });
});
