import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { HybridSearch } from "../src/state/hybrid-search.js";
import { SearchIndex } from "../src/state/search-index.js";
import { VectorIndex } from "../src/state/vector-index.js";
import { KV } from "../src/state/schema.js";
import { memoryToObservation } from "../src/state/memory-utils.js";
import type { Memory } from "../src/types.js";
import { makeMemory, mockKV, settle } from "./helpers/mocks.js";

const AUTH_NOTE: Partial<Memory> = {
  title: "Edit auth middleware",
  content: "Modified the auth middleware to validate JWT tokens",
  concepts: ["authentication", "jwt"],
  files: ["src/middleware/auth.ts"],
  strength: 7,
};

describe("HybridSearch", () => {
  let bm25: SearchIndex;
  let kv: ReturnType<typeof mockKV>;

  async function store(memory: Memory): Promise<void> {
    bm25.add(memoryToObservation(memory));
    await kv.set(KV.memories, memory.id, memory);
  }

  beforeEach(() => {
    bm25 = new SearchIndex();
    kv = mockKV();
  });

  it("returns BM25-only results when no vector index is provided", async () => {
    await store(makeMemory({ ...AUTH_NOTE, id: "mem_1" }));

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("auth");

    expect(results.length).toBe(1);
    expect(results[0].observation.id).toBe("mem_1");
    expect(results[0].vectorScore).toBe(0);
    expect(results[0].bm25Score).toBeGreaterThan(0);
  });

  it("omits zero totals in cc mode and keeps weak positive matches", async () => {
    const vectors = new VectorIndex();
    for (const [id, score] of [["zero", 0], ["negative", -1], ["weak", 0.01]] as const) {
      await store(makeMemory({ id }));
      vectors.add(id, "memory", new Float32Array([score, 1]));
    }
    const provider = { name: "stub", dimensions: 2, embed: async () => new Float32Array([1, 0]) };
    const hybrid = new HybridSearch(bm25, vectors, provider as never, kv as never);
    expect((await hybrid.search("unrelated")).map(hit => hit.observation.id)).toEqual(["weak"]);
  });

  it("returns empty results for no-match query", async () => {
    await store(makeMemory({ ...AUTH_NOTE, id: "mem_1" }));

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("database");
    expect(results).toEqual([]);
  });

  it("combinedScore is derived from bm25Score when no vector index", async () => {
    await store(makeMemory({ ...AUTH_NOTE, id: "mem_1" }));

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("auth");

    expect(results[0].combinedScore).toBeGreaterThan(0);
    expect(results[0].vectorScore).toBe(0);
  });

  it("results are sorted by combinedScore descending", async () => {
    await store(
      makeMemory({
        ...AUTH_NOTE,
        id: "mem_1",
        title: "auth handler",
        content: "auth auth auth module",
        concepts: ["auth"],
      }),
    );
    await store(
      makeMemory({
        ...AUTH_NOTE,
        id: "mem_2",
        title: "database setup",
        content: "auth connection config",
        concepts: ["database"],
      }),
    );

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("auth");

    expect(results.length).toBe(2);
    expect(results[0].combinedScore).toBeGreaterThanOrEqual(
      results[1].combinedScore,
    );
  });

  it("respects limit parameter", async () => {
    for (let i = 0; i < 10; i++) {
      await store(makeMemory({ ...AUTH_NOTE, id: `mem_${i}`, title: `auth feature ${i}` }));
    }

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("auth", 3);
    expect(results.length).toBe(3);
  });

  it("skips memories not found in KV", async () => {
    bm25.add(memoryToObservation(makeMemory({ ...AUTH_NOTE, id: "mem_missing" })));

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("auth");
    expect(results).toEqual([]);
  });

  it("resolves an indexed saved memory through KV.memories", async () => {
    await store(
      makeMemory({
        ...AUTH_NOTE,
        id: "mem_abc",
        title: "Test memory for search",
        content: "Test memory for search",
        concepts: ["test", "search"],
        files: [],
      }),
    );

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("test memory search");

    expect(results.length).toBe(1);
    expect(results[0].observation.id).toBe("mem_abc");
    expect(results[0].observation.narrative).toBe("Test memory for search");
    expect(results[0].observation.concepts).toEqual(["test", "search"]);
  });

  it("fills a filtered page from rows below fused rank 100", async () => {
    for (let i = 0; i < 150; i++) {
      await store(makeMemory({ ...AUTH_NOTE, id: `mem_a${i}`, agentId: "agent-a", title: "auth token", content: "auth auth auth", concepts: [], files: [] }));
    }
    const agentB: string[] = [];
    for (let i = 0; i < 5; i++) {
      agentB.push(`mem_b${i}`);
      await store(
        makeMemory({
          ...AUTH_NOTE,
          id: `mem_b${i}`,
          agentId: "agent-b",
          title: "release checklist",
          content: "auth is one step among many others in this long release checklist for the router firmware",
          concepts: [],
          files: [],
        }),
      );
    }

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const unfiltered = await hybrid.search("auth", 200);
    const lowestAgentB = Math.min(...agentB.map((id) => unfiltered.findIndex((r) => r.observation.id === id)));
    expect(lowestAgentB).toBeGreaterThanOrEqual(100);

    const results = await hybrid.search("auth", 10, (o) => o.agentId === "agent-b");
    expect(results.map((r) => r.observation.id).sort()).toEqual(agentB);
  });

  function countMemoryReads(): () => number {
    let reads = 0;
    const get = kv.get;
    kv.get = async <T>(scope: string, key: string): Promise<T | null> => {
      if (scope === KV.memories) reads++;
      return get<T>(scope, key);
    };
    return () => reads;
  }

  it("walks a filtered pool in batches of at least 32 and stops when the page is full", async () => {
    for (let i = 0; i < 50; i++) {
      await store(makeMemory({ ...AUTH_NOTE, id: `mem_${i}`, agentId: "agent-b", title: `auth feature ${i}` }));
    }
    const reads = countMemoryReads();

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("auth", 5, (o) => o.agentId === "agent-b");

    expect(results).toHaveLength(5);
    expect(reads()).toBe(32);
  });

  it("fills a filtered page from BM25 matches below rank 1000", async () => {
    for (let i = 0; i < 1100; i++) {
      await store(makeMemory({ ...AUTH_NOTE, id: `mem_a${i}`, agentId: "agent-a", title: "auth token", content: "auth auth auth", concepts: [], files: [] }));
    }
    const agentB: string[] = [];
    for (let i = 0; i < 40; i++) {
      agentB.push(`mem_b${i}`);
      await store(
        makeMemory({
          ...AUTH_NOTE,
          id: `mem_b${i}`,
          agentId: "agent-b",
          title: `release checklist ${i}`,
          content: "auth is one step among many others in this long release checklist for the router firmware",
          concepts: [],
          files: [],
        }),
      );
    }

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const unfiltered = await hybrid.search("auth", 1140);
    const lowestAgentB = Math.min(...agentB.map((id) => unfiltered.findIndex((r) => r.observation.id === id)));
    expect(lowestAgentB).toBeGreaterThanOrEqual(1000);

    const results = await hybrid.search("auth", 30, (o) => o.agentId === "agent-b");
    expect(results).toHaveLength(30);
    expect(results.every((r) => r.observation.agentId === "agent-b")).toBe(true);
  });

  it.each([1, 3])("fills a filtered page from vector matches below rank 1000 (%i vectors per memory)", async (chunks) => {
    const near = new Float32Array([1, 0]);
    const far = new Float32Array([0.2, 1]);
    const vectors = new VectorIndex();
    const addVectors = (id: string, embedding: Float32Array) => {
      for (let c = 0; c < chunks; c++) vectors.add(chunks > 1 ? `${id}#${c}` : id, "memory", embedding);
    };
    for (let i = 0; i < 1100; i++) {
      await store(makeMemory({ ...AUTH_NOTE, id: `mem_a${i}`, agentId: "agent-a", title: "garden", content: "tomatoes", concepts: [], files: [] }));
      addVectors(`mem_a${i}`, near);
    }
    for (let i = 0; i < 40; i++) {
      await store(makeMemory({ ...AUTH_NOTE, id: `mem_b${i}`, agentId: "agent-b", title: "kitchen", content: "onions", concepts: [], files: [] }));
      addVectors(`mem_b${i}`, far);
    }
    const provider = { name: "stub", dimensions: 2, embed: async () => near, embedBatch: async () => [near] };

    const hybrid = new HybridSearch(bm25, vectors, provider as never, kv as never);
    const results = await hybrid.search("query", 30, (o) => o.agentId === "agent-b");
    expect(results).toHaveLength(30);
    expect(results.every((r) => r.observation.agentId === "agent-b")).toBe(true);
    expect(new Set(results.map((r) => r.observation.id)).size).toBe(30);
  });

  it("reads each ranked row at most once when the filter matches nothing", async () => {
    for (let i = 0; i < 1200; i++) {
      await store(makeMemory({ ...AUTH_NOTE, id: `mem_${i}`, agentId: "agent-a", title: `auth feature ${i}` }));
    }
    const reads = countMemoryReads();

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("auth", 60, (o) => o.agentId === "agent-b");

    expect(results).toEqual([]);
    expect(reads()).toBeLessThanOrEqual(1200);
  });

  it("resolves no more rows than the page needs when unfiltered", async () => {
    for (let i = 0; i < 60; i++) {
      await store(makeMemory({ ...AUTH_NOTE, id: `mem_${i}`, title: `auth feature ${i}` }));
    }
    let memoryGets = 0;
    const get = kv.get;
    kv.get = async <T>(scope: string, key: string): Promise<T | null> => {
      if (scope === KV.memories) memoryGets++;
      return get<T>(scope, key);
    };

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("auth", 5);
    expect(results).toHaveLength(5);
    expect(memoryGets).toBe(5);
  });

  describe("probe capture", () => {
    let dir: string;
    let file: string;

    beforeEach(() => {
      dir = mkdtempSync(join(tmpdir(), "am-capture-"));
      file = join(dir, "capture.jsonl");
    });
    afterEach(() => {
      vi.unstubAllEnvs();
      rmSync(dir, { recursive: true, force: true });
    });

    async function seed(n: number) {
      for (let i = 0; i < n; i++) {
        await store(makeMemory({ ...AUTH_NOTE, id: `mem_${i}`, title: `auth feature ${i}` }));
      }
      // Two rows the index still ranks whose memory is gone: the page backfills past them.
      await kv.delete(KV.memories, "mem_0");
      await kv.delete(KV.memories, "mem_3");
    }

    it("returns the same page with the capture on or off, and reads the 20-row head only while it is on", async () => {
      await seed(60);
      const hybrid = new HybridSearch(bm25, null, null, kv as never);

      const off = await hybrid.search("auth", 5);
      vi.stubEnv("AGENTMEMORY_PROBE_CAPTURE", file);
      let memoryGets = 0;
      const get = kv.get;
      kv.get = async <T>(scope: string, key: string): Promise<T | null> => {
        if (scope === KV.memories) memoryGets++;
        return get<T>(scope, key);
      };
      const on = await hybrid.search("auth", 5);

      expect(off).toHaveLength(5);
      expect(on).toEqual(off);
      expect(memoryGets).toBeGreaterThanOrEqual(20);
      const lines = readFileSync(file, "utf8").trim().split("\n").map((l) => JSON.parse(l));
      expect(lines).toHaveLength(1);
      expect(lines[0]).toMatchObject({ query: "auth", point: "head", count: 20 });
      expect(lines[0].ids.slice(0, 5)).toEqual(on.map((r) => r.observation.id));
    });

    it("writes nothing while the variable is unset", async () => {
      await seed(30);
      await new HybridSearch(bm25, null, null, kv as never).search("auth", 5);
      expect(() => readFileSync(file)).toThrow(/ENOENT/);
    });
  });

  describe("the query embed", () => {
    const provider = (embed: () => Promise<Float32Array>) => ({ name: "stub", dimensions: 2, embed, embedBatch: async () => [] });

    async function withVectors() {
      await store(makeMemory({ ...AUTH_NOTE, id: "mem_1" }));
      const vectors = new VectorIndex();
      vectors.add("mem_1", "memory", new Float32Array([1, 0]));
      return vectors;
    }

    it("is requested before the BM25 leg runs", async () => {
      const calls: string[] = [];
      const vectors = await withVectors();
      const search = bm25.search.bind(bm25);
      bm25.search = (query, limit) => {
        calls.push("bm25");
        return search(query, limit);
      };
      const hybrid = new HybridSearch(
        bm25,
        vectors,
        provider(async () => {
          calls.push("embed");
          return new Float32Array([1, 0]);
        }) as never,
        kv as never,
      );

      const results = await hybrid.search("auth");

      expect(calls).toEqual(["embed", "bm25"]);
      expect(results[0].vectorScore).toBeGreaterThan(0.99);
    });

    it("a BM25 failure surfaces as that failure, and the embed's own failure is not left unhandled", async () => {
      const unhandled = vi.fn();
      process.on("unhandledRejection", unhandled);
      try {
        const vectors = await withVectors();
        bm25.search = () => {
          throw new Error("bm25 broke");
        };
        const hybrid = new HybridSearch(
          bm25,
          vectors,
          provider(async () => {
            await settle();
            throw new Error("embedder down");
          }) as never,
          kv as never,
        );

        await expect(hybrid.search("auth")).rejects.toThrow("bm25 broke");
        await settle();
        await settle();
        expect(unhandled).not.toHaveBeenCalled();
      } finally {
        process.off("unhandledRejection", unhandled);
      }
    });

    it("a synchronous throw from the provider is a failed embed: BM25 answers", async () => {
      const vectors = await withVectors();
      const hybrid = new HybridSearch(
        bm25,
        vectors,
        provider(() => {
          throw new Error("no connection");
        }) as never,
        kv as never,
      );

      const results = await hybrid.search("auth");

      expect(results.map((r) => r.observation.id)).toEqual(["mem_1"]);
      expect(results[0].vectorScore).toBe(0);
    });
  });
});
