import { describe, it, expect, beforeEach, vi } from "vitest";

import { HybridSearch } from "../src/state/hybrid-search.js";
import { SearchIndex } from "../src/state/search-index.js";
import { memoryToObservation } from "../src/state/memory-utils.js";
import { KV } from "../src/state/schema.js";
import type { Memory } from "../src/types.js";
import { makeMemory, mockKV } from "./helpers/mocks.js";

const RUNBOOK: Partial<Memory> = {
  title: "deploy runbook",
  content: "The deploy runbook lives in ops and the tripwire verifies it",
  concepts: ["deploy", "runbook"],
  type: "architecture",
  strength: 7,
};

describe("search suppresses memories that are no longer the latest version", () => {
  let bm25: SearchIndex;
  let kv: ReturnType<typeof mockKV>;

  // Index a memory the way production does: the BM25 entry carries the
  // memory's id + synthetic sessionId, and the record lives in KV.memories,
  // which is the only scope a hit resolves through.
  async function indexMemory(mem: Memory) {
    const doc = memoryToObservation(mem);
    bm25.add(doc);
    await kv.set(KV.memories, mem.id, mem);
  }

  beforeEach(() => {
    bm25 = new SearchIndex();
    kv = mockKV();
  });

  // THE CATASTROPHIC CASE. types.ts declares `isLatest: boolean` as
  // required, so the predicate `isLatest !== false` looks redundant and
  // invites simplification to truthiness. Rows written before the field
  // existed carry no value at runtime: truthiness would hide the entire
  // corpus in order to suppress a handful of demoted rows.
  it("returns a legacy memory with no isLatest field", async () => {
    const legacy = makeMemory({ id: "mem_legacy", ...RUNBOOK });
    delete (legacy as Partial<Memory>).isLatest;
    await indexMemory(legacy);

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("runbook");

    expect(results.map((r) => r.observation.id)).toEqual(["mem_legacy"]);
  });

  it("returns a memory explicitly marked isLatest:true", async () => {
    await indexMemory(makeMemory({ id: "mem_latest", ...RUNBOOK, isLatest: true }));

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("runbook");

    expect(results.map((r) => r.observation.id)).toEqual(["mem_latest"]);
  });

  it("excludes a memory explicitly marked isLatest:false", async () => {
    await indexMemory(makeMemory({ id: "mem_stale", ...RUNBOOK, isLatest: false }));

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("runbook");

    expect(results).toEqual([]);
  });

  it("refills the page from lower-ranked eligible rows instead of underfilling", async () => {
    // Three stale rows interleaved with eligible ones. The page must come
    // back with every eligible row, not short by the number rejected.
    for (const id of ["mem_a", "mem_b", "mem_c"]) {
      await indexMemory(makeMemory({ id, ...RUNBOOK }));
    }
    for (const id of ["mem_x", "mem_y", "mem_z"]) {
      await indexMemory(makeMemory({ id, ...RUNBOOK, isLatest: false }));
    }

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const results = await hybrid.search("runbook");
    const ids = results.map((r) => r.observation.id);

    expect(new Set(ids)).toEqual(new Set(["mem_a", "mem_b", "mem_c"]));
  });

  it("resolves only as far as the page needs, not the whole candidate pool", async () => {
    // 30 eligible rows, page size 2. A full-pool materialisation would
    // read all 30; progressive refill must stop at the page.
    for (let i = 0; i < 30; i++) {
      await indexMemory(makeMemory({ id: `mem_${i}`, ...RUNBOOK }));
    }

    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    const get = vi.spyOn(kv, "get");
    const results = await hybrid.search("runbook", 2);

    expect(results.length).toBe(2);
    // retrievalDepth floors at 20, so the first batch is 20 rows / 20
    // reads, not the whole pool.
    expect(get.mock.calls.length).toBeLessThanOrEqual(20);
  });

  it("terminates when every candidate is ineligible", async () => {
    for (let i = 0; i < 5; i++) {
      await indexMemory(makeMemory({ id: `mem_${i}`, ...RUNBOOK, isLatest: false }));
    }

    const get = kv.get.bind(kv);
    const seen = new Set<string>();
    kv.get = async <T>(scope: string, id: string) => {
      if (seen.has(id)) throw new Error("candidate cursor did not advance");
      seen.add(id);
      return get<T>(scope, id);
    };
    const hybrid = new HybridSearch(bm25, null, null, kv as never);
    expect(await hybrid.search("runbook")).toEqual([]);
    expect(seen.size).toBe(5);
  });
});
