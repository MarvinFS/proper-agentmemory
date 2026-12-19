import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";

import { registerRememberFunction } from "../src/functions/remember.js";
import { setVectorIndex, setEmbeddingProvider, getVectorIndex, getSearchIndex } from "../src/functions/search.js";
import { KV } from "../src/state/schema.js";
import { VectorIndex } from "../src/state/vector-index.js";
import type { EmbeddingProvider } from "../src/types.js";
import { mockSdk } from "./helpers/mocks.js";
import { vectorStores } from "./helpers/stores.js";

// Counts distinct PARENTS, not raw vectors. "one vector per memory" was
// the old contract; under chunking a memory owns as many vectors as it
// has chunks, and what callers actually depend on is that it resolves to
// exactly one retrievable row.
function distinctParents(idx: VectorIndex): Set<string> {
  const ids = idx.search(new Float32Array([0.1, 0.2, 0.3]), 1000);
  return new Set(ids.map((r) => r.obsId));
}

describe("vector index population on remember", () => {
  const mockEmbedder: EmbeddingProvider = {
    name: "test",
    dimensions: 3,
    embed: async (_text: string) => new Float32Array([0.1, 0.2, 0.3]),
    embedBatch: async (_texts: string[]) =>
      _texts.map(() => new Float32Array([0.1, 0.2, 0.3])),
  };

  let stores: ReturnType<typeof vectorStores>;
  let vectorIndex: VectorIndex;

  beforeEach(() => {
    getSearchIndex().clear();
    stores = vectorStores();
    vectorIndex = stores.index;
    setEmbeddingProvider(mockEmbedder);
  });

  afterEach(() => {
    setEmbeddingProvider(null);
    getSearchIndex().clear();
    stores.close();
  });

  it("rolls back both versions and indexes if removing the previous vector fails", async () => {
    const sdk = mockSdk();
    registerRememberFunction(sdk as never, stores.kv);
    const { id } = await sdk.trigger("mem::remember", { content: "revision rollback" }) as { id: string };
    stores.state.db.exec("CREATE TRIGGER reject_vector BEFORE DELETE ON vectors BEGIN SELECT RAISE(ABORT, 'disk full'); END");
    await expect(sdk.trigger("mem::remember", { content: "replacement", supersedesId: id })).rejects.toThrow("disk full");
    expect(stores.state.list(KV.memories)).toMatchObject([{ id, isLatest: true }]);
    expect(distinctParents(vectorIndex)).toEqual(new Set([id]));
    expect(getSearchIndex().has(id)).toBe(true);
  });

  it("keeps the previous version on disk but removes it from both indexes", async () => {
    const sdk = mockSdk();
    registerRememberFunction(sdk as never, stores.kv);
    const content = "The proxy terminates TLS and forwards to the application";
    const first = await sdk.trigger("mem::remember", { content }) as { id: string };
    const next = await sdk.trigger("mem::remember", { content: content + " server" }) as { id: string };
    expect(next).toMatchObject({ supersedes: [first.id] });
    expect(stores.state.get(KV.memories, first.id)).toMatchObject({ isLatest: false });
    expect(getSearchIndex().has(first.id)).toBe(false);
    expect(getSearchIndex().has(next.id)).toBe(true);
    expect(distinctParents(vectorIndex)).toEqual(new Set([next.id]));
    expect(stores.state.db.prepare("SELECT id FROM vectors").all()).toEqual([{ id: next.id }]);
  });

  it("keeps unrelated memories in both indexes", async () => {
    const sdk = mockSdk();
    registerRememberFunction(sdk as never, stores.kv);
    const ids = new Set<string>();
    for (const content of ["Store backups offline", "Rotate service credentials"]) {
      const row = await sdk.trigger("mem::remember", { content }) as { id: string };
      ids.add(row.id);
    }
    expect(distinctParents(vectorIndex)).toEqual(ids);
    for (const id of ids) expect(getSearchIndex().has(id)).toBe(true);
  });

  it("writes exactly one vector, under the bare id, for a memory of a single chunk", async () => {
    const sdk = mockSdk();
    registerRememberFunction(sdk as never, stores.kv);

    await sdk.trigger({
      function_id: "mem::remember",
      payload: { content: "a short note that fits one chunk", type: "fact" },
    });

    expect(vectorIndex.size).toBe(1);
    const [only] = [...distinctParents(vectorIndex)];
    expect(stores.state.db.prepare("SELECT id, length(input_hash) AS len FROM vectors").all()).toEqual([{ id: only, len: 64 }]);
  });

  it("writes one vector per chunk of a long memory, resolving to one row", async () => {
    const sdk = mockSdk();
    registerRememberFunction(sdk as never, stores.kv);

    // ~7.8k chars over many paragraphs — the shape that embeds to mush
    // as a single vector.
    const content = Array.from(
      { length: 20 },
      (_, i) => `SECTION ${i}\n` + `topic ${i} detail sentence. `.repeat(15),
    ).join("\n\n");
    const result = (await sdk.trigger({
      function_id: "mem::remember",
      payload: { content, type: "architecture", concepts: ["alpha", "beta"] },
    })) as { success: boolean; id: string };

    expect(result.success).toBe(true);
    expect(vectorIndex.size).toBeGreaterThan(1);
    // …and every one of them collapses back to the single parent id.
    expect([...distinctParents(vectorIndex)]).toEqual([result.id]);
  });

  it("commits the vectors of a multi-chunk save in one transaction, reading the memory once", async () => {
    const sdk = mockSdk();
    registerRememberFunction(sdk as never, stores.kv);
    const exec = vi.spyOn(stores.state.db, "exec");
    const get = vi.spyOn(stores.state, "get");
    // The row is written before the embed starts: count from here.
    setEmbeddingProvider({
      ...mockEmbedder,
      embedBatch: async (texts: string[]) => {
        exec.mockClear();
        get.mockClear();
        return texts.map(() => new Float32Array([0.1, 0.2, 0.3]));
      },
    });

    const content = Array.from(
      { length: 20 },
      (_, i) => `SECTION ${i}\n` + `topic ${i} detail sentence. `.repeat(15),
    ).join("\n\n");
    const result = (await sdk.trigger("mem::remember", { content, type: "architecture" })) as { id: string };

    const stored = (stores.state.db.prepare("SELECT id FROM vectors ORDER BY seq").all() as Array<{ id: string }>).map((r) => r.id);
    expect(stored.length).toBeGreaterThan(2);
    expect(stored).toEqual(stored.map((_, i) => `${result.id}#${i}`));
    expect(exec.mock.calls.filter((c) => c[0] === "COMMIT")).toHaveLength(1);
    expect(get.mock.calls.filter((c) => c[0] === KV.memories)).toHaveLength(1);
    expect(vectorIndex.size).toBe(stored.length);
  });

  it("handles missing embedder gracefully (vectorIndex stays null)", async () => {
    // Override beforeEach setup: this case wants null state explicitly.
    setVectorIndex(null);
    setEmbeddingProvider(null);

    const sdk = mockSdk();
    registerRememberFunction(sdk as never, stores.kv);

    const result = await sdk.trigger({
      function_id: "mem::remember",
      payload: { content: "This should work without vector index", type: "fact" },
    });

    expect((result as { success: boolean }).success).toBe(true);
    expect(getVectorIndex()).toBeNull();
  });
});
