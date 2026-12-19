import { createServer, type RequestListener, type Server } from "node:http";
import { afterEach, describe, expect, it, vi } from "vitest";

import { createEmbeddingProvider } from "../src/providers/embedding.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import { getSearchIndex, setEmbeddingProvider } from "../src/functions/search.js";
import { VectorIndex } from "../src/state/vector-index.js";
import { SearchIndex } from "../src/state/search-index.js";
import { HybridSearch } from "../src/state/hybrid-search.js";
import { memoryToObservation } from "../src/state/memory-utils.js";
import { KV } from "../src/state/schema.js";
import { logger } from "../src/logger.js";
import type { Memory } from "../src/types.js";
import { makeMemory, mockKV, mockSdk } from "./helpers/mocks.js";
import { vectorStores } from "./helpers/stores.js";

const servers: Server[] = [];

async function serve(handler: RequestListener): Promise<string> {
  const server = createServer(handler);
  servers.push(server);
  await new Promise<void>((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  const address = server.address();
  if (!address || typeof address === "string") throw new Error("Missing server port");
  return `http://127.0.0.1:${address.port}`;
}

let stalledRequests = 0;
const stalledEmbeddingServer: RequestListener = (_req, res) => {
  stalledRequests++;
  res.writeHead(200, { "content-type": "application/json" });
  res.flushHeaders();
  res.write('{"data":[');
};

let stores: ReturnType<typeof vectorStores> | null = null;

afterEach(async () => {
  stalledRequests = 0;
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  setEmbeddingProvider(null);
  stores?.close();
  stores = null;
  await Promise.all(servers.splice(0).map((server) => new Promise<void>((resolve) => {
    server.closeAllConnections();
    server.close(() => resolve());
  })));
});

const STALL_BUDGET_MS = 250;

describe("the embedding request's deadline covers the response body", () => {
  function stubEmbeddingEnv(url: string, budgetMs: number) {
    vi.stubEnv("OPENAI_EMBEDDING_BASE_URL", `${url}/v1`);
    vi.stubEnv("OPENAI_EMBEDDING_API_KEY", "dummy");
    vi.stubEnv("OPENAI_EMBEDDING_MODEL", "fake-embed");
    vi.stubEnv("OPENAI_EMBEDDING_DIMENSIONS", "3");
    vi.stubEnv("AGENTMEMORY_EMBED_TIMEOUT_MS", String(budgetMs));
  }

  it("keeps a prompt response readable", async () => {
    const url = await serve((_req, res) => {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(JSON.stringify({ data: [{ index: 0, embedding: [1, 0, 0] }] }));
    });
    stubEmbeddingEnv(url, 1000);
    expect(await createEmbeddingProvider()!.embedBatch(["hello"])).toEqual([new Float32Array([1, 0, 0])]);
  });

  it.each([200, 400, 429, 503])("aborts a %i reply whose body stalls after the headers", async (status) => {
    const url = await serve((_req, res) => {
      res.writeHead(status, { "content-type": "application/json", "retry-after": "60" });
      res.flushHeaders();
      res.write('{"ok":');
    });
    stubEmbeddingEnv(url, STALL_BUDGET_MS);
    const started = Date.now();
    await expect(createEmbeddingProvider()!.embedBatch(["hello"])).rejects.toThrow();
    expect(Date.now() - started).toBeLessThan(2000);
  });

  it("sends one request per call and arms one deadline, whatever the status", async () => {
    let attempts = 0;
    const url = await serve((_req, res) => {
      attempts++;
      res.writeHead(429, { "retry-after": "0.05" });
      res.end();
    });
    stubEmbeddingEnv(url, STALL_BUDGET_MS * 2);
    const timeout = vi.spyOn(AbortSignal, "timeout");
    await expect(createEmbeddingProvider()!.embedBatch(["hello"])).rejects.toThrow("OpenAI embedding failed (429)");
    expect(attempts).toBe(1);
    expect(timeout).toHaveBeenCalledTimes(1);
  });
});

describe("embedding through a stalled body", () => {
  function stubEmbeddingEnv(url: string) {
    vi.stubEnv("OPENAI_EMBEDDING_BASE_URL", `${url}/v1`);
    vi.stubEnv("OPENAI_EMBEDDING_API_KEY", "dummy");
    vi.stubEnv("OPENAI_EMBEDDING_MODEL", "fake-embed");
    vi.stubEnv("OPENAI_EMBEDDING_DIMENSIONS", "3");
    vi.stubEnv("AGENTMEMORY_EMBED_TIMEOUT_MS", "200");
  }

  it("rejects embedBatch within the budget", async () => {
    stubEmbeddingEnv(await serve(stalledEmbeddingServer));
    const provider = createEmbeddingProvider()!;
    const started = Date.now();
    await expect(provider.embedBatch(["hello"])).rejects.toThrow();
    expect(Date.now() - started).toBeLessThan(2000);
  });

  it("lets memory_save succeed and release the save lock for the next save", async () => {
    stubEmbeddingEnv(await serve(stalledEmbeddingServer));
    setEmbeddingProvider(createEmbeddingProvider());
    stores = vectorStores();
    const { index: vectorIndex, kv } = stores;
    const sdk = mockSdk();
    registerRememberFunction(sdk as never, kv);

    type Saved = { success: boolean; id: string };
    const first = (await sdk.trigger("mem::remember", { content: "first note about the stalled embedder", type: "fact" })) as Saved;
    const second = (await sdk.trigger("mem::remember", { content: "second unrelated note on lock release", type: "fact" })) as Saved;

    expect(first.success).toBe(true);
    expect(second.success).toBe(true);
    expect(await kv.list(KV.memories)).toHaveLength(2);
    expect(getSearchIndex().search("stalled embedder", 5).map((h) => h.obsId)).toContain(first.id);
    expect(stalledRequests).toBeGreaterThanOrEqual(2);
    expect(vectorIndex.size).toBe(0);
  }, 5000);
});

describe("embed budgets", () => {
  const INTERACTIVE_MS = 1234;
  const TOTAL_MS = 5678;

  function stubBudgets() {
    vi.stubEnv("OPENAI_EMBEDDING_BASE_URL", "http://127.0.0.1:9/v1");
    vi.stubEnv("OPENAI_EMBEDDING_API_KEY", "dummy");
    vi.stubEnv("OPENAI_EMBEDDING_MODEL", "fake-embed");
    vi.stubEnv("OPENAI_EMBEDDING_DIMENSIONS", "3");
    vi.stubEnv("AGENTMEMORY_EMBED_TIMEOUT_MS", String(TOTAL_MS));
    vi.stubEnv("AGENTMEMORY_EMBED_INTERACTIVE_TIMEOUT_MS", String(INTERACTIVE_MS));
    vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
      const { input } = JSON.parse(String(init?.body)) as { input: string[] };
      return new Response(JSON.stringify({ data: input.map((_t, index) => ({ embedding: [1, 0, 0], index })) }));
    });
    return vi.spyOn(AbortSignal, "timeout");
  }

  it("gives a query embed the interactive budget and a batch the total budget", async () => {
    const timeout = stubBudgets();
    const provider = createEmbeddingProvider()!;

    await provider.embed("heron colony");
    expect(timeout).toHaveBeenLastCalledWith(INTERACTIVE_MS);
    await provider.embedBatch(["stored text"]);
    expect(timeout).toHaveBeenLastCalledWith(TOTAL_MS);
  });

  it("embeds a save on the total budget", async () => {
    const timeout = stubBudgets();
    setEmbeddingProvider(createEmbeddingProvider());
    stores = vectorStores();
    const sdk = mockSdk();
    registerRememberFunction(sdk as never, stores.kv);

    const saved = (await sdk.trigger("mem::remember", { content: "pelican survey counts for the estuary" })) as { success: boolean };

    expect(saved.success).toBe(true);
    expect(timeout.mock.calls).toEqual([[TOTAL_MS]]);
  });
});

describe("the save lock during an embed", () => {
  it("commits the next save while the first save's embed is still pending", async () => {
    const pending: Array<{ texts: string[]; resolve: (v: Float32Array[]) => void }> = [];
    setEmbeddingProvider({
      name: "hand",
      dimensions: 3,
      embed: async () => new Float32Array([1, 0, 0]),
      embedBatch: (texts) => new Promise((resolve) => pending.push({ texts, resolve })),
    });
    stores = vectorStores();
    const { kv } = stores;
    const sdk = mockSdk();
    registerRememberFunction(sdk as never, kv);

    const first = sdk.trigger("mem::remember", { content: "pelican migration counts for the spring survey" });
    await vi.waitFor(() => expect(pending).toHaveLength(1));
    const second = sdk.trigger("mem::remember", { content: "router firmware rollback procedure after a failed flash" });
    await vi.waitFor(() => expect(pending).toHaveLength(2));

    const rows = await kv.list<Memory>(KV.memories);
    expect(rows).toHaveLength(2);
    const secondRow = rows.find((m) => m.content.startsWith("router"))!;
    expect(getSearchIndex().search("router firmware rollback", 5).map((h) => h.obsId)).toContain(secondRow.id);

    for (const p of pending) p.resolve(p.texts.map(() => new Float32Array([1, 0, 0])));
    expect(await first).toMatchObject({ success: true });
    expect(await second).toMatchObject({ success: true });
  });
});

describe("hybrid search without a query embed", () => {
  it("answers from BM25 and logs the failed query embed", async () => {
    const kv = mockKV();
    const memory = makeMemory({
      id: "mem_heron",
      title: "Heron nesting colony",
      content: "The heron nesting colony moved upstream this year.",
      strength: 7,
    });
    await kv.set(KV.memories, memory.id, memory);
    const bm25 = new SearchIndex();
    bm25.add(memoryToObservation(memory));
    const vectors = new VectorIndex();
    vectors.add(memory.id, "memory", new Float32Array([0.1, 0.2, 0.3]));
    const provider = {
      name: "down",
      dimensions: 3,
      embed: async () => { throw new Error("The operation was aborted due to timeout"); },
      embedBatch: async () => [],
    };
    const warn = vi.mocked(logger.warn);
    warn.mockClear();

    const results = await new HybridSearch(bm25, vectors, provider, kv as never).search("heron colony", 5);

    expect(results.map((r) => r.observation.id)).toEqual(["mem_heron"]);
    expect(warn).toHaveBeenCalledWith("hybrid search: query embed failed, BM25 only", expect.any(Object));
  });
});
