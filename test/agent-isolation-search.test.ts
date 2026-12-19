import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";

vi.mock("../src/functions/access-tracker.js", () => ({
  recordAccessBatch: vi.fn(),
}));

// resolveAgentFilter reads AGENT_ID / AGENTMEMORY_AGENT_SCOPE through
// module-internal calls, so the suite steers the real env vars.
const ENV_KEYS = ["AGENT_ID", "AGENTMEMORY_AGENT_SCOPE"] as const;
function setScope(opts: { agentId?: string; isolated: boolean }): void {
  if (opts.agentId === undefined) delete process.env.AGENT_ID;
  else process.env.AGENT_ID = opts.agentId;
  process.env.AGENTMEMORY_AGENT_SCOPE = opts.isolated ? "isolated" : "shared";
}

import { getSearchIndex } from "../src/functions/search.js";
import { hybridSearchFn, registerSmartSearchFunction } from "../src/functions/smart-search.js";
import { HybridSearch } from "../src/state/hybrid-search.js";
import { KV } from "../src/state/schema.js";
import { memoryToObservation } from "../src/state/memory-utils.js";
import type { CompactSearchResult, Memory } from "../src/types.js";
import { makeMemory, mockKV, mockSdk } from "./helpers/mocks.js";

const secretMemory = (id: string, content: string, agentId: string): Memory =>
  makeMemory({ id, title: content, content, concepts: ["secret"], strength: 7, agentId });

async function seedTwoAgents(kv: ReturnType<typeof mockKV>) {
  const memA = secretMemory("mem-a-secret", "agent A private SECRET_MARKER value AAA", "agent_a");
  const memB = secretMemory("mem-b-public", "agent B note SECRET_MARKER value BBB", "agent_b");
  await kv.set(KV.memories, memA.id, memA);
  await kv.set(KV.memories, memB.id, memB);

  const idx = getSearchIndex();
  idx.add(memoryToObservation(memA));
  idx.add(memoryToObservation(memB));
}

describe("mem::smart-search agent-scope isolation", () => {
  let sdk: ReturnType<typeof mockSdk>;
  let kv: ReturnType<typeof mockKV>;

  const saved: Record<string, string | undefined> = {};

  const search = (payload: { query: string; limit: number; agentId?: string }) =>
    sdk.trigger("mem::smart-search", { ...payload, includeLessons: false }) as Promise<{
      results: CompactSearchResult[];
    }>;

  beforeEach(() => {
    for (const k of ENV_KEYS) saved[k] = process.env[k];
    sdk = mockSdk();
    kv = mockKV();
    getSearchIndex().clear();
    setScope({ isolated: false });
    const hybrid = new HybridSearch(getSearchIndex(), null, null, kv as never);
    registerSmartSearchFunction(sdk as never, kv as never, hybridSearchFn(hybrid));
  });

  afterEach(() => {
    for (const k of ENV_KEYS) {
      if (saved[k] === undefined) delete process.env[k];
      else process.env[k] = saved[k]!;
    }
  });

  it("isolated mode + env AGENT_ID excludes other agent's memories", async () => {
    setScope({ agentId: "agent_a", isolated: true });
    await seedTwoAgents(kv);

    const result = await search({ query: "SECRET_MARKER", limit: 10 });
    expect(result.results.map((r) => r.obsId)).toEqual(["mem-a-secret"]);
  });

  it('isolated mode + agentId: "*" wildcard bypasses and returns both agents', async () => {
    setScope({ agentId: "agent_a", isolated: true });
    await seedTwoAgents(kv);

    const result = await search({ query: "SECRET_MARKER", limit: 10, agentId: "*" });
    const ids = result.results.map((r) => r.obsId);
    expect(ids).toContain("mem-a-secret");
    expect(ids).toContain("mem-b-public");
  });

  it("an explicit agentId pins the search to that agent even in shared mode", async () => {
    setScope({ isolated: false });
    await seedTwoAgents(kv);

    const result = await search({ query: "SECRET_MARKER", limit: 10, agentId: "agent_b" });
    expect(result.results.map((r) => r.obsId)).toEqual(["mem-b-public"]);
  });

  it("non-isolated mode (default) returns all rows regardless of agentId", async () => {
    setScope({ isolated: false });
    await seedTwoAgents(kv);

    const result = await search({ query: "SECRET_MARKER", limit: 10 });
    const ids = result.results.map((r) => r.obsId);
    expect(ids).toContain("mem-a-secret");
    expect(ids).toContain("mem-b-public");
  });

  it("isolated mode with no AGENT_ID and no explicit agentId fails closed, except lesson-only expandIds", async () => {
    setScope({ isolated: true });
    await seedTwoAgents(kv);
    await kv.set(KV.lessons, "lsn_only", {
      id: "lsn_only",
      content: "a lesson",
      context: "",
      confidence: 0.8,
      reinforcements: 0,
      tags: [],
      createdAt: "2026-01-01T00:00:00Z",
      updatedAt: "2026-01-01T00:00:00Z",
    });

    await expect(search({ query: "SECRET_MARKER", limit: 10 })).rejects.toThrow(
      /AGENTMEMORY_AGENT_SCOPE=isolated/,
    );
    await expect(
      sdk.trigger("mem::smart-search", { expandIds: ["mem-a-secret"] }),
    ).rejects.toThrow(/AGENTMEMORY_AGENT_SCOPE=isolated/);

    const expanded = (await sdk.trigger("mem::smart-search", {
      expandIds: ["lsn_only"],
    })) as { mode: string; results: unknown[]; lessons?: Array<{ lessonId: string }> };
    expect(expanded.mode).toBe("expanded");
    expect(expanded.results).toEqual([]);
    expect(expanded.lessons?.map((l) => l.lessonId)).toEqual(["lsn_only"]);
  });

  it("matches an agentId longer than 128 chars consistently between stored tag and search filter", async () => {
    const longId = "a".repeat(200);
    const storedId = "a".repeat(128);
    setScope({ isolated: true });
    const mem = secretMemory("mem-long", "agent long SECRET_MARKER value", storedId);
    await kv.set(KV.memories, mem.id, mem);
    getSearchIndex().add(memoryToObservation(mem));

    const result = await search({ query: "SECRET_MARKER", limit: 10, agentId: longId });
    expect(result.results.map((r) => r.obsId)).toEqual(["mem-long"]);
  });
});
