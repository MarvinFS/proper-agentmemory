import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { bearerAuthorizer } from "../src/auth.js";
import { registerDiagnosticsFunction } from "../src/functions/diagnostics.js";
import { registerGovernanceFunction } from "../src/functions/governance.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import {
  getSearchIndex,
  getVectorIndex,
  setEmbeddingProvider,
  setVectorStore,
  setVectorIndex,
} from "../src/functions/search.js";
import { hybridSearchFn, registerSmartSearchFunction } from "../src/functions/smart-search.js";
import { registerMcpHttp } from "../src/mcp/http.js";
import { createCallTool } from "../src/mcp/server.js";
import { createInprocSdk, type InprocSdk } from "../src/runtime/sdk.js";
import { SqliteVectorStore } from "../src/runtime/vectors.js";
import { HybridSearch } from "../src/state/hybrid-search.js";
import { StateKV } from "../src/state/kv.js";
import { refersToDifferentDates } from "../src/state/memory-utils.js";
import { KV, jaccardAgainst } from "../src/state/schema.js";
import { VectorIndex } from "../src/state/vector-index.js";
import type { DiagnosticCheck, EmbeddingProvider, Memory } from "../src/types.js";
import { mockSdk } from "./helpers/mocks.js";
import { testKV, vectorStores } from "./helpers/stores.js";

const embedder: EmbeddingProvider = {
  name: "test",
  dimensions: 3,
  embed: async (text: string) =>
    text.includes("9f8e7d6")
      ? new Float32Array([0.0, 1.0, 0.0])
      : new Float32Array([1.0, 0.0, 0.0]),
  embedBatch: async (texts: string[]) =>
    texts.map((text) =>
      text.includes("9f8e7d6")
        ? new Float32Array([0.0, 1.0, 0.0])
        : new Float32Array([1.0, 0.0, 0.0]),
    ),
};

describe("mem::remember explicit supersedesId", () => {
  let stores: ReturnType<typeof vectorStores>;

  beforeEach(() => {
    getSearchIndex().clear();
    stores = vectorStores();
    setEmbeddingProvider(embedder);
  });

  afterEach(() => {
    getSearchIndex().clear();
    setEmbeddingProvider(null);
    stores.close();
  });

  it("supersedes a living summary even when Jaccard similarity is far below 0.70 and dates differ, de-indexing the old version from BM25 and vectors", async () => {
    const sdk = mockSdk();
    const kv = stores.kv;
    registerRememberFunction(sdk as never, kv);
    registerDiagnosticsFunction(sdk as never, kv);
    const hybrid = new HybridSearch(getSearchIndex(), getVectorIndex(), embedder, kv, 0.4, 0.6);
    registerSmartSearchFunction(sdk as never, kv, hybridSearchFn(hybrid));

    const v1Content =
      "2026-12-03 workspace snapshot: commit a1b2c3d, branch alpha-init, ENV_ALPHA=100, port 8080";
    const v2Content =
      "2026-12-04 rollout checkpoint: revision 9f8e7d6, release beta-prod, SECRET_ROTATION=done, listener 9443";

    expect(jaccardAgainst(v1Content.toLowerCase())(v2Content.toLowerCase())).toBeLessThan(0.2);
    expect(refersToDifferentDates(v1Content, v2Content)).toBe(true);

    const first = (await sdk.trigger("mem::remember", {
      content: v1Content,
      type: "fact",
      project: "living-state",
    })) as { success: boolean; id: string; version: number };
    expect(first.success).toBe(true);
    expect(first.version).toBe(1);
    expect(getSearchIndex().has(first.id)).toBe(true);

    const second = (await sdk.trigger("mem::remember", {
      content: v2Content,
      type: "fact",
      project: "living-state",
      supersedesId: `  ${first.id}  `,
    })) as {
      success: boolean;
      id: string;
      version: number;
      supersedes?: string[];
      similarTo?: unknown;
    };

    expect(second).toMatchObject({
      success: true,
      version: 2,
      supersedes: [first.id],
    });
    expect(second.similarTo).toBeUndefined();

    // Old row is demoted in KV and removed from BM25 + vector index.
    const oldRow = await kv.get<Memory>(KV.memories, first.id);
    const newRow = await kv.get<Memory>(KV.memories, second.id);
    expect(oldRow?.isLatest).toBe(false);
    expect(oldRow?.updatedAt).toBe(newRow?.createdAt);
    expect(newRow?.isLatest).toBe(true);
    expect(newRow?.version).toBe(2);
    expect(newRow?.supersedes).toEqual([first.id]);

    expect(getSearchIndex().has(first.id)).toBe(false);
    expect(getSearchIndex().has(second.id)).toBe(true);
    expect(
      getVectorIndex()!
        .search(new Float32Array([1.0, 0.0, 0.0]), 10)
        .map((r) => r.obsId),
    ).toEqual([second.id]);

    // smart-search no longer surfaces the old living summary, and finds the new one.
    const oldSearch = (await sdk.trigger("mem::smart-search", {
      query: "a1b2c3d ENV_ALPHA alpha-init",
      includeLessons: false,
    })) as { results: Array<{ obsId: string }> };
    expect(oldSearch.results.map((r) => r.obsId)).not.toContain(first.id);

    const newSearch = (await sdk.trigger("mem::smart-search", {
      query: "9f8e7d6 SECRET_ROTATION beta-prod",
      includeLessons: false,
    })) as { results: Array<{ obsId: string }> };
    expect(newSearch.results.map((r) => r.obsId)).toContain(second.id);

    // Chaining a third version increments version to 3 and demotes v2.
    const third = (await sdk.trigger("mem::remember", {
      content: "2026-12-05 final state: commit f0e1d2c, listener 9444",
      project: "living-state",
      supersedesId: second.id,
    })) as { success: boolean; id: string; version: number; supersedes?: string[] };
    expect(third).toMatchObject({ success: true, version: 3, supersedes: [second.id] });
    expect((await kv.get<Memory>(KV.memories, second.id))?.isLatest).toBe(false);
    expect(getSearchIndex().has(second.id)).toBe(false);
    expect(getSearchIndex().has(third.id)).toBe(true);

    const diagnosis = (await sdk.trigger("mem::diagnose", { categories: ["memories"] })) as {
      checks: DiagnosticCheck[];
      summary: { warn: number; fail: number };
    };
    expect(diagnosis.summary.warn).toBe(0);
    expect(diagnosis.summary.fail).toBe(0);
  });

  it("skips Jaccard duplicate detection when supersedesId is explicit so unrelated similar rows are untouched and similarTo is omitted", async () => {
    const sdk = mockSdk();
    const kv = stores.kv;
    registerRememberFunction(sdk as never, kv);

    const target = (await sdk.trigger("mem::remember", {
      content: "original target living state alpha",
    })) as { id: string };
    const similarOther = (await sdk.trigger("mem::remember", {
      content: "completely different cluster topology notes for region eu central one production",
    })) as { id: string };

    // Very high Jaccard against similarOther, zero overlap with target.
    const updated = (await sdk.trigger("mem::remember", {
      content: "completely different cluster topology notes for region eu central one production updated",
      supersedesId: target.id,
    })) as { success: boolean; id: string; supersedes?: string[]; similarTo?: unknown };

    expect(updated.success).toBe(true);
    expect(updated.supersedes).toEqual([target.id]);
    expect(updated.similarTo).toBeUndefined();
    expect((await kv.get<Memory>(KV.memories, target.id))?.isLatest).toBe(false);
    expect((await kv.get<Memory>(KV.memories, similarOther.id))?.isLatest).toBe(true);
    expect(getSearchIndex().has(similarOther.id)).toBe(true);
  });
});

describe("mem::remember explicit supersedesId validation and boundaries", () => {
  const ORIG_ID = process.env["AGENT_ID"];
  const ORIG_SCOPE = process.env["AGENTMEMORY_AGENT_SCOPE"];

  beforeEach(() => {
    getSearchIndex().clear();
    delete process.env["AGENT_ID"];
    delete process.env["AGENTMEMORY_AGENT_SCOPE"];
  });

  afterEach(() => {
    if (ORIG_ID === undefined) delete process.env["AGENT_ID"];
    else process.env["AGENT_ID"] = ORIG_ID;
    if (ORIG_SCOPE === undefined) delete process.env["AGENTMEMORY_AGENT_SCOPE"];
    else process.env["AGENTMEMORY_AGENT_SCOPE"] = ORIG_SCOPE;
  });

  function setup() {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);
    registerGovernanceFunction(sdk as never, kv);
    registerDiagnosticsFunction(sdk as never, kv);
    return { sdk, kv };
  }

  it("rejects non-string, blank, lesson, missing, and already-superseded supersedesId without writing anything", async () => {
    const { sdk, kv } = setup();
    const v1 = (await sdk.trigger("mem::remember", { content: "initial state" })) as { id: string };
    const v2 = (await sdk.trigger("mem::remember", {
      content: "second state",
      supersedesId: v1.id,
    })) as { id: string };

    const countBefore = (await kv.list(KV.memories)).length;
    expect(countBefore).toBe(2);

    for (const bad of ["", "   ", 123, null, [], {}]) {
      const res = (await sdk.trigger("mem::remember", {
        content: "should not save",
        supersedesId: bad,
      })) as { success: boolean; error?: string };
      expect(res.success).toBe(false);
      expect(res.error).toMatch(/non-empty string/);
    }

    const lessonRef = (await sdk.trigger("mem::remember", {
      content: "should not save",
      supersedesId: "lsn_abc123",
    })) as { success: boolean; error?: string };
    expect(lessonRef.success).toBe(false);
    expect(lessonRef.error).toMatch(/not a lesson/);

    const missing = (await sdk.trigger("mem::remember", {
      content: "should not save",
      supersedesId: "mem_missing_id",
    })) as { success: boolean; error?: string };
    expect(missing.success).toBe(false);
    expect(missing.error).toMatch(/not found/);

    const alreadySuperseded = (await sdk.trigger("mem::remember", {
      content: "should not fork v1",
      supersedesId: v1.id,
    })) as { success: boolean; error?: string };
    expect(alreadySuperseded.success).toBe(false);
    expect(alreadySuperseded.error).toMatch(/already superseded/);

    // Nothing extra written and v2 stays latest.
    expect(await kv.list(KV.memories)).toHaveLength(countBefore);
    expect((await kv.get<Memory>(KV.memories, v2.id))?.isLatest).toBe(true);
  });

  it("enforces agentId isolation and prevents one agent from superseding another agent's or untagged memory", async () => {
    const { sdk, kv } = setup();
    const untagged = (await sdk.trigger("mem::remember", {
      content: "legacy untagged living note",
    })) as { id: string };

    process.env["AGENTMEMORY_AGENT_SCOPE"] = "isolated";
    const a1 = (await sdk.trigger("mem::remember", {
      content: "agent A workspace state v1",
      agentId: "agent-a",
    })) as { id: string };

    // Agent B cannot supersede Agent A's memory.
    const crossAgent = (await sdk.trigger("mem::remember", {
      content: "agent B overwrite attempt",
      agentId: "agent-b",
      supersedesId: a1.id,
    })) as { success: boolean; error?: string };
    expect(crossAgent.success).toBe(false);
    expect(crossAgent.error).toMatch(/outside current agent scope/);
    expect((await kv.get<Memory>(KV.memories, a1.id))?.isLatest).toBe(true);
    expect(getSearchIndex().has(a1.id)).toBe(true);

    // Agent A cannot supersede an untagged row in isolated mode.
    const crossUntagged = (await sdk.trigger("mem::remember", {
      content: "agent A overwrite untagged attempt",
      agentId: "agent-a",
      supersedesId: untagged.id,
    })) as { success: boolean; error?: string };
    expect(crossUntagged.success).toBe(false);
    expect(crossUntagged.error).toMatch(/outside current agent scope/);
    expect((await kv.get<Memory>(KV.memories, untagged.id))?.isLatest).toBe(true);

    // Agent A CAN supersede its own memory.
    const a2 = (await sdk.trigger("mem::remember", {
      content: "agent A workspace state v2 completely rewritten",
      agentId: "agent-a",
      supersedesId: a1.id,
    })) as { success: boolean; id: string; version: number; supersedes?: string[] };
    expect(a2).toMatchObject({ success: true, version: 2, supersedes: [a1.id] });
    expect((await kv.get<Memory>(KV.memories, a1.id))?.isLatest).toBe(false);
    expect((await kv.get<Memory>(KV.memories, a2.id))?.agentId).toBe("agent-a");
  });

  it("enforces cross-project boundary when both sides set a project, while allowing unscoped wildcard legacy rows", async () => {
    const { sdk, kv } = setup();
    const apiRow = (await sdk.trigger("mem::remember", {
      content: "api service living state v1",
      project: "api",
    })) as { id: string };
    const legacyRow = (await sdk.trigger("mem::remember", {
      content: "unscoped living state v1",
    })) as { id: string };

    // Cross-project is refused.
    const crossProject = (await sdk.trigger("mem::remember", {
      content: "web service state",
      project: "web",
      supersedesId: apiRow.id,
    })) as { success: boolean; error?: string };
    expect(crossProject.success).toBe(false);
    expect(crossProject.error).toMatch(/different project/);
    expect((await kv.get<Memory>(KV.memories, apiRow.id))?.isLatest).toBe(true);

    // Scoped replacing unscoped is allowed.
    const scopedUpgrade = (await sdk.trigger("mem::remember", {
      content: "now scoped living state v2",
      project: "web",
      supersedesId: legacyRow.id,
    })) as { success: boolean; supersedes?: string[]; version: number };
    expect(scopedUpgrade).toMatchObject({ success: true, version: 2, supersedes: [legacyRow.id] });

    // Unscoped replacing scoped is allowed (matches existing remember.ts wildcard rule).
    const unscopedUpdate = (await sdk.trigger("mem::remember", {
      content: "unscoped update to api state",
      supersedesId: apiRow.id,
    })) as { success: boolean; supersedes?: string[]; version: number };
    expect(unscopedUpdate).toMatchObject({ success: true, version: 2, supersedes: [apiRow.id] });
  });

  it("serializes concurrent explicit supersedes on the same target so no fork occurs", async () => {
    const { sdk, kv } = setup();
    const v1 = (await sdk.trigger("mem::remember", { content: "shared target v1" })) as { id: string };

    const [r1, r2] = (await Promise.all([
      sdk.trigger("mem::remember", { content: "writer one completely new text", supersedesId: v1.id }),
      sdk.trigger("mem::remember", { content: "writer two completely new text", supersedesId: v1.id }),
    ])) as Array<{ success: boolean; error?: string; version?: number; supersedes?: string[] }>;

    const succeeded = [r1, r2].filter((r) => r.success);
    const failed = [r1, r2].filter((r) => !r.success);
    expect(succeeded).toHaveLength(1);
    expect(failed).toHaveLength(1);
    expect(succeeded[0].version).toBe(2);
    expect(succeeded[0].supersedes).toEqual([v1.id]);
    expect(failed[0].error).toMatch(/already superseded/);

    const rows = await kv.list<Memory>(KV.memories);
    expect(rows).toHaveLength(2);
    expect(rows.filter((m) => m.isLatest !== false)).toHaveLength(1);
  });

  it("handles a concurrent delete of the explicit supersedesId with zero dangling references", async () => {
    const { sdk } = setup();
    const v1 = (await sdk.trigger("mem::remember", { content: "target racing delete" })) as { id: string };

    await Promise.all([
      sdk.trigger("mem::remember", { content: "replacement racing delete", supersedesId: v1.id }),
      sdk.trigger("mem::governance-delete", { memoryIds: [v1.id] }),
    ]);

    const diagnosis = (await sdk.trigger("mem::diagnose", { categories: ["memories"] })) as {
      checks: DiagnosticCheck[];
      summary: { warn: number; fail: number };
    };
    expect(diagnosis.checks.filter((c) => c.name.startsWith("memory-missing-supersedes:"))).toEqual([]);
    expect(diagnosis.summary.warn).toBe(0);
    expect(diagnosis.summary.fail).toBe(0);
  });
});

describe("MCP HTTP end-to-end memory_save with supersedesId", () => {
  const SECRET = "test-secret";
  let dir: string;
  let sdk: InprocSdk;
  let url: string;

  beforeEach(async () => {
    getSearchIndex().clear();
    dir = mkdtempSync(join(tmpdir(), "am-explicit-sup-"));
    sdk = createInprocSdk({
      restPort: 0,
      sqlitePath: join(dir, "state.sqlite"),
      authorize: bearerAuthorizer(SECRET),
    });
    await sdk.listening();
    url = `http://127.0.0.1:${sdk.ports().rest}/agentmemory/mcp`;
    const kv = new StateKV(sdk.store);
    const vi = new VectorIndex();
    const vs = new SqliteVectorStore(sdk.store);
    vi.attachStore(vs);
    setVectorStore(vs);
    setVectorIndex(vi);
    setEmbeddingProvider(embedder);
    registerRememberFunction(sdk, kv);
    const hybrid = new HybridSearch(getSearchIndex(), vi, embedder, kv, 0.4, 0.6);
    registerSmartSearchFunction(sdk, kv, hybridSearchFn(hybrid));
    registerMcpHttp(sdk, createCallTool(sdk));
    sdk.setReady();
  });

  afterEach(async () => {
    setVectorStore(null);
    setVectorIndex(null);
    setEmbeddingProvider(null);
    getSearchIndex().clear();
    await sdk.shutdown();
    rmSync(dir, { recursive: true, force: true });
  });

  const rpc = async (method: string, params: Record<string, unknown> = {}) => {
    const res = await fetch(url, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: `Bearer ${SECRET}`,
        "mcp-protocol-version": "2025-11-25",
      },
      body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
    });
    return (await res.json()) as any;
  };

  it("exposes supersedesId in tools/list and supersedes atomically through tools/call", async () => {
    const listed = await rpc("tools/list");
    const saveTool = listed.result.tools.find((t: any) => t.name === "memory_save");
    expect(saveTool.inputSchema.properties.supersedesId).toMatchObject({ type: "string" });
    expect(saveTool.description).toContain("supersedesId");

    const save1 = await rpc("tools/call", {
      name: "memory_save",
      arguments: { content: "living summary commit a1b2c3d old env", type: "fact" },
    });
    expect(save1.result.isError).toBeUndefined();
    const first = JSON.parse(save1.result.content[0].text) as { id: string; version: number };
    expect(first.version).toBe(1);

    const save2 = await rpc("tools/call", {
      name: "memory_save",
      arguments: {
        content: "living summary commit 9f8e7d6 completely rotated credentials",
        type: "fact",
        supersedesId: first.id,
      },
    });
    expect(save2.result.isError).toBeUndefined();
    const second = JSON.parse(save2.result.content[0].text) as {
      id: string;
      version: number;
      supersedes: string[];
    };
    expect(second.version).toBe(2);
    expect(second.supersedes).toEqual([first.id]);

    // Searching for the old commit SHA returns nothing; new SHA returns v2.
    const searchOld = await rpc("tools/call", {
      name: "memory_smart_search",
      arguments: { query: "a1b2c3d" },
    });
    const oldHits = JSON.parse(searchOld.result.content[0].text).results as Array<{ obsId: string }>;
    expect(oldHits.map((r) => r.obsId)).not.toContain(first.id);

    const searchNew = await rpc("tools/call", {
      name: "memory_smart_search",
      arguments: { query: "9f8e7d6" },
    });
    const newHits = JSON.parse(searchNew.result.content[0].text).results as Array<{ obsId: string }>;
    expect(newHits.map((r) => r.obsId)).toContain(second.id);

    // Passing invalid / missing / already-superseded supersedesId returns isError: true with real reason.
    for (const [badVal, pattern] of [
      ["", /non-empty string/],
      ["   ", /non-empty string/],
      [42, /non-empty string/],
      ["lsn_123", /not a lesson/],
      ["mem_unknown", /not found/],
      [first.id, /already superseded/],
    ] as const) {
      const errRes = await rpc("tools/call", {
        name: "memory_save",
        arguments: { content: "should fail", supersedesId: badVal },
      });
      expect(errRes.result.isError).toBe(true);
      expect(errRes.result.content[0].text).toMatch(pattern);
      expect(errRes.result.content[0].text).not.toBe("Internal error");
    }
  });
});
