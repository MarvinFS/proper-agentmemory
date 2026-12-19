import { describe, it, expect, vi } from "vitest";
import { MetricsStore } from "../src/health/metrics-store.js";
import { mockKV } from "./helpers/mocks.js";

describe("MetricsStore", () => {
  it("counts in memory on top of the stored totals and writes only on flush", async () => {
    const kv = mockKV();
    await kv.set("mem:metrics", "mcp_tool:memory_save", { functionId: "mcp_tool:memory_save", totalCalls: 5 });
    const writes: string[] = [];
    const setMany = kv.setMany;
    kv.setMany = async (scope, entries) => {
      writes.push(...entries.map((e) => e.key));
      return setMany(scope, entries);
    };
    const store = new MetricsStore(kv as never);

    store.record("memory_save");
    store.record("memory_save");
    store.record("memory_delete");
    expect(writes).toEqual([]);

    const all = await store.getAll();
    expect(all.find((m) => m.functionId === "mcp_tool:memory_save")?.totalCalls).toBe(7);
    expect(all.find((m) => m.functionId === "mcp_tool:memory_delete")?.totalCalls).toBe(1);

    await store.flush();
    expect(writes.sort()).toEqual(["mcp_tool:memory_delete", "mcp_tool:memory_save"]);
    expect((await kv.get<{ totalCalls: number }>("mem:metrics", "mcp_tool:memory_save"))?.totalCalls).toBe(7);
    await store.flush();
    expect(writes).toHaveLength(2);
  });

  it("ignores the stored rows of retired tools and functions, and never writes them back", async () => {
    const kv = mockKV();
    const retired = ["mcp_tool:memory_recall", "mcp_tool:memory_smart_search_old", "mem::remember", "api::livez"];
    for (const id of retired) await kv.set("mem:metrics", id, { functionId: id, totalCalls: 9 });
    await kv.set("mem:metrics", "mcp_tool:memory_diagnose", { functionId: "mcp_tool:memory_diagnose", totalCalls: 3 });
    const writes: string[] = [];
    const setMany = kv.setMany;
    kv.setMany = async (scope, entries) => {
      writes.push(...entries.map((e) => e.key));
      return setMany(scope, entries);
    };
    const store = new MetricsStore(kv as never);

    expect((await store.getAll()).map((m) => m.functionId)).toEqual(["mcp_tool:memory_diagnose"]);

    store.record("memory_diagnose");
    store.record("memory_lesson_save");
    await store.flush();
    expect(writes.sort()).toEqual(["mcp_tool:memory_diagnose", "mcp_tool:memory_lesson_save"]);
    for (const id of retired) expect(await kv.get<{ totalCalls: number }>("mem:metrics", id)).toMatchObject({ totalCalls: 9 });
  });

  it("skips flushing and retries load after a transient list failure instead of overwriting stored totals", async () => {
    const kv = mockKV();
    await kv.set("mem:metrics", "mcp_tool:memory_save", { functionId: "mcp_tool:memory_save", totalCalls: 10 });
    const realList = kv.list;
    let failList = true;
    kv.list = async (scope) => {
      if (failList) throw new Error("db busy");
      return realList(scope);
    };
    const writes: string[] = [];
    const realSetMany = kv.setMany;
    kv.setMany = async (scope, entries) => {
      writes.push(...entries.map((e) => e.key));
      return realSetMany(scope, entries);
    };
    const store = new MetricsStore(kv as never);

    store.record("memory_save");
    await store.flush();
    expect(writes).toEqual([]);
    expect((await kv.get<{ totalCalls: number }>("mem:metrics", "mcp_tool:memory_save"))?.totalCalls).toBe(10);

    failList = false;
    await store.flush();
    expect(writes).toEqual(["mcp_tool:memory_save"]);
    expect((await kv.get<{ totalCalls: number }>("mem:metrics", "mcp_tool:memory_save"))?.totalCalls).toBe(11);
  });

  it("does not double-count rows when a malformed stored row throws partway through load()", async () => {
    const kv = mockKV();
    const realList = kv.list;
    let corrupt = true;
    kv.list = async (scope) => {
      if (corrupt) {
        return [
          { functionId: "mcp_tool:memory_save", totalCalls: 10 },
          null,
        ] as never;
      }
      return realList(scope);
    };
    await kv.set("mem:metrics", "mcp_tool:memory_save", { functionId: "mcp_tool:memory_save", totalCalls: 10 });
    const store = new MetricsStore(kv as never);
    store.record("memory_save");

    await store.flush();
    expect((await kv.get<{ totalCalls: number }>("mem:metrics", "mcp_tool:memory_save"))?.totalCalls).toBe(10);

    corrupt = false;
    await store.flush();
    expect((await kv.get<{ totalCalls: number }>("mem:metrics", "mcp_tool:memory_save"))?.totalCalls).toBe(11);
  });

  it("can be imported when AGENTMEMORY_AGENT_SCOPE holds an invalid value", async () => {
    const prev = process.env["AGENTMEMORY_AGENT_SCOPE"];
    process.env["AGENTMEMORY_AGENT_SCOPE"] = "typo";
    try {
      vi.resetModules();
      await expect(import("../src/health/metrics-store.js")).resolves.toBeDefined();
    } finally {
      if (prev === undefined) delete process.env["AGENTMEMORY_AGENT_SCOPE"];
      else process.env["AGENTMEMORY_AGENT_SCOPE"] = prev;
    }
  });
});
