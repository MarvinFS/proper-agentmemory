import { describe, it, expect } from "vitest";

import { registerRestRoutes } from "../src/http/api.js";
import { createCallTool, ToolArgError } from "../src/mcp/server.js";
import { mockSdk } from "./helpers/mocks.js";

type Res = { status_code: number; body: any };

describe("REST routes and MCP tools validate their arguments", () => {
  function setup() {
    const calls: Array<{ id: string; payload: any }> = [];
    const sdk = mockSdk((id, payload) => {
      calls.push({ id, payload });
      return { success: true };
    });
    registerRestRoutes(sdk as never);
    const callTool = createCallTool(sdk as never);
    const rest = (path: string, body: unknown, query_params: Record<string, string> = {}) =>
      sdk.routes.get(`POST /agentmemory/${path}`)!({ body, query_params }) as Promise<Res>;
    // The status codes the MCP route maps these to: an argument error is the caller's (400).
    const mcp = async (name: string, args: unknown): Promise<Res> => {
      try {
        return { status_code: 200, body: await callTool(name, args as Record<string, unknown>) };
      } catch (err) {
        if (err instanceof ToolArgError) return { status_code: 400, body: { error: err.message } };
        throw err;
      }
    };
    return { rest, mcp, calls };
  }

  it("heal treats \"true\" as a dry run on REST and refuses other values or unknown categories", async () => {
    const { rest, calls } = setup();
    await rest("diagnostics/heal", { dryRun: "true" });
    expect(calls.at(-1)!.payload.dryRun).toBe(true);
    expect((await rest("diagnostics/heal", { dryRun: "yes" })).status_code).toBe(400);
    const before = calls.length;
    const badCat = await rest("diagnostics/heal", { categories: "memories,typo" });
    expect(badCat.status_code).toBe(400);
    expect(badCat.body.error).toContain("unknown categories: typo");
    expect(calls.length).toBe(before);
  });

  it("REST auto-forget rejects invalid dryRun in query or body instead of running a real prune", async () => {
    const { rest, calls } = setup();
    expect((await rest("auto-forget", { dryRun: "yes" })).status_code).toBe(400);
    expect((await rest("auto-forget", { dryRun: 1 })).status_code).toBe(400);
    expect((await rest("auto-forget", {}, { dryRun: "1" })).status_code).toBe(400);
    expect((await rest("auto-forget", { dryRun: true }, { dryRun: "yes" })).status_code).toBe(400);
    expect((await rest("auto-forget", { dryRun: "yes" }, { dryRun: "true" })).status_code).toBe(400);
    expect(calls).toEqual([]);

    expect((await rest("auto-forget", {})).status_code).toBe(200);
    expect(calls.at(-1)!.payload).toEqual({ dryRun: false });
    expect((await rest("auto-forget", { dryRun: true })).status_code).toBe(200);
    expect(calls.at(-1)!.payload).toEqual({ dryRun: true });
    expect((await rest("auto-forget", {}, { dryRun: "true" })).status_code).toBe(200);
    expect(calls.at(-1)!.payload).toEqual({ dryRun: true });
  });

  it("REST smart-search validates includeLessons when present and keeps default undefined when omitted", async () => {
    const { rest, calls } = setup();
    expect((await rest("smart-search", { query: "x" })).status_code).toBe(200);
    expect(calls.at(-1)!.payload.includeLessons).toBeUndefined();
    expect((await rest("smart-search", { query: "x", includeLessons: "false" })).status_code).toBe(200);
    expect(calls.at(-1)!.payload.includeLessons).toBe(false);
    expect((await rest("smart-search", { query: "x", includeLessons: "true" })).status_code).toBe(200);
    expect(calls.at(-1)!.payload.includeLessons).toBe(true);
    expect((await rest("smart-search", { query: "x", includeLessons: "yes" })).status_code).toBe(400);
    expect((await rest("smart-search", { query: "x", includeLessons: 1 })).status_code).toBe(400);
  });

  it("MCP smart search accepts expandIds without a query, deduplicates repeats, and forwards >20 unique ids so truncated can fire", async () => {
    const { mcp, calls } = setup();
    const r = await mcp("memory_smart_search", { expandIds: "mem_b,mem_a,mem_b,lsn_1,lsn_1" });
    expect(r.status_code).toBe(200);
    expect(calls.at(-1)!.payload.expandIds).toEqual(["mem_b", "mem_a", "lsn_1"]);
    const many = Array.from({ length: 25 }, (_, i) => `mem_${i}`);
    expect((await mcp("memory_smart_search", { expandIds: many.join(",") })).status_code).toBe(200);
    expect(calls.at(-1)!.payload.expandIds).toHaveLength(25);
    expect((await mcp("memory_smart_search", {})).status_code).toBe(400);
  });

  it("MCP delete accepts an array and routes lessons apart from memories", async () => {
    const { mcp, calls } = setup();
    expect((await mcp("memory_delete", { ids: ["mem_a", "lsn_b"], reason: "x" })).status_code).toBe(200);
    expect(calls.find((c) => c.id === "mem::governance-delete")!.payload).toEqual({ memoryIds: ["mem_a"], reason: "x" });
    expect(calls.find((c) => c.id === "mem::lesson-delete")!.payload).toEqual({ lessonId: "lsn_b" });
    expect((await mcp("memory_delete", {})).status_code).toBe(400);
  });

  it("MCP lesson_save trims project and drops whitespace-only project", async () => {
    const { mcp, calls } = setup();
    expect((await mcp("memory_lesson_save", { content: "use locks", project: "   " })).status_code).toBe(200);
    expect(calls.at(-1)!.payload.project).toBeUndefined();
    expect((await mcp("memory_lesson_save", { content: "use locks", project: "  /app  " })).status_code).toBe(200);
    expect(calls.at(-1)!.payload.project).toBe("/app");
  });

  it("MCP memory_save validates supersedesId when present and forwards it trimmed", async () => {
    const { mcp, calls } = setup();
    expect((await mcp("memory_save", { content: "state", supersedesId: "" })).status_code).toBe(400);
    expect((await mcp("memory_save", { content: "state", supersedesId: "   " })).status_code).toBe(400);
    expect((await mcp("memory_save", { content: "state", supersedesId: 123 })).status_code).toBe(400);
    expect((await mcp("memory_save", { content: "state", supersedesId: "lsn_1" })).status_code).toBe(400);
    expect(calls).toEqual([]);

    expect((await mcp("memory_save", { content: "state", supersedesId: "  mem_prev  " })).status_code).toBe(200);
    expect(calls.at(-1)!.payload.supersedesId).toBe("mem_prev");
  });

  it("REST smart-search rejects a non-numeric limit and a request with neither query nor expandIds", async () => {
    const { rest } = setup();
    expect((await rest("smart-search", { query: "x", limit: "abc" })).status_code).toBe(400);
    expect((await rest("smart-search", {})).status_code).toBe(400);
  });

  it("REST smart-search answers 400 when isolated mode has no agent id, except lesson-only expandIds", async () => {
    const prevScope = process.env["AGENTMEMORY_AGENT_SCOPE"];
    const prevId = process.env["AGENT_ID"];
    process.env["AGENTMEMORY_AGENT_SCOPE"] = "isolated";
    delete process.env["AGENT_ID"];
    try {
      const { rest, calls } = setup();
      const r = await rest("smart-search", { query: "x" });
      expect(r.status_code).toBe(400);
      expect(r.body.error).toContain("AGENTMEMORY_AGENT_SCOPE=isolated");
      expect((await rest("smart-search", { expandIds: ["mem_a", "lsn_b"] })).status_code).toBe(400);
      expect(calls).toEqual([]);
      expect((await rest("smart-search", { expandIds: ["lsn_b"] })).status_code).toBe(200);
      expect((await rest("smart-search", { query: "x", agentId: "agent_a" })).status_code).toBe(200);
    } finally {
      if (prevScope === undefined) delete process.env["AGENTMEMORY_AGENT_SCOPE"];
      else process.env["AGENTMEMORY_AGENT_SCOPE"] = prevScope;
      if (prevId === undefined) delete process.env["AGENT_ID"];
      else process.env["AGENT_ID"] = prevId;
    }
  });
});
