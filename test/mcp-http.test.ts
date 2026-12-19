import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { createInprocSdk, type InprocSdk } from "../src/runtime/sdk.js";
import { bearerAuthorizer } from "../src/auth.js";
import { registerRestRoutes } from "../src/http/api.js";
import { createCallTool } from "../src/mcp/server.js";
import { registerMcpHttp } from "../src/mcp/http.js";
import { send } from "./helpers/http.js";
import { mockSdk } from "./helpers/mocks.js";

const SECRET = "s3cret";
const MODERN = "2026-07-28";
const META = { "io.modelcontextprotocol/protocolVersion": MODERN };
const TOOL_NAMES = ["memory_delete", "memory_diagnose", "memory_lesson_save", "memory_save", "memory_smart_search"];
const STORED = "2026-10-14T00:00:00.000Z";

describe("POST /agentmemory/mcp", () => {
  let dir: string;
  let sdk: InprocSdk;
  let url: string;
  const calls: Array<{ id: string; payload: any }> = [];

  const stub = (id: string, result: unknown) =>
    sdk.registerFunction(id, async (payload: unknown) => {
      calls.push({ id, payload });
      return result;
    });

  beforeEach(async () => {
    calls.length = 0;
    dir = mkdtempSync(join(tmpdir(), "am-mcp-http-"));
    sdk = createInprocSdk({ restPort: 0, sqlitePath: join(dir, "s.sqlite"), authorize: bearerAuthorizer(SECRET) });
    await sdk.listening();
    url = `http://127.0.0.1:${sdk.ports().rest}/agentmemory/mcp`;
    registerRestRoutes(sdk);
    registerMcpHttp(sdk, createCallTool(sdk));
    sdk.setReady();
    stub("mem::remember", { success: true, id: "mem_1", version: 1 });
    stub("mem::smart-search", { results: [{ obsId: "mem_1", timestamp: STORED, title: `quotes ${STORED}` }] });
    stub("mem::governance-delete", { success: true, deleted: 1, total: 1 });
    stub("mem::lesson-delete", { success: true });
    stub("mem::diagnose", { success: true });
  });

  afterEach(async () => {
    await sdk.shutdown();
    rmSync(dir, { recursive: true, force: true });
  });

  const post = (body: unknown, headers: Record<string, string> = {}, auth = true) =>
    fetch(url, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        ...(auth ? { authorization: `Bearer ${SECRET}` } : {}),
        ...headers,
      },
      body: JSON.stringify(body),
    });

  const modernHeaders = (method: string, name?: string): Record<string, string> => ({
    "mcp-protocol-version": MODERN,
    "mcp-method": method,
    ...(name ? { "mcp-name": name } : {}),
  });
  const modernCall = (method: string, params: Record<string, unknown> = {}, headers = modernHeaders(method)) =>
    post({ jsonrpc: "2.0", id: 1, method, params: { ...params, _meta: META } }, headers);

  describe("legacy era", () => {
    it("initialize negotiates a supported version, mints no session, then lists and calls tools", async () => {
      let res = await post({
        jsonrpc: "2.0",
        id: 1,
        method: "initialize",
        params: { protocolVersion: "2025-11-25", capabilities: {}, clientInfo: { name: "t", version: "1" } },
      });
      expect(res.status).toBe(200);
      expect(res.headers.get("mcp-session-id")).toBeNull();
      const init = (await res.json()) as any;
      expect(init.result).toMatchObject({
        protocolVersion: "2025-11-25",
        capabilities: { tools: { listChanged: false } },
        serverInfo: { name: "pam" },
      });
      expect(typeof init.result.instructions).toBe("string");

      res = await post({ jsonrpc: "2.0", method: "notifications/initialized" }, { "mcp-protocol-version": "2025-11-25" });
      expect(res.status).toBe(202);
      expect(await res.text()).toBe("");

      res = await post({ jsonrpc: "2.0", id: 2, method: "tools/list" }, { "mcp-protocol-version": "2025-11-25" });
      const list = (await res.json()) as any;
      expect(list.result.tools.map((t: any) => t.name).sort()).toEqual(TOOL_NAMES);
      expect(list.result.resultType).toBeUndefined();

      res = await post(
        { jsonrpc: "2.0", id: 3, method: "tools/call", params: { name: "memory_smart_search", arguments: { query: "x" } } },
        { "mcp-protocol-version": "2025-11-25" },
      );
      const call = (await res.json()) as any;
      expect(call.result.isError).toBeUndefined();
      expect(call.result.content[0].text).toContain("mem_1");
    });

    it("an unknown requested version falls back to the newest, and a request without a version header is 2025-03-26", async () => {
      let res = await post({ jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "1999-01-01" } });
      expect(((await res.json()) as any).result.protocolVersion).toBe("2025-11-25");
      res = await post({ jsonrpc: "2.0", id: 2, method: "ping" });
      expect(((await res.json()) as any).result).toEqual({});
    });

    it("rejects an unsupported version header with -32022 and a modern header without _meta with -32020", async () => {
      let res = await post({ jsonrpc: "2.0", id: 1, method: "ping" }, { "mcp-protocol-version": "2024-11-05" });
      expect(res.status).toBe(400);
      expect(((await res.json()) as any).error).toMatchObject({ code: -32022, data: { requested: "2024-11-05" } });
      res = await post({ jsonrpc: "2.0", id: 1, method: "ping" }, { "mcp-protocol-version": MODERN });
      expect(res.status).toBe(400);
      expect(((await res.json()) as any).error.code).toBe(-32020);
    });

    it("answers an unknown method with 200 and -32601", async () => {
      const res = await post({ jsonrpc: "2.0", id: 1, method: "resources/list" });
      expect(res.status).toBe(200);
      expect(((await res.json()) as any).error.code).toBe(-32601);
    });
  });

  describe("modern era", () => {
    it("tools/list carries resultType, cache hints and the server identity", async () => {
      const res = await modernCall("tools/list");
      expect(res.status).toBe(200);
      const { result } = (await res.json()) as any;
      expect(result).toMatchObject({ resultType: "complete", ttlMs: 60_000, cacheScope: "private" });
      expect(result.tools.map((t: any) => t.name).sort()).toEqual(TOOL_NAMES);
      const hints = Object.fromEntries(result.tools.map((t: any) => [t.name, t.annotations]));
      expect(hints.memory_smart_search).toMatchObject({ readOnlyHint: true, destructiveHint: false });
      expect(hints.memory_delete).toMatchObject({ readOnlyHint: false, destructiveHint: true });
      expect(hints.memory_save).toMatchObject({ readOnlyHint: false, destructiveHint: true });
      expect(hints.memory_lesson_save).toMatchObject({ readOnlyHint: false, destructiveHint: false });
      expect(result._meta["io.modelcontextprotocol/serverInfo"].name).toBe("pam");
    });

    it("server/discover lists the supported versions", async () => {
      const { result } = (await (await modernCall("server/discover")).json()) as any;
      expect(result).toMatchObject({
        resultType: "complete",
        supportedVersions: [MODERN, "2025-11-25", "2025-06-18", "2025-03-26"],
        capabilities: { tools: {} },
        cacheScope: "private",
      });
      expect(typeof result.instructions).toBe("string");
    });

    it("tools/call matches Mcp-Name, including the base64 sentinel form", async () => {
      const args = { query: "x" };
      let res = await modernCall("tools/call", { name: "memory_smart_search", arguments: args }, modernHeaders("tools/call", "memory_smart_search"));
      expect(((await res.json()) as any).result).toMatchObject({ resultType: "complete" });
      const encoded = `=?base64?${Buffer.from("memory_smart_search").toString("base64")}?=`;
      res = await modernCall("tools/call", { name: "memory_smart_search", arguments: args }, modernHeaders("tools/call", encoded));
      expect(res.status).toBe(200);
      expect(((await res.json()) as any).result.content[0].text).toContain("mem_1");
    });

    it.each([
      ["a missing MCP-Protocol-Version", { "mcp-method": "tools/list" }],
      ["a different MCP-Protocol-Version", { "mcp-protocol-version": "2025-11-25", "mcp-method": "tools/list" }],
      ["a missing Mcp-Method", { "mcp-protocol-version": MODERN }],
      ["a different Mcp-Method", { "mcp-protocol-version": MODERN, "mcp-method": "ping" }],
    ])("rejects %s with 400 and -32020", async (_label, headers) => {
      const res = await modernCall("tools/list", {}, headers);
      expect(res.status).toBe(400);
      expect(((await res.json()) as any).error.code).toBe(-32020);
    });

    it("rejects a tools/call whose Mcp-Name is missing, malformed base64, or differs from params.name", async () => {
      for (const headers of [modernHeaders("tools/call"), modernHeaders("tools/call", "memory_save")]) {
        const res = await modernCall("tools/call", { name: "memory_smart_search", arguments: { query: "x" } }, headers);
        expect(res.status).toBe(400);
        expect(((await res.json()) as any).error.code).toBe(-32020);
      }
      // Missing Mcp-Name is rejected even when params.name is omitted.
      const missingBoth = await modernCall("tools/call", {}, modernHeaders("tools/call"));
      expect(missingBoth.status).toBe(400);
      expect(((await missingBoth.json()) as any).error.code).toBe(-32020);

      // Invalid Base64 sentinel is rejected even if params.name echoes the raw sentinel.
      for (const bad of ["=?base64?not!!valid?=", "=?base64?abc?=", "=?base64?a===?="]) {
        const res = await modernCall("tools/call", { name: bad, arguments: {} }, modernHeaders("tools/call", bad));
        expect(res.status).toBe(400);
        expect(((await res.json()) as any).error).toMatchObject({
          code: -32020,
          message: expect.stringContaining("Base64"),
        });
      }
      expect(calls).toHaveLength(0);
    });

    it("rejects an unsupported _meta version with -32022 and the supported list", async () => {
      const res = await post(
        { jsonrpc: "2.0", id: 1, method: "tools/list", params: { _meta: { "io.modelcontextprotocol/protocolVersion": "1900-01-01" } } },
        { "mcp-protocol-version": "1900-01-01", "mcp-method": "tools/list" },
      );
      expect(res.status).toBe(400);
      expect(((await res.json()) as any).error).toMatchObject({
        code: -32022,
        data: { requested: "1900-01-01", supported: expect.arrayContaining([MODERN, "2025-11-25"]) },
      });
    });

    it("answers an unknown method with 404 and -32601", async () => {
      const res = await modernCall("resources/list");
      expect(res.status).toBe(404);
      expect(((await res.json()) as any).error.code).toBe(-32601);
    });
  });

  describe("tools/call", () => {
    const call = async (name: string, args: unknown) => {
      const res = await post(
        { jsonrpc: "2.0", id: 1, method: "tools/call", params: { name, arguments: args } },
        { "mcp-protocol-version": "2025-11-25" },
      );
      return (await res.json()) as any;
    };

    it("answers an unknown tool with -32602 and clips long names", async () => {
      expect((await call("memory_recall", { query: "x" })).error.code).toBe(-32602);
      const huge = "x".repeat(300);
      const clipped = await call(huge, {});
      expect(clipped.error.code).toBe(-32602);
      expect(clipped.error.message).toBe(`Unknown tool: ${"x".repeat(128)}...`);
    });

    it.each([
      ["a string", "oops"],
      ["an array", ["x"]],
      ["a number", 42],
    ])("rejects tools/call with %s arguments using -32602 without running the tool", async (_label, badArgs) => {
      const body = await call("memory_diagnose", badArgs);
      expect(body.error).toMatchObject({ code: -32602, message: "arguments must be an object" });
      expect(calls).toEqual([]);
    });

    it("accepts null or omitted arguments on tools/call as an empty object", async () => {
      const withNull = await call("memory_diagnose", null);
      expect(withNull.result.isError).toBeUndefined();
      const res = await post(
        { jsonrpc: "2.0", id: 2, method: "tools/call", params: { name: "memory_diagnose" } },
        { "mcp-protocol-version": "2025-11-25" },
      );
      expect(((await res.json()) as any).result.isError).toBeUndefined();
    });

    it("turns an argument error into an isError result, not a protocol error", async () => {
      const body = await call("memory_smart_search", {});
      expect(body.result).toEqual({
        content: [{ type: "text", text: "query or expandIds is required for memory_smart_search" }],
        isError: true,
      });
    });

    it("reports an unknown diagnose category as an argument error, without running diagnose", async () => {
      const body = await call("memory_diagnose", { categories: "memories,summaries" });
      expect(body.result).toEqual({
        content: [{ type: "text", text: "unknown categories: summaries (known: memories, lessons, index)" }],
        isError: true,
      });
      expect(calls.filter((c) => c.id === "mem::diagnose")).toEqual([]);
    });

    it("turns a failing tool into an isError result without leaking the cause", async () => {
      sdk.registerFunction("mem::diagnose", async () => {
        throw new Error("secret detail");
      });
      const body = await call("memory_diagnose", {});
      expect(body.result).toEqual({ content: [{ type: "text", text: "Internal error" }], isError: true });

      sdk.registerFunction("mem::governance-delete", async () => {
        throw new Error("secret delete failure");
      });
      const del = await call("memory_delete", { ids: "mem_1" });
      expect(del.result).toEqual({ content: [{ type: "text", text: "Internal error" }], isError: true });
    });

    it("memory_delete sends lsn_ ids to lesson-delete and the rest to governance-delete", async () => {
      const body = await call("memory_delete", { ids: "mem_a, lsn_b,mem_c", reason: "dup" });
      expect(body.result.isError).toBeUndefined();
      expect(calls.find((c) => c.id === "mem::governance-delete")!.payload).toEqual({ memoryIds: ["mem_a", "mem_c"], reason: "dup" });
      expect(calls.filter((c) => c.id === "mem::lesson-delete").map((c) => c.payload)).toEqual([{ lessonId: "lsn_b" }]);
      expect(JSON.parse(body.result.content[0].text)).toEqual({
        memories: { success: true, deleted: 1, total: 1 },
        lessons: [{ success: true }],
      });
    });

    it("renders stored UTC instants in the daemon's local timezone, leaving quoted ones alone", async () => {
      const body = await call("memory_smart_search", { query: "x" });
      expect(body.result.content[0].text).not.toContain("\n");
      const row = JSON.parse(body.result.content[0].text).results[0];
      expect(row.timestamp).toMatch(/^2026-10-1[34]T\d\d:\d\d:00\.000[+-]\d\d:\d\d$/);
      expect(new Date(row.timestamp).getTime()).toBe(new Date(STORED).getTime());
      expect(row.title).toBe(`quotes ${STORED}`);
    });

    describe("agent scope on MCP tools", () => {
      const ORIG_SCOPE = process.env["AGENTMEMORY_AGENT_SCOPE"];
      const ORIG_ID = process.env["AGENT_ID"];

      afterEach(() => {
        if (ORIG_SCOPE === undefined) delete process.env["AGENTMEMORY_AGENT_SCOPE"];
        else process.env["AGENTMEMORY_AGENT_SCOPE"] = ORIG_SCOPE;
        if (ORIG_ID === undefined) delete process.env["AGENT_ID"];
        else process.env["AGENT_ID"] = ORIG_ID;
      });

      it("shared mode hides agentId in tools/list and refuses an explicit agentId argument", async () => {
        delete process.env["AGENTMEMORY_AGENT_SCOPE"];
        delete process.env["AGENT_ID"];
        const list = await post({ jsonrpc: "2.0", id: 10, method: "tools/list" });
        const tools = ((await list.json()) as any).result.tools as Array<{ name: string; inputSchema: { properties: Record<string, unknown> } }>;
        expect(tools.every((t) => !("agentId" in t.inputSchema.properties))).toBe(true);

        for (const [name, args] of [
          ["memory_save", { content: "hi", agentId: "agent_a" }],
          ["memory_smart_search", { query: "hi", agentId: "agent_a" }],
          ["memory_delete", { ids: "mem_a", agentId: "agent_a" }],
        ] as const) {
          const res = await call(name, args as Record<string, unknown>);
          expect(res.result).toEqual({
            content: [{ type: "text", text: "agentId requires AGENTMEMORY_AGENT_SCOPE=isolated" }],
            isError: true,
          });
        }
        expect(calls).toEqual([]);
      });

      it("isolated mode exposes and forwards agentId, refuses missing agentId with a real message, and lets lesson-only delete/expand run", async () => {
        process.env["AGENTMEMORY_AGENT_SCOPE"] = "isolated";
        delete process.env["AGENT_ID"];

        const list = await post({ jsonrpc: "2.0", id: 11, method: "tools/list" });
        const tools = ((await list.json()) as any).result.tools as Array<{ name: string; inputSchema: { properties: Record<string, unknown> } }>;
        expect(tools.filter((t) => "agentId" in t.inputSchema.properties).map((t) => t.name).sort()).toEqual([
          "memory_delete",
          "memory_save",
          "memory_smart_search",
        ]);

        // Missing agentId refuses with the actual reason (not "Internal error") and runs no function.
        for (const [name, args] of [
          ["memory_save", { content: "hi" }],
          ["memory_smart_search", { query: "hi" }],
          ["memory_smart_search", { expandIds: "mem_a,lsn_b" }],
          ["memory_delete", { ids: "mem_a,lsn_b" }],
        ] as const) {
          const res = await call(name, args as Record<string, unknown>);
          expect(res.result.isError).toBe(true);
          expect(res.result.content[0].text).toContain("AGENTMEMORY_AGENT_SCOPE=isolated");
          expect(res.result.content[0].text).not.toBe("Internal error");
        }
        // In particular, the mixed mem_a + lsn_b delete must not have soft-deleted lsn_b.
        expect(calls).toEqual([]);

        // "*" is refused on memory_save with a real reason.
        const starSave = await call("memory_save", { content: "hi", agentId: "*" });
        expect(starSave.result.isError).toBe(true);
        expect(starSave.result.content[0].text).toContain("*");

        // Lesson-only delete and lesson-only expand need no agentId.
        const lessonDel = await call("memory_delete", { ids: "lsn_only" });
        expect(lessonDel.result.isError).toBeUndefined();
        expect(calls.filter((c) => c.id === "mem::lesson-delete")).toHaveLength(1);
        const lessonExpand = await call("memory_smart_search", { expandIds: "lsn_only" });
        expect(lessonExpand.result.isError).toBeUndefined();
        expect(calls.filter((c) => c.id === "mem::smart-search")).toHaveLength(1);

        // With explicit agentId, all three forward it.
        calls.length = 0;
        await call("memory_save", { content: "hi", agentId: "agent_a" });
        await call("memory_smart_search", { query: "hi", agentId: "agent_a" });
        await call("memory_delete", { ids: "mem_a", agentId: "agent_a" });
        expect(calls.find((c) => c.id === "mem::remember")!.payload.agentId).toBe("agent_a");
        expect(calls.find((c) => c.id === "mem::smart-search")!.payload.agentId).toBe("agent_a");
        expect(calls.find((c) => c.id === "mem::governance-delete")!.payload.agentId).toBe("agent_a");
      });
    });
  });

  describe("official SDK clients", () => {
    const requestInit = () => ({ headers: { authorization: `Bearer ${SECRET}` } });
    const smartSearch = { name: "memory_smart_search", arguments: { query: "x" } };

    it("@modelcontextprotocol/sdk 1.x (legacy era) lists the tools and calls one", async () => {
      const { Client } = await import("@modelcontextprotocol/sdk/client/index.js");
      const { StreamableHTTPClientTransport } = await import("@modelcontextprotocol/sdk/client/streamableHttp.js");
      const client = new Client({ name: "conformance-v1", version: "1" });
      await client.connect(new StreamableHTTPClientTransport(new URL(url), { requestInit: requestInit() }));
      try {
        expect((await client.listTools()).tools.map((t) => t.name).sort()).toEqual(TOOL_NAMES);
        const res = (await client.callTool(smartSearch)) as { content: Array<{ text: string }> };
        expect(res.content[0].text).toContain("mem_1");
      } finally {
        await client.close();
      }
    });

    // 'legacy' is the 2.x client's default; 'auto' probes server/discover and must settle on modern.
    it.each([
      ["legacy", "legacy", false],
      ["auto", "auto", true],
      ["pinned to 2026-07-28", { pin: MODERN }, true],
    ] as const)("@modelcontextprotocol/client 2.x negotiating %s lists the tools and calls one", async (_label, mode, isModern) => {
      const { Client, StreamableHTTPClientTransport } = await import("@modelcontextprotocol/client");
      const client = new Client({ name: "conformance-v2", version: "1" }, { versionNegotiation: { mode } });
      const sent: Array<{ method?: string; headers: Headers; meta?: Record<string, unknown> }> = [];
      const spy = (async (input: any, init?: any) => {
        const body = typeof init?.body === "string" ? JSON.parse(init.body) : {};
        sent.push({ method: body.method, headers: new Headers(init?.headers), meta: body.params?._meta });
        return fetch(input, init);
      }) as typeof fetch;
      await client.connect(new StreamableHTTPClientTransport(new URL(url), { requestInit: requestInit(), fetch: spy }));
      try {
        expect((await client.listTools()).tools.map((t) => t.name).sort()).toEqual(TOOL_NAMES);
        const res = (await client.callTool(smartSearch)) as { content: Array<{ text: string }> };
        expect(res.content[0].text).toContain("mem_1");

        const rpc = sent.filter((r) => r.method);
        expect(rpc.some((r) => r.method === "initialize")).toBe(!isModern);
        if (isModern) {
          for (const r of rpc) {
            expect(r.meta?.["io.modelcontextprotocol/protocolVersion"]).toBe(MODERN);
            expect(r.headers.get("mcp-method")).toBe(r.method);
          }
          expect(rpc.find((r) => r.method === "tools/call")!.headers.get("mcp-name")).toBe("memory_smart_search");
          expect(client.getDiscoverResult()?.supportedVersions).toContain(MODERN);
        }
      } finally {
        await client.close();
      }
    });
  });

  describe("transport rules", () => {
    it("is 401 with WWW-Authenticate: Bearer without the bearer", async () => {
      const res = await post({ jsonrpc: "2.0", id: 1, method: "ping" }, {}, false);
      expect(res.status).toBe(401);
      expect(res.headers.get("www-authenticate")).toBe('Bearer realm="agentmemory"');
    });

    it("is 403 when an Origin header is present", async () => {
      const res = await post({ jsonrpc: "2.0", id: 1, method: "ping" }, { origin: "http://evil.example" });
      expect(res.status).toBe(403);
      expect(await res.json()).toEqual({
        jsonrpc: "2.0",
        id: null,
        error: { code: -32600, message: "Origin header not allowed" },
      });
    });

    it("answers a Host that is not the loopback, which the loopback-only REST routes refuse", async () => {
      const port = sdk.ports().rest;
      const ping = JSON.stringify({ jsonrpc: "2.0", id: 1, method: "ping" });
      const headers = { "content-type": "application/json", authorization: `Bearer ${SECRET}`, host: "evil.example:3111" };

      const mcp = await send(port, { method: "POST", path: "/agentmemory/mcp", headers, chunks: [ping] });
      expect(mcp.status).toBe(200);
      expect(JSON.parse(mcp.text)).toEqual({ jsonrpc: "2.0", id: 1, result: {} });

      const rest = await send(port, { method: "POST", path: "/agentmemory/smart-search", headers, chunks: ["{}"] });
      expect(rest.status).toBe(403);

      const withOrigin = await send(port, { method: "POST", path: "/agentmemory/mcp", headers: { ...headers, origin: "http://evil.example" }, chunks: [ping] });
      expect(withOrigin.status).toBe(403);
      expect(JSON.parse(withOrigin.text).error.code).toBe(-32600);
    });

    it("is 405 with Allow: POST on GET and DELETE, and 404 on HEAD", async () => {
      for (const method of ["GET", "DELETE"]) {
        const res = await fetch(url, { method, headers: { authorization: `Bearer ${SECRET}` } });
        expect(res.status).toBe(405);
        expect(res.headers.get("allow")).toBe("POST");
      }
      expect((await fetch(url, { method: "HEAD", headers: { authorization: `Bearer ${SECRET}` } })).status).toBe(404);
    });

    it.each([
      ["a batch", [{ jsonrpc: "2.0", id: 1, method: "ping" }]],
      ["a response", { jsonrpc: "2.0", id: 1, result: {} }],
      ["a wrong jsonrpc version", { jsonrpc: "1.0", id: 1, method: "ping" }],
      ["an object id", { jsonrpc: "2.0", id: {}, method: "ping" }],
      ["a null id", { jsonrpc: "2.0", id: null, method: "ping" }],
      ["a fractional id", { jsonrpc: "2.0", id: 1.5, method: "ping" }],
    ])("rejects %s with 400 and -32600", async (_label, body) => {
      const res = await post(body);
      expect(res.status).toBe(400);
      expect(((await res.json()) as any).error.code).toBe(-32600);
    });

    it.each([
      ["a string", "oops"],
      ["an array", [1, 2]],
      ["a number", 7],
      ["null", null],
    ])("rejects non-object params (%s) with 400 and -32602", async (_label, badParams) => {
      const res = await post({ jsonrpc: "2.0", id: 9, method: "ping", params: badParams });
      expect(res.status).toBe(400);
      expect(await res.json()).toEqual({
        jsonrpc: "2.0",
        id: 9,
        error: { code: -32602, message: "params must be an object" },
      });
    });

    it("clips long echoed method and protocol version strings to 128 chars", async () => {
      const longMethod = "m".repeat(250);
      const legacyMethod = await post({ jsonrpc: "2.0", id: 1, method: longMethod });
      expect(((await legacyMethod.json()) as any).error.message).toBe(`Method not found: ${"m".repeat(128)}...`);

      const modernMethod = await modernCall(longMethod);
      expect(modernMethod.status).toBe(404);
      expect(((await modernMethod.json()) as any).error.message).toBe(`Method not found: ${"m".repeat(128)}...`);

      const longVersion = "v".repeat(250);
      const legacyVer = await post({ jsonrpc: "2.0", id: 2, method: "ping" }, { "mcp-protocol-version": longVersion });
      expect(legacyVer.status).toBe(400);
      expect(((await legacyVer.json()) as any).error.data.requested).toBe(`${"v".repeat(128)}...`);

      const modernVer = await post(
        { jsonrpc: "2.0", id: 3, method: "tools/list", params: { _meta: { "io.modelcontextprotocol/protocolVersion": longVersion } } },
        { "mcp-protocol-version": longVersion, "mcp-method": "tools/list" },
      );
      expect(modernVer.status).toBe(400);
      expect(((await modernVer.json()) as any).error.data.requested).toBe(`${"v".repeat(128)}...`);
    });

    it("rejects a body that is not JSON with 400", async () => {
      const res = await fetch(url, { method: "POST", headers: { "content-type": "application/json", authorization: `Bearer ${SECRET}` }, body: "{nope" });
      expect(res.status).toBe(400);
      expect(((await res.json()) as any).error.code).toBe(-32600);
    });

    it("counts a call once under its tool name, and never an unknown name", async () => {
      const recorded: string[] = [];
      const metrics = { record: (k: string) => void recorded.push(k) } as never;
      const own = createCallTool(sdk, metrics);
      await own("memory_diagnose", {});
      await expect(own("memory_nope", {})).rejects.toThrow("Unknown tool");
      expect(recorded).toEqual(["memory_diagnose"]);
    });
  });
});

describe("tool results", () => {
  const textOf = async (name: string, args: Record<string, unknown>, answer: unknown) =>
    (await createCallTool(mockSdk(() => answer) as never)(name, args)).content[0].text;
  const search = (answer: unknown) => textOf("memory_smart_search", { query: "x" }, answer);

  it("is one compact JSON text, for every tool that answers with JSON", async () => {
    expect(await search({ mode: "compact", results: [{ obsId: "mem_1" }], lessons: [] })).toBe(
      '{"mode":"compact","results":[{"obsId":"mem_1"}],"lessons":[]}',
    );
    const answer = { success: true, nested: { list: [1, 2] } };
    const compact = JSON.stringify(answer);
    for (const [name, args] of [
      ["memory_save", { content: "c" }],
      ["memory_lesson_save", { content: "c" }],
      ["memory_diagnose", {}],
    ] as const) {
      expect(await textOf(name, args, answer)).toBe(compact);
    }
    expect(await textOf("memory_delete", { ids: "mem_1" }, answer)).toBe(`{"memories":${compact}}`);
  });

  it("converts a value that is a whole UTC instant and leaves a timestamp quoted in prose alone", async () => {
    const prose = "the digest ran at 2026-10-14T00:00:00Z and failed";
    const out = JSON.parse(
      await search({ at: "2026-10-14T00:00:00Z", content: prose, rows: [{ t: "2026-10-14T00:00:00.250Z" }] }),
    );

    expect(out.content).toBe(prose);
    expect(out.at).not.toBe("2026-10-14T00:00:00Z");
    expect(new Date(out.at).getTime()).toBe(Date.parse("2026-10-14T00:00:00Z"));
    expect(new Date(out.rows[0].t).getTime()).toBe(Date.parse("2026-10-14T00:00:00.250Z"));
  });

  it("leaves strings that are not a UTC instant as they are", async () => {
    const same = { a: "2026-10-14T00:00:00+03:00", b: "2026-10-14", c: "2026-13-45T00:00:00Z", d: "plain words" };
    expect(JSON.parse(await search(same))).toEqual(same);
  });

  it("writes the process offset, so 13:57Z reads as local wall-clock time", async () => {
    const prev = process.env.TZ;
    process.env.TZ = "Europe/Moscow";
    try {
      expect(JSON.parse(await search({ t: "2026-10-14T13:57:03.5Z" })).t).toBe("2026-10-14T16:57:03.500+03:00");
    } finally {
      if (prev === undefined) delete process.env.TZ;
      else process.env.TZ = prev;
    }
  });
});
