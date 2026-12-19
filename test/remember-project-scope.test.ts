import { createCallTool } from "../src/mcp/server.js";
import { testKV } from "./helpers/stores.js";
import { describe, it, expect, beforeEach, vi } from "vitest";
import { logger } from "../src/logger.js";

import { registerRememberFunction } from "../src/functions/remember.js";
import { getSearchIndex } from "../src/functions/search.js";
import { mockSdk } from "./helpers/mocks.js";

describe("mem::remember — project field stamping", () => {
  beforeEach(() => {
    getSearchIndex().clear();
  });

  it("saves the project sent over MCP and finds a duplicate behind 51 other projects", async () => {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);
    const call = createCallTool(sdk as never);
    const save = async (project: string) => JSON.parse((await call("memory_save", {
      content: "project specific retrieval regression", project,
    })).content[0].text);
    for (let i = 0; i < 51; i++) await save("other" + i);
    const first = await save("target");
    expect(await kv.get("mem:memories", first.id)).toMatchObject({ project: "target" });
    expect(await save("target")).toMatchObject({ version: 2, supersedes: [first.id] });
    expect(logger.info).toHaveBeenCalledWith("Memory saved", expect.objectContaining({ supersedesId: first.id }));
  });

  it("stops reading candidates after 50 eligible rows", async () => {
    const kv = testKV();
    const sdk = mockSdk();
    registerRememberFunction(sdk as never, kv);
    const save = (content: string) => sdk.trigger("mem::remember", { content, project: "target" });
    for (let i = 0; i < 60; i++) await save("snapshot unique" + i);
    const get = vi.spyOn(kv, "get");
    expect(await save("snapshot unrelated")).toMatchObject({ version: 1 });
    expect(get.mock.calls.filter(([scope]) => scope === "mem:memories")).toHaveLength(50);
  });

  it("leaves project undefined when not provided (backward-compat)", async () => {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const result = await sdk.trigger({
      function_id: "mem::remember",
      payload: { content: "some unscoped memory" },
    }) as { success: boolean; id: string };

    expect(result.success).toBe(true);
    const stored = await kv.get<object>("mem:memories", result.id);
    expect(stored).not.toBeNull();
    expect(stored).not.toHaveProperty("project");
  });

  it("trims whitespace from the project value", async () => {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const result = await sdk.trigger({
      function_id: "mem::remember",
      payload: { content: "padded project name", project: "  api  " },
    }) as { success: boolean; id: string };

    expect((await kv.get<{ project?: string }>("mem:memories", result.id))?.project).toBe("api");
  });

  it("treats a blank project string the same as no project", async () => {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const result = await sdk.trigger({
      function_id: "mem::remember",
      payload: { content: "blank project string", project: "   " },
    }) as { success: boolean; id: string };

    const stored = await kv.get<object>("mem:memories", result.id);
    expect(stored).not.toBeNull();
    expect(stored).not.toHaveProperty("project");
  });
});

describe("mem::remember — cross-project dedup isolation", () => {
  beforeEach(() => {
    getSearchIndex().clear();
  });

  it("does not supersede a memory from a different project even when content is similar", async () => {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    // Save a memory in project "api"
    const first = await sdk.trigger({
      function_id: "mem::remember",
      payload: {
        content: "always use express-jwt middleware for token validation in this project",
        type: "pattern",
        project: "api",
      },
    }) as { id: string };

    // Save a near-identical memory in project "web" — should NOT supersede the api one
    const second = await sdk.trigger({
      function_id: "mem::remember",
      payload: {
        content: "always use express-jwt middleware for token validation in this project",
        type: "pattern",
        project: "web",
      },
    }) as { id: string; supersedes?: string[] };

    expect((await kv.get<{ project?: string }>("mem:memories", second.id))?.project).toBe("web");
    expect(second.supersedes).toBeUndefined();

    // The api memory must still be isLatest
    const apiMemory = await kv.get<{ isLatest: boolean }>("mem:memories", first.id);
    expect(apiMemory?.isLatest).toBe(true);
  });

  it("still supersedes within the same project when content is similar", async () => {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const first = await sdk.trigger({
      function_id: "mem::remember",
      payload: {
        content: "always use express-jwt middleware for token validation in this project",
        type: "pattern",
        project: "api",
      },
    }) as { id: string };

    const second = await sdk.trigger({
      function_id: "mem::remember",
      payload: {
        content: "always use express-jwt middleware for token validation in this project",
        type: "pattern",
        project: "api",
      },
    }) as { supersedes: string[] };

    expect(second.supersedes).toContain(first.id);

    const original = await kv.get<{ isLatest: boolean }>("mem:memories", first.id);
    expect(original?.isLatest).toBe(false);
  });

  it("allows an unscoped memory to be superseded by a scoped one (legacy compat)", async () => {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    // Existing legacy memory with no project
    const legacy = await sdk.trigger({
      function_id: "mem::remember",
      payload: {
        content: "always use express-jwt middleware for token validation in this project",
        type: "pattern",
      },
    }) as { id: string };

    // New scoped memory — should supersede the legacy unscoped one
    const scoped = await sdk.trigger({
      function_id: "mem::remember",
      payload: {
        content: "always use express-jwt middleware for token validation in this project",
        type: "pattern",
        project: "api",
      },
    }) as { supersedes: string[] };

    expect(scoped.supersedes).toContain(legacy.id);
  });

  it("allows a scoped memory to be superseded by an unscoped one (legacy compat)", async () => {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const scoped = await sdk.trigger({
      function_id: "mem::remember",
      payload: {
        content: "always use express-jwt middleware for token validation in this project",
        type: "pattern",
        project: "api",
      },
    }) as { id: string };

    // Unscoped write — should still supersede since one side has no project
    const unscoped = await sdk.trigger({
      function_id: "mem::remember",
      payload: {
        content: "always use express-jwt middleware for token validation in this project",
        type: "pattern",
      },
    }) as { supersedes: string[] };

    expect(unscoped.supersedes).toContain(scoped.id);
  });
});

describe("mem::remember — CJK dedup", () => {
  beforeEach(() => {
    getSearchIndex().clear();
  });

  it("dedups two near-identical CJK memories (new one supersedes old)", async () => {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const first = await sdk.trigger({
      function_id: "mem::remember",
      payload: {
        content: "用户认证中间件必须先去除请求头里的 Bearer 前缀然后再校验令牌",
        type: "pattern",
      },
    }) as { id: string };

    const second = await sdk.trigger({
      function_id: "mem::remember",
      payload: {
        content: "用户认证中间件必须先去除请求头里的 Bearer 前缀然后校验令牌",
        type: "pattern",
      },
    }) as { supersedes: string[] };

    expect(second.supersedes).toContain(first.id);

    const original = await kv.get<{ isLatest: boolean }>("mem:memories", first.id);
    expect(original?.isLatest).toBe(false);
  });

  it("does NOT supersede two unrelated short CJK memories (北京 vs 上海)", async () => {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const beijing = await sdk.trigger({
      function_id: "mem::remember",
      payload: { content: "北京", type: "fact" },
    }) as { id: string };

    const shanghai = await sdk.trigger({
      function_id: "mem::remember",
      payload: { content: "上海", type: "fact" },
    }) as { supersedes?: string[] };

    // The old empty-set shortcut returned similarity 1 here and falsely
    // chained "上海" as a new version of "北京".
    expect(shanghai.supersedes).toBeUndefined();

    const original = await kv.get<{ isLatest: boolean }>("mem:memories", beijing.id);
    expect(original?.isLatest).toBe(true);
  });

  it("preserves a trailing astral character in the title (no lone surrogate)", async () => {
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    // 80th UTF-16 code unit falls inside a surrogate pair; the title must
    // not end on a lone high surrogate.
    const content = "x".repeat(79) + "😀 trailing";
    const result = await sdk.trigger({
      function_id: "mem::remember",
      payload: { content, type: "fact" },
    }) as { id: string };

    const { title } = (await kv.get<{ title: string }>("mem:memories", result.id))!;
    expect(/[\uD800-\uDBFF]$/.test(title)).toBe(false);
    expect(title.length).toBe(79);
  });
});
