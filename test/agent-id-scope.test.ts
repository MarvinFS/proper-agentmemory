import { testKV } from "./helpers/stores.js";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";

import { mockSdk } from "./helpers/mocks.js";

// AGENT_ID scope for multi-agent memory isolation.

describe("loadAgentScope", () => {
  const ORIG = process.env["AGENT_ID"];
  beforeEach(() => {
    vi.resetModules();
    delete process.env["AGENT_ID"];
  });
  afterEach(() => {
    if (ORIG === undefined) delete process.env["AGENT_ID"];
    else process.env["AGENT_ID"] = ORIG;
  });

  it("returns null when AGENT_ID is unset", async () => {
    const { loadAgentScope, getAgentId } = await import("../src/config.js");
    expect(loadAgentScope()).toBeNull();
    expect(getAgentId()).toBeUndefined();
  });

  it("returns the agentId + scope mode when AGENT_ID is set", async () => {
    process.env["AGENT_ID"] = "architect";
    const { loadAgentScope, getAgentId } = await import("../src/config.js");
    expect(loadAgentScope()).toEqual({ agentId: "architect", mode: "shared" });
    expect(getAgentId()).toBe("architect");
  });

  it("trims whitespace and rejects empty after trim", async () => {
    process.env["AGENT_ID"] = "  ";
    const { loadAgentScope } = await import("../src/config.js");
    expect(loadAgentScope()).toBeNull();
  });

  it("caps length at 128 chars to keep KV writes well-formed", async () => {
    process.env["AGENT_ID"] = "x".repeat(500);
    const { getAgentId } = await import("../src/config.js");
    expect(getAgentId()!.length).toBe(128);
  });

  it('rejects AGENT_ID="*" in loadAgentScope and validateAgentScopeConfig', async () => {
    process.env["AGENT_ID"] = " * ";
    const { loadAgentScope, validateAgentScopeConfig } = await import("../src/config.js");
    expect(() => loadAgentScope()).toThrow(/AGENT_ID/);
    expect(() => validateAgentScopeConfig()).toThrow(/AGENT_ID/);
  });
});

describe("mem::remember stamps agentId on the Memory", () => {
  const ORIG = process.env["AGENT_ID"];
  beforeEach(() => {
    vi.resetModules();
    delete process.env["AGENT_ID"];
  });
  afterEach(() => {
    if (ORIG === undefined) delete process.env["AGENT_ID"];
    else process.env["AGENT_ID"] = ORIG;
  });

  it("stamps env AGENT_ID on Memory when no body override", async () => {
    process.env["AGENT_ID"] = "developer";
    const { registerRememberFunction } = await import(
      "../src/functions/remember.js"
    );
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const result = (await sdk.trigger("mem::remember", {
      content: "prefer async-std over tokio",
      type: "preference",
    })) as { id: string };
    const stored = (await kv.get<{ agentId?: string }>("mem:memories", result.id))!;

    expect(stored.agentId).toBe("developer");
  });

  it("body agentId overrides env AGENT_ID", async () => {
    process.env["AGENT_ID"] = "architect";
    const { registerRememberFunction } = await import(
      "../src/functions/remember.js"
    );
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const result = (await sdk.trigger("mem::remember", {
      content: "use http-cache for github API",
      agentId: "reviewer",
    })) as { id: string };
    const stored = (await kv.get<{ agentId?: string }>("mem:memories", result.id))!;

    expect(stored.agentId).toBe("reviewer");
  });

  it("no env, no body → no agentId on Memory (legacy)", async () => {
    const { registerRememberFunction } = await import(
      "../src/functions/remember.js"
    );
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const result = (await sdk.trigger("mem::remember", {
      content: "legacy unscoped memory",
    })) as { id: string };
    const stored = (await kv.get<{ agentId?: string }>("mem:memories", result.id))!;

    expect(stored.agentId).toBeUndefined();
  });

  it("body agentId is trimmed of leading/trailing whitespace", async () => {
    const { registerRememberFunction } = await import(
      "../src/functions/remember.js"
    );
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const result = (await sdk.trigger("mem::remember", {
      content: "trim me",
      agentId: "  architect  ",
    })) as { id: string };
    const stored = (await kv.get<{ agentId?: string }>("mem:memories", result.id))!;

    expect(stored.agentId).toBe("architect");
  });

  it("body agentId longer than 128 chars is truncated to 128", async () => {
    const { registerRememberFunction } = await import(
      "../src/functions/remember.js"
    );
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const long = "x".repeat(500);
    const result = (await sdk.trigger("mem::remember", {
      content: "cap length",
      agentId: long,
    })) as { id: string };
    const stored = (await kv.get<{ agentId?: string }>("mem:memories", result.id))!;

    expect(stored.agentId).toBeDefined();
    expect(stored.agentId!.length).toBe(128);
    expect(stored.agentId).toBe("x".repeat(128));
  });

  it("whitespace-only body agentId falls back to env AGENT_ID", async () => {
    process.env["AGENT_ID"] = "developer";
    const { registerRememberFunction } = await import(
      "../src/functions/remember.js"
    );
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const result = (await sdk.trigger("mem::remember", {
      content: "fall through to env",
      agentId: "   ",
    })) as { id: string };
    const stored = (await kv.get<{ agentId?: string }>("mem:memories", result.id))!;

    expect(stored.agentId).toBe("developer");
  });

  it("empty-string body agentId with no env → no agentId stamped", async () => {
    const { registerRememberFunction } = await import(
      "../src/functions/remember.js"
    );
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);

    const result = (await sdk.trigger("mem::remember", {
      content: "no env no usable body",
      agentId: "",
    })) as { id: string };
    const stored = (await kv.get<{ agentId?: string }>("mem:memories", result.id))!;

    expect(stored.agentId).toBeUndefined();
  });
});

describe("AGENTMEMORY_AGENT_SCOPE mode", () => {
  const ORIG_ID = process.env["AGENT_ID"];
  const ORIG_MODE = process.env["AGENTMEMORY_AGENT_SCOPE"];
  beforeEach(() => {
    vi.resetModules();
    delete process.env["AGENT_ID"];
    delete process.env["AGENTMEMORY_AGENT_SCOPE"];
  });
  afterEach(() => {
    if (ORIG_ID === undefined) delete process.env["AGENT_ID"];
    else process.env["AGENT_ID"] = ORIG_ID;
    if (ORIG_MODE === undefined) delete process.env["AGENTMEMORY_AGENT_SCOPE"];
    else process.env["AGENTMEMORY_AGENT_SCOPE"] = ORIG_MODE;
  });

  it("defaults to shared mode when AGENT_ID set but scope unset", async () => {
    process.env["AGENT_ID"] = "developer";
    const { loadAgentScope, isAgentScopeIsolated } = await import(
      "../src/config.js"
    );
    expect(loadAgentScope()).toEqual({
      agentId: "developer",
      mode: "shared",
    });
    expect(isAgentScopeIsolated()).toBe(false);
  });

  it("flips to isolated when AGENTMEMORY_AGENT_SCOPE=isolated", async () => {
    process.env["AGENT_ID"] = "developer";
    process.env["AGENTMEMORY_AGENT_SCOPE"] = "isolated";
    const { loadAgentScope, isAgentScopeIsolated } = await import(
      "../src/config.js"
    );
    expect(loadAgentScope()).toEqual({
      agentId: "developer",
      mode: "isolated",
    });
    expect(isAgentScopeIsolated()).toBe(true);
  });

  it("is isolated even when AGENT_ID is unset, and resolveAgentFilter fails closed", async () => {
    process.env["AGENTMEMORY_AGENT_SCOPE"] = "isolated";
    const { isAgentScopeIsolated, loadAgentScope, resolveAgentFilter } = await import(
      "../src/config.js"
    );
    expect(isAgentScopeIsolated()).toBe(true);
    expect(loadAgentScope()).toBeNull();
    expect(() => resolveAgentFilter(undefined, "test")).toThrow(/AGENTMEMORY_AGENT_SCOPE=isolated/);
    expect(resolveAgentFilter("agent-a", "test")).toBe("agent-a");
    expect(resolveAgentFilter("*", "test")).toBeUndefined();
  });

  it("refuses unknown scope values instead of falling back to shared", async () => {
    process.env["AGENT_ID"] = "developer";
    process.env["AGENTMEMORY_AGENT_SCOPE"] = "isolate";
    const { isAgentScopeIsolated, loadAgentScope, validateAgentScopeConfig, resolveAgentFilter } =
      await import("../src/config.js");
    expect(() => isAgentScopeIsolated()).toThrow(/Invalid AGENTMEMORY_AGENT_SCOPE/);
    expect(() => loadAgentScope()).toThrow(/Invalid AGENTMEMORY_AGENT_SCOPE/);
    expect(() => validateAgentScopeConfig()).toThrow(/Invalid AGENTMEMORY_AGENT_SCOPE/);
    expect(() => resolveAgentFilter(undefined, "test")).toThrow(/Invalid AGENTMEMORY_AGENT_SCOPE/);
  });

  it("normalizes explicit agentId the same way on reads and writes (trim + 128-char cap)", async () => {
    const { normalizeAgentId, resolveAgentFilter } = await import("../src/config.js");
    const long = `  ${"a".repeat(200)}  `;
    expect(normalizeAgentId(long)).toBe("a".repeat(128));
    expect(resolveAgentFilter(long, "test")).toBe("a".repeat(128));
  });
});

describe("mem::remember agent-scope boundaries", () => {
  const ORIG_ID = process.env["AGENT_ID"];
  const ORIG_MODE = process.env["AGENTMEMORY_AGENT_SCOPE"];
  beforeEach(() => {
    vi.resetModules();
    delete process.env["AGENT_ID"];
    delete process.env["AGENTMEMORY_AGENT_SCOPE"];
  });
  afterEach(() => {
    if (ORIG_ID === undefined) delete process.env["AGENT_ID"];
    else process.env["AGENT_ID"] = ORIG_ID;
    if (ORIG_MODE === undefined) delete process.env["AGENTMEMORY_AGENT_SCOPE"];
    else process.env["AGENTMEMORY_AGENT_SCOPE"] = ORIG_MODE;
  });

  async function setupRemember() {
    const { registerRememberFunction } = await import("../src/functions/remember.js");
    const { getSearchIndex } = await import("../src/functions/search.js");
    getSearchIndex().clear();
    const sdk = mockSdk();
    const kv = testKV();
    registerRememberFunction(sdk as never, kv);
    return { sdk, kv };
  }

  it('refuses agentId: "*" on save in both shared and isolated modes', async () => {
    const { sdk } = await setupRemember();
    await expect(
      sdk.trigger("mem::remember", { content: "wildcard save", agentId: "*" }),
    ).rejects.toThrow(/\*/);

    process.env["AGENTMEMORY_AGENT_SCOPE"] = "isolated";
    process.env["AGENT_ID"] = "agent-a";
    await expect(
      sdk.trigger("mem::remember", { content: "wildcard save", agentId: " * " }),
    ).rejects.toThrow(/\*/);
  });

  it("refuses save on an isolated daemon when neither AGENT_ID nor call agentId is set", async () => {
    process.env["AGENTMEMORY_AGENT_SCOPE"] = "isolated";
    const { sdk, kv } = await setupRemember();
    await expect(
      sdk.trigger("mem::remember", { content: "untagged in isolated mode" }),
    ).rejects.toThrow(/AGENTMEMORY_AGENT_SCOPE=isolated/);
    expect(await kv.list("mem:memories")).toEqual([]);
  });

  it("does not supersede or expose similarTo across agents in isolated mode", async () => {
    process.env["AGENTMEMORY_AGENT_SCOPE"] = "isolated";
    const { sdk, kv } = await setupRemember();
    const a1 = (await sdk.trigger("mem::remember", {
      content: "deploy service alpha to eu-west cluster with postgres pool size 20",
      agentId: "agent-a",
    })) as { id: string };

    // Near-duplicate (>0.7 Jaccard) saved by agent-b must not supersede agent-a
    const b1 = (await sdk.trigger("mem::remember", {
      content: "deploy service alpha to eu-west cluster with postgres pool size 25",
      agentId: "agent-b",
    })) as { id: string; supersedes?: string[]; similarTo?: { id: string; title: string } };
    expect(b1.supersedes).toBeUndefined();
    expect(b1.similarTo).toBeUndefined();
    const storedA1 = (await kv.get<{ isLatest: boolean }>("mem:memories", a1.id))!;
    expect(storedA1.isLatest).toBe(true);

    // Sub-threshold (~0.5 Jaccard) saved by agent-c must not receive agent-a or agent-b in similarTo
    const c1 = (await sdk.trigger("mem::remember", {
      content: "deploy service alpha to eu-west cluster with redis cache enabled",
      agentId: "agent-c",
    })) as { id: string; similarTo?: { id: string; title: string } };
    expect(c1.similarTo).toBeUndefined();
  });

  it("in shared mode with AGENT_ID set, still supersedes untagged legacy rows", async () => {
    const { sdk, kv } = await setupRemember();
    const legacy = (await sdk.trigger("mem::remember", {
      content: "configure nginx reverse proxy timeout to thirty seconds on production",
    })) as { id: string };

    process.env["AGENT_ID"] = "developer";
    process.env["AGENTMEMORY_AGENT_SCOPE"] = "shared";
    const next = (await sdk.trigger("mem::remember", {
      content: "configure nginx reverse proxy timeout to sixty seconds on production",
    })) as { id: string; supersedes?: string[] };

    expect(next.supersedes).toEqual([legacy.id]);
    const oldRow = (await kv.get<{ isLatest: boolean }>("mem:memories", legacy.id))!;
    expect(oldRow.isLatest).toBe(false);
    const newRow = (await kv.get<{ agentId?: string }>("mem:memories", next.id))!;
    expect(newRow.agentId).toBe("developer");
  });
});
