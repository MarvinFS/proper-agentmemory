import { testKV } from "./helpers/stores.js";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";

import { registerGovernanceFunction } from "../src/functions/governance.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import { registerAutoForgetFunction } from "../src/functions/auto-forget.js";
import { registerDiagnosticsFunction } from "../src/functions/diagnostics.js";
import { dropSupersedesRefs } from "../src/state/memory-utils.js";
import { KV } from "../src/state/schema.js";
import type { DiagnosticCheck, Memory } from "../src/types.js";
import { makeMemory, mockSdk } from "./helpers/mocks.js";

const T0 = "2026-01-01T00:00:00.000Z";
const OLD = { createdAt: T0, updatedAt: T0 };

// The writes to the memory rows only: a delete or a pass also writes its audit row.
const memoryWrites = (spy: { mock: { calls: unknown[][] } }) => spy.mock.calls.filter((c) => c[0] === KV.memories);

describe("a memory delete drops the deleted id from newer versions", () => {
  let sdk: ReturnType<typeof mockSdk>;
  let kv: ReturnType<typeof testKV>;

  // mem_old was replaced by mem_new, which also replaced the live-but-demoted
  // mem_older; mem_other replaced mem_keep and must never be touched.
  async function seed(oldOverrides: Partial<Memory> = {}, newOverrides: Partial<Memory> = {}) {
    await kv.set(KV.memories, "mem_older", makeMemory({ id: "mem_older", ...OLD, isLatest: false }));
    await kv.set(KV.memories, "mem_old", makeMemory({ id: "mem_old", ...OLD, isLatest: false, type: "bug", ...oldOverrides }));
    await kv.set(
      KV.memories,
      "mem_new",
      makeMemory({ id: "mem_new", ...OLD, supersedes: ["mem_older", "mem_old"], version: 3, ...newOverrides }),
    );
    await kv.set(KV.memories, "mem_keep", makeMemory({ id: "mem_keep", ...OLD, isLatest: false }));
    await kv.set(KV.memories, "mem_other", makeMemory({ id: "mem_other", ...OLD, supersedes: ["mem_keep"] }));
  }

  async function expectCleaned() {
    const next = await kv.get<Memory>(KV.memories, "mem_new");
    expect(next!.supersedes).toEqual(["mem_older"]);
    expect(next!.updatedAt).toBe(T0);
    const other = await kv.get<Memory>(KV.memories, "mem_other");
    expect(other!.supersedes).toEqual(["mem_keep"]);
    expect(other!.updatedAt).toBe(T0);

    const diagnosis = (await sdk.trigger("mem::diagnose", { categories: ["memories"] })) as {
      checks: DiagnosticCheck[];
      summary: { warn: number; fail: number };
    };
    expect(diagnosis.checks.filter((c) => c.name.startsWith("memory-missing-supersedes:"))).toEqual([]);
    expect(diagnosis.summary.warn).toBe(0);
    expect(diagnosis.summary.fail).toBe(0);
  }

  beforeEach(() => {
    sdk = mockSdk();
    kv = testKV();
    registerGovernanceFunction(sdk as never, kv);
    registerRememberFunction(sdk as never, kv);
    registerAutoForgetFunction(sdk as never, kv);
    registerDiagnosticsFunction(sdk as never, kv);
  });

  afterEach(() => {
    delete process.env["AGENTMEMORY_DELETE_REPLACED"];
    delete process.env["AGENTMEMORY_IDLE_DAYS"];
  });

  it("a delete does not list the memory scope, and neither does dropSupersedesRefs", async () => {
    await seed();
    const list = vi.spyOn(kv, "list");

    await sdk.trigger("mem::governance-delete", { memoryIds: ["mem_old"] });
    await kv.delete(KV.memories, "mem_older");
    await dropSupersedesRefs(kv, ["mem_older"]);

    expect(list.mock.calls.filter((c) => c[0] === KV.memories)).toEqual([]);
    expect((await kv.get<Memory>(KV.memories, "mem_new"))!.supersedes).toEqual([]);
  });

  it("mem::governance-delete (MCP memory_delete)", async () => {
    await seed();
    await sdk.trigger("mem::governance-delete", { memoryIds: ["mem_old"] });
    expect(await kv.get(KV.memories, "mem_old")).toBeNull();
    await expectCleaned();
  });

  it("mem::governance-delete with an id that does not exist leaves every list alone", async () => {
    await seed();
    const set = vi.spyOn(kv, "set");
    await sdk.trigger("mem::governance-delete", { memoryIds: ["mem_missing"] });
    expect(memoryWrites(set)).toEqual([]);
    expect((await kv.get<Memory>(KV.memories, "mem_new"))!.supersedes).toEqual(["mem_older", "mem_old"]);
  });

  it("mem::governance-delete of the older and the newer version together rewrites no memory row", async () => {
    await seed();
    const set = vi.spyOn(kv, "set");
    await sdk.trigger("mem::governance-delete", { memoryIds: ["mem_old", "mem_new"] });
    expect(await kv.get(KV.memories, "mem_old")).toBeNull();
    expect(await kv.get(KV.memories, "mem_new")).toBeNull();
    expect(await kv.list(KV.memories)).toHaveLength(3);
    expect(memoryWrites(set)).toEqual([]);
  });

  it("mem::governance-delete also cleans a row written while it was deleting", async () => {
    await seed();
    const del = kv.store.delete.bind(kv.store);
    kv.store.delete = (scope: string, key: string) => {
      del(scope, key);
      if (scope === KV.memories && key === "mem_old") {
        kv.store.set(KV.memories, "mem_late", makeMemory({ id: "mem_late", ...OLD, supersedes: ["mem_old"] }));
      }
    };
    await sdk.trigger("mem::governance-delete", { memoryIds: ["mem_old"] });
    expect((await kv.get<Memory>(KV.memories, "mem_late"))!.supersedes).toEqual([]);
  });

  describe("a delete that fails part way still cleans what it deleted, and only that", () => {
    async function seedTwoPairs(oldOverrides: Partial<Memory> = {}) {
      for (const k of ["a", "b"]) {
        await kv.set(KV.memories, `mem_old_${k}`, makeMemory({ id: `mem_old_${k}`, ...OLD, isLatest: false, ...oldOverrides }));
        await kv.set(KV.memories, `mem_new_${k}`, makeMemory({ id: `mem_new_${k}`, ...OLD, supersedes: [`mem_old_${k}`] }));
      }
      const del = kv.store.delete.bind(kv.store);
      kv.store.delete = (scope: string, key: string) => {
        if (scope === KV.memories && key === "mem_old_b") throw new Error("delete failed");
        return del(scope, key);
      };
    }

    async function expectOnlyTheFirstCleaned() {
      expect(await kv.get(KV.memories, "mem_old_a")).toBeNull();
      expect((await kv.get<Memory>(KV.memories, "mem_new_a"))!.supersedes).toEqual([]);
      expect(await kv.get(KV.memories, "mem_old_b")).not.toBeNull();
      expect((await kv.get<Memory>(KV.memories, "mem_new_b"))!.supersedes).toEqual(["mem_old_b"]);
    }

    it("mem::auto-forget DELETE_REPLACED step", async () => {
      process.env["AGENTMEMORY_DELETE_REPLACED"] = "on";
      await seedTwoPairs();
      await expect(sdk.trigger("mem::auto-forget", {})).rejects.toThrow("delete failed");
      await expectOnlyTheFirstCleaned();
    });

    it("mem::auto-forget idle step", async () => {
      process.env["AGENTMEMORY_IDLE_DAYS"] = "180";
      await seedTwoPairs({ isLatest: true });
      for (const k of ["a", "b"]) {
        const fresh = new Date().toISOString();
        await kv.set(KV.memories, `mem_new_${k}`, makeMemory({ id: `mem_new_${k}`, ...OLD,
          supersedes: [`mem_old_${k}`],
          createdAt: fresh,
          updatedAt: fresh,
        }));
      }
      await expect(sdk.trigger("mem::auto-forget", {})).rejects.toThrow("delete failed");
      await expectOnlyTheFirstCleaned();
    });

    it("mem::governance-delete", async () => {
      await seedTwoPairs();
      await expect(
        sdk.trigger("mem::governance-delete", { memoryIds: ["mem_old_a", "mem_old_b"] }),
      ).rejects.toThrow("delete failed");
      await expectOnlyTheFirstCleaned();
    });
  });

  it("mem::auto-forget DELETE_REPLACED step", async () => {
    process.env["AGENTMEMORY_DELETE_REPLACED"] = "on";
    await seed();
    const result = (await sdk.trigger("mem::auto-forget", {})) as { replacedDeleted: string[] };
    expect(result.replacedDeleted.sort()).toEqual(["mem_keep", "mem_old", "mem_older"]);
    const next = await kv.get<Memory>(KV.memories, "mem_new");
    expect(next!.supersedes).toEqual([]);
    expect(next!.updatedAt).toBe(T0);
    expect((await kv.get<Memory>(KV.memories, "mem_other"))!.supersedes).toEqual([]);
    const diagnosis = (await sdk.trigger("mem::diagnose", { categories: ["memories"] })) as { summary: { warn: number } };
    expect(diagnosis.summary.warn).toBe(0);
  });

  it("mem::auto-forget idle step", async () => {
    process.env["AGENTMEMORY_IDLE_DAYS"] = "180";
    const now = new Date().toISOString();
    await seed(
      { isLatest: true },
      { createdAt: now, updatedAt: now },
    );
    const result = (await sdk.trigger("mem::auto-forget", {})) as { idleDeleted: string[] };
    expect(result.idleDeleted).toContain("mem_old");
    const next = await kv.get<Memory>(KV.memories, "mem_new");
    expect(next!.supersedes).toEqual(["mem_older"]);
    expect(next!.updatedAt).toBe(now);
  });

  it("mem::auto-forget dry run changes no list in any step", async () => {
    process.env["AGENTMEMORY_DELETE_REPLACED"] = "on";
    process.env["AGENTMEMORY_IDLE_DAYS"] = "180";
    await seed();
    const set = vi.spyOn(kv, "set");
    await sdk.trigger("mem::auto-forget", { dryRun: true });
    expect(memoryWrites(set)).toEqual([]);
    expect((await kv.get<Memory>(KV.memories, "mem_new"))!.supersedes).toEqual(["mem_older", "mem_old"]);
  });

  describe("dropSupersedesRefs", () => {
    it("rewrites only the rows that name a deleted id, and reports how many", async () => {
      await seed();
      const set = vi.spyOn(kv, "set");
      await kv.delete(KV.memories, "mem_old");
      const rewritten = await dropSupersedesRefs(kv, ["mem_old"]);
      expect(rewritten).toBe(1);
      expect(set).toHaveBeenCalledTimes(1);
      expect(set.mock.calls[0][1]).toBe("mem_new");
    });

    it("does nothing for no ids, and for ids no row names", async () => {
      await seed();
      const set = vi.spyOn(kv, "set");
      const list = vi.spyOn(kv, "list");
      expect(await dropSupersedesRefs(kv, [])).toBe(0);
      expect(list).not.toHaveBeenCalled();
      expect(await dropSupersedesRefs(kv, ["mem_unrelated"])).toBe(0);
      expect(set).not.toHaveBeenCalled();
    });

    it("reads the memory list when it runs, so a row written during the caller's deletes is cleaned too", async () => {
      await seed();
      await kv.delete(KV.memories, "mem_old");
      kv.store.set(KV.memories, "mem_late", makeMemory({ id: "mem_late", ...OLD, supersedes: ["mem_old"] }));
      expect(await dropSupersedesRefs(kv, ["mem_old"])).toBe(2);
      expect((await kv.get<Memory>(KV.memories, "mem_late"))!.supersedes).toEqual([]);
      expect((await kv.get<Memory>(KV.memories, "mem_new"))!.supersedes).toEqual(["mem_older"]);
    });

    it("preserves references to an id restored before cleanup", async () => {
      await seed();
      const set = vi.spyOn(kv, "set");
      expect(await dropSupersedesRefs(kv, ["mem_old", "mem_new"])).toBe(0);
      expect(set).not.toHaveBeenCalled();
      expect((await kv.get<Memory>(KV.memories, "mem_new"))!.supersedes).toEqual(["mem_older", "mem_old"]);
    });

    it("tolerates a row whose supersedes is not a list", async () => {
      await seed();
      await kv.delete(KV.memories, "mem_old");
      await kv.set(KV.memories, "mem_odd", { ...makeMemory({ id: "mem_odd", ...OLD }), supersedes: "mem_old" });
      expect(await dropSupersedesRefs(kv, ["mem_old"])).toBe(1);
    });
  });
});
