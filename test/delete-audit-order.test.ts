import { testKV } from "./helpers/stores.js";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";

import { registerGovernanceFunction } from "../src/functions/governance.js";
import { registerAutoForgetFunction } from "../src/functions/auto-forget.js";
import { KV } from "../src/state/schema.js";
import { logger } from "../src/logger.js";
import type { Memory } from "../src/types.js";
import { makeMemory, mockSdk } from "./helpers/mocks.js";

const T0 = "2026-01-01T00:00:00.000Z";
const OLD = { createdAt: T0, updatedAt: T0 };

type AuditLine = { operation: string; functionId: string; targetIds: string[]; details: Record<string, unknown> };

describe("a delete is audited before its cleanup runs", () => {
  let sdk: ReturnType<typeof mockSdk>;
  let kv: ReturnType<typeof testKV>;

  // The cleanup rewrites the newer version through kv.set on the memories
  // scope; nothing else in these paths writes that scope, so failing it makes
  // the cleanup, and only the cleanup, throw. `auditedBeforeCleanup` is how many
  // audit lines had been written when the cleanup first ran.
  function failCleanup() {
    const seen = { auditedBeforeCleanup: -1 };
    const real = kv.set.bind(kv);
    (kv as { set: unknown }).set = async (scope: string, key: string, data: unknown) => {
      if (scope === KV.memories) {
        seen.auditedBeforeCleanup = vi.mocked(logger.audit).mock.calls.length;
        throw new Error("cleanup failed");
      }
      return real(scope, key, data);
    };
    return seen;
  }

  // The delete of this one row throws, as a failing disk would. `auditedWhenFailed`
  // is how many audit lines had been written when it did.
  function failDeleteOf(id: string) {
    const seen = { auditedWhenFailed: -1 };
    const real = kv.store.delete.bind(kv.store);
    kv.store.delete = (scope: string, key: string) => {
      if (scope === KV.memories && key === id) {
        seen.auditedWhenFailed = vi.mocked(logger.audit).mock.calls.length;
        throw new Error("delete failed");
      }
      return real(scope, key);
    };
    return seen;
  }

  async function seedPairs(oldOverrides: Partial<Memory> = {}, keys = ["a", "b"]) {
    for (const k of keys) {
      await kv.set(KV.memories, `mem_old_${k}`, makeMemory({ id: `mem_old_${k}`, ...OLD, isLatest: false, type: "bug", ...oldOverrides }));
      await kv.set(KV.memories, `mem_new_${k}`, makeMemory({ id: `mem_new_${k}`, ...OLD, supersedes: [`mem_old_${k}`] }));
    }
  }

  const audits = () =>
    vi.mocked(logger.audit).mock.calls.map(([operation, fields]) => ({ operation, ...fields }) as AuditLine);
  const supersedesOf = async (id: string) => (await kv.get<Memory>(KV.memories, id))!.supersedes;

  beforeEach(() => {
    vi.mocked(logger.audit).mockClear();
    sdk = mockSdk();
    kv = testKV();
    registerGovernanceFunction(sdk as never, kv);
    registerAutoForgetFunction(sdk as never, kv);
  });

  afterEach(() => {
    delete process.env["AGENTMEMORY_DELETE_REPLACED"];
    delete process.env["AGENTMEMORY_IDLE_DAYS"];
  });

  describe("mem::governance-delete (MCP memory_delete)", () => {
    it("audits the delete when the cleanup throws", async () => {
      await seedPairs();
      const seen = failCleanup();
      await expect(sdk.trigger("mem::governance-delete", { memoryIds: ["mem_old_a"], reason: "tidy" })).rejects.toThrow(
        "cleanup failed",
      );
      expect(await kv.get(KV.memories, "mem_old_a")).toBeNull();
      expect(seen.auditedBeforeCleanup).toBe(1);
      const entries = audits();
      expect(entries).toHaveLength(1);
      expect(entries[0].operation).toBe("delete");
      expect(entries[0].targetIds).toEqual(["mem_old_a"]);
      expect(entries[0].details).toMatchObject({ reason: "tidy", deleted: 1, requested: 1 });
    });

    it("audits and cleans the first of two deletes when the second throws", async () => {
      await seedPairs();
      failDeleteOf("mem_old_b");
      await expect(
        sdk.trigger("mem::governance-delete", { memoryIds: ["mem_old_a", "mem_old_b"] }),
      ).rejects.toThrow("delete failed");
      const entries = audits();
      expect(entries).toHaveLength(1);
      expect(entries[0].targetIds).toEqual(["mem_old_a"]);
      expect(entries[0].details).toMatchObject({ deleted: 1, requested: 2, reason: "manual deletion" });
      expect(await supersedesOf("mem_new_a")).toEqual([]);
      expect(await supersedesOf("mem_new_b")).toEqual(["mem_old_b"]);
    });

    it("writes no entry when the loop throws before it deleted anything", async () => {
      await seedPairs();
      const real = kv.get.bind(kv);
      (kv as { get: unknown }).get = async (scope: string, key: string) => {
        if (scope === KV.memories && key === "mem_old_a") throw new Error("read failed");
        return real(scope, key);
      };
      await expect(sdk.trigger("mem::governance-delete", { memoryIds: ["mem_old_a"] })).rejects.toThrow("read failed");
      expect(audits()).toEqual([]);
    });

    it("still writes its entry when nothing was deleted, with the same contents", async () => {
      await sdk.trigger("mem::governance-delete", { memoryIds: ["mem_x", "mem_y"] });
      const entries = audits();
      expect(entries).toHaveLength(1);
      expect(entries[0].targetIds).toEqual([]);
      expect(entries[0].details).toEqual({ reason: "manual deletion", deleted: 0, requested: 2 });
    });

    it("concurrent governance-delete on the same id does not deadlock and counts/audits the deletion once", async () => {
      await seedPairs({}, ["a"]);
      const [r1, r2] = (await Promise.all([
        sdk.trigger("mem::governance-delete", { memoryIds: ["mem_old_a"], reason: "first" }),
        sdk.trigger("mem::governance-delete", { memoryIds: ["mem_old_a"], reason: "second" }),
      ])) as Array<{ deleted: number }>;

      expect(r1.deleted + r2.deleted).toBe(1);
      expect(await kv.get(KV.memories, "mem_old_a")).toBeNull();
      const deletedTargets = audits().flatMap((e) => e.targetIds);
      expect(deletedTargets).toEqual(["mem_old_a"]);
    });
  });

  // The weekly steps audit each deleted row and clean in a finally; these pin
  // the rule.
  describe("mem::auto-forget", () => {
    const stepCases: Array<{ name: string; env: Record<string, string>; old: Partial<Memory>; reason: RegExp }> = [
      { name: "DELETE_REPLACED step", env: { AGENTMEMORY_DELETE_REPLACED: "on" }, old: {}, reason: /replaced by a newer version/ },
      { name: "idle step", env: { AGENTMEMORY_IDLE_DAYS: "180" }, old: { isLatest: true }, reason: /not used for 180 days/ },
    ];

    for (const c of stepCases) {
      it(`${c.name}: every deleted row is audited when the cleanup throws`, async () => {
        Object.assign(process.env, c.env);
        await seedPairs(c.old);
        const fresh = new Date().toISOString();
        for (const k of ["a", "b"]) {
          await kv.set(KV.memories, `mem_new_${k}`, makeMemory({ id: `mem_new_${k}`, ...OLD, supersedes: [`mem_old_${k}`], createdAt: fresh, updatedAt: fresh }));
        }
        const seen = failCleanup();
        await expect(sdk.trigger("mem::auto-forget", {})).rejects.toThrow("cleanup failed");
        expect(seen.auditedBeforeCleanup).toBe(2);
        const entries = audits().filter((e) => e.functionId === "mem::auto-forget");
        expect(entries.flatMap((e) => e.targetIds).sort()).toEqual(["mem_old_a", "mem_old_b"]);
        expect(entries.every((e) => c.reason.test(String(e.details.reason)))).toBe(true);
      });

      it(`${c.name}: the rows deleted before a failing delete are audited and cleaned`, async () => {
        Object.assign(process.env, c.env);
        await seedPairs(c.old);
        const fresh = new Date().toISOString();
        for (const k of ["a", "b"]) {
          await kv.set(KV.memories, `mem_new_${k}`, makeMemory({ id: `mem_new_${k}`, ...OLD, supersedes: [`mem_old_${k}`], createdAt: fresh, updatedAt: fresh }));
        }
        failDeleteOf("mem_old_b");
        await expect(sdk.trigger("mem::auto-forget", {})).rejects.toThrow("delete failed");
        const entries = audits().filter((e) => e.functionId === "mem::auto-forget");
        expect(entries.flatMap((e) => e.targetIds)).toEqual(["mem_old_a"]);
        expect(await supersedesOf("mem_new_a")).toEqual([]);
        expect(await supersedesOf("mem_new_b")).toEqual(["mem_old_b"]);
      });

      it(`${c.name}: a row is audited right after its delete, before the next row is touched`, async () => {
        Object.assign(process.env, c.env);
        await seedPairs(c.old, ["a", "b", "c"]);
        const fresh = new Date().toISOString();
        for (const k of ["a", "b", "c"]) {
          await kv.set(KV.memories, `mem_new_${k}`, makeMemory({ id: `mem_new_${k}`, ...OLD, supersedes: [`mem_old_${k}`], createdAt: fresh, updatedAt: fresh }));
        }
        const seen = failDeleteOf("mem_old_b");
        await expect(sdk.trigger("mem::auto-forget", {})).rejects.toThrow("delete failed");
        // The first row's line was already written when the second row's delete
        // failed, so a crash there would not have lost it.
        expect(seen.auditedWhenFailed).toBe(1);
        const entries = audits().filter((e) => e.functionId === "mem::auto-forget");
        expect(entries.flatMap((e) => e.targetIds)).toEqual(["mem_old_a"]);
        expect(await supersedesOf("mem_new_a")).toEqual([]);
        expect(await supersedesOf("mem_new_b")).toEqual(["mem_old_b"]);
        expect(await supersedesOf("mem_new_c")).toEqual(["mem_old_c"]);
        expect(await kv.get(KV.memories, "mem_old_c")).not.toBeNull();
      });
    }

    it("does not double-count or double-audit when a concurrent governance-delete removes the row first", async () => {
      process.env["AGENTMEMORY_DELETE_REPLACED"] = "on";
      await seedPairs({}, ["a"]);
      const [gov, forget] = (await Promise.all([
        sdk.trigger("mem::governance-delete", { memoryIds: ["mem_old_a"], reason: "manual" }),
        sdk.trigger("mem::auto-forget", {}),
      ])) as [{ deleted: number }, { replacedDeleted: string[] }];

      expect(gov.deleted + forget.replacedDeleted.length).toBe(1);
      expect(audits().flatMap((e) => e.targetIds)).toEqual(["mem_old_a"]);
    });
  });
});
