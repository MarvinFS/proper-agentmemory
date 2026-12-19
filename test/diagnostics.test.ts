import { testKV } from "./helpers/stores.js";
import { describe, it, expect, beforeEach, vi } from "vitest";

const indexState = vi.hoisted(() => ({
  bm25: { ready: true, docs: 10 },
  vector: { provider: "fake" as string | null, dimensions: 2, rows: 10 },
  lastFill: null as null | Record<string, unknown>,
}));
const completeFill = {
  at: "2026-10-14T00:00:00.000Z", skipped: false, expected: 10, present: 8, missing: 2,
  embedded: 2, failed: 0, pruned: 1, aborted: false, durationMs: 5,
};
vi.mock("../src/functions/index-fill.js", () => ({ getIndexState: () => indexState }));

import { registerDiagnosticsFunction } from "../src/functions/diagnostics.js";
import type { DiagnosticCheck, Memory } from "../src/types.js";
import { KV } from "../src/state/schema.js";
import { makeMemory, mockSdk } from "./helpers/mocks.js";

describe("Diagnostics Functions", () => {
  let sdk: ReturnType<typeof mockSdk>;
  let kv: ReturnType<typeof testKV>;

  beforeEach(() => {
    sdk = mockSdk();
    kv = testKV();
    registerDiagnosticsFunction(sdk as never, kv);
    indexState.bm25 = { ready: true, docs: 10 };
    indexState.vector = { provider: "fake", dimensions: 2, rows: 10 };
    indexState.lastFill = completeFill;
  });

  describe("mem::diagnose", () => {
    it("empty system passes all checks", async () => {
      const result = (await sdk.trigger("mem::diagnose", {})) as {
        success: boolean;
        checks: DiagnosticCheck[];
        summary: { pass: number; warn: number; fail: number; fixable: number };
      };

      expect(result.success).toBe(true);
      // memories-ok + lessons-ok + bm25-ok + vector-ok
      expect(result.summary.pass).toBe(4);
      expect(result.summary.warn).toBe(0);
      expect(result.summary.fail).toBe(0);
      expect(result.summary.fixable).toBe(0);
      expect(result.checks.every((c) => c.status === "pass")).toBe(true);
      expect(new Set(result.checks.map((c) => c.category))).toEqual(
        new Set(["memories", "lessons", "index"]),
      );
    });

    it("index category reports BM25 and vector fill state", async () => {
      const run = async () =>
        ((await sdk.trigger("mem::diagnose", { categories: ["index"] })) as { checks: DiagnosticCheck[] }).checks;

      const ok = await run();
      expect(ok.map((c) => [c.name, c.status])).toEqual([["bm25-ok", "pass"], ["vector-ok", "pass"]]);
      expect(ok[1].message).toMatch(/10 of 10 expected vectors.*fake, 2 dims.*2026-10-14T00:00:00.000Z/);

      indexState.bm25.ready = false;
      indexState.lastFill = { ...completeFill, failed: 3, embedded: 0, aborted: true };
      const bad = await run();
      expect(bad.find((c) => c.name === "bm25-not-ready")?.status).toBe("fail");
      expect(bad.find((c) => c.name === "vector-incomplete")?.message).toMatch(/^2 vectors still missing/);

      indexState.lastFill = null;
      expect((await run()).find((c) => c.name === "vector-fill-pending")?.status).toBe("warn");

      indexState.vector.provider = null;
      expect((await run()).find((c) => c.name === "vector-disabled")?.status).toBe("warn");
    });

    it("memory with stale isLatest produces fail (fixable)", async () => {
      const oldMemory = makeMemory({ isLatest: true });
      const newMemory = makeMemory({ supersedes: [oldMemory.id] });
      await kv.set(KV.memories, oldMemory.id, oldMemory);
      await kv.set(KV.memories, newMemory.id, newMemory);

      const result = (await sdk.trigger("mem::diagnose", {
        categories: ["memories"],
      })) as { checks: DiagnosticCheck[] };

      const check = result.checks.find((c) =>
        c.name.startsWith("memory-stale-latest:"),
      );
      expect(check).toBeDefined();
      expect(check!.status).toBe("fail");
      expect(check!.fixable).toBe(true);
    });

    it("memory superseding non-existent produces warn", async () => {
      const memory = makeMemory({ supersedes: ["mem_gone"] });
      await kv.set(KV.memories, memory.id, memory);

      const result = (await sdk.trigger("mem::diagnose", {
        categories: ["memories"],
      })) as { checks: DiagnosticCheck[] };

      const check = result.checks.find((c) =>
        c.name.startsWith("memory-missing-supersedes:"),
      );
      expect(check).toBeDefined();
      expect(check!.status).toBe("warn");
      expect(check!.fixable).toBe(true);
    });

    it("a supersedes value that is not a list is not reported as missing ids", async () => {
      const memory = makeMemory({ supersedes: "mem_gone" as unknown as string[] });
      await kv.set(KV.memories, memory.id, memory);

      const result = (await sdk.trigger("mem::diagnose", {
        categories: ["memories"],
      })) as { checks: DiagnosticCheck[] };

      expect(result.checks.some((c) => c.name.startsWith("memory-missing-supersedes:"))).toBe(false);
    });

    it("unscoped memories are not reported", async () => {
      const unscoped = makeMemory();
      await kv.set(KV.memories, unscoped.id, unscoped);

      const result = (await sdk.trigger("mem::diagnose", {
        categories: ["memories"],
      })) as { checks: DiagnosticCheck[] };

      expect(result.checks.map((c) => c.name)).toEqual(["memories-ok"]);
    });

    it("filters by categories", async () => {
      const oldMemory = makeMemory({ isLatest: true });
      const newMemory = makeMemory({ supersedes: [oldMemory.id] });
      await kv.set(KV.memories, oldMemory.id, oldMemory);
      await kv.set(KV.memories, newMemory.id, newMemory);

      const result = (await sdk.trigger("mem::diagnose", {
        categories: ["memories"],
      })) as { checks: DiagnosticCheck[] };

      expect(result.checks.length).toBeGreaterThan(0);
      expect(result.checks.every((c) => c.category === "memories")).toBe(true);
      expect(
        result.checks.some((c) => c.category === "lessons"),
      ).toBe(false);
    });

    it("rejects an unknown category instead of reporting success with no checks", async () => {
      const result = (await sdk.trigger("mem::diagnose", { categories: ["summaries"] })) as {
        success: boolean;
        error?: string;
        checks?: DiagnosticCheck[];
      };

      expect(result.success).toBe(false);
      expect(result.error).toBe("unknown categories: summaries (known: memories, lessons, index)");
      expect(result.checks).toBeUndefined();
    });

    it("rejects a list with one unknown name without running the known ones", async () => {
      const result = (await sdk.trigger("mem::diagnose", { categories: ["lessons", "summaries"] })) as {
        success: boolean;
        checks?: DiagnosticCheck[];
      };

      expect(result.success).toBe(false);
      expect(result.checks).toBeUndefined();
    });
  });

  describe("mem::heal", () => {
    it("clears isLatest on a superseded memory", async () => {
      const oldMemory = makeMemory({ isLatest: true, title: "Old fact" });
      const newMemory = makeMemory({ supersedes: [oldMemory.id] });
      await kv.set(KV.memories, oldMemory.id, oldMemory);
      await kv.set(KV.memories, newMemory.id, newMemory);

      const result = (await sdk.trigger("mem::heal", {
        categories: ["memories"],
      })) as { success: boolean; fixed: number; skipped: number; details: string[] };

      expect(result.success).toBe(true);
      expect(result.fixed).toBe(1);
      expect(result.details[0]).toContain("Set isLatest=false");
      expect(result.details[0]).toContain(oldMemory.id);

      const updated = await kv.get<Memory>(KV.memories, oldMemory.id);
      expect(updated!.isLatest).toBe(false);
      const untouched = await kv.get<Memory>(KV.memories, newMemory.id);
      expect(untouched!.isLatest).toBe(true);
    });

    it("re-verifies under the memory lock that the superseder still exists before clearing isLatest", async () => {
      const oldMemory = makeMemory({ id: "mem_old", isLatest: true, title: "Old fact" });
      const newMemory = makeMemory({ id: "mem_new", supersedes: ["mem_old"] });
      await kv.set(KV.memories, oldMemory.id, oldMemory);
      await kv.set(KV.memories, newMemory.id, newMemory);

      const realGet = kv.get.bind(kv);
      let removed = false;
      vi.spyOn(kv, "get").mockImplementation(async (scope: string, key: string) => {
        if (!removed && scope === KV.memories && key === "mem_old") {
          removed = true;
          await kv.delete(KV.memories, "mem_new");
        }
        return realGet(scope, key);
      });

      const result = (await sdk.trigger("mem::heal", { categories: ["memories"] })) as {
        success: boolean;
        fixed: number;
        skipped: number;
      };

      expect(result).toMatchObject({ success: true, fixed: 0, skipped: 1 });
      expect((await kv.get<Memory>(KV.memories, "mem_old"))!.isLatest).toBe(true);
    });

    it("dry run reports but does not fix", async () => {
      const oldMemory = makeMemory({ isLatest: true, title: "Old fact" });
      const newMemory = makeMemory({ supersedes: [oldMemory.id] });
      await kv.set(KV.memories, oldMemory.id, oldMemory);
      await kv.set(KV.memories, newMemory.id, newMemory);

      const result = (await sdk.trigger("mem::heal", {
        categories: ["memories"],
        dryRun: true,
      })) as { success: boolean; fixed: number; details: string[] };

      expect(result.success).toBe(true);
      expect(result.fixed).toBe(1);
      expect(result.details[0]).toContain("[dry-run]");

      const unchanged = await kv.get<Memory>(KV.memories, oldMemory.id);
      expect(unchanged!.isLatest).toBe(true);
    });

    it("repairs only memories: another category is a no-op", async () => {
      const oldMemory = makeMemory({ isLatest: true });
      const newMemory = makeMemory({ supersedes: [oldMemory.id] });
      await kv.set(KV.memories, oldMemory.id, oldMemory);
      await kv.set(KV.memories, newMemory.id, newMemory);

      const result = (await sdk.trigger("mem::heal", { categories: ["lessons"] })) as {
        success: boolean;
        fixed: number;
        details: string[];
      };

      expect(result).toMatchObject({ success: true, fixed: 0, details: [] });
      expect((await kv.get<Memory>(KV.memories, oldMemory.id))!.isLatest).toBe(true);
    });

    it("rejects an unknown category instead of reporting success", async () => {
      const result = (await sdk.trigger("mem::heal", { categories: ["typo"] })) as {
        success: boolean;
        error?: string;
      };
      expect(result).toEqual({
        success: false,
        error: "unknown categories: typo (known: memories, lessons, index)",
      });
    });

    it("ignores a corrupted non-array supersedes value instead of iterating its characters", async () => {
      const charId = makeMemory({ id: "a", isLatest: true });
      const bad = makeMemory({ id: "mem_bad", supersedes: "abc" as unknown as string[] });
      await kv.set(KV.memories, charId.id, charId);
      await kv.set(KV.memories, bad.id, bad);

      const result = (await sdk.trigger("mem::heal", { categories: ["memories"] })) as {
        success: boolean;
        fixed: number;
      };
      expect(result).toMatchObject({ success: true, fixed: 0 });
      expect((await kv.get<Memory>(KV.memories, "a"))!.isLatest).toBe(true);
    });

    it("healed system no longer reports the stale-latest failure", async () => {
      const oldMemory = makeMemory({ isLatest: true });
      const newMemory = makeMemory({ supersedes: [oldMemory.id] });
      await kv.set(KV.memories, oldMemory.id, oldMemory);
      await kv.set(KV.memories, newMemory.id, newMemory);

      await sdk.trigger("mem::heal", {});
      const result = (await sdk.trigger("mem::diagnose", {
        categories: ["memories"],
      })) as { checks: DiagnosticCheck[] };

      expect(result.checks.some((c) => c.name.startsWith("memory-stale-latest:"))).toBe(false);
    });

    describe("dangling supersedes references", () => {
      const T0 = "2026-01-01T00:00:00.000Z";
      const replaced = () =>
        makeMemory({ id: "mem_replaced", isLatest: false, createdAt: T0, updatedAt: T0 });
      const dangling = (supersedes: string[]) =>
        makeMemory({ id: "mem_next", title: "Newer fact", supersedes, createdAt: T0, updatedAt: T0 });

      type HealResult = { success: boolean; fixed: number; skipped: number; details: string[] };
      const heal = (dryRun?: boolean) =>
        sdk.trigger("mem::heal", { categories: ["memories"], dryRun }) as Promise<HealResult>;

      it("drops an id with no memory row, keeps updatedAt and leaves diagnose clean", async () => {
        await kv.set(KV.memories, "mem_replaced", replaced());
        await kv.set(KV.memories, "mem_next", dangling(["mem_gone", "mem_replaced"]));

        const result = await heal();

        expect(result.success).toBe(true);
        expect(result.fixed).toBe(1);
        expect(result.skipped).toBe(0);
        expect(result.details).toEqual([
          'Dropped missing mem_gone from the supersedes list of memory "Newer fact" (mem_next)',
        ]);
        const next = await kv.get<Memory>(KV.memories, "mem_next");
        expect(next!.supersedes).toEqual(["mem_replaced"]);
        expect(next!.updatedAt).toBe(T0);

        const diagnosis = (await sdk.trigger("mem::diagnose", { categories: ["memories"] })) as {
          checks: DiagnosticCheck[];
          summary: { warn: number; fail: number };
        };
        expect(diagnosis.checks.some((c) => c.name === "memories-ok")).toBe(true);
        expect(diagnosis.summary.warn).toBe(0);
        expect(diagnosis.summary.fail).toBe(0);
      });

      it("reports one line per missing id", async () => {
        await kv.set(KV.memories, "mem_next", dangling(["mem_gone_a", "mem_gone_b"]));

        const result = await heal();

        expect(result.fixed).toBe(2);
        expect(result.details).toHaveLength(2);
        expect((await kv.get<Memory>(KV.memories, "mem_next"))!.supersedes).toEqual([]);
      });

      it("dry run lists the same repairs and writes nothing", async () => {
        await kv.set(KV.memories, "mem_replaced", replaced());
        await kv.set(KV.memories, "mem_next", dangling(["mem_gone", "mem_replaced"]));
        const set = vi.spyOn(kv, "set");

        const preview = await heal(true);

        expect(preview.fixed).toBe(1);
        expect(preview.details).toEqual([
          '[dry-run] Would drop missing mem_gone from the supersedes list of memory "Newer fact" (mem_next)',
        ]);
        expect(set).not.toHaveBeenCalled();
        expect((await kv.get<Memory>(KV.memories, "mem_next"))!.supersedes).toEqual(["mem_gone", "mem_replaced"]);

        const real = await heal();
        expect(real.fixed).toBe(preview.fixed);
        expect(real.details.map((d) => d.replace(/^Dropped/, "Would drop"))).toEqual(
          preview.details.map((d) => d.replace("[dry-run] ", "")),
        );
      });

      it("leaves a reference to an existing memory alone", async () => {
        await kv.set(KV.memories, "mem_replaced", replaced());
        await kv.set(KV.memories, "mem_next", dangling(["mem_replaced"]));
        const set = vi.spyOn(kv, "set");

        const result = await heal();

        expect(result.fixed).toBe(0);
        expect(result.details).toEqual([]);
        expect(set).not.toHaveBeenCalled();
        expect((await kv.get<Memory>(KV.memories, "mem_next"))!.supersedes).toEqual(["mem_replaced"]);
      });

      it("re-checks under the lock: an id restored after the listing is kept", async () => {
        await kv.set(KV.memories, "mem_next", dangling(["mem_gone"]));
        const realGet = kv.get.bind(kv);
        let restored = false;
        vi.spyOn(kv, "get").mockImplementation(async (scope: string, key: string) => {
          if (!restored && scope === KV.memories && key === "mem_next") {
            restored = true;
            await kv.set(KV.memories, "mem_gone", makeMemory({ id: "mem_gone", isLatest: false }));
          }
          return realGet(scope, key);
        });

        const result = await heal();

        expect(result.fixed).toBe(0);
        expect(result.skipped).toBe(1);
        expect((await kv.get<Memory>(KV.memories, "mem_next"))!.supersedes).toEqual(["mem_gone"]);
      });

      it("a dry run on a store with only dangling references lists nothing else", async () => {
        await kv.set(KV.memories, "mem_replaced", replaced());
        await kv.set(KV.memories, "mem_next", dangling(["mem_gone", "mem_replaced"]));
        await kv.set(KV.memories, "mem_plain", makeMemory({ id: "mem_plain", createdAt: T0, updatedAt: T0 }));

        const preview = await heal(true);

        expect(preview.details).toHaveLength(1);
        expect(preview.details[0]).not.toContain("isLatest");
      });
    });
  });

  it("reports cycles, ambiguous heads and undated records without demoting them", async () => {
    for (const [id, supersedes] of Object.entries({
      mem_a: ["mem_b"], mem_b: ["mem_a"], mem_self: ["mem_self"],
      mem_root: [], mem_left: ["mem_root"], mem_right: ["mem_root"],
    })) await kv.set(KV.memories, id, makeMemory({ id, supersedes, createdAt: "", updatedAt: "" }));
    const result = await sdk.trigger("mem::diagnose", {}) as { checks: DiagnosticCheck[] };
    expect(result.checks.some(c => !c.fixable && /cycle/i.test(c.message))).toBe(true);
    expect(result.checks.some(c => /date|timestamp/i.test(c.message))).toBe(true);
    expect(await sdk.trigger("mem::heal", {})).toMatchObject({ fixed: 0 });
    expect((await kv.list<Memory>(KV.memories)).every(m => m.isLatest)).toBe(true);
  });

  it("follows a replaced intermediate to a distinct current version", async () => {
    await kv.set(KV.memories, "a", makeMemory({ id: "a" }));
    await kv.set(KV.memories, "b", makeMemory({ id: "b", supersedes: ["a"], isLatest: false }));
    await kv.set(KV.memories, "c", makeMemory({ id: "c", supersedes: ["b"] }));
    expect(await sdk.trigger("mem::heal", {})).toMatchObject({ fixed: 1 });
    expect(await kv.get(KV.memories, "a")).toMatchObject({ isLatest: false });
    expect(await kv.get(KV.memories, "c")).toMatchObject({ isLatest: true });
  });

  describe("lessons category", () => {
    it("passes with valid live lessons + ignores tombstoned", async () => {
      await kv.set(KV.lessons, "lsn_live", {
        id: "lsn_live", content: "x", context: "", confidence: 0.8,
        reinforcements: 0, tags: [],
        createdAt: new Date().toISOString(), updatedAt: "",
      });
      await kv.set(KV.lessons, "lsn_tomb", {
        id: "lsn_tomb", content: "x", context: "", confidence: 0.5,
        reinforcements: 0, tags: [],
        createdAt: new Date().toISOString(), updatedAt: "", deleted: true,
      });

      const result = (await sdk.trigger("mem::diagnose", {
        categories: ["lessons"],
      })) as { checks: DiagnosticCheck[] };

      const ok = result.checks.find((c) => c.name === "lessons-ok");
      expect(ok?.status).toBe("pass");
      expect(ok?.message).toMatch(/All 1 lessons.*1 tombstoned/);
    });

    it("warns on out-of-range confidence", async () => {
      await kv.set(KV.lessons, "lsn_bad", {
        id: "lsn_bad", content: "x", context: "", confidence: 1.5,
        reinforcements: 0, tags: [],
        createdAt: new Date().toISOString(), updatedAt: "",
      });

      const result = (await sdk.trigger("mem::diagnose", {
        categories: ["lessons"],
      })) as { checks: DiagnosticCheck[] };

      const warn = result.checks.find((c) => c.name.startsWith("lesson-bad-confidence:"));
      expect(warn?.status).toBe("warn");
    });

    it("NaN/Infinity confidence on a lesson is flagged as warn, not silently passed", async () => {
      await kv.set(KV.lessons, "lsn_nan", {
        id: "lsn_nan", content: "x", context: "", confidence: NaN,
        reinforcements: 0, tags: [],
        createdAt: new Date().toISOString(), updatedAt: "",
      });
      await kv.set(KV.lessons, "lsn_inf", {
        id: "lsn_inf", content: "x", context: "", confidence: Infinity,
        reinforcements: 0, tags: [],
        createdAt: new Date().toISOString(), updatedAt: "",
      });

      const result = (await sdk.trigger("mem::diagnose", {
        categories: ["lessons"],
      })) as { checks: DiagnosticCheck[] };

      expect(result.checks.find((c) => c.name === "lesson-bad-confidence:lsn_nan")?.status).toBe("warn");
      expect(result.checks.find((c) => c.name === "lesson-bad-confidence:lsn_inf")?.status).toBe("warn");
    });
  });
});
