import { testKV } from "./helpers/stores.js";
import { describe, it, expect, beforeEach } from "vitest";

import { registerGovernanceFunction } from "../src/functions/governance.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import { registerDiagnosticsFunction } from "../src/functions/diagnostics.js";
import { getSearchIndex } from "../src/functions/search.js";
import { memoryToObservation } from "../src/state/memory-utils.js";
import { KV } from "../src/state/schema.js";
import type { DiagnosticCheck, Memory } from "../src/types.js";
import { makeMemory, mockSdk, settle } from "./helpers/mocks.js";

const T0 = "2026-01-01T00:00:00.000Z";
const OLD = { createdAt: T0, updatedAt: T0 };

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((r) => (resolve = r));
  return { promise, resolve };
}

describe("a version writer and the supersedes repairs never interleave", () => {
  let sdk: ReturnType<typeof mockSdk>;
  let kv: ReturnType<typeof testKV>;

  // Holds the next write of memory rows between the writer's read of the
  // previous row and its write, which is where the interleaving that leaves a
  // dangling id sits. `reached` resolves once the writer is parked there.
  function holdNextVersionWrite() {
    const reached = deferred();
    const release = deferred();
    const real = kv.get.bind(kv);
    let reads = 0;
    kv.get = async <T>(scope: string, key: string) => {
      const row = await real<T>(scope, key);
      if (scope === KV.memories && key === "mem_b" && ++reads === 2) {
        reached.resolve();
        await release.promise;
      }
      return row;
    };
    return { reached: reached.promise, release: release.resolve };
  }

  // A stored memory is also in the BM25 index, which is where a save looks for
  // the version it replaces.
  async function put(memory: Memory) {
    await kv.set(KV.memories, memory.id, memory);
    getSearchIndex().add(memoryToObservation(memory));
  }

  async function memoriesDiagnosis() {
    return (await sdk.trigger("mem::diagnose", { categories: ["memories"] })) as {
      checks: DiagnosticCheck[];
      summary: { warn: number; fail: number };
    };
  }

  beforeEach(() => {
    getSearchIndex().clear();
    sdk = mockSdk();
    kv = testKV();
    registerGovernanceFunction(sdk as never, kv);
    registerRememberFunction(sdk as never, kv);
    registerDiagnosticsFunction(sdk as never, kv);
  });

  it("mem::remember superseding B copies a list that is already clean when A is deleted meanwhile", async () => {
    const content = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
    await kv.set(KV.memories, "mem_a", makeMemory({ id: "mem_a", ...OLD, isLatest: false }));
    await put(makeMemory({ id: "mem_b", ...OLD, supersedes: ["mem_a"], version: 2, content, title: content }));
    const hold = holdNextVersionWrite();

    const saving = sdk.trigger("mem::remember", { content: content + " nu" });
    await hold.reached;
    const deleting = sdk.trigger("mem::governance-delete", { memoryIds: ["mem_a"] });
    await settle();
    hold.release();
    const saved = (await saving) as { success: boolean; id: string };
    await deleting;

    expect(saved.success).toBe(true);
    const next = await kv.get<Memory>(KV.memories, saved.id);
    expect(next!.supersedes).toEqual(["mem_b"]);
    expect((await kv.get<Memory>(KV.memories, "mem_b"))!.supersedes).toEqual([]);
    expect(await kv.get(KV.memories, "mem_a")).toBeNull();
    const diagnosis = await memoriesDiagnosis();
    expect(diagnosis.checks.filter((c) => c.name.startsWith("memory-missing-supersedes:"))).toEqual([]);
    expect(diagnosis.summary.warn).toBe(0);
  });

  it("mem::remember superseding B while B is deleted ends with no reference to B", async () => {
    const content = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
    await put(makeMemory({ id: "mem_b", ...OLD, content, title: content }));
    const hold = holdNextVersionWrite();

    const saving = sdk.trigger("mem::remember", { content: content + " nu" });
    await hold.reached;
    const deleting = sdk.trigger("mem::governance-delete", { memoryIds: ["mem_b"] });
    await settle();
    hold.release();
    const saved = (await saving) as { success: boolean; id: string };
    await deleting;

    expect(saved.success).toBe(true);
    const next = await kv.get<Memory>(KV.memories, saved.id);
    expect(next!.supersedes).toEqual([]);
    expect(await kv.get(KV.memories, "mem_b")).toBeNull();
    expect((await memoriesDiagnosis()).summary.warn).toBe(0);
  });

  it("mem::heal repairing B's dangling id also repairs the version a save writes meanwhile", async () => {
    const content = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
    await put(makeMemory({ id: "mem_b", ...OLD, supersedes: ["mem_gone"], version: 2, content, title: content }));
    const hold = holdNextVersionWrite();

    const saving = sdk.trigger("mem::remember", { content: content + " nu" });
    await hold.reached;
    const healing = sdk.trigger("mem::heal", { categories: ["memories"] });
    await settle();
    hold.release();
    const saved = (await saving) as { success: boolean; id: string };
    await healing;

    expect(saved.success).toBe(true);
    const next = await kv.get<Memory>(KV.memories, saved.id);
    expect(next!.supersedes).toEqual(["mem_b"]);
    expect((await kv.get<Memory>(KV.memories, "mem_b"))!.supersedes).toEqual([]);
    const diagnosis = await memoriesDiagnosis();
    expect(diagnosis.checks.filter((c) => c.name.startsWith("memory-missing-supersedes:"))).toEqual([]);
  });

  describe("no deadlock", () => {
    beforeEach(async () => {
      await kv.set(KV.memories, "mem_a", makeMemory({ id: "mem_a", ...OLD, isLatest: false }));
      await kv.set(KV.memories, "mem_b", makeMemory({ id: "mem_b", ...OLD, supersedes: ["mem_a"], version: 2 }));
    });

    it("a save completes while no delete is running", async () => {
      const saved = (await sdk.trigger("mem::remember", { content: "a brand new unrelated note about rivers" })) as { success: boolean };
      expect(saved.success).toBe(true);
    });

    it("a delete followed by a save in the same tick both finish", async () => {
      const [deleted, saved] = (await Promise.all([
        sdk.trigger("mem::governance-delete", { memoryIds: ["mem_a"] }),
        sdk.trigger("mem::remember", { content: "a brand new unrelated note about mountains" }),
      ])) as Array<{ success: boolean }>;
      expect(deleted.success).toBe(true);
      expect(saved.success).toBe(true);
      expect((await memoriesDiagnosis()).summary.warn).toBe(0);
    });

    it("a save followed by a delete in the same tick both finish", async () => {
      const [saved, deleted] = (await Promise.all([
        sdk.trigger("mem::remember", { content: "a brand new unrelated note about oceans" }),
        sdk.trigger("mem::governance-delete", { memoryIds: ["mem_a"] }),
      ])) as Array<{ success: boolean }>;
      expect(saved.success).toBe(true);
      expect(deleted.success).toBe(true);
      expect((await memoriesDiagnosis()).summary.warn).toBe(0);
    });

    it("a superseding save, a delete and a delete of a missing id in the same tick all finish", async () => {
      const results = (await Promise.all([
        sdk.trigger("mem::remember", { content: "Content for mem_b updated" }),
        sdk.trigger("mem::governance-delete", { memoryIds: ["mem_a"] }),
        sdk.trigger("mem::governance-delete", { memoryIds: ["mem_missing"] }),
      ])) as Array<{ success: boolean }>;
      expect(results.every((r) => r.success)).toBe(true);
      expect((await memoriesDiagnosis()).summary.warn).toBe(0);
    });

    it("a heal and a delete in the same tick both finish", async () => {
      const [healed, deleted] = (await Promise.all([
        sdk.trigger("mem::heal", { categories: ["memories"] }),
        sdk.trigger("mem::governance-delete", { memoryIds: ["mem_a"] }),
      ])) as Array<{ success: boolean }>;
      expect(healed.success).toBe(true);
      expect(deleted.success).toBe(true);
    });
  });
});
