import { testKV } from "./helpers/stores.js";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";

import { initAccessTracker, recordAccessBatch, stopAccessTracker } from "../src/functions/access-tracker.js";
import { registerAutoForgetFunction } from "../src/functions/auto-forget.js";
import { getSearchIndex } from "../src/functions/search.js";
import { SqliteState } from "../src/runtime/state.js";
import { StateKV } from "../src/state/kv.js";
import { KV } from "../src/state/schema.js";
import { memoryToObservation } from "../src/state/memory-utils.js";
import type { Memory } from "../src/types.js";
import { makeMemory, mockSdk } from "./helpers/mocks.js";

describe("Auto-Forget Function", () => {
  let sdk: ReturnType<typeof mockSdk>;
  let kv: ReturnType<typeof testKV>;

  beforeEach(() => {
    sdk = mockSdk();
    kv = testKV();
    registerAutoForgetFunction(sdk as never, kv);
  });

  it("a row with no content does not fail the pass", async () => {
    await kv.set("mem:memories", "mem_bad", { ...makeMemory({ id: "mem_bad", concepts: ["x"] }), content: undefined });
    await kv.set("mem:memories", "mem_ok", makeMemory({ id: "mem_ok", concepts: ["x"] }));

    await expect(sdk.trigger("mem::auto-forget", {})).resolves.toMatchObject({ dryRun: false });
  });

  describe("search-index cleanup", () => {
    beforeEach(() => {
      getSearchIndex().clear();
      process.env["AGENTMEMORY_DELETE_REPLACED"] = "on";
    });
    afterEach(() => {
      delete process.env["AGENTMEMORY_DELETE_REPLACED"];
    });

    it("removes deleted memories from the BM25 index", async () => {
      const replaced = makeMemory({ id: "mem_replaced", isLatest: false });
      await kv.set("mem:memories", "mem_replaced", replaced);
      getSearchIndex().add(memoryToObservation(replaced));
      expect(getSearchIndex().has("mem_replaced")).toBe(true);

      await sdk.trigger("mem::auto-forget", {});

      expect(getSearchIndex().has("mem_replaced")).toBe(false);
    });

    it("leaves the BM25 index untouched on dryRun", async () => {
      const replaced = makeMemory({ id: "mem_replaced", isLatest: false });
      await kv.set("mem:memories", "mem_replaced", replaced);
      getSearchIndex().add(memoryToObservation(replaced));

      await sdk.trigger("mem::auto-forget", { dryRun: true });

      expect(getSearchIndex().has("mem_replaced")).toBe(true);
    });
  });

});

describe("weekly pruning: AGENTMEMORY_DELETE_REPLACED and AGENTMEMORY_IDLE_DAYS", () => {
  let sdk: ReturnType<typeof mockSdk>;
  let kv: ReturnType<typeof testKV>;
  const DAY = 86400000;
  const ago = (d: number) => new Date(Date.now() - d * DAY).toISOString();
  type R = {
    replacedDeleted: string[];
    idleDeleted: string[];
    idleLessonsDeleted: string[];
    softDeletedLessonsPurged: string[];
  };

  beforeEach(() => {
    sdk = mockSdk();
    kv = testKV();
    registerAutoForgetFunction(sdk as never, kv);
  });
  afterEach(() => {
    delete process.env["AGENTMEMORY_DELETE_REPLACED"];
    delete process.env["AGENTMEMORY_IDLE_DAYS"];
  });

  async function put(m: Memory) {
    await kv.set("mem:memories", m.id, m);
  }
  const lesson = (id: string, over: Record<string, unknown> = {}) => ({
    id, content: id, context: "", confidence: 0.5, reinforcements: 0,
    tags: [], createdAt: ago(300), updatedAt: ago(300), ...over,
  });

  it("deletes a replaced memory on the next run, whatever its age, and cleans the newer version's supersedes", async () => {
    process.env["AGENTMEMORY_DELETE_REPLACED"] = "on";
    await put(makeMemory({ id: "mem_old", content: "alpha one", concepts: ["a"], isLatest: false }));
    await put(makeMemory({ id: "mem_new", content: "beta two", concepts: ["b"], supersedes: ["mem_old"] }));
    const r = (await sdk.trigger("mem::auto-forget", {})) as R;
    expect(r.replacedDeleted).toEqual(["mem_old"]);
    expect(await kv.get("mem:memories", "mem_old")).toBeNull();
    expect((await kv.get<Memory>("mem:memories", "mem_new"))!.supersedes).toEqual([]);
  });

  it("neither demotes nor deletes a near-duplicate pair, dry run or not", async () => {
    process.env["AGENTMEMORY_DELETE_REPLACED"] = "on";
    const text = "the backup job writes a vacuum snapshot of the sqlite store every night";
    await put(makeMemory({ id: "mem_a", content: text, concepts: ["backup"], project: "alpha", createdAt: ago(10) }));
    await put(makeMemory({ id: "mem_b", content: text + " exactly", concepts: ["backup"], project: "beta", createdAt: ago(5) }));
    const dry = (await sdk.trigger("mem::auto-forget", { dryRun: true })) as R;
    const real = (await sdk.trigger("mem::auto-forget", {})) as R;
    expect(real.replacedDeleted).toEqual(dry.replacedDeleted);
    expect(real.replacedDeleted).toEqual([]);
    expect((await kv.get<Memory>("mem:memories", "mem_a"))!.isLatest).toBe(true);
    expect(await kv.get("mem:memories", "mem_b")).not.toBeNull();
  });

  it("keeps a memory restored to current while the pass ran", async () => {
    process.env["AGENTMEMORY_DELETE_REPLACED"] = "on";
    await put(makeMemory({ id: "mem_old", content: "alpha one", concepts: ["a"], isLatest: false }));
    const list = kv.list.bind(kv);
    kv.list = async <T>(scope: string): Promise<T[]> => {
      const rows = await list<T>(scope);
      if (scope === "mem:memories") {
        await kv.set("mem:memories", "mem_old", { ...(await kv.get<Memory>("mem:memories", "mem_old"))!, isLatest: true });
      }
      return rows;
    };
    const r = (await sdk.trigger("mem::auto-forget", {})) as R;
    expect(r.replacedDeleted).toEqual([]);
    expect(await kv.get("mem:memories", "mem_old")).not.toBeNull();
  });

  it("idle: deletes a memory unused for N days, keeps one searched recently or created recently", async () => {
    process.env["AGENTMEMORY_IDLE_DAYS"] = "180";
    await put(makeMemory({ id: "mem_idle", content: "alpha one", concepts: ["a"], createdAt: ago(200), updatedAt: ago(200) }));
    await put(makeMemory({ id: "mem_hit", content: "beta two", concepts: ["b"], createdAt: ago(200), updatedAt: ago(200) }));
    await put(makeMemory({ id: "mem_young", content: "gamma three", concepts: ["c"], createdAt: ago(10), updatedAt: ago(10) }));
    await kv.set("mem:access", "mem_hit", { memoryId: "mem_hit", count: 1, lastAt: ago(5), recent: [] });
    await kv.set("mem:access", "mem_idle", { memoryId: "mem_idle", count: 3, lastAt: ago(190), recent: [] });
    const r = (await sdk.trigger("mem::auto-forget", {})) as R;
    expect(r.idleDeleted).toEqual(["mem_idle"]);
    expect(await kv.get("mem:memories", "mem_idle")).toBeNull();
    expect(await kv.get("mem:access", "mem_idle")).toBeNull();
    expect(await kv.get("mem:memories", "mem_hit")).not.toBeNull();
    expect(await kv.get("mem:memories", "mem_young")).not.toBeNull();
  });

  it("idle: lessons unused for N days and soft-deleted lessons are removed with their vector row", async () => {
    process.env["AGENTMEMORY_IDLE_DAYS"] = "180";
    await kv.set("mem:lessons", "lsn_idle", lesson("lsn_idle"));
    await kv.set("mem:lessons", "lsn_gone", lesson("lsn_gone", { deleted: true, createdAt: ago(1), updatedAt: ago(1) }));
    await kv.set("mem:lessons", "lsn_used", lesson("lsn_used"));
    await kv.set("mem:access", "lsn_used", { memoryId: "lsn_used", count: 1, lastAt: ago(3), recent: [] });
    await kv.set("mem:lesson-vectors", "lsn_idle", { id: "lsn_idle", hash: "h", vec: "" });
    const dry = (await sdk.trigger("mem::auto-forget", { dryRun: true })) as R;
    expect(dry.idleLessonsDeleted).toEqual(["lsn_idle"]);
    expect(dry.softDeletedLessonsPurged).toEqual(["lsn_gone"]);
    const r = (await sdk.trigger("mem::auto-forget", {})) as R;
    expect(r.idleLessonsDeleted).toEqual(["lsn_idle"]);
    expect(r.softDeletedLessonsPurged).toEqual(["lsn_gone"]);
    expect(await kv.get("mem:lessons", "lsn_idle")).toBeNull();
    expect(await kv.get("mem:lessons", "lsn_gone")).toBeNull();
    expect(await kv.get("mem:lesson-vectors", "lsn_idle")).toBeNull();
    expect(await kv.get("mem:lessons", "lsn_used")).not.toBeNull();
  });

  it("idle: a failed access read ends the pass instead of deleting", async () => {
    process.env["AGENTMEMORY_IDLE_DAYS"] = "180";
    await put(makeMemory({ id: "mem_idle", content: "alpha one", concepts: ["a"], createdAt: ago(200), updatedAt: ago(200) }));
    await kv.set("mem:lessons", "lsn_idle", lesson("lsn_idle"));
    const get = kv.store.get.bind(kv.store);
    vi.spyOn(kv.store, "get").mockImplementation((scope, key) => {
      if (scope === KV.accessLog) throw new Error("read failed");
      return get(scope, key);
    });
    await expect(sdk.trigger("mem::auto-forget", {})).rejects.toThrow("read failed");
    expect(await kv.get("mem:memories", "mem_idle")).not.toBeNull();
    expect(await get("mem:lessons", "lsn_idle")).not.toBeNull();
  });

  it("dry run reports without writing; unset deletes nothing", async () => {
    process.env["AGENTMEMORY_DELETE_REPLACED"] = "on";
    process.env["AGENTMEMORY_IDLE_DAYS"] = "180";
    await put(makeMemory({ id: "mem_old", content: "alpha one", concepts: ["a"], isLatest: false }));
    await put(makeMemory({ id: "mem_idle", content: "beta two", concepts: ["b"], createdAt: ago(200), updatedAt: ago(200) }));
    await put(makeMemory({ id: "mem_young", content: "gamma three", concepts: ["c"], createdAt: ago(10), updatedAt: ago(10) }));
    const dry = (await sdk.trigger("mem::auto-forget", { dryRun: true })) as R;
    expect(dry.replacedDeleted).toEqual(["mem_old"]);
    expect(dry.idleDeleted).toEqual(["mem_idle"]);
    expect(await kv.get("mem:memories", "mem_old")).not.toBeNull();
    expect(await kv.get("mem:memories", "mem_idle")).not.toBeNull();
    delete process.env["AGENTMEMORY_DELETE_REPLACED"];
    delete process.env["AGENTMEMORY_IDLE_DAYS"];
    const off = (await sdk.trigger("mem::auto-forget", {})) as R;
    expect(off.replacedDeleted).toEqual([]);
    expect(off.idleDeleted).toEqual([]);
    expect(await kv.get("mem:memories", "mem_old")).not.toBeNull();
    expect(await kv.get("mem:memories", "mem_idle")).not.toBeNull();
  });
});

// A search only notes its hits in memory; the idle rule must still see them.
describe("the idle rule and the access log still pending in memory", () => {
  let sdk: ReturnType<typeof mockSdk>;
  let state: SqliteState;
  let kv: StateKV;
  const DAY = 86400000;
  const ago = (d: number) => new Date(Date.now() - d * DAY).toISOString();
  type R = { idleDeleted: string[]; idleLessonsDeleted: string[] };

  beforeEach(() => {
    process.env["AGENTMEMORY_IDLE_DAYS"] = "180";
    state = new SqliteState(":memory:");
    kv = new StateKV(state);
    initAccessTracker(state);
    sdk = mockSdk();
    registerAutoForgetFunction(sdk as never, kv);
  });
  afterEach(() => {
    delete process.env["AGENTMEMORY_IDLE_DAYS"];
    vi.restoreAllMocks();
    stopAccessTracker();
    state.close();
  });

  const old = (id: string) => makeMemory({ id, content: `${id} content`, concepts: [id], createdAt: ago(200), updatedAt: ago(200) });
  const lesson = (id: string) => ({
    id, content: id, context: "", confidence: 0.5, reinforcements: 0, tags: [], createdAt: ago(300), updatedAt: ago(300),
  });

  it("preserves memories and lessons of unknown age and distinguishes the Unix epoch", async () => {
    const invalid = { createdAt: "invalid", updatedAt: "" };
    state.set(KV.memories, "mem_unknown", { ...old("mem_unknown"), ...invalid });
    state.set(KV.lessons, "lsn_unknown", { ...lesson("lsn_unknown"), ...invalid });
    state.set(KV.memories, "mem_epoch", { ...old("mem_epoch"), ...invalid, createdAt: new Date(0).toISOString() });
    for (const dryRun of [true, false]) {
      expect(await sdk.trigger("mem::auto-forget", { dryRun })).toMatchObject({
        idleDeleted: ["mem_epoch"], idleLessonsDeleted: [],
      });
    }
    expect(state.has(KV.memories, "mem_unknown")).toBe(true);
    expect(state.has(KV.lessons, "lsn_unknown")).toBe(true);
  });

  it("flushes before it applies the rule: a memory touched since the last flush is kept", async () => {
    for (const id of ["mem_touched", "mem_idle"]) state.set(KV.memories, id, old(id));
    recordAccessBatch(["mem_touched"]);
    expect(state.get(KV.accessLog, "mem_touched")).toBeNull();

    const r = (await sdk.trigger("mem::auto-forget", {})) as R;

    expect(r.idleDeleted).toEqual(["mem_idle"]);
    expect(state.get(KV.memories, "mem_touched")).not.toBeNull();
    expect(state.get(KV.accessLog, "mem_touched")).toMatchObject({ memoryId: "mem_touched" });
  });

  it("flushes on a dry run too, and a lesson touched since the last flush is not idle", async () => {
    state.set(KV.memories, "mem_touched", old("mem_touched"));
    state.set(KV.lessons, "lsn_touched", lesson("lsn_touched"));
    state.set(KV.lessons, "lsn_idle", lesson("lsn_idle"));
    recordAccessBatch(["mem_touched", "lsn_touched"]);

    const r = (await sdk.trigger("mem::auto-forget", { dryRun: true })) as R;

    expect(r.idleDeleted).toEqual([]);
    expect(r.idleLessonsDeleted).toEqual(["lsn_idle"]);
  });

  describe("a flush of the access log that fails", () => {
    const failOnce = () =>
      vi.spyOn(state, "transaction").mockImplementationOnce(() => {
        throw new Error("disk full");
      });

    it("at the start ends the pass before anything is deleted, and keeps the touch for the next run", async () => {
      state.set(KV.memories, "mem_touched", old("mem_touched"));
      state.set(KV.memories, "mem_idle", old("mem_idle"));
      recordAccessBatch(["mem_touched"]);
      failOnce();

      await expect(sdk.trigger("mem::auto-forget", {})).rejects.toThrow("access log could not be written");
      expect(state.get(KV.memories, "mem_idle")).not.toBeNull();
      expect(state.get(KV.memories, "mem_touched")).not.toBeNull();

      const r = (await sdk.trigger("mem::auto-forget", {})) as R;
      expect(r.idleDeleted).toEqual(["mem_idle"]);
      expect(state.get(KV.memories, "mem_touched")).not.toBeNull();
    });

    it("does not end a pass that does not apply the idle rule", async () => {
      delete process.env["AGENTMEMORY_IDLE_DAYS"];
      state.set(KV.memories, "mem_idle", old("mem_idle"));
      recordAccessBatch(["mem_idle"]);
      failOnce();

      await expect(sdk.trigger("mem::auto-forget", {})).resolves.toMatchObject({ idleDeleted: [] });
    });

    it("at the re-check before a memory delete ends the pass and keeps the memory", async () => {
      state.set(KV.memories, "mem_late", old("mem_late"));
      const get = kv.get.bind(kv);
      kv.get = async <T>(scope: string, key: string): Promise<T | null> => {
        const row = await get<T>(scope, key);
        if (scope === KV.memories && key === "mem_late") {
          recordAccessBatch(["mem_late"]);
          failOnce();
        }
        return row;
      };

      await expect(sdk.trigger("mem::auto-forget", {})).rejects.toThrow("access log could not be written");
      expect(state.get(KV.memories, "mem_late")).not.toBeNull();
    });

    it("at the re-check before a lesson delete ends the pass and keeps the lesson", async () => {
      state.set(KV.lessons, "lsn_late", lesson("lsn_late"));
      const get = kv.get.bind(kv);
      kv.get = async <T>(scope: string, key: string): Promise<T | null> => {
        const row = await get<T>(scope, key);
        if (scope === KV.lessons && key === "lsn_late") {
          recordAccessBatch(["lsn_late"]);
          failOnce();
        }
        return row;
      };

      await expect(sdk.trigger("mem::auto-forget", {})).rejects.toThrow("access log could not be written");
      expect(state.get(KV.lessons, "lsn_late")).not.toBeNull();
    });
  });

  it("an old row with count and recent still counts by its lastAt", async () => {
    state.set(KV.memories, "mem_seen", old("mem_seen"));
    state.set(KV.accessLog, "mem_seen", { memoryId: "mem_seen", count: 9, lastAt: ago(5), recent: [1, 2] });

    const r = (await sdk.trigger("mem::auto-forget", {})) as R;

    expect(r.idleDeleted).toEqual([]);
  });

  it("a memory touched while the pass runs is kept: the re-check before its delete sees the touch", async () => {
    state.set(KV.memories, "mem_late", old("mem_late"));
    const get = kv.get.bind(kv);
    kv.get = async <T>(scope: string, key: string): Promise<T | null> => {
      const row = await get<T>(scope, key);
      if (scope === KV.memories && key === "mem_late") recordAccessBatch(["mem_late"]);
      return row;
    };

    const r = (await sdk.trigger("mem::auto-forget", {})) as R;

    expect(r.idleDeleted).toEqual([]);
    expect(state.get(KV.memories, "mem_late")).not.toBeNull();
  });

  it("a lesson touched while the pass runs is kept too", async () => {
    state.set(KV.lessons, "lsn_late", lesson("lsn_late"));
    const get = kv.get.bind(kv);
    kv.get = async <T>(scope: string, key: string): Promise<T | null> => {
      const row = await get<T>(scope, key);
      if (scope === KV.lessons && key === "lsn_late") recordAccessBatch(["lsn_late"]);
      return row;
    };

    const r = (await sdk.trigger("mem::auto-forget", {})) as R;

    expect(r.idleLessonsDeleted).toEqual([]);
    expect(state.get(KV.lessons, "lsn_late")).not.toBeNull();
  });

  describe("pruning an idle lesson", () => {
    beforeEach(() => {
      state.set(KV.lessons, "lsn_idle", lesson("lsn_idle"));
      state.set(KV.lessonVectors, "lsn_idle", { id: "lsn_idle", hash: "h", vec: "" });
      state.set(KV.accessLog, "lsn_idle", { memoryId: "lsn_idle", lastAt: ago(250) });
    });

    it("removes the lesson, its vector row and its access row in one transaction", async () => {
      const exec = vi.spyOn(state.db, "exec");

      const r = (await sdk.trigger("mem::auto-forget", {})) as R;

      expect(r.idleLessonsDeleted).toEqual(["lsn_idle"]);
      expect(exec.mock.calls.filter((c) => c[0] === "COMMIT")).toHaveLength(1);
      for (const scope of [KV.lessons, KV.lessonVectors, KV.accessLog]) expect(state.get(scope, "lsn_idle")).toBeNull();
    });

    it("leaves all three when the delete fails part way", async () => {
      const del = state.delete.bind(state);
      vi.spyOn(state, "delete").mockImplementation((scope: string, key: string) => {
        if (scope === KV.lessons) throw new Error("delete failed");
        return del(scope, key);
      });

      await expect(sdk.trigger("mem::auto-forget", {})).rejects.toThrow("delete failed");

      for (const scope of [KV.lessons, KV.lessonVectors, KV.accessLog]) expect(state.get(scope, "lsn_idle")).not.toBeNull();
    });
  });
});
