import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { request } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { bearerAuthorizer } from "../src/auth.js";
import { flushAccess, initAccessTracker, recordAccessBatch, stopAccessTracker } from "../src/functions/access-tracker.js";
import { registerDiagnosticsFunction } from "../src/functions/diagnostics.js";
import { registerGovernanceFunction } from "../src/functions/governance.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import { registerAutoForgetFunction } from "../src/functions/auto-forget.js";
import { registerExportImportFunction } from "../src/functions/export-import.js";
import { logger } from "../src/logger.js";
import { withMemoryLock } from "../src/state/memory-utils.js";
import { createIndexFill } from "../src/functions/index-fill.js";
import { recallLessons, resetLessonIndex, withLessonLock } from "../src/functions/lessons.js";
import { embedMemoryJobs, getSearchIndex, writeIndexedMemory, setEmbeddingProvider, setVectorStore } from "../src/functions/search.js";
import { hybridSearchFn, registerSmartSearchFunction } from "../src/functions/smart-search.js";
import { IMPORT_MAX_BODY_BYTES, registerRestRoutes } from "../src/http/api.js";
import { createInprocSdk, type InprocSdk } from "../src/runtime/sdk.js";
import { SqliteVectorStore } from "../src/runtime/vectors.js";
import { HybridSearch } from "../src/state/hybrid-search.js";
import { StateKV } from "../src/state/kv.js";
import { KV } from "../src/state/schema.js";
import type { EmbeddingProvider, Lesson, Memory } from "../src/types.js";
import { VERSION } from "../src/version.js";
import { send } from "./helpers/http.js";
import { makeMemory, mockSdk, settle } from "./helpers/mocks.js";
import { vectorStores } from "./helpers/stores.js";

const T0 = "2026-02-01T00:00:00.000Z";

const memory = (id: string, over: Partial<Memory> = {}) =>
  makeMemory({ id, createdAt: T0, updatedAt: T0, title: `Title ${id}`, content: `content of ${id}`, ...over });

const lesson = (id: string, over: Partial<Lesson> = {}): Lesson => ({
  id,
  content: `lesson ${id}`,
  context: "",
  confidence: 0.7,
  reinforcements: 1,
  tags: [],
  createdAt: T0,
  updatedAt: T0,
  ...over,
});

const fileOf = (parts: Record<string, unknown> = {}): Record<string, any> => ({ version: VERSION, exportedAt: T0, memories: [], ...parts });

type ExportFile = {
  version: string;
  exportedAt: string;
  memories: Memory[];
  lessons: Lesson[];
  accessLogs: Array<{ memoryId: string; lastAt: string }>;
};

// Two-dimensional deterministic embedder, as in the fill pass tests.
function fakeProvider(): EmbeddingProvider {
  const p: EmbeddingProvider = {
    name: "fake",
    dimensions: 2,
    embed: async (t) => (await p.embedBatch([t]))[0],
    embedBatch: async (ts) => ts.map((t) => new Float32Array([t.length % 7, 1])),
  };
  return p;
}

describe("export and import", () => {
  let env: ReturnType<typeof vectorStores>;
  let sdk: ReturnType<typeof mockSdk>;
  let onWritten: ReturnType<typeof vi.fn<() => void>>;

  const open = () => {
    env = vectorStores();
    initAccessTracker(env.state);
    getSearchIndex().clear();
    resetLessonIndex();
    onWritten = vi.fn<() => void>();
    sdk = mockSdk();
    registerExportImportFunction(sdk as never, env.state, onWritten);
  };
  const close = () => {
    stopAccessTracker();
    env.close();
    setEmbeddingProvider(null);
    getSearchIndex().clear();
    resetLessonIndex();
  };
  beforeEach(open);
  afterEach(() => {
    vi.unstubAllEnvs();
    close();
  });

  const exported = () => sdk.trigger("mem::export", {}) as Promise<ExportFile>;
  const imported = (exportData: unknown, strategy?: string) => sdk.trigger("mem::import", { exportData, strategy }) as Promise<any>;
  const rows = () => env.state.db.prepare("SELECT scope, key, value FROM kv ORDER BY scope, key").all();
  const vectorIds = () => (env.state.db.prepare("SELECT id FROM vectors ORDER BY id").all() as Array<{ id: string }>).map((r) => r.id);
  const accessAt = (id: string) => (env.state.get(KV.accessLog, id) as { lastAt: string } | null)?.lastAt;
  const found = (query: string) => getSearchIndex().search(query, 10).map((h) => h.obsId);

  describe("export", () => {
    it("returns the memories, lessons and access rows of the store in today's shape", async () => {
      env.state.set(KV.memories, "mem_1", memory("mem_1"));
      env.state.set(KV.lessons, "lsn_1", lesson("lsn_1"));
      env.state.set(KV.accessLog, "mem_1", { memoryId: "mem_1", count: 3, lastAt: "2026-02-02T00:00:00.000Z", recent: [1, 2, 3] });
      env.state.set(KV.accessLog, "mem_blank", { memoryId: "mem_blank", count: 0, lastAt: "", recent: [] });

      const out = await exported();

      expect(Object.keys(out).sort()).toEqual(["accessLogs", "exportedAt", "lessons", "memories", "version"]);
      expect(out.version).toBe(VERSION);
      expect(out.exportedAt).toMatch(/^\d{4}-\d{2}-\d{2}T/);
      expect(out.memories.map((m) => m.id)).toEqual(["mem_1"]);
      expect(out.lessons.map((l) => l.id)).toEqual(["lsn_1"]);
      expect(out.accessLogs).toEqual([{ memoryId: "mem_1", lastAt: "2026-02-02T00:00:00.000Z" }]);
    });

    it("exports an empty store as empty collections", async () => {
      expect(await exported()).toMatchObject({ memories: [], lessons: [], accessLogs: [] });
    });

    it("flushes the access buffer first, so the exported lastAt is current", async () => {
      env.state.set(KV.memories, "mem_1", memory("mem_1"));
      recordAccessBatch(["mem_1"], Date.parse("2026-03-01T12:00:00.000Z"));

      expect((await exported()).accessLogs).toEqual([{ memoryId: "mem_1", lastAt: "2026-03-01T12:00:00.000Z" }]);
      expect(accessAt("mem_1")).toBe("2026-03-01T12:00:00.000Z");
    });

    it("fails, writing nothing, when the access buffer cannot be flushed", async () => {
      env.state.set(KV.memories, "mem_1", memory("mem_1"));
      recordAccessBatch(["mem_1"], 1_000);
      vi.spyOn(env.state, "transaction").mockImplementationOnce(() => {
        throw new Error("disk full");
      });

      await expect(exported()).rejects.toThrow(/access log could not be written/);
    });
  });

  describe("round trip", () => {
    it("loads an export of one store into an empty one, ids and timestamps included", async () => {
      env.state.set(KV.memories, "mem_1", memory("mem_1", { updatedAt: "2026-02-05T00:00:00.000Z", concepts: ["a"], project: "p" }));
      env.state.set(KV.memories, "mem_2", memory("mem_2", { isLatest: false, supersedes: ["mem_1"] }));
      env.state.set(KV.lessons, "lsn_1", lesson("lsn_1", { tags: ["t"], lastReinforcedAt: "2026-02-04T00:00:00.000Z" }));
      env.state.set(KV.lessons, "lsn_2", lesson("lsn_2", { deleted: true }));
      recordAccessBatch(["mem_1", "lsn_1"], Date.parse("2026-02-06T00:00:00.000Z"));
      const a = await exported();
      expect(a.accessLogs).toHaveLength(2);

      close();
      open();
      const result = await imported(a);
      const b = await exported();

      expect(result).toEqual({ success: true, strategy: "merge", memories: 2, lessons: 2, accessLogs: 2, skipped: 0 });
      expect(b.memories).toEqual(a.memories);
      expect(b.lessons).toEqual(a.lessons);
      expect(b.accessLogs).toEqual(a.accessLogs);
    });

    it("survives the JSON the HTTP route carries", async () => {
      env.state.set(KV.memories, "mem_1", memory("mem_1"));
      const a = await exported();
      close();
      open();

      await imported(JSON.parse(JSON.stringify(a)));

      expect((await exported()).memories).toEqual(a.memories);
    });
  });

  describe("strategy", () => {
    const seed = () => {
      env.state.set(KV.memories, "mem_1", memory("mem_1", { content: "stored text" }));
      env.state.set(KV.lessons, "lsn_1", lesson("lsn_1", { content: "stored lesson" }));
    };
    const file = () =>
      fileOf({
        memories: [memory("mem_1", { content: "file text" }), memory("mem_2")],
        lessons: [lesson("lsn_1", { content: "file lesson" }), lesson("lsn_2")],
      });
    const content = (scope: string, id: string) => (env.state.get(scope, id) as { content: string } | null)?.content;

    it("merge, the default, lets a row of the file overwrite the stored row with its id", async () => {
      seed();

      const result = await imported(file());

      expect(result).toEqual({ success: true, strategy: "merge", memories: 2, lessons: 2, accessLogs: 0, skipped: 0 });
      expect(content(KV.memories, "mem_1")).toBe("file text");
      expect(content(KV.lessons, "lsn_1")).toBe("file lesson");
      expect(content(KV.memories, "mem_2")).toBe("content of mem_2");
      expect(content(KV.lessons, "lsn_2")).toBe("lesson lsn_2");
    });

    it("skip keeps the stored row and adds only the rows that are not stored", async () => {
      seed();

      const result = await imported(file(), "skip");

      expect(result).toEqual({ success: true, strategy: "skip", memories: 1, lessons: 1, accessLogs: 0, skipped: 2 });
      expect(content(KV.memories, "mem_1")).toBe("stored text");
      expect(content(KV.lessons, "lsn_1")).toBe("stored lesson");
      expect(content(KV.memories, "mem_2")).toBe("content of mem_2");
      expect(content(KV.lessons, "lsn_2")).toBe("lesson lsn_2");
    });

    it("skip of a file the store already holds writes nothing", async () => {
      env.state.set(KV.memories, "mem_1", memory("mem_1"));
      const before = rows();

      const result = await imported(fileOf({ memories: [memory("mem_1", { content: "other" })] }), "skip");

      expect(result).toMatchObject({ memories: 0, lessons: 0, accessLogs: 0, skipped: 1 });
      expect(rows()).toEqual(before);
    });

    it("rejects replace: no single call may wipe the store", async () => {
      seed();
      const before = rows();

      const result = await imported(file(), "replace");

      expect(result).toEqual({ success: false, error: expect.stringContaining("replace is not supported") });
      expect(rows()).toEqual(before);
      expect(getSearchIndex().size).toBe(0);
    });
  });

  describe("validation", () => {
    const tooMany = (n: number) => Array.from({ length: n }, () => ({}));
    const cases: Array<[string, () => { exportData?: unknown; strategy?: unknown }, RegExp]> = [
      ["no exportData", () => ({}), /exportData with string version/],
      ["an exportData that is not an object", () => ({ exportData: "text" }), /exportData with string version/],
      ["a version that is not a string", () => ({ exportData: fileOf({ version: 1 }) }), /exportData with string version/],
      ["a version no build wrote", () => ({ exportData: fileOf({ version: "2.0.0" }) }), /Unsupported export version: 2\.0\.0/],
      ["a version that is not three numbers", () => ({ exportData: fileOf({ version: "0.9" }) }), /Unsupported export version/],
      ["no memories", () => ({ exportData: { version: VERSION } }), /memories must be an array/],
      ["memories that are not an array", () => ({ exportData: fileOf({ memories: {} }) }), /memories must be an array/],
      ["too many memories", () => ({ exportData: fileOf({ memories: tooMany(50_001) }) }), /Too many memories \(max 50000\)/],
      ["lessons that are not an array", () => ({ exportData: fileOf({ lessons: "x" }) }), /lessons must be an array/],
      ["too many lessons", () => ({ exportData: fileOf({ lessons: tooMany(50_001) }) }), /Too many lessons/],
      ["access rows that are not an array", () => ({ exportData: fileOf({ accessLogs: {} }) }), /accessLogs must be an array/],
      ["too many access rows", () => ({ exportData: fileOf({ accessLogs: tooMany(100_001) }) }), /Too many accessLogs/],
      ["a memory without an id", () => ({ exportData: fileOf({ memories: [memory("mem_ok"), { content: "x" }] }) }), /every memory needs a string id/],
      ["a memory without a content", () => ({ exportData: fileOf({ memories: [{ id: "mem_x" }] }) }), /every memory needs a string id/],
      ["a null memory", () => ({ exportData: fileOf({ memories: [null] }) }), /every memory needs a string id/],
      ["a memory id twice", () => ({ exportData: fileOf({ memories: [memory("mem_d"), memory("mem_d")] }) }), /memory id mem_d appears more than once/],
      ["a memory id with a #", () => ({ exportData: fileOf({ memories: [memory("mem#1")] }) }), /must not contain #/],
      ["a lesson id with a #", () => ({ exportData: fileOf({ lessons: [lesson("lsn#1")] }) }), /must not contain #/],
      ["a lesson without a content, after good memories", () => ({ exportData: fileOf({ memories: [memory("mem_ok")], lessons: [lesson("lsn_ok"), { id: "lsn_bad" }] }) }), /every lesson needs a string id/],
      ["a memory with non-array concepts", () => ({ exportData: fileOf({ memories: [memory("mem_c", { concepts: "not-a-list" as never })] }) }), /memory mem_c has non-array concepts/],
      ["a memory with non-array files", () => ({ exportData: fileOf({ memories: [memory("mem_f", { files: "src/a.ts" as never })] }) }), /memory mem_f has non-array files/],
      ["a memory with null files", () => ({ exportData: fileOf({ memories: [memory("mem_fn", { files: null as never })] }) }), /memory mem_fn has non-array files/],
      ["a lesson with non-array tags", () => ({ exportData: fileOf({ lessons: [lesson("lsn_t", { tags: "security" as never })] }) }), /lesson lsn_t has non-array tags/],
      ["an unknown strategy", () => ({ exportData: fileOf(), strategy: "wipe" }), /strategy must be one of: merge, skip/],
    ];

    it.each(cases)("%s: refused, and the store, the indexes and the callback are untouched", async (_name, payload, error) => {
      env.state.set(KV.memories, "mem_1", memory("mem_1"));
      env.state.set(KV.lessons, "lsn_1", lesson("lsn_1"));
      const before = rows();

      const result = await sdk.trigger("mem::import", payload());

      expect(result).toEqual({ success: false, error: expect.stringMatching(error) });
      expect(rows()).toEqual(before);
      expect(getSearchIndex().size).toBe(0);
      expect(onWritten).not.toHaveBeenCalled();
    });

    it("refuses a payload with nothing in it", async () => {
      expect(await sdk.trigger("mem::import", undefined)).toMatchObject({ success: false });
    });

    it("accepts every 0.x and 1.x version and the running one", async () => {
      for (const version of ["0.1.0", "0.8.11", "0.9.29", "1.0.0", "1.2.3", VERSION]) {
        expect(await imported(fileOf({ version }))).toMatchObject({ success: true });
      }
    });

    it("accepts memories and lessons with omitted array fields without mutating stored rows", async () => {
      const { concepts: _c, files: _f, ...bareMem } = memory("mem_bare", { content: "osprey nest survey" });
      const { tags: _t, ...bareLesson } = lesson("lsn_bare", { content: "check osprey nest before pruning" });

      const result = await imported(fileOf({ memories: [bareMem], lessons: [bareLesson] }));

      expect(result).toMatchObject({ success: true, memories: 1, lessons: 1 });
      const storedMem = env.state.get(KV.memories, "mem_bare") as Record<string, unknown>;
      expect(storedMem).not.toHaveProperty("concepts");
      expect(storedMem).not.toHaveProperty("files");
      const storedLesson = env.state.get(KV.lessons, "lsn_bare") as Record<string, unknown>;
      expect(storedLesson).not.toHaveProperty("tags");
      expect(found("osprey")).toEqual(["mem_bare"]);
      expect(await recallLessons(env.kv, { query: "osprey nest" })).toMatchObject({ success: true, lessons: [{ id: "lsn_bare" }] });
    });
  });

  describe("a file written by an older build", () => {
    it("imports, ignores the collections that are gone, and normalises the access rows", async () => {
      const old = fileOf({
        version: "0.9.29",
        memories: [
          memory("mem_1", { sessionIds: ["ses_1"], origin: { channel: "user", capturedAt: T0 }, strength: 8 } as Partial<Memory>),
          memory("mem_2"),
        ],
        lessons: [lesson("lsn_1", { source: "manual", sourceIds: [], decayRate: 0.05 } as Partial<Lesson>)],
        relations: [{ id: "rel_1", sourceId: "mem_1", targetId: "mem_2", type: "related" }],
        sessions: [{ id: "ses_1", project: "p" }],
        observations: { ses_1: [{ id: "obs_1" }] },
        graphNodes: [{ id: "n1" }],
        accessLogs: [
          { memoryId: "mem_1", count: 2, lastAt: "2026-02-02T00:00:00Z", recent: [1, 2] },
          { memoryId: "lsn_1", count: 1, lastAt: "2026-02-03T00:00:00.000Z", recent: [3] },
          { memoryId: "mem_2", count: 0, lastAt: "", recent: [] },
          { memoryId: "mem_gone", count: 1, lastAt: "2026-02-04T00:00:00.000Z", recent: [4] },
          { lastAt: "2026-02-04T00:00:00.000Z" },
          null,
        ],
      });

      const result = await imported(old);

      expect(result).toEqual({ success: true, strategy: "merge", memories: 2, lessons: 1, accessLogs: 2, skipped: 0 });
      expect(env.state.get(KV.memories, "mem_1")).toEqual(old.memories[0]);
      expect(env.state.get(KV.lessons, "lsn_1")).toEqual(old.lessons[0]);
      expect(env.state.get(KV.accessLog, "mem_1")).toEqual({ memoryId: "mem_1", lastAt: "2026-02-02T00:00:00.000Z" });
      expect(env.state.get(KV.accessLog, "lsn_1")).toEqual({ memoryId: "lsn_1", lastAt: "2026-02-03T00:00:00.000Z" });
      expect(env.state.has(KV.accessLog, "mem_2")).toBe(false);
      expect(env.state.has(KV.accessLog, "mem_gone")).toBe(false);
      const scopes = (env.state.db.prepare("SELECT DISTINCT scope FROM kv").all() as Array<{ scope: string }>).map((r) => r.scope).sort();
      expect(scopes).toEqual([KV.accessLog, KV.lessons, KV.memories].sort());
    });
  });

  describe("indexes", () => {
    it("finds an imported memory by search at once", async () => {
      const hybrid = new HybridSearch(getSearchIndex(), null, null, env.kv);
      registerSmartSearchFunction(sdk as never, env.kv, hybridSearchFn(hybrid));
      const query = { query: "heron colony census", limit: 5, includeLessons: false };
      const hits = async () => ((await sdk.trigger("mem::smart-search", query)) as { results: Array<{ obsId: string }> }).results.map((r) => r.obsId);
      expect(await hits()).toEqual([]);

      await imported(fileOf({ memories: [memory("mem_h", { title: "Heron colony census", content: "counting the heron colony from the north bank" }), memory("mem_o")] }));

      expect(await hits()).toEqual(["mem_h"]);
    });

    it("leaves a superseded memory out of the index", async () => {
      await imported(fileOf({ memories: [memory("mem_old", { content: "zebra migration", isLatest: false })] }));

      expect(found("zebra")).toEqual([]);
    });

    it("recalls an imported lesson on the next recall, after an earlier recall built the lesson index", async () => {
      const recall = () => recallLessons(env.kv, { query: "rotate signing keys" });
      expect(await recall()).toEqual({ success: true, lessons: [] });

      await imported(fileOf({ lessons: [lesson("lsn_k", { content: "rotate signing keys every quarter" })] }));

      expect(await recall()).toMatchObject({ success: true, lessons: [{ id: "lsn_k" }] });
    });

    describe("an imported memory over a stored id", () => {
      const long = (word: string) => Array.from({ length: 40 }, (_, i) => `Sentence ${i} about ${word} that is long enough to need splitting.`).join(" ");

      beforeEach(() => setEmbeddingProvider(fakeProvider()));

      const store = async (m: Memory) => {
        await embedMemoryJobs(env.state.transaction(() => writeIndexedMemory(env.state, m)));
      };

      it("leaves no BM25 document and no vector row of the old content behind", async () => {
        await store(memory("mem_1", { content: "alpha beta" }));
        await store(memory("mem_c", { content: long("granite") }));
        expect(found("alpha")).toEqual(["mem_1"]);
        expect(vectorIds().filter((id) => id.startsWith("mem_c#")).length).toBeGreaterThan(1);

        await imported(fileOf({ memories: [memory("mem_1", { content: "gamma delta" }), memory("mem_c", { content: "short now" })] }));

        expect(found("alpha")).toEqual([]);
        expect(found("gamma")).toEqual(["mem_1"]);
        expect(found("granite")).toEqual([]);
        expect(vectorIds()).toEqual([]);
        expect(env.index.size).toBe(0);
      });

      it("keeps the vector rows of a memory whose embedded text did not change", async () => {
        await store(memory("mem_1", { content: "alpha beta" }));

        await imported(fileOf({ memories: [memory("mem_1", { content: "alpha beta", strength: 9 })] }));

        expect(vectorIds()).toEqual(["mem_1"]);
        expect(env.index.size).toBe(1);
      });

      it("drops the vector rows of a memory that is superseded by the file", async () => {
        await store(memory("mem_1"));

        await imported(fileOf({ memories: [memory("mem_1", { isLatest: false })] }));

        expect(vectorIds()).toEqual([]);
        expect(found("content")).toEqual([]);
      });

      it("leaves the vectors of the new text to the fill pass, which builds them", async () => {
        await store(memory("mem_1", { content: "alpha beta" }));
        await imported(fileOf({ memories: [memory("mem_1", { content: "gamma delta" }), memory("mem_2")] }));
        expect(vectorIds()).toEqual([]);

        const report = await createIndexFill(env.state, env.store, env.index).run();

        expect(report).toMatchObject({ expected: 2, missing: 2, embedded: 2, failed: 0 });
        expect(vectorIds()).toEqual(["mem_1", "mem_2"]);
      });
    });

    it("tells the daemon once an import wrote memories, and not when it wrote none", async () => {
      await imported(fileOf({ lessons: [lesson("lsn_1")] }));
      expect(onWritten).not.toHaveBeenCalled();

      await imported(fileOf({ memories: [memory("mem_1")] }));
      expect(onWritten).toHaveBeenCalledTimes(1);

      await imported(fileOf({ memories: [memory("mem_1")] }), "skip");
      expect(onWritten).toHaveBeenCalledTimes(1);
    });
  });

  describe("access rows", () => {
    const ms = (iso: string) => Date.parse(iso);
    const seed = (...ids: string[]) => ids.forEach((id) => env.state.set(KV.memories, id, memory(id)));

    it("only lesson tombstones suppress an imported access time", async () => {
      const row = { ...memory("mem_legacy"), deleted: true };
      const result = await imported(fileOf({
        memories: [row],
        lessons: [lesson("lsn_gone", { deleted: true })],
        accessLogs: [row.id, "lsn_gone"].map((memoryId) => ({ memoryId, lastAt: T0 })),
      }));
      expect(result.accessLogs).toBe(1);
      expect(accessAt(row.id)).toBe(T0);
      expect(accessAt("lsn_gone")).toBeUndefined();
    });

    it("merge keeps the later of the stored and the imported lastAt", async () => {
      seed("mem_new", "mem_old");
      env.state.set(KV.accessLog, "mem_new", { memoryId: "mem_new", lastAt: "2026-06-01T00:00:00.000Z" });
      env.state.set(KV.accessLog, "mem_old", { memoryId: "mem_old", count: 4, lastAt: "2026-01-01T00:00:00.000Z", recent: [1] });

      const result = await imported(
        fileOf({
          memories: [memory("mem_new"), memory("mem_old")],
          accessLogs: [
            { memoryId: "mem_new", lastAt: "2026-03-01T00:00:00.000Z" },
            { memoryId: "mem_old", lastAt: "2026-03-01T00:00:00.000Z" },
          ],
        }),
      );

      expect(result.accessLogs).toBe(1);
      expect(env.state.get(KV.accessLog, "mem_new")).toEqual({ memoryId: "mem_new", lastAt: "2026-06-01T00:00:00.000Z" });
      expect(env.state.get(KV.accessLog, "mem_old")).toEqual({ memoryId: "mem_old", lastAt: "2026-03-01T00:00:00.000Z" });
    });

    it("skip leaves the access row of a kept memory alone and loads the row of a new one", async () => {
      seed("mem_kept");
      env.state.set(KV.accessLog, "mem_kept", { memoryId: "mem_kept", lastAt: "2026-01-01T00:00:00.000Z" });

      const result = await imported(
        fileOf({
          memories: [memory("mem_kept"), memory("mem_fresh")],
          accessLogs: [
            { memoryId: "mem_kept", lastAt: "2026-09-01T00:00:00.000Z" },
            { memoryId: "mem_fresh", lastAt: "2026-09-01T00:00:00.000Z" },
          ],
        }),
        "skip",
      );

      expect(result.accessLogs).toBe(1);
      expect(accessAt("mem_kept")).toBe("2026-01-01T00:00:00.000Z");
      expect(accessAt("mem_fresh")).toBe("2026-09-01T00:00:00.000Z");
    });

    it("writes a row only for a memory or lesson the import wrote", async () => {
      seed("mem_stored");

      await imported(fileOf({ memories: [memory("mem_in")], accessLogs: [{ memoryId: "mem_stored", lastAt: T0 }, { memoryId: "mem_in", lastAt: T0 }] }));

      expect(accessAt("mem_stored")).toBeUndefined();
      expect(accessAt("mem_in")).toBe(T0);
    });

    it("a later flush of the buffer does not put an older touch over an imported lastAt", async () => {
      seed("mem_1");
      recordAccessBatch(["mem_1"], ms("2026-04-01T00:00:00.000Z"));

      await imported(fileOf({ memories: [memory("mem_1")], accessLogs: [{ memoryId: "mem_1", lastAt: "2026-05-01T00:00:00.000Z" }] }));
      flushAccess();

      expect(accessAt("mem_1")).toBe("2026-05-01T00:00:00.000Z");
    });

    it("a touch in the buffer that is later than the imported lastAt is not lost", async () => {
      seed("mem_1");
      recordAccessBatch(["mem_1"], ms("2026-07-01T00:00:00.000Z"));

      await imported(fileOf({ memories: [memory("mem_1")], accessLogs: [{ memoryId: "mem_1", lastAt: "2026-05-01T00:00:00.000Z" }] }));

      expect(accessAt("mem_1")).toBe("2026-07-01T00:00:00.000Z");
    });

    it("the weekly idle rule reads an imported row as the last use", async () => {
      vi.stubEnv("AGENTMEMORY_IDLE_DAYS", "30");
      registerAutoForgetFunction(sdk as never, env.kv);
      const old = { createdAt: "2020-01-01T00:00:00.000Z", updatedAt: "2020-01-01T00:00:00.000Z" };
      await imported(
        fileOf({
          memories: [memory("mem_used", old), memory("mem_idle", old)],
          accessLogs: [{ memoryId: "mem_used", lastAt: new Date(Date.now() - 86_400_000).toISOString() }],
        }),
      );

      const result = (await sdk.trigger("mem::auto-forget", { dryRun: true })) as { idleDeleted: string[] };

      expect(result.idleDeleted).toEqual(["mem_idle"]);
    });
  });

  it.each([
    { memories: [memory("lsn_bad")] },
    { memories: [memory("mem,bad")] },
    { memories: [memory(" mem_bad")] },
    { memories: [memory("mem_bad", { createdAt: "invalid" })] },
    { memories: [memory("mem_bad", { title: "" })] },
    { memories: [memory("mem_bad", { supersedes: ["mem_bad"] })] },
    { memories: [memory("mem_bad", { isLatest: "false" as never })] },
    { lessons: [lesson("mem_bad")] },
    { lessons: [lesson("lsn_bad", { tags: [42 as never] })] },
    { lessons: [lesson("lsn_bad", { confidence: 1.1 })] },
    { lessons: [lesson("lsn_bad", { context: 42 as never })] },
  ])("rejects malformed or unroutable rows before writing %#", async (bad) => {
    expect(await imported(fileOf({ memories: [memory("mem_good")], ...bad }))).toMatchObject({ success: false });
    expect(rows()).toEqual([]);
  });

  it("publishes only committed lesson imports when a later chunk fails", async () => {
    expect(await recallLessons(env.kv, { query: "coral" })).toMatchObject({ lessons: [] });
    env.state.db.exec(`CREATE TRIGGER reject_later BEFORE INSERT ON kv WHEN NEW.key = 'lsn_100'
      BEGIN SELECT RAISE(ABORT, 'out of space'); END`);
    const lessons = Array.from({ length: 101 }, (_, i) => lesson("lsn_" + i, { content: i === 100 ? "reef" : "coral" }));
    expect(await imported(fileOf({ lessons }))).toMatchObject({ partial: true, lessons: 100 });
    expect(await recallLessons(env.kv, { query: "coral", limit: 1 })).toMatchObject({ lessons: [{ content: "coral" }] });
    expect(await recallLessons(env.kv, { query: "reef" })).toMatchObject({ lessons: [] });
  });

  it("checks version cycles in the effective merged graph and honors skip", async () => {
    const first = memory("legacy", { supersedes: ["mem_next"] });
    expect(await imported(fileOf({ memories: [first, memory("mem_next")] }))).toMatchObject({ success: true });
    const cycle = fileOf({ memories: [memory("mem_next", { supersedes: ["legacy"] })] });
    expect(await imported(cycle)).toMatchObject({ success: false });
    expect(await imported(cycle, "skip")).toMatchObject({ success: true, skipped: 1 });
    expect(env.state.get(KV.memories, "mem_next")).toMatchObject({ supersedes: [] });
  });

  it("commits an access record with its content and reports a later failed chunk", async () => {
    const list = Array.from({ length: 101 }, (_, i) => memory("mem_" + i));
    env.state.db.exec(`CREATE TRIGGER fail_later BEFORE INSERT ON kv WHEN NEW.key = 'mem_100'
      BEGIN SELECT RAISE(ABORT, 'out of space'); END`);
    const data = fileOf({ memories: list, accessLogs: [{ memoryId: "mem_0", lastAt: T0 }] });
    expect(await imported(data)).toMatchObject({ success: false, partial: true, memories: 100, accessLogs: 1 });
    expect(accessAt("mem_0")).toBe(T0);
    expect(getSearchIndex().has("mem_99")).toBe(true);
    expect(getSearchIndex().has("mem_100")).toBe(false);
    expect(onWritten).toHaveBeenCalledOnce();
    expect(logger.audit).toHaveBeenCalledWith("import", expect.objectContaining({
      details: expect.objectContaining({ partial: true, memories: 100, accessLogs: 1 }),
    }));
  });

  describe("concurrent writers", () => {
    it("refuses overlapping destructive maintenance in either order", async () => {
      vi.stubEnv("AGENTMEMORY_DELETE_REPLACED", "on");
      registerAutoForgetFunction(sdk as never, env.kv);
      registerDiagnosticsFunction(sdk as never, env.kv);
      const data = fileOf({ memories: [memory("mem_hold", { isLatest: false })] });
      const merging = imported(data);
      for (const name of ["mem::auto-forget", "mem::heal"]) {
        expect(await sdk.trigger(name, {})).toMatchObject({ success: false, busy: true });
      }
      await merging;
      for (const name of ["mem::auto-forget", "mem::heal"]) {
        const working = sdk.trigger(name, {});
        expect(await imported(data)).toMatchObject({ success: false, busy: true });
        await working;
      }
    });

    it.each(["delete", "save"])("rechecks the replacement row for a queued %s", async (action) => {
      vi.stubEnv("AGENTMEMORY_AGENT_SCOPE", "isolated");
      registerGovernanceFunction(sdk as never, env.kv);
      registerRememberFunction(sdk as never, env.kv);
      const old = memory("mem_target", { agentId: "a", project: "first" });
      await imported(fileOf({ memories: [old] }));
      const fresh = memory(old.id, { agentId: "b", project: "next", content: "entirely different" });
      const gate = Promise.withResolvers<void>();
      const held = withMemoryLock(old.id, () => gate.promise);
      const merge = imported(fileOf({ memories: [fresh] }));
      const operation = action === "delete"
        ? sdk.trigger("mem::governance-delete", { memoryIds: [old.id], agentId: "a" })
        : sdk.trigger("mem::remember", { agentId: "a", project: "first", content: old.content });
      await settle();
      gate.resolve();
      await Promise.all([held, merge, operation]);
      expect(env.state.get(KV.memories, old.id)).toEqual(fresh);
    });

    it("waits for the lock of a memory another writer holds, and does not overwrite what it wrote", async () => {
      env.state.set(KV.memories, "mem_1", memory("mem_1", { content: "stored text" }));
      let release!: () => void;
      const held = withMemoryLock("mem_1", () => new Promise<void>((resolve) => (release = resolve)));
      await settle();

      let finished = false;
      const run = imported(fileOf({ memories: [memory("mem_1", { content: "file text" }), memory("mem_2")] })).then(() => {
        finished = true;
      });
      await settle();
      await settle();
      expect(finished).toBe(false);
      expect(env.state.has(KV.memories, "mem_2")).toBe(false);

      release();
      await held;
      await run;
      expect(env.state.get(KV.memories, "mem_1")).toMatchObject({ content: "file text" });
      expect(env.state.has(KV.memories, "mem_2")).toBe(true);
    });

    it("waits for the lock of a lesson another writer holds", async () => {
      env.state.set(KV.lessons, "lsn_1", lesson("lsn_1", { content: "stored lesson" }));
      let release!: () => void;
      const held = withLessonLock("lsn_1", () => new Promise<void>((resolve) => (release = resolve)));
      await settle();

      let finished = false;
      const run = imported(fileOf({ lessons: [lesson("lsn_1", { content: "file lesson" }), lesson("lsn_2")] })).then(() => {
        finished = true;
      });
      await settle();
      await settle();
      expect(finished).toBe(false);
      expect(env.state.has(KV.lessons, "lsn_2")).toBe(false);

      release();
      await held;
      await run;
      expect(env.state.get(KV.lessons, "lsn_1")).toMatchObject({ content: "file lesson" });
      expect(env.state.has(KV.lessons, "lsn_2")).toBe(true);
    });
  });

  describe("one import at a time", () => {
    it("refuses a second import while one runs, writes nothing for it, and accepts one once the first has ended", async () => {
      let release!: () => void;
      const held = withMemoryLock("mem_1", () => new Promise<void>((resolve) => (release = resolve)));
      await settle();
      const first = imported(fileOf({ memories: [memory("mem_1")] }));
      await settle();

      try {
        const second = await imported(fileOf({ memories: [memory("mem_2")], lessons: [lesson("lsn_2")] }));

        expect(second).toMatchObject({ success: false, busy: true });
        expect(env.state.has(KV.memories, "mem_2")).toBe(false);
        expect(env.state.has(KV.lessons, "lsn_2")).toBe(false);
        expect(onWritten).not.toHaveBeenCalled();
      } finally {
        release();
        await held;
      }
      expect(await first).toMatchObject({ success: true, memories: 1 });
      expect(await imported(fileOf({ memories: [memory("mem_2")] }))).toMatchObject({ success: true, memories: 1 });
      expect(env.state.has(KV.memories, "mem_2")).toBe(true);
    });

    it("accepts the next import after one that was refused as invalid", async () => {
      expect(await imported({ nope: true })).toMatchObject({ success: false, error: expect.stringContaining("exportData") });

      expect(await imported(fileOf({ memories: [memory("mem_1")] }))).toMatchObject({ success: true, memories: 1 });
    });

    it("accepts the next import after one that threw", async () => {
      vi.spyOn(env.state, "transaction").mockImplementationOnce(() => {
        throw new Error("disk full");
      });

      await expect(imported(fileOf({ memories: [memory("mem_1")] }))).rejects.toThrow(/disk full/);
      expect(env.state.has(KV.memories, "mem_1")).toBe(false);

      expect(await imported(fileOf({ memories: [memory("mem_1")] }))).toMatchObject({ success: true, memories: 1 });
      expect(env.state.has(KV.memories, "mem_1")).toBe(true);
    });
  });

  it("journals one audit line with the strategy and the counts", async () => {
    await imported(fileOf({ memories: [memory("mem_1")] }), "skip");

    expect(logger.audit).toHaveBeenCalledWith(
      "import",
      expect.objectContaining({
        functionId: "mem::import",
        details: { strategy: "skip", memories: 1, lessons: 0, accessLogs: 0, skipped: 0 },
      }),
    );
  });

  describe("a large file", () => {
    const many = (n: number) => Array.from({ length: n }, (_, i) => memory(`mem_${i}`));

    it("yields to the event loop between chunks", async () => {
      let done = false;
      const run = imported(fileOf({ memories: many(450) })).finally(() => {
        done = true;
      });
      let turns = 0;
      while (!done) {
        await settle();
        turns++;
      }
      await run;

      expect(turns).toBeGreaterThanOrEqual(4);
      expect(env.state.list(KV.memories)).toHaveLength(450);
    });

    it("writes in a few transactions, not one per row", async () => {
      const exec = vi.spyOn(env.state.db, "exec");
      const mems = many(250);

      await imported(
        fileOf({
          memories: mems,
          lessons: Array.from({ length: 120 }, (_, i) => lesson(`lsn_${i}`)),
          accessLogs: mems.slice(0, 120).map((m) => ({ memoryId: m.id, lastAt: T0 })),
        }),
      );

      const commits = exec.mock.calls.filter((c) => c[0] === "COMMIT").length;
      expect(commits).toBeGreaterThan(0);
      expect(commits).toBeLessThanOrEqual(12);
      expect(env.state.list(KV.accessLog)).toHaveLength(120);
    });
  });
});

describe("the import and export routes over HTTP", () => {
  const SECRET = "s3cret";
  const MIB = 1024 * 1024;
  let dir: string;
  let sdk: InprocSdk;
  let base: string;

  beforeEach(async () => {
    dir = mkdtempSync(join(tmpdir(), "am-import-"));
    sdk = createInprocSdk({ restPort: 0, sqlitePath: join(dir, "state.sqlite"), authorize: bearerAuthorizer(SECRET) });
    await sdk.listening();
    setVectorStore(new SqliteVectorStore(sdk.store));
    initAccessTracker(sdk.store);
    getSearchIndex().clear();
    registerExportImportFunction(sdk, sdk.store);
    registerRestRoutes(sdk);
    sdk.setReady();
    base = `http://127.0.0.1:${sdk.ports().rest}/agentmemory`;
  });

  afterEach(async () => {
    stopAccessTracker();
    setVectorStore(null);
    getSearchIndex().clear();
    await sdk.shutdown();
    rmSync(dir, { recursive: true, force: true });
  });

  const auth = { authorization: `Bearer ${SECRET}` };
  // Its own connection: the server destroys the one an oversized body arrives on.
  const post = (path: string, body: string) =>
    fetch(`${base}${path}`, { method: "POST", headers: { ...auth, "content-type": "application/json", connection: "close" }, body });
  const fileBody = (extra: Record<string, unknown> = {}, strategy?: string) =>
    JSON.stringify({ exportData: fileOf({ memories: [memory("mem_1")], ...extra }), ...(strategy ? { strategy } : {}) });

  it("returns retryable conflicts and keeps the first chunk searchable during import", async () => {
    const kv = new StateKV(sdk.store);
    registerAutoForgetFunction(sdk, kv);
    registerDiagnosticsFunction(sdk, kv);
    const gate = Promise.withResolvers<void>();
    const held = withMemoryLock("mem_100", () => gate.promise);
    const records = Array.from({ length: 101 }, (_, i) => memory("mem_" + i));
    const pending = post("/import", fileBody({ memories: records, accessLogs: [{ memoryId: "mem_0", lastAt: T0 }] }));
    try {
      await vi.waitFor(() => expect(getSearchIndex().has("mem_0")).toBe(true));
      expect(sdk.store.get(KV.accessLog, "mem_0")).toMatchObject({ lastAt: T0 });
      for (const route of ["/auto-forget", "/diagnostics/heal", "/import"]) {
        const response = await post(route, "{}");
        expect(response.status).toBe(409);
        expect(await response.json()).toMatchObject({ busy: true });
      }
    } finally {
      gate.resolve();
      await held;
      expect((await pending).status).toBe(200);
    }
  });

  it("answers 500 with committed counts after a failed second chunk", async () => {
    sdk.store.db.exec(`CREATE TRIGGER reject_later BEFORE INSERT ON kv WHEN NEW.key = 'mem_100'
      BEGIN SELECT RAISE(ABORT, 'out of space'); END`);
    const records = Array.from({ length: 101 }, (_, i) => memory("mem_" + i));
    const response = await post("/import", fileBody({ memories: records }));
    expect(response.status).toBe(500);
    expect(await response.json()).toMatchObject({ partial: true, success: false, memories: 100 });
  });

  it("accepts an import body above the 16 MiB default, and refuses the same body on another route", async () => {
    const body = fileBody({ sessions: "x".repeat(17 * MIB) });
    expect(Buffer.byteLength(body)).toBeGreaterThan(16 * MIB);

    const res = await post("/import", body);
    expect(res.status).toBe(200);
    expect(await res.json()).toMatchObject({ success: true, memories: 1 });
    expect(sdk.store.has(KV.memories, "mem_1")).toBe(true);

    // The server destroys the socket of an oversized body, so the 413 may reach
    // the client as a reset; either way the body was refused and not handled.
    const other = await post("/smart-search", body).then((r) => r.status, () => "reset");
    expect(["reset", 413]).toContain(other);
  });

  it("limits an import body to 64 MiB, and answers 413 to a larger Content-Length without reading it", async () => {
    expect(IMPORT_MAX_BODY_BYTES).toBe(64 * MIB);

    const res = await send(sdk.ports().rest, {
      method: "POST",
      path: "/agentmemory/import",
      headers: { ...auth, "content-type": "application/json", "content-length": String(64 * MIB + 1) },
      chunks: ["{"],
      complete: false,
    });

    expect(res.status).toBe(413);
    expect(sdk.store.list(KV.memories)).toEqual([]);
  });

  it("does not parse an import body whose Content-Type only mentions application/json", async () => {
    const res = await fetch(`${base}/import`, {
      method: "POST",
      headers: { ...auth, "content-type": "text/plain; x=application/json" },
      body: fileBody(),
    });

    expect(res.status).toBe(400);
    expect(((await res.json()) as { error: string }).error).toMatch(/request body must be a JSON object/);
    expect(sdk.store.list(KV.memories)).toEqual([]);

    const json = await fetch(`${base}/import`, {
      method: "POST",
      headers: { ...auth, "content-type": "application/json; charset=utf-8" },
      body: fileBody(),
    });
    expect(json.status).toBe(200);
    expect(sdk.store.has(KV.memories, "mem_1")).toBe(true);
  });

  describe("a request from a web page", () => {
    let runs: Record<string, number>;
    const guarded = [
      ["POST", "import", "mem::import"],
      ["GET", "export", "mem::export"],
      ["POST", "auto-forget", "mem::auto-forget"],
    ] as const;

    beforeEach(() => {
      runs = {};
      for (const [, , functionId] of guarded) {
        sdk.registerFunction(functionId, async () => {
          runs[functionId] = (runs[functionId] ?? 0) + 1;
          return { success: true };
        });
      }
    });

    const call = (method: string, path: string, headers: Record<string, string>) =>
      send(sdk.ports().rest, { method, path: `/agentmemory/${path}`, headers, chunks: method === "POST" ? ["{}"] : [] });

    it.each(guarded)("is refused with 403 on %s %s, with the bearer or without it, and nothing runs", async (method, path, functionId) => {
      const headers = { origin: "http://evil.example", "content-type": "text/plain; x=application/json" };

      for (const extra of [auth, {}]) {
        const res = await call(method, path, { ...headers, ...extra });
        expect(res.status).toBe(403);
        expect(JSON.parse(res.text)).toEqual({ error: "forbidden" });
      }
      expect(runs[functionId]).toBeUndefined();
    });

    it.each(guarded)("is refused with 403 on %s %s when the Host is not the loopback", async (method, path, functionId) => {
      const res = await call(method, path, { ...auth, host: "evil.example:3111", "content-type": "application/json" });

      expect(res.status).toBe(403);
      expect(runs[functionId]).toBeUndefined();
    });

    it("is served when the request comes from localhost, 127.0.0.1 or [::1]", async () => {
      const port = sdk.ports().rest;
      for (const host of [`localhost:${port}`, `127.0.0.1:${port}`, `[::1]:${port}`]) {
        expect((await call("GET", "export", { ...auth, host })).status, host).toBe(200);
      }
      expect(runs["mem::export"]).toBe(3);
    });
  });

  it("refuses an unauthorized import before its body is read", async () => {
    const status = await new Promise<number>((resolve) => {
      const req = request(
        {
          host: "127.0.0.1",
          port: sdk.ports().rest,
          method: "POST",
          path: "/agentmemory/import",
          headers: { "content-type": "application/json", "content-length": String(200 * MIB) },
        },
        (res) => {
          resolve(res.statusCode ?? 0);
          res.resume();
          req.destroy();
        },
      );
      req.on("error", () => {});
      req.write("{");
    });

    expect(status).toBe(401);
    expect(sdk.store.list(KV.memories)).toEqual([]);
  });

  it("refuses an unauthorized export", async () => {
    expect((await fetch(`${base}/export`)).status).toBe(401);
    expect((await fetch(`${base}/export`, { headers: { authorization: "Bearer nope" } })).status).toBe(401);
  });

  it("serves the export of the store, and an import of that file with skip writes nothing", async () => {
    await post("/import", fileBody());

    const res = await fetch(`${base}/export`, { headers: auth });
    expect(res.status).toBe(200);
    const file = (await res.json()) as ExportFile;
    expect(file.memories.map((m) => m.id)).toEqual(["mem_1"]);

    const again = await post("/import", JSON.stringify({ exportData: file, strategy: "skip" }));
    expect(await again.json()).toEqual({ success: true, strategy: "skip", memories: 0, lessons: 0, accessLogs: 0, skipped: 1 });
  });

  it("answers 400 to replace, to an unknown strategy and to a body that is not an export file", async () => {
    for (const [body, error] of [
      [fileBody({}, "replace"), /replace is not supported/],
      [fileBody({}, "wipe"), /strategy must be one of/],
      [JSON.stringify({ exportData: { version: "9.9.9", memories: [] } }), /Unsupported export version/],
      [JSON.stringify({ memories: [] }), /exportData with string version/],
      ["not json", /request body must be a JSON object/],
    ] as const) {
      const res = await post("/import", body);
      expect(res.status).toBe(400);
      expect(((await res.json()) as { error: string }).error).toMatch(error);
    }
    expect(sdk.store.list(KV.memories)).toEqual([]);
  });

  it("passes only exportData and strategy to the import", async () => {
    const spy = vi.fn(async () => ({ success: true }));
    sdk.registerFunction("mem::import", spy);

    await post("/import", JSON.stringify({ exportData: { version: VERSION, memories: [] }, strategy: "skip", extra: "x", dir: "/tmp" }));

    expect(spy).toHaveBeenCalledWith({ exportData: { version: VERSION, memories: [] }, strategy: "skip" });
  });
});
