import { testKV } from "./helpers/stores.js";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { SqliteState } from "../src/runtime/state.js";
import { mockSdk, settle } from "./helpers/mocks.js";

// Three concept axes: data, release, and a small constant so no vector is zero.
function fakeEmbed(text: string): Float32Array {
  const t = text.toLowerCase();
  return new Float32Array([
    /transaction|sql|schema|database/.test(t) ? 1 : 0,
    /deploy|release|rollout/.test(t) ? 1 : 0,
    0.01,
  ]);
}

function fakeProvider() {
  return {
    name: "fake",
    dimensions: 3,
    batches: 0,
    embed: async (t: string) => fakeEmbed(t),
    async embedBatch(ts: string[]) {
      this.batches++;
      return ts.map(fakeEmbed);
    },
  };
}

type Recall = { success: boolean; lessons: Array<{ id: string; content: string }> };

async function boot(kv: ReturnType<typeof testKV>, provider: ReturnType<typeof fakeProvider>) {
  vi.resetModules();
  const search = await import("../src/functions/search.js");
  search.setEmbeddingProvider(provider as never);
  const lessons = await import("../src/functions/lessons.js");
  const sdk = mockSdk();
  lessons.registerLessonsFunctions(sdk as never, kv);
  const recallRaw = (data: Parameters<typeof lessons.recallLessons>[1]) => lessons.recallLessons(kv, data);
  const recall = async (query: string) => {
    const r = (await recallRaw({ query })) as Recall;
    await lessons.lessonVectorFillDone();
    return r;
  };
  return { sdk, recall, recallRaw };
}

describe("lesson recall vector leg (AGENTMEMORY_LESSON_VECTORS)", () => {
  beforeEach(() => {
    delete process.env["AGENTMEMORY_LESSON_VECTORS"];
  });
  afterEach(() => {
    delete process.env["AGENTMEMORY_LESSON_VECTORS"];
  });

  const DATA = "always wrap schema changes in a transaction";
  const RELEASE = "tag the release before the rollout starts";

  it("off: a query with no shared term finds nothing, and nothing is embedded", async () => {
    const kv = testKV();
    const p = fakeProvider();
    const { sdk, recall } = await boot(kv, p);
    await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
    await recall("sql");
    const r = await recall("sql");
    expect(r.lessons).toHaveLength(0);
    expect(p.batches).toBe(0);
    expect(await kv.list("mem:lesson-vectors")).toHaveLength(0);
  });

  it("on: finds a lesson by meaning, ranks it first, and persists its vector", async () => {
    process.env["AGENTMEMORY_LESSON_VECTORS"] = "on";
    const kv = testKV();
    const p = fakeProvider();
    const { sdk, recall } = await boot(kv, p);
    await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
    await sdk.trigger("mem::lesson-save", { content: RELEASE, confidence: 0.8 });
    await recall("sql"); // starts the fill
    const r = await recall("sql");
    expect(r.lessons[0].content).toBe(DATA);
    expect(await kv.list("mem:lesson-vectors")).toHaveLength(2);
  });

  it("on: a query vector of the wrong length falls back to BM25 only", async () => {
    process.env["AGENTMEMORY_LESSON_VECTORS"] = "on";
    const kv = testKV();
    const p = { ...fakeProvider(), embed: async () => new Float32Array([1, 0]) };
    const { sdk, recall } = await boot(kv, p as ReturnType<typeof fakeProvider>);
    await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
    await recall("sql");
    const r = await recall("sql");
    expect(r.lessons).toHaveLength(0);
  });

  it("on: a deleted lesson loses its stored vector immediately; a restart re-embeds nothing", async () => {
    process.env["AGENTMEMORY_LESSON_VECTORS"] = "on";
    const kv = testKV();
    const p = fakeProvider();
    const { sdk, recall } = await boot(kv, p);
    await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
    const saved = (await sdk.trigger("mem::lesson-save", { content: RELEASE, confidence: 0.8 })) as {
      lesson: { id: string };
    };
    await recall("sql");
    await sdk.trigger("mem::lesson-delete", { lessonId: saved.lesson.id });
    const storedImmediately = (await kv.list<{ id: string }>("mem:lesson-vectors")).map((r) => r.id);
    expect(storedImmediately).not.toContain(saved.lesson.id);
    expect(storedImmediately).toHaveLength(1);

    const p2 = fakeProvider();
    const again = await boot(kv, p2);
    await again.recall("sql");
    const r = await again.recall("sql");
    expect(p2.batches).toBe(0);
    expect(r.lessons[0].content).toBe(DATA);
  });
});

type GatedLesson = { id: string; content: string; score: number; similarity?: number; lexical?: boolean };
type GatedRecall = { success: boolean; degraded?: boolean; lessons: GatedLesson[] };

describe("similarity gate (minSimilarity on recallLessons)", () => {
  const DATA = "always wrap schema changes in a transaction";
  const RELEASE = "tag the release before the rollout starts";
  const gate = { minSimilarity: 0.5 };

  beforeEach(() => {
    process.env["AGENTMEMORY_LESSON_VECTORS"] = "on";
    delete process.env["AGENTMEMORY_LESSON_LEXICAL_CAP"];
  });
  afterEach(() => {
    delete process.env["AGENTMEMORY_LESSON_VECTORS"];
    delete process.env["AGENTMEMORY_LESSON_LEXICAL_CAP"];
  });

  async function gated(recallRaw: Awaited<ReturnType<typeof boot>>["recallRaw"], query: string, extra: object = {}) {
    return (await recallRaw({ query, ...gate, ...extra })) as GatedRecall;
  }

  async function filled(kv: ReturnType<typeof testKV>, ...contents: Array<[string, number]>) {
    const booted = await boot(kv, fakeProvider());
    for (const [content, confidence] of contents) {
      await booted.sdk.trigger("mem::lesson-save", { content, confidence });
    }
    await booted.recall("anything"); // waits out the fills the saves started
    await booted.recall("anything");
    return booted;
  }

  it("confidence does not gate: a 0.05 lesson returns for a query it matches by meaning", async () => {
    const kv = testKV();
    const { recallRaw } = await filled(kv, [DATA, 0.05]);
    const r = await gated(recallRaw, "sql");
    expect(r.lessons.map((l) => l.content)).toEqual([DATA]);
    expect(r.lessons[0].similarity).toBeGreaterThan(0.9);
  });

  it("a high-confidence lesson with a low cosine and no lexical match stays out", async () => {
    const kv = testKV();
    const { recallRaw } = await filled(kv, [DATA, 0.05], [RELEASE, 0.95]);
    const r = await gated(recallRaw, "sql");
    expect(r.lessons.map((l) => l.content)).toEqual([DATA]);
  });

  it("ranks by relevance, not confidence", async () => {
    const kv = testKV();
    const strong = "schema transaction schema transaction sql";
    const weak = "database note shares nothing else with the query, a long unrelated sentence";
    const { recallRaw } = await filled(kv, [weak, 0.95], [strong, 0.1]);
    const r = await gated(recallRaw, "schema transaction");
    expect(r.lessons.map((l) => l.content)).toEqual([strong, weak]);
    expect(r.lessons[0].score).toBe(1);
  });

  it("applies the gate before the limit, so unqualified lessons take no slots", async () => {
    const kv = testKV();
    const noise: Array<[string, number]> = Array.from({ length: 12 }, (_, i) => [`deploy step ${i} shares the word zebra`, 0.95]);
    const { recallRaw } = await filled(kv, ...noise, [`${DATA} zebra`, 0.05]);
    process.env["AGENTMEMORY_LESSON_LEXICAL_CAP"] = "0";
    const r = await gated(recallRaw, "sql zebra", { limit: 3 });
    expect(r.lessons.map((l) => l.content)).toEqual([`${DATA} zebra`]);
  });

  it("a literal string passes by the lexical rule with a low cosine, and is flagged", async () => {
    const kv = testKV();
    const { recallRaw } = await filled(kv, [DATA, 0.8], [RELEASE, 0.8]);
    const r = await gated(recallRaw, "tag");
    expect(r.lessons.map((l) => l.content)).toEqual([RELEASE]);
    expect(r.lessons[0].lexical).toBe(true);
    expect(r.lessons[0].similarity).toBeLessThan(0.5);
  });

  it("the lexical rule does not fire when more lessons cover the query than the cap", async () => {
    const kv = testKV();
    const data = `${DATA} note`;
    const release = `${RELEASE} note`;
    const { recallRaw } = await filled(kv, [data, 0.8], [release, 0.8]);
    process.env["AGENTMEMORY_LESSON_LEXICAL_CAP"] = "1";
    expect((await gated(recallRaw, "note")).lessons).toEqual([]);
    expect((await gated(recallRaw, "tag")).lessons.map((l) => l.content)).toEqual([release]);
  });

  it("the default cap keeps a word on most lessons out and a product name on many lessons in", async () => {
    const kv = testKV();
    const named: Array<[string, number]> = Array.from({ length: 30 }, (_, i) => [`schema note ${i} about the zebra`, 0.8]);
    const rest: Array<[string, number]> = Array.from({ length: 30 }, (_, i) => [`schema note ${i + 30} about the yak`, 0.8]);
    const { recallRaw } = await filled(kv, ...named, ...rest);
    expect((await gated(recallRaw, "zebra")).lessons.length).toBe(10);
    expect((await gated(recallRaw, "note")).lessons).toEqual([]);
  });

  it("cold start: the first search after a restart scores against the stored vectors", async () => {
    const kv = testKV();
    await filled(kv, [DATA, 0.05], [RELEASE, 0.8]);
    const p2 = fakeProvider();
    const again = await boot(kv, p2);
    const r = await gated(again.recallRaw, "sql");
    expect(r.lessons.map((l) => l.content)).toEqual([DATA]);
    expect(r.lessons[0].similarity).toBeGreaterThan(0.9);
    expect(p2.batches).toBe(0);
  });

  it("a same-text restore during cold start cannot leave a vector only in memory", async () => {
    const kv = testKV();
    await filled(kv, [DATA, 0.8]);
    const [record] = await kv.list<import("../src/types.js").Lesson>("mem:lessons");
    const provider = fakeProvider();
    const again = await boot(kv, provider);
    const lessons = await import("../src/functions/lessons.js");
    const list = kv.store.list.bind(kv.store);
    let restored = false;
    vi.spyOn(kv.store, "list").mockImplementation((scope) => {
      const rows = list(scope);
      if (scope === "mem:lesson-vectors" && !restored) {
        queueMicrotask(() => {
          lessons.writeLesson(kv.store, record);
          restored = true;
        });
      }
      return rows;
    });
    await gated(again.recallRaw, "sql");
    await lessons.lessonVectorFillDone();
    expect(restored).toBe(true);
    expect(list("mem:lesson-vectors")).toHaveLength(1);
    expect(provider.batches).toBe(1);
  });

  it("a save schedules the fill without waiting for a recall", async () => {
    const kv = testKV();
    const p = fakeProvider();
    const { sdk, recallRaw } = await boot(kv, p);
    const lessons = await import("../src/functions/lessons.js");
    await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
    await lessons.lessonVectorFillDone();
    expect(p.batches).toBe(1);
    expect(await kv.list("mem:lesson-vectors")).toHaveLength(1);
  });

  it("a lesson with no vector yet qualifies on a BM25 hit alone", async () => {
    const kv = testKV();
    let release!: () => void;
    const held = new Promise<void>((r) => (release = r));
    const slow = {
      ...fakeProvider(),
      embedBatch: async (ts: string[]) => {
        await held;
        return ts.map(fakeEmbed);
      },
    };
    const { sdk, recallRaw } = await boot(kv, slow as ReturnType<typeof fakeProvider>);
    process.env["AGENTMEMORY_LESSON_LEXICAL_CAP"] = "0";
    await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.1 });
    const r = await gated(recallRaw, "wrap");
    expect(r.lessons.map((l) => l.content)).toEqual([DATA]);
    expect(r.lessons[0].similarity).toBeUndefined();
    expect((await gated(recallRaw, "sql")).lessons).toEqual([]);
    release();
    const lessons = await import("../src/functions/lessons.js");
    await lessons.lessonVectorFillDone();
  });

  describe("vector leg down", () => {
    async function downAfterFill(embed: () => Promise<Float32Array>) {
      const kv = testKV();
      const contents: Array<[string, number]> = Array.from({ length: 5 }, (_, i) => [`schema change ${i} and more words`, 0.9]);
      await filled(kv, ...contents);
      const p = { ...fakeProvider(), embed };
      const booted = await boot(kv, p as ReturnType<typeof fakeProvider>);
      return { ...booted, kv };
    }
    const down = async (): Promise<Float32Array> => {
      throw new Error("embedder down");
    };

    it("an embed failure shows the BM25 top 3, warns, and flags the response", async () => {
      const { recallRaw } = await downAfterFill(down);
      const { logger } = await import("../src/logger.js");
      vi.mocked(logger.warn).mockClear();
      const r = await gated(recallRaw, "schema");
      expect(r.degraded).toBe(true);
      expect(r.lessons).toHaveLength(3);
      expect(r.lessons[0].similarity).toBeUndefined();
      expect(logger.warn).toHaveBeenCalled();
    });

    it("a query vector of the wrong length is an outage too", async () => {
      const { recallRaw } = await downAfterFill(async () => new Float32Array([1, 0]));
      const r = await gated(recallRaw, "schema");
      expect(r.degraded).toBe(true);
      expect(r.lessons).toHaveLength(3);
    });

    it("an ungated recall does not degrade, it falls back to BM25 as before", async () => {
      const { recall, recallRaw } = await downAfterFill(down);
      await recall("schema");
      const r = (await recallRaw({ query: "schema" })) as GatedRecall;
      expect(r.degraded).toBeUndefined();
      expect(r.lessons).toHaveLength(5);
    });
  });

  describe("vectors not there to measure with", () => {
    afterEach(() => vi.useRealTimers());
    // Past the wait a failed fill imposes before the next attempt.
    const pastRetryWait = () => {
      vi.useFakeTimers({ toFake: ["Date"] });
      vi.setSystemTime(Date.now() + 31_000);
    };
    const many = (n: number): Array<[string, number]> =>
      Array.from({ length: n }, (_, i): [string, number] => [`schema change ${i} and more words`, 0.9]);

    function failingFill() {
      return {
        ...fakeProvider(),
        embedBatch: async () => {
          throw new Error("batch endpoint down");
        },
      } as unknown as ReturnType<typeof fakeProvider>;
    }

    it("a fill that never succeeds is an outage, even with the query embed working", async () => {
      const kv = testKV();
      const { sdk, recallRaw } = await boot(kv, failingFill());
      for (const [content, confidence] of many(6)) await sdk.trigger("mem::lesson-save", { content, confidence });
      const lessons = await import("../src/functions/lessons.js");
      await lessons.lessonVectorFillDone();
      const r = await gated(recallRaw, "schema");
      expect(r.degraded).toBe(true);
      expect(r.lessons).toHaveLength(3);
    });

    it("one failed fill degrades a single unmeasured lesson; a clean pass clears it", async () => {
      const kv = testKV();
      let failing = true;
      const p = fakeProvider();
      const flaky = {
        ...p,
        embedBatch: async (ts: string[]) => {
          if (failing) throw new Error("batch endpoint down");
          return ts.map(fakeEmbed);
        },
      };
      const { sdk, recallRaw } = await boot(kv, flaky as ReturnType<typeof fakeProvider>);
      const lessons = await import("../src/functions/lessons.js");
      await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
      await lessons.lessonVectorFillDone();
      expect((await gated(recallRaw, "wrap")).degraded).toBe(true);

      failing = false;
      await lessons.lessonVectorFillDone();
      pastRetryWait();
      await gated(recallRaw, "wrap"); // starts the retry
      await lessons.lessonVectorFillDone();
      const r = await gated(recallRaw, "sql");
      expect(r.degraded).toBeUndefined();
      expect(r.lessons[0].similarity).toBeGreaterThan(0.9);
    });

    it("a backlog past the tolerance is an outage while it lasts, as during a re-embed", async () => {
      const kv = testKV();
      const p = fakeProvider();
      let release: () => void = () => {};
      let holding = false;
      const held = {
        ...p,
        embedBatch: async (ts: string[]) => {
          if (holding) await new Promise<void>((r) => (release = r));
          return ts.map(fakeEmbed);
        },
      };
      const { sdk, recallRaw } = await boot(kv, held as ReturnType<typeof fakeProvider>);
      const lessons = await import("../src/functions/lessons.js");
      for (const [content, confidence] of many(11)) {
        await sdk.trigger("mem::lesson-save", { content, confidence });
        await lessons.lessonVectorFillDone();
      }
      await gated(recallRaw, "schema");
      await lessons.lessonVectorFillDone();
      expect((await gated(recallRaw, "schema")).degraded).toBeUndefined();

      holding = true;
      lessons.invalidateLessonVectors(kv);
      await settle();
      const during = await gated(recallRaw, "schema");
      expect(during.degraded).toBe(true);
      expect(during.lessons).toHaveLength(3);

      holding = false;
      release();
      await lessons.lessonVectorFillDone();
      expect((await gated(recallRaw, "schema")).degraded).toBeUndefined();
    });

    it("a fill that gets fewer vectors than it asked for warns and tries again", async () => {
      const kv = testKV();
      const p = fakeProvider();
      let short = true;
      const flaky = {
        ...p,
        embedBatch: async (ts: string[]) => (short ? [] : ts.map(fakeEmbed)),
      };
      const { sdk, recallRaw } = await boot(kv, flaky as unknown as ReturnType<typeof fakeProvider>);
      const lessons = await import("../src/functions/lessons.js");
      const { logger } = await import("../src/logger.js");
      vi.mocked(logger.warn).mockClear();
      await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
      await lessons.lessonVectorFillDone();
      expect(logger.warn).toHaveBeenCalled();
      expect((await gated(recallRaw, "wrap")).degraded).toBe(true);

      short = false;
      await lessons.lessonVectorFillDone();
      pastRetryWait();
      await gated(recallRaw, "wrap"); // starts the retry
      await lessons.lessonVectorFillDone();
      expect(await kv.list("mem:lesson-vectors")).toHaveLength(1);
    });

    describe("after a failed fill", () => {
      async function failedOnce() {
        vi.useFakeTimers({ toFake: ["Date"] });
        const kv = testKV();
        let attempts = 0;
        const flaky = {
          ...fakeProvider(),
          embedBatch: async (ts: string[]) => {
            attempts++;
            if (attempts === 1) throw new Error("batch endpoint down");
            return ts.map(fakeEmbed);
          },
        };
        const { sdk, recallRaw } = await boot(kv, flaky as unknown as ReturnType<typeof fakeProvider>);
        const lessons = await import("../src/functions/lessons.js");
        await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
        await lessons.lessonVectorFillDone();
        return { kv, lessons, recallRaw, attempts: () => attempts };
      }

      it("recalls within 30 seconds do not try again, and the first one after that does", async () => {
        const { lessons, recallRaw, attempts } = await failedOnce();
        expect(attempts()).toBe(1);

        for (let i = 0; i < 3; i++) {
          await gated(recallRaw, "wrap");
          await lessons.lessonVectorFillDone();
        }
        expect(attempts()).toBe(1);

        vi.setSystemTime(Date.now() + 29_000);
        await gated(recallRaw, "wrap");
        await lessons.lessonVectorFillDone();
        expect(attempts()).toBe(1);

        vi.setSystemTime(Date.now() + 2_000);
        await gated(recallRaw, "wrap");
        await lessons.lessonVectorFillDone();
        expect(attempts()).toBe(2);
        expect((await gated(recallRaw, "sql")).degraded).toBeUndefined();
      });

      it("a new embedding revision does not wait for the 30 seconds", async () => {
        const { kv, lessons, attempts } = await failedOnce();
        lessons.invalidateLessonVectors(kv);
        await lessons.lessonVectorFillDone();
        await settle();
        await lessons.lessonVectorFillDone();
        expect(attempts()).toBe(2);
      });
    });
  });

  it("the ungated path adds no similarity field", async () => {
    const kv = testKV();
    const { recallRaw } = await filled(kv, [DATA, 0.9]);
    const r = (await recallRaw({ query: "sql" })) as GatedRecall;
    expect(r.lessons).toHaveLength(1);
    expect(r.lessons[0].similarity).toBeUndefined();
  });

  describe("embedding revision change", () => {
    it("a revision seen while a fill is checking its batch cannot keep that batch", async () => {
      const kv = testKV();
      const p = fakeProvider();
      const { recallRaw } = await boot(kv, p);
      const lessons = await import("../src/functions/lessons.js");
      const realGet = kv.get.bind(kv);
      let flip = true;
      (kv as { get: unknown }).get = async (scope: string, key: string) => {
        if (scope === "mem:lessons" && flip) {
          flip = false;
          lessons.invalidateLessonVectors(kv);
        }
        return realGet(scope, key);
      };
      const before = p.batches;
      await kv.set("mem:lessons", "lsn_seed", {
        id: "lsn_seed",
        tags: [],
        content: DATA,
        context: "",
        confidence: 0.8,
        createdAt: "2026-10-01T00:00:00Z",
      });
      await gated(recallRaw, "anything");
      await lessons.lessonVectorFillDone();
      await settle();
      await lessons.lessonVectorFillDone();
      expect(p.batches).toBe(before + 2);
    });

    function heldProvider() {
      const p = fakeProvider();
      const gates: Array<() => void> = [];
      let holding = false;
      return Object.assign(p, {
        hold() {
          holding = true;
        },
        release() {
          holding = false;
          for (const open of gates.splice(0)) open();
        },
        async embedBatch(ts: string[]) {
          p.batches++;
          if (holding) await new Promise<void>((r) => gates.push(r));
          return ts.map(fakeEmbed);
        },
      });
    }

    it("re-embeds every lesson, and no old vector is scored meanwhile", async () => {
      const kv = testKV();
      const p = heldProvider();
      const { sdk, recallRaw } = await boot(kv, p);
      const lessons = await import("../src/functions/lessons.js");
      await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
      await lessons.lessonVectorFillDone();
      expect((await gated(recallRaw, "sql")).lessons[0].similarity).toBeGreaterThan(0.9);
      const before = p.batches;

      p.hold();
      lessons.invalidateLessonVectors(kv);
      await settle();
      expect((await gated(recallRaw, "sql")).lessons).toEqual([]);
      const pending = (await gated(recallRaw, "wrap")).lessons[0];
      expect(pending.content).toBe(DATA);
      expect(pending.similarity).toBeUndefined();

      p.release();
      await lessons.lessonVectorFillDone();
      expect(p.batches).toBe(before + 1);
      expect((await gated(recallRaw, "sql")).lessons[0].similarity).toBeGreaterThan(0.9);
    });

    it("drops what a fill already running embedded, and fills again", async () => {
      const kv = testKV();
      const p = heldProvider();
      const { sdk, recallRaw } = await boot(kv, p);
      const lessons = await import("../src/functions/lessons.js");
      p.hold();
      await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
      await settle();
      expect(p.batches).toBe(1);

      lessons.invalidateLessonVectors(kv);
      p.release();
      await settle();
      await lessons.lessonVectorFillDone();
      expect(p.batches).toBe(2);
      expect(await kv.list("mem:lesson-vectors")).toHaveLength(1);
    });

    it("a restart treats a row marked stale as no vector, and re-embeds it", async () => {
      const kv = testKV();
      await filled(kv, [DATA, 0.8]);
      const rows = await kv.list<{ id: string; hash: string }>("mem:lesson-vectors");
      await kv.set("mem:lesson-vectors", rows[0].id, { ...rows[0], hash: "" });

      const p2 = fakeProvider();
      const again = await boot(kv, p2);
      const lessons = await import("../src/functions/lessons.js");
      const first = (await gated(again.recallRaw, "wrap")).lessons[0];
      expect(first.similarity).toBeUndefined();
      await lessons.lessonVectorFillDone();
      expect(p2.batches).toBe(1);
      expect((await kv.list<{ hash: string }>("mem:lesson-vectors"))[0].hash).not.toBe("");
      expect((await gated(again.recallRaw, "sql")).lessons[0].similarity).toBeGreaterThan(0.9);
    });
  });

  it("ungated recall still multiplies confidence and skips low confidence", async () => {
    const kv = testKV();
    const { recallRaw } = await filled(kv, [DATA, 0.05], [`${DATA} too`, 0.9]);
    const r = (await recallRaw({ query: "schema" })) as GatedRecall;
    expect(r.lessons.map((l) => l.content)).toEqual([`${DATA} too`]);
    expect(r.lessons[0].score).toBeLessThan(0.91);
    expect(r.degraded).toBeUndefined();
  });
});

describe("saving an existing lesson again", () => {
  const DATA = "always wrap schema changes in a transaction";

  beforeEach(() => {
    process.env["AGENTMEMORY_LESSON_VECTORS"] = "on";
  });
  afterEach(() => {
    delete process.env["AGENTMEMORY_LESSON_VECTORS"];
  });

  async function savedAndFilled() {
    const kv = testKV();
    const p = fakeProvider();
    const { sdk, recall } = await boot(kv, p);
    const lessons = await import("../src/functions/lessons.js");
    await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
    await lessons.lessonVectorFillDone();
    await recall("schema");
    const lessonReads = vi.spyOn(kv, "list");
    return { kv, p, sdk, recall, lessonReads };
  }

  it("with unchanged text starts no vector fill: no listing of the lessons, nothing embedded", async () => {
    const { p, sdk, recall, lessonReads } = await savedAndFilled();
    expect(p.batches).toBe(1);
    lessonReads.mockClear();

    const again = (await sdk.trigger("mem::lesson-save", { content: DATA })) as { action: string };
    await recall("schema");

    expect(again.action).toBe("strengthened");
    expect(lessonReads).not.toHaveBeenCalled();
    expect(p.batches).toBe(1);
  });

  it("with a context the lesson did not have re-embeds it", async () => {
    const { p, sdk, recall } = await savedAndFilled();

    await sdk.trigger("mem::lesson-save", { content: DATA, context: "when a migration touches two tables" });
    await recall("schema");

    expect(p.batches).toBe(2);
  });

  it("with whitespace-only context starts no vector fill", async () => {
    const { p, sdk, recall, lessonReads } = await savedAndFilled();
    lessonReads.mockClear();

    await sdk.trigger("mem::lesson-save", { content: DATA, context: "   " });
    await recall("schema");

    expect(lessonReads).not.toHaveBeenCalled();
    expect(p.batches).toBe(1);
  });

  it("batches orphaned lesson vector deletes into a single deleteMany call", async () => {
    const kv = testKV();
    const p = fakeProvider();
    const orphanVec = Buffer.from(new Float32Array([1, 0, 0]).buffer).toString("base64");
    await kv.set("mem:lesson-vectors", "lsn_orphan_a", { id: "lsn_orphan_a", hash: "h1", vec: orphanVec });
    await kv.set("mem:lesson-vectors", "lsn_orphan_b", { id: "lsn_orphan_b", hash: "h2", vec: orphanVec });
    const { recall } = await boot(kv, p);
    const lessons = await import("../src/functions/lessons.js");

    const delSpy = vi.spyOn(kv, "delete");
    const delManySpy = vi.spyOn(kv, "deleteMany");
    await recall("lesson");
    await lessons.lessonVectorFillDone();

    expect(delSpy).not.toHaveBeenCalled();
    expect(delManySpy).toHaveBeenCalledTimes(1);
    expect(delManySpy.mock.calls[0][0].map((e) => e.key).sort()).toEqual(["lsn_orphan_a", "lsn_orphan_b"]);
  });

  it("a delete racing fillLessonVectors cannot leave a resurrected vector in KV or memory", async () => {
    const kv = testKV();
    const embedHeld = Promise.withResolvers<void>();
    const embedStarted = Promise.withResolvers<void>();
    const p = {
      ...fakeProvider(),
      async embedBatch(ts: string[]) {
        embedStarted.resolve();
        await embedHeld.promise;
        return ts.map(fakeEmbed);
      },
    };
    const { sdk, recallRaw } = await boot(kv, p as ReturnType<typeof fakeProvider>);
    const lessons = await import("../src/functions/lessons.js");

    const saved = (await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 })) as {
      lesson: { id: string };
    };
    await embedStarted.promise;

    // Pause the fill inside its commit re-check while delete tries to remove the lesson:
    // the per-lesson lock must serialize them so no vector survives for the deleted lesson.
    const realGet = kv.get.bind(kv);
    const atCommit = Promise.withResolvers<void>();
    const releaseGet = Promise.withResolvers<void>();
    (kv as { get: unknown }).get = async (scope: string, key: string) => {
      const val = await realGet(scope, key);
      if (scope === "mem:lessons" && key === saved.lesson.id) {
        atCommit.resolve();
        await releaseGet.promise;
      }
      return val;
    };

    embedHeld.resolve();
    await atCommit.promise;

    const del = sdk.trigger("mem::lesson-delete", { lessonId: saved.lesson.id });
    await settle();
    releaseGet.resolve();
    await del;
    await lessons.lessonVectorFillDone();

    expect(await kv.list("mem:lesson-vectors")).toEqual([]);
    const r = (await recallRaw({ query: "sql", minSimilarity: 0.5 })) as GatedRecall;
    expect(r.lessons).toEqual([]);
  });

  it("keeps a failed vector write out of recall and retries after the backoff", async () => {
    const kv = testKV();
    const p = fakeProvider();
    const { sdk, recall } = await boot(kv, p);
    const lessons = await import("../src/functions/lessons.js");
    const now = Date.now();
    const clock = vi.spyOn(Date, "now").mockReturnValue(now);
    try {
      kv.store.db.exec(`CREATE TRIGGER reject_fill BEFORE INSERT ON kv
        WHEN NEW.scope = 'mem:lesson-vectors' BEGIN SELECT RAISE(ABORT, 'disk full'); END`);
      await sdk.trigger("mem::lesson-save", { content: DATA });
      await lessons.lessonVectorFillDone();
      expect(await kv.list("mem:lesson-vectors")).toEqual([]);
      expect((await recall("sql")).lessons).toEqual([]);
      expect(p.batches).toBe(1);
      kv.store.db.exec("DROP TRIGGER reject_fill");
      clock.mockReturnValue(now + 31_000);
      await recall("sql");
      expect(p.batches).toBe(2);
      expect(await kv.list("mem:lesson-vectors")).toHaveLength(1);
      expect((await recall("sql")).lessons).toHaveLength(1);
    } finally {
      clock.mockRestore();
    }
  });

  it("never serves the previous vector after an import or restart with a failed provider", async () => {
    const kv = testKV();
    const p = fakeProvider();
    const { sdk } = await boot(kv, p);
    const { lesson } = await sdk.trigger("mem::lesson-save", { content: DATA }) as { lesson: { id: string } };
    await (await import("../src/functions/lessons.js")).lessonVectorFillDone();
    const previous = await kv.get("mem:lesson-vectors", lesson.id);
    expect(previous).not.toBeNull();
    const { registerExportImportFunction } = await import("../src/functions/export-import.js");
    const { VERSION } = await import("../src/version.js");
    registerExportImportFunction(sdk as never, kv.store);
    p.embedBatch = async () => { throw new Error("offline"); };
    expect(await sdk.trigger("mem::import", { exportData: {
      version: VERSION, memories: [], lessons: [{ ...lesson, content: "tag a release before rollout" }],
    } })).toMatchObject({ success: true });
    expect(await kv.get("mem:lesson-vectors", lesson.id)).toBeNull();
    const check = async () => {
      const live = await import("../src/functions/lessons.js");
      expect(await live.recallLessons(kv, { query: "sql" })).toMatchObject({ lessons: [] });
      await live.lessonVectorFillDone();
    };
    await check();
    await kv.set("mem:lesson-vectors", lesson.id, previous);
    await boot(kv, p);
    await check();
  });

  it("rolls a tombstone back if deleting its stored vector fails", async () => {
    const kv = testKV();
    const { sdk, recall } = await boot(kv, fakeProvider());
    const { lesson } = await sdk.trigger("mem::lesson-save", { content: DATA }) as { lesson: { id: string } };
    await (await import("../src/functions/lessons.js")).lessonVectorFillDone();
    kv.store.db.exec(`CREATE TRIGGER reject_delete BEFORE DELETE ON kv
      WHEN OLD.scope = 'mem:lesson-vectors' BEGIN SELECT RAISE(ABORT, 'disk full'); END`);
    await expect(sdk.trigger("mem::lesson-delete", { lessonId: lesson.id })).rejects.toThrow("disk full");
    expect(await kv.get("mem:lessons", lesson.id)).toEqual(lesson);
    expect((await recall("sql")).lessons.map(l => l.id)).toEqual([lesson.id]);
  });

  it("drops a stale vector if a lesson's context changed while embedBatch was in flight", async () => {
    const kv = testKV();
    let releaseFirst!: () => void;
    let batchNum = 0;
    const p = {
      ...fakeProvider(),
      async embedBatch(ts: string[]) {
        batchNum++;
        if (batchNum === 1) await new Promise<void>((r) => (releaseFirst = r));
        return ts.map(fakeEmbed);
      },
    };
    const { sdk } = await boot(kv, p as ReturnType<typeof fakeProvider>);
    const lessons = await import("../src/functions/lessons.js");

    await sdk.trigger("mem::lesson-save", { content: DATA, confidence: 0.8 });
    await settle();
    expect(batchNum).toBe(1);

    // Strengthen with a new context while batch 1 (embedding the old text) is still in flight.
    await sdk.trigger("mem::lesson-save", { content: DATA, context: "for deploy rollout safety" });
    releaseFirst();
    await lessons.lessonVectorFillDone();

    expect(batchNum).toBe(2);
    const rows = await kv.list<{ vec: string }>("mem:lesson-vectors");
    expect(rows).toHaveLength(1);
    expect(Buffer.from(rows[0].vec, "base64")).toEqual(Buffer.from(fakeEmbed(DATA + " for deploy rollout safety").buffer));
  });
});

describe("a lesson smart-search returns records access", () => {
  it("a returned lesson gets an access row", async () => {
    const kv = testKV();
    const { sdk, recall } = await boot(kv, fakeProvider());
    const { registerSmartSearchFunction } = await import("../src/functions/smart-search.js");
    registerSmartSearchFunction(sdk as never, kv, async () => []);
    const saved = (await sdk.trigger("mem::lesson-save", { content: "always wrap schema changes in a transaction" })) as {
      lesson: { id: string };
    };
    const state = new SqliteState(":memory:");
    state.set("mem:lessons", saved.lesson.id, saved.lesson);
    const tracker = await import("../src/functions/access-tracker.js");
    tracker.initAccessTracker(state);
    try {
      await recall("schema transaction");
      await sdk.trigger("mem::smart-search", { query: "schema transaction" });
      expect(state.get("mem:access", saved.lesson.id)).toBeNull();
      tracker.flushAccess();
      const a = state.get("mem:access", saved.lesson.id) as { memoryId: string; lastAt: string } | null;
      expect(a?.memoryId).toBe(saved.lesson.id);
      expect(a?.lastAt).toBeTruthy();
    } finally {
      tracker.stopAccessTracker();
      state.close();
    }
  });
});

describe("lessonEmbedText and middle conjunction gate", () => {
  beforeEach(() => {
    process.env["AGENTMEMORY_LESSON_VECTORS"] = "on";
    delete process.env["AGENTMEMORY_LESSON_LEXICAL_CAP"];
    delete process.env["AGENTMEMORY_LESSON_CONJUNCTION_MIN_SIMILARITY"];
  });
  afterEach(() => {
    delete process.env["AGENTMEMORY_LESSON_VECTORS"];
    delete process.env["AGENTMEMORY_LESSON_LEXICAL_CAP"];
    delete process.env["AGENTMEMORY_LESSON_CONJUNCTION_MIN_SIMILARITY"];
  });

  function unitAtCosine(c: number): Float32Array {
    return new Float32Array([c, Math.sqrt(Math.max(0, 1 - c * c))]);
  }

  function cosineProvider(map: (text: string) => Float32Array) {
    return {
      name: "cosine-controlled",
      dimensions: 2,
      batches: 0,
      embedTexts: [] as string[],
      embed: async (t: string) => map(t),
      async embedBatch(ts: string[]) {
        this.batches++;
        this.embedTexts.push(...ts);
        return ts.map(map);
      },
    };
  }

  it("lessonEmbedText includes project and tags when present and keeps plain lessons unchanged", async () => {
    const { lessonEmbedText } = await import("../src/functions/lessons.js");
    const base = {
      id: "lsn_1",
      content: "SVG gradient uses local color stops",
      context: "",
      confidence: 0.8,
      reinforcements: 0,
      tags: [] as string[],
      createdAt: "2026-11-27T00:00:00Z",
      updatedAt: "2026-11-27T00:00:00Z",
    };

    expect(lessonEmbedText(base)).toBe("SVG gradient uses local color stops");
    expect(lessonEmbedText({ ...base, context: "Color Panel notes" })).toBe(
      "SVG gradient uses local color stops\nColor Panel notes",
    );
    expect(
      lessonEmbedText({
        ...base,
        context: "Color Panel notes",
        project: " art-editor ",
        tags: ["color panel", " ", "gradient"],
      }),
    ).toBe("SVG gradient uses local color stops\nColor Panel notes\nproject: art-editor\ntags: color panel, gradient");
  });

  it("embeds tags and project when saving a lesson and re-embeds on restart when tags change", async () => {
    const kv = testKV();
    const p1 = cosineProvider(() => new Float32Array([1, 0]));
    const { sdk } = await boot(kv, p1 as never);
    const lessons1 = await import("../src/functions/lessons.js");
    const saved = (await sdk.trigger("mem::lesson-save", {
      content: "Automate CSV exports from the library",
      context: "catalog-import skill",
      project: "bookstore",
      tags: ["csv", "isbn"],
    })) as { lesson: { id: string } };
    await lessons1.lessonVectorFillDone();
    expect(p1.embedTexts[0]).toContain("project: bookstore");
    expect(p1.embedTexts[0]).toContain("tags: csv, isbn");

    // Simulate an older stored row whose stored vector hash was computed before tags/project existed.
    const stored = (await kv.get<Record<string, unknown>>("mem:lessons", saved.lesson.id))!;
    await kv.set("mem:lessons", saved.lesson.id, { ...stored, tags: ["csv", "isbn", "tsv"] });
    const p2 = cosineProvider(() => new Float32Array([1, 0]));
    const again = await boot(kv, p2 as never);
    const lessons2 = await import("../src/functions/lessons.js");
    await again.recallRaw({ query: "csv isbn", minSimilarity: 0.46 });
    await lessons2.lessonVectorFillDone();
    expect(p2.batches).toBe(1);
    expect(p2.embedTexts[0]).toContain("tags: csv, isbn, tsv");
  });

  it("admits a domain lesson in [0.40, 0.46) with >= 2 rare token/tag matches and rejects noisy 0.45 lessons with < 2", async () => {
    const kv = testKV();
    const p = cosineProvider((text) => {
      if (text.startsWith("download from the gallery")) return new Float32Array([1, 0]);
      if (text.includes("SVG gradient")) return unitAtCosine(0.415);
      if (text.includes("Loom API port")) return unitAtCosine(0.452);
      if (text.includes("below floor")) return unitAtCosine(0.38);
      return unitAtCosine(0.1);
    });
    const { sdk, recallRaw } = await boot(kv, p as never);
    const lessons = await import("../src/functions/lessons.js");

    await sdk.trigger("mem::lesson-save", {
      content: "Preserve the SVG gradient when saving a palette",
      tags: ["color panel", "gradient"],
      confidence: 0.5,
    });
    await lessons.lessonVectorFillDone();
    await sdk.trigger("mem::lesson-save", {
      content: "Loom API port configuration for download harness",
      tags: ["loom", "mcp"],
      confidence: 0.9,
    });
    await lessons.lessonVectorFillDone();
    await sdk.trigger("mem::lesson-save", {
      content: "below floor color panel gradient note",
      tags: ["svg"],
      confidence: 0.9,
    });
    await lessons.lessonVectorFillDone();

    const r = (await recallRaw({
      query: "download from the gallery color panel SVG gradient space",
      minSimilarity: 0.46,
    })) as GatedRecall;

    expect(r.lessons.map((l) => l.content)).toEqual([
      "Preserve the SVG gradient when saving a palette",
    ]);
    expect(r.lessons[0].similarity).toBeCloseTo(0.415, 3);
    expect(r.lessons[0].lexical).toBeUndefined();
  });

  it("rejects cosine 0.45 when overlapping tokens exceed lexicalCap (common words only)", async () => {
    const kv = testKV();
    const p = cosineProvider((text) => {
      if (text === "UI Code patch extra") return new Float32Array([1, 0]);
      if (text.includes("Loom API port")) return unitAtCosine(0.452);
      return unitAtCosine(0.1);
    });
    const { sdk, recallRaw } = await boot(kv, p as never);
    const lessons = await import("../src/functions/lessons.js");

    // Make "code" and "patch" exceed lexicalCap=2 while Loom lesson shares only those common words.
    await sdk.trigger("mem::lesson-save", { content: "Loom API port code patch note", confidence: 0.9 });
    await lessons.lessonVectorFillDone();
    await sdk.trigger("mem::lesson-save", { content: "unrelated one code patch", confidence: 0.5 });
    await lessons.lessonVectorFillDone();
    await sdk.trigger("mem::lesson-save", { content: "unrelated two code patch", confidence: 0.5 });
    await lessons.lessonVectorFillDone();

    process.env["AGENTMEMORY_LESSON_LEXICAL_CAP"] = "2";
    const r = (await recallRaw({
      query: "UI Code patch extra",
      minSimilarity: 0.46,
    })) as GatedRecall;

    expect(r.lessons).toEqual([]);
  });

  it("disables the middle conjunction gate when AGENTMEMORY_LESSON_CONJUNCTION_MIN_SIMILARITY=0", async () => {
    const kv = testKV();
    const p = cosineProvider((text) => {
      if (text.startsWith("bookstore.example ISBN")) return new Float32Array([1, 0]);
      return unitAtCosine(0.44);
    });
    const { sdk, recallRaw } = await boot(kv, p as never);
    const lessons = await import("../src/functions/lessons.js");

    await sdk.trigger("mem::lesson-save", {
      content: "Automate CSV imports for library catalogs",
      context: "catalog-import",
      tags: ["csv", "isbn"],
      confidence: 0.9,
    });
    await lessons.lessonVectorFillDone();

    process.env["AGENTMEMORY_LESSON_CONJUNCTION_MIN_SIMILARITY"] = "0";
    const r = (await recallRaw({
      query: "bookstore.example ISBN CSV TSV column layout",
      minSimilarity: 0.46,
    })) as GatedRecall;

    expect(r.lessons).toEqual([]);
  });

  it("admits a lesson matching a short acronym (< 4 chars) via conjunction gate even when > 50 other lessons share its prefix", async () => {
    const kv = testKV();
    const query = "willow feature-willow PRs carried a11ce01 origin/main c0ffee2";
    const targetContent = "When updating willow, verify open PRs before rebasing";
    const p = cosineProvider((text) => {
      if (text === query) return new Float32Array([1, 0]);
      if (text.includes("When updating willow")) return unitAtCosine(0.4583);
      return unitAtCosine(0.1);
    });
    const { sdk, recall, recallRaw } = await boot(kv, p as never);

    await sdk.trigger("mem::lesson-save", {
      content: targetContent,
      tags: ["willow"],
      confidence: 0.95,
    });
    const prefixWords = ["proximity", "project", "production", "process", "proxy"];
    for (let i = 0; i < 55; i++) {
      await sdk.trigger("mem::lesson-save", {
        content: `Operational note ${i} for ${prefixWords[i % prefixWords.length]} deployments`,
        confidence: 0.7,
      });
    }
    await recall("anything");
    await recall("anything");

    const r = (await recallRaw({
      query,
      minSimilarity: 0.46,
    })) as GatedRecall;

    expect(r.lessons.map((l) => l.content)).toEqual([targetContent]);
    expect(r.lessons[0].similarity).toBeCloseTo(0.4583, 3);
  });

  it("reports conjunctionHitsCount in OTLP telemetry and excludes conjunction hits from topRejectedCosine", async () => {
    const { createServer } = await import("node:http");
    const captured: Array<{ resourceSpans: Array<{ scopeSpans: Array<{ spans: Array<{ name: string; attributes: Array<{ key: string; value: Record<string, unknown> }> }> }> }> }> = [];
    const srv = createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c) => chunks.push(c));
      req.on("end", () => {
        captured.push(JSON.parse(Buffer.concat(chunks).toString("utf8")));
        res.writeHead(200, { "Content-Type": "application/json" });
        res.end("{}");
      });
    });
    await new Promise<void>((resolve) => srv.listen(0, "127.0.0.1", () => resolve()));
    const port = (srv.address() as { port: number }).port;

    const prevEndpoint = process.env["AGENTMEMORY_OTLP_ENDPOINT"];
    try {
      const kv = testKV();
      const p = cosineProvider((text) => {
        if (text.startsWith("bookstore.example ISBN")) return new Float32Array([1, 0]);
        if (text.includes("Automate CSV")) return unitAtCosine(0.445);
        return unitAtCosine(0.39);
      });
      const { sdk, recallRaw } = await boot(kv, p as never);
      const lessons = await import("../src/functions/lessons.js");
      const otlp = await import("../src/telemetry/otlp.js");
      process.env["AGENTMEMORY_OTLP_ENDPOINT"] = `http://127.0.0.1:${port}/api/public/otel`;
      otlp.resetOtlpForTests();

      const good = (await sdk.trigger("mem::lesson-save", {
        content: "Automate CSV imports for library catalogs",
        context: "catalog-import",
        tags: ["csv", "isbn"],
      })) as { lesson: { id: string } };
      await lessons.lessonVectorFillDone();
      const noisy = (await sdk.trigger("mem::lesson-save", {
        content: "Unrelated Loom port note",
        tags: ["loom"],
      })) as { lesson: { id: string } };
      await lessons.lessonVectorFillDone();

      await otlp.withSpan({ name: "mcp.memory_smart_search", type: "tool" }, async () => {
        await recallRaw({
          query: "bookstore.example ISBN CSV TSV column layout",
          minSimilarity: 0.46,
        });
      });
      await otlp.flushOtlp();

      const spans = captured.flatMap((r) => r.resourceSpans.flatMap((rs) => rs.scopeSpans.flatMap((ss) => ss.spans)));
      const recallSpan = spans.find((s) => s.name === "agentmemory.lesson_recall")!;
      const attrs = Object.fromEntries(
        recallSpan.attributes.map((a) => [
          a.key,
          "intValue" in a.value
            ? Number(a.value.intValue)
            : "doubleValue" in a.value
              ? a.value.doubleValue
              : "boolValue" in a.value
                ? a.value.boolValue
                : a.value.stringValue,
        ]),
      );

      expect(attrs["langfuse.observation.metadata.conjunctionHitsCount"]).toBe(1);
      expect(attrs["langfuse.observation.metadata.conjunctionMinSimilarity"]).toBe(0.4);
      expect(attrs["langfuse.observation.metadata.topRejectedLessonId"]).toBe(noisy.lesson.id);
      expect(attrs["langfuse.observation.metadata.topRejectedLessonId"]).not.toBe(good.lesson.id);
      expect(attrs["langfuse.observation.metadata.topRejectedCosine"]).toBeCloseTo(0.39, 3);
    } finally {
      if (prevEndpoint === undefined) delete process.env["AGENTMEMORY_OTLP_ENDPOINT"];
      else process.env["AGENTMEMORY_OTLP_ENDPOINT"] = prevEndpoint;
      await new Promise<void>((resolve) => srv.close(() => resolve()));
    }
  });
});
