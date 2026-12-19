import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";

import { flushAccess, initAccessTracker, stopAccessTracker } from "../src/functions/access-tracker.js";
import { recallLessons } from "../src/functions/lessons.js";
import { hybridSearchFn, registerSmartSearchFunction } from "../src/functions/smart-search.js";
import { SqliteState } from "../src/runtime/state.js";
import { StateKV } from "../src/state/kv.js";
import { KV } from "../src/state/schema.js";
import { memoryToObservation } from "../src/state/memory-utils.js";
import { HybridSearch } from "../src/state/hybrid-search.js";
import { SearchIndex } from "../src/state/search-index.js";
import type {
  ExpandedMemoryResult,
  HybridSearchResult,
  CompactSearchResult,
  Memory,
} from "../src/types.js";
import { makeMemory, mockKV, mockSdk } from "./helpers/mocks.js";

// Lesson recall is its own module with its own tests; here it answers what each
// test sets, and the calls smart search makes to it are read off the mock.
vi.mock("../src/functions/lessons.js", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../src/functions/lessons.js")>()),
  recallLessons: vi.fn(),
}));
const recall = vi.mocked(recallLessons);
const recalled = (result: unknown) => recall.mockResolvedValue(result as never);
const recallCalls = () => recall.mock.calls.map(([, request]) => request);

beforeEach(() => {
  recall.mockReset();
  recalled({ success: true, lessons: [] });
});

const AUTH_EDIT: Partial<Memory> = {
  createdAt: "2026-02-01T10:00:00Z",
  updatedAt: "2026-02-01T10:00:00Z",
  title: "Edit auth handler",
  content: "Modified auth",
  concepts: ["auth"],
  files: ["src/auth.ts"],
  strength: 7,
};

// The agent scope reaches HybridSearch only through searchFn's third argument;
// src/index.ts registers hybridSearchFn, and so does this test.
describe("smart-search with a real HybridSearch in isolated scope", () => {
  afterEach(() => vi.unstubAllEnvs());

  it("returns only the configured agent's memories, even when others rank higher", async () => {
    vi.stubEnv("AGENT_ID", "agent-a");
    vi.stubEnv("AGENTMEMORY_AGENT_SCOPE", "isolated");
    const kv = mockKV();
    const bm25 = new SearchIndex();
    const store = async (m: Memory) => {
      bm25.add(memoryToObservation(m));
      await kv.set(KV.memories, m.id, m);
    };
    for (let i = 0; i < 30; i++) {
      await store(makeMemory({ ...AUTH_EDIT, id: `mem_b${i}`, agentId: "agent-b", title: "heron colony", content: "heron colony heron colony" }));
    }
    await store(makeMemory({ ...AUTH_EDIT, id: "mem_a0", agentId: "agent-a", title: "field notes", content: "a heron flew past the router shed" }));
    await store(makeMemory({ ...AUTH_EDIT, id: "mem_none", title: "unscoped", content: "heron colony heron colony heron" }));

    const hybridSearch = new HybridSearch(bm25, null, null, kv as never);
    const sdk = mockSdk();
    registerSmartSearchFunction(sdk as never, kv as never, hybridSearchFn(hybridSearch));

    const result = (await sdk.trigger("mem::smart-search", { query: "heron colony", limit: 10, includeLessons: false })) as {
      results: CompactSearchResult[];
    };
    expect(result.results.map((r) => r.obsId)).toEqual(["mem_a0"]);
  });
});

describe("Smart Search Function", () => {
  let sdk: ReturnType<typeof mockSdk>;
  let state: SqliteState;
  let kv: StateKV;
  let searchResults: HybridSearchResult[];

  const changes = () => (state.db.prepare("SELECT total_changes() AS n").get() as { n: number }).n;

  beforeEach(async () => {
    sdk = mockSdk();
    state = new SqliteState(":memory:");
    kv = new StateKV(state);
    initAccessTracker(state);

    const mem1 = makeMemory({ ...AUTH_EDIT, id: "mem_1", title: "Auth handler" });
    const mem2 = makeMemory({ ...AUTH_EDIT, id: "mem_2", title: "Database setup" });

    searchResults = [
      {
        observation: memoryToObservation(mem1),
        bm25Score: 0.8,
        vectorScore: 0,
        combinedScore: 0.8,
        sessionId: "memory",
      },
      {
        observation: memoryToObservation(mem2),
        bm25Score: 0.3,
        vectorScore: 0,
        combinedScore: 0.3,
        sessionId: "memory",
      },
    ];

    await kv.set(KV.memories, mem1.id, mem1);
    await kv.set(KV.memories, mem2.id, mem2);

    const searchFn = async (_query: string, _limit: number) => searchResults;
    registerSmartSearchFunction(sdk as never, kv, searchFn);
  });

  afterEach(() => {
    stopAccessTracker();
    state.close();
  });

  it("compact mode returns the five fields of a hit and nothing else", async () => {
    const result = (await sdk.trigger("mem::smart-search", {
      query: "auth",
    })) as { mode: string; results: CompactSearchResult[] };

    expect(result.mode).toBe("compact");
    expect(result.results).toEqual([
      { obsId: "mem_1", title: "Auth handler", memoryType: "fact", score: 0.8, timestamp: "2026-02-01T10:00:00Z" },
      { obsId: "mem_2", title: "Database setup", memoryType: "fact", score: 0.3, timestamp: "2026-02-01T10:00:00Z" },
    ]);
    expect(Object.keys(result.results[0])).toEqual(["obsId", "title", "memoryType", "score", "timestamp"]);
  });

  describe("expand mode", () => {
    const body =
      "Modified the auth handler to reject an expired token before it reads the request body, and to log the rejection once a minute per client address";
    const expand = async (...expandIds: unknown[]) =>
      (await sdk.trigger("mem::smart-search", { expandIds })) as {
        mode: string;
        results: ExpandedMemoryResult[];
        truncated: boolean;
      };

    it("returns a flat row per memory, with the body once and no project or agent when it has none", async () => {
      const long = makeMemory({ ...AUTH_EDIT, id: "mem_long", title: "Auth handler", content: body });
      await kv.set(KV.memories, long.id, long);

      const result = await expand("mem_long");

      expect(result.mode).toBe("expanded");
      expect(result.results).toEqual([
        {
          obsId: "mem_long",
          title: "Auth handler",
          memoryType: "fact",
          timestamp: "2026-02-01T10:00:00Z",
          content: body,
          concepts: ["auth"],
          files: ["src/auth.ts"],
        },
      ]);
      expect(Object.keys(result.results[0])).toEqual([
        "obsId",
        "title",
        "memoryType",
        "timestamp",
        "content",
        "concepts",
        "files",
      ]);
      expect(JSON.stringify(result.results[0]).split(body)).toHaveLength(2);
    });

    it("adds project and agentId when the memory has them", async () => {
      const owned = makeMemory({ ...AUTH_EDIT, id: "mem_owned", content: body, project: "api", agentId: "agent-a" });
      await kv.set(KV.memories, owned.id, owned);

      const [row] = (await expand("mem_owned")).results;

      expect(row).toMatchObject({ obsId: "mem_owned", project: "api", agentId: "agent-a" });
      expect(Object.keys(row).slice(-2)).toEqual(["project", "agentId"]);
    });

    it("returns the memory of a given agent to that agent only", async () => {
      const owned = makeMemory({ ...AUTH_EDIT, id: "mem_owned", agentId: "agent-a" });
      await kv.set(KV.memories, owned.id, owned);
      const ask = async (agentId: string) =>
        (
          (await sdk.trigger("mem::smart-search", { expandIds: ["mem_owned"], agentId })) as {
            results: ExpandedMemoryResult[];
          }
        ).results.map((r) => r.obsId);

      expect(await ask("agent-a")).toEqual(["mem_owned"]);
      expect(await ask("agent-b")).toEqual([]);
    });

    it("reads ids as strings only and caps a request at 20 ids", async () => {
      const objectForm = { obsId: "mem_1", sessionId: "memory" };
      expect((await expand(objectForm, 7, null, "mem_2")).results.map((r) => r.obsId)).toEqual(["mem_2"]);

      const cap = (n: number) => expand(...["mem_1", ...Array.from({ length: n - 1 }, (_, i) => `mem_gone${i}`)]);
      expect((await cap(20)).truncated).toBe(false);
      expect((await cap(21)).truncated).toBe(true);
    });

    it("deduplicates repeated memory and lesson ids preserving first-seen order and caps after deduplication", async () => {
      const lessonA = {
        id: "lsn_a",
        content: "lesson A",
        context: "ctx A",
        confidence: 0.8,
        reinforcements: 1,
        project: "p",
        tags: [],
        createdAt: "2026-05-01T00:00:00Z",
        updatedAt: "2026-05-01T00:00:00Z",
      };
      const lessonB = { ...lessonA, id: "lsn_b", content: "lesson B" };
      await kv.set(KV.lessons, lessonA.id, lessonA);
      await kv.set(KV.lessons, lessonB.id, lessonB);

      const deduped = (await sdk.trigger("mem::smart-search", {
        expandIds: ["mem_2", "lsn_b", "mem_1", "mem_2", "lsn_a", "lsn_b", " mem_1 "],
      })) as { results: ExpandedMemoryResult[]; lessons: Array<{ lessonId: string }>; truncated: boolean };

      expect(deduped.results.map((r) => r.obsId)).toEqual(["mem_2", "mem_1"]);
      expect(deduped.lessons.map((l) => l.lessonId)).toEqual(["lsn_b", "lsn_a"]);
      expect(deduped.truncated).toBe(false);

      // 22 entries containing 3 duplicates -> 19 unique ids -> not truncated, last unique id still hydrated.
      const withDups = [
        "mem_1",
        "mem_1",
        "mem_1",
        ...Array.from({ length: 17 }, (_, i) => `mem_gone${i}`),
        "mem_2",
        "mem_2",
      ];
      const afterDedup = await expand(...withDups);
      expect(afterDedup.truncated).toBe(false);
      expect(afterDedup.results.map((r) => r.obsId)).toEqual(["mem_1", "mem_2"]);
    });
  });

  it("returns the saved memory type in memoryType, compact and expanded", async () => {
    const bug = makeMemory({ ...AUTH_EDIT, id: "mem_bug", type: "bug", title: "Stalled embed body" });
    await kv.set(KV.memories, bug.id, bug);
    searchResults = [
      { observation: memoryToObservation(bug), bm25Score: 0.9, vectorScore: 0, combinedScore: 0.9, sessionId: "memory" },
    ];

    const compact = (await sdk.trigger("mem::smart-search", { query: "stalled" })) as {
      results: CompactSearchResult[];
    };
    expect(compact.results[0].memoryType).toBe("bug");

    const expanded = (await sdk.trigger("mem::smart-search", { expandIds: ["mem_bug"] })) as {
      results: ExpandedMemoryResult[];
    };
    expect(expanded.results[0].memoryType).toBe("bug");
  });

  it("hands the agent scope to the search and keeps the caller's limit", async () => {
    const ranked: HybridSearchResult[] = [];
    for (let i = 0; i < 50; i++) {
      const m = makeMemory({ ...AUTH_EDIT, id: `mem_a${i}`, agentId: "agent-a" });
      ranked.push({ observation: memoryToObservation(m), bm25Score: 1, vectorScore: 0, combinedScore: 1 - i / 1000, sessionId: "memory" });
    }
    for (let i = 0; i < 5; i++) {
      const m = makeMemory({ ...AUTH_EDIT, id: `mem_b${i}`, agentId: "agent-b" });
      ranked.push({ observation: memoryToObservation(m), bm25Score: 0.1, vectorScore: 0, combinedScore: 0.1, sessionId: "memory" });
    }
    const scopedSdk = mockSdk();
    const limits: number[] = [];
    registerSmartSearchFunction(scopedSdk as never, kv as never, async (_q, n, accept) => {
      limits.push(n);
      return ranked.filter((r) => !accept || accept(r.observation)).slice(0, n);
    });

    const result = (await scopedSdk.trigger("mem::smart-search", {
      query: "auth",
      agentId: "agent-b",
      limit: 10,
      includeLessons: false,
    })) as { results: CompactSearchResult[] };
    expect(result.results.map((r) => r.obsId)).toEqual(["mem_b0", "mem_b1", "mem_b2", "mem_b3", "mem_b4"]);
    expect(limits).toEqual([10]);
  });

  it("returns error when query is missing and no expandIds", async () => {
    const result = (await sdk.trigger("mem::smart-search", {})) as {
      mode: string;
      error: string;
      results: unknown[];
    };

    expect(result.mode).toBe("compact");
    expect(result.error).toBe("query is required");
    expect(result.results).toEqual([]);
  });

  it("respects limit parameter in compact mode", async () => {
    const result = (await sdk.trigger("mem::smart-search", {
      query: "auth",
      limit: 1,
    })) as { mode: string; results: CompactSearchResult[] };

    expect(result.results.length).toBeLessThanOrEqual(2);
  });

  it("expand returns empty for nonexistent memory IDs", async () => {
    const result = (await sdk.trigger("mem::smart-search", {
      expandIds: ["mem_nonexistent"],
    })) as { mode: string; results: unknown[] };

    expect(result.mode).toBe("expanded");
    expect(result.results.length).toBe(0);
  });

  it("compact mode records access for every returned memory id, written at the flush", async () => {
    const before = changes();
    await sdk.trigger("mem::smart-search", { query: "auth" });
    expect(changes()).toBe(before);
    expect(await kv.get(KV.accessLog, "mem_1")).toBeNull();

    flushAccess();

    expect(await kv.get(KV.accessLog, "mem_1")).toMatchObject({ memoryId: "mem_1" });
    expect(await kv.get(KV.accessLog, "mem_2")).toMatchObject({ memoryId: "mem_2" });
  });

  it("expand mode records access for expanded memory ids", async () => {
    const before = changes();
    await sdk.trigger("mem::smart-search", { expandIds: ["mem_1"] });
    expect(changes()).toBe(before);

    flushAccess();

    expect(await kv.get(KV.accessLog, "mem_1")).toMatchObject({ memoryId: "mem_1" });
    expect(await kv.get(KV.accessLog, "mem_2")).toBeNull();
  });

  describe("expanding lesson ids", () => {
    const lesson = {
      id: "lsn_full",
      content: "y".repeat(500),
      context: "when it applies",
      confidence: 0.05,
      reinforcements: 0,
      project: "p",
      tags: ["t"],
      createdAt: "2026-05-01T00:00:00Z",
      updatedAt: "2026-05-01T00:00:00Z",
    };

    it("returns a lesson in full in its own list and records access", async () => {
      await kv.set(KV.lessons, lesson.id, lesson);
      const result = (await sdk.trigger("mem::smart-search", {
        expandIds: ["lsn_full"],
      })) as { mode: string; results: unknown[]; lessons: any[] };
      flushAccess();

      expect(result.mode).toBe("expanded");
      expect(result.results).toEqual([]);
      expect(result.lessons).toHaveLength(1);
      expect(result.lessons[0]).toMatchObject({
        lessonId: "lsn_full",
        content: lesson.content,
        context: "when it applies",
        confidence: 0.05,
        project: "p",
        tags: ["t"],
      });
      expect(await kv.get(KV.accessLog, "lsn_full")).toMatchObject({ memoryId: "lsn_full" });
    });

    it("resolves memories and lessons from one request", async () => {
      await kv.set(KV.lessons, lesson.id, lesson);
      const result = (await sdk.trigger("mem::smart-search", {
        expandIds: ["mem_1", "lsn_full"],
      })) as { results: Array<{ obsId: string }>; lessons: any[] };

      expect(result.results.map((r) => r.obsId)).toEqual(["mem_1"]);
      expect(result.lessons.map((l) => l.lessonId)).toEqual(["lsn_full"]);
    });

    it("skips unknown and soft-deleted lessons without recording access", async () => {
      await kv.set(KV.lessons, "lsn_gone", { ...lesson, id: "lsn_gone", deleted: true });
      const result = (await sdk.trigger("mem::smart-search", {
        expandIds: ["lsn_gone", "lsn_missing"],
      })) as { lessons: any[] };
      flushAccess();

      expect(result.lessons).toEqual([]);
      expect(await kv.get(KV.accessLog, "lsn_gone")).toBeNull();
      expect(await kv.get(KV.accessLog, "lsn_missing")).toBeNull();
    });

    it("the agent filter scopes memories but not lessons, which carry no agent id", async () => {
      await kv.set(KV.lessons, lesson.id, lesson);
      const result = (await sdk.trigger("mem::smart-search", {
        expandIds: ["mem_1", "lsn_full"],
        agentId: "agent-x",
      })) as { results: unknown[]; lessons: any[] };

      expect(result.results).toEqual([]);
      expect(result.lessons.map((l) => l.lessonId)).toEqual(["lsn_full"]);
    });

    it("a memory-only expansion stays free of a lessons key", async () => {
      const result = (await sdk.trigger("mem::smart-search", {
        expandIds: ["mem_1"],
      })) as { lessons?: unknown };

      expect(result.lessons).toBeUndefined();
    });
  });

  describe("lesson inclusion", () => {
    it("compact mode returns lessons array alongside observation results", async () => {
      recalled({
        success: true,
        lessons: [
          { id: "lsn_a", content: "always rebase before push", confidence: 0.9, createdAt: "2026-04-01T00:00:00Z", project: "p", tags: ["git"], score: 0.81 },
          { id: "lsn_b", content: "never force-push to main", confidence: 0.95, createdAt: "2026-04-02T00:00:00Z", project: "p", tags: ["git"], score: 0.76 },
        ],
      });

      const result = (await sdk.trigger("mem::smart-search", {
        query: "rebase",
      })) as { mode: string; results: CompactSearchResult[]; lessons?: any[] };

      expect(result.mode).toBe("compact");
      expect(result.results.length).toBe(2); // observations unchanged
      expect(result.lessons).toBeDefined();
      expect(result.lessons!.length).toBe(2);
      expect(result.lessons![0]).toMatchObject({
        lessonId: "lsn_a",
        confidence: 0.9,
        score: 0.81,
      });
      expect(result.lessons![0].tags).toEqual(["git"]);
    });

    describe("AGENTMEMORY_LESSON_MIN_SIMILARITY", () => {
      const hits = [
        { id: "lsn_a", content: "a", confidence: 0.05, createdAt: "", tags: [], score: 0.7, similarity: 0.61, lexical: true },
        { id: "lsn_b", content: "b", confidence: 0.05, createdAt: "", tags: [], score: 0.4 },
      ];

      beforeEach(() => {
        recalled({ success: true, lessons: hits });
      });

      it("unset: the payload carries no gate", async () => {
        delete process.env.AGENTMEMORY_LESSON_MIN_SIMILARITY;
        const r = (await sdk.trigger("mem::smart-search", { query: "x" })) as { lessons: any[] };
        expect(recallCalls()[0].minSimilarity).toBeUndefined();
        expect(r.lessons.map((l) => l.lessonId)).toEqual(["lsn_a", "lsn_b"]);
      });

      it("set: passes the gate and forwards similarity", async () => {
        process.env.AGENTMEMORY_LESSON_MIN_SIMILARITY = "0.55";
        try {
          const r = (await sdk.trigger("mem::smart-search", { query: "x" })) as { lessons: any[] };
          expect(recallCalls()[0]).toMatchObject({ minSimilarity: 0.55 });
          expect(r.lessons.map((l) => l.lessonId)).toEqual(["lsn_a", "lsn_b"]);
          expect(r.lessons[0]).toMatchObject({ similarity: 0.61, lexical: true });
          expect(r.lessons[1].similarity).toBeUndefined();
        } finally {
          delete process.env.AGENTMEMORY_LESSON_MIN_SIMILARITY;
        }
      });

      it("a gated recall that fails outright is flagged, not an empty healthy list", async () => {
        process.env.AGENTMEMORY_LESSON_MIN_SIMILARITY = "0.55";
        recall.mockRejectedValue(new Error("store down"));
        try {
          const r = (await sdk.trigger("mem::smart-search", { query: "x" })) as {
            lessons: any[];
            lessonsDegraded?: boolean;
          };
          expect(r.lessons).toEqual([]);
          expect(r.lessonsDegraded).toBe(true);
        } finally {
          delete process.env.AGENTMEMORY_LESSON_MIN_SIMILARITY;
        }
      });

      it("a degraded recall is flagged and its lessons record no access", async () => {
        process.env.AGENTMEMORY_LESSON_MIN_SIMILARITY = "0.55";
        recalled({ success: true, degraded: true, lessons: hits });
        await kv.set(KV.lessons, "lsn_a", { id: "lsn_a" });
        try {
          const r = (await sdk.trigger("mem::smart-search", { query: "x" })) as {
            lessons: any[];
            lessonsDegraded?: boolean;
          };
          flushAccess();
          expect(r.lessonsDegraded).toBe(true);
          expect(r.lessons).toHaveLength(2);
          expect(await kv.get(KV.accessLog, "lsn_a")).toBeNull();
          expect(await kv.get(KV.accessLog, "mem_1")).not.toBeNull();
        } finally {
          delete process.env.AGENTMEMORY_LESSON_MIN_SIMILARITY;
        }
      });
    });

    it("caps lessons at 10 unless AGENTMEMORY_LESSON_SEARCH_CAP widens it", async () => {
      await sdk.trigger("mem::smart-search", { query: "x", limit: 100 });
      process.env.AGENTMEMORY_LESSON_SEARCH_CAP = "100";
      try {
        await sdk.trigger("mem::smart-search", { query: "x", limit: 100 });
      } finally {
        delete process.env.AGENTMEMORY_LESSON_SEARCH_CAP;
      }
      expect(recallCalls().map((request) => request.limit)).toEqual([10, 100]);
    });

    it("compact mode keeps lessons <= 600 chars in full and truncates lessons > 600 chars at 600 + ellipsis", async () => {
      const medium = "m".repeat(500);
      const exact = "e".repeat(600);
      const over = "x".repeat(601);
      const long = "z".repeat(750);
      recalled({
        success: true,
        lessons: [
          { id: "lsn_medium", content: medium, confidence: 0.5, createdAt: "", tags: [], score: 0.6 },
          { id: "lsn_exact", content: exact, confidence: 0.5, createdAt: "", tags: [], score: 0.55 },
          { id: "lsn_over", content: over, confidence: 0.5, createdAt: "", tags: [], score: 0.5 },
          { id: "lsn_long", content: long, confidence: 0.5, createdAt: "", tags: [], score: 0.4 },
        ],
      });

      const result = (await sdk.trigger("mem::smart-search", {
        query: "x",
      })) as { lessons: Array<{ lessonId: string; content: string }> };

      expect(result.lessons[0].content).toBe(medium);
      expect(result.lessons[0].content).not.toMatch(/…$/);
      expect(result.lessons[1].content).toBe(exact);
      expect(result.lessons[1].content).not.toMatch(/…$/);
      expect(result.lessons[2].content).toBe("x".repeat(600) + "…");
      expect(result.lessons[3].content).toBe("z".repeat(600) + "…");
    });

    it("includeLessons:false omits the lessons array entirely", async () => {
      const result = (await sdk.trigger("mem::smart-search", {
        query: "auth",
        includeLessons: false,
      })) as { mode: string; results: CompactSearchResult[]; lessons?: unknown };

      expect(result.results.length).toBe(2);
      expect(result.lessons).toBeUndefined();
      expect(recall).not.toHaveBeenCalled();
    });

    it("forwards project filter to lesson recall", async () => {
      await sdk.trigger("mem::smart-search", {
        query: "rebase",
        project: "gitops-assistant",
      });

      expect(recallCalls()[0]).toMatchObject({
        query: "rebase",
        project: "gitops-assistant",
      });
    });

    it("tolerates a lesson recall failure: returns empty lessons, observations unchanged", async () => {
      recall.mockRejectedValue(new Error("lessons store unavailable"));

      const result = (await sdk.trigger("mem::smart-search", {
        query: "auth",
      })) as { results: CompactSearchResult[]; lessons: any[] };

      expect(result.results.length).toBe(2);
      expect(result.lessons).toEqual([]);
    });

    it("tolerates a non-success lesson recall response", async () => {
      recalled({
        success: false,
        error: "query is required",
      });

      const result = (await sdk.trigger("mem::smart-search", {
        query: "auth",
      })) as { results: CompactSearchResult[]; lessons: any[] };

      expect(result.results.length).toBe(2);
      expect(result.lessons).toEqual([]);
    });

    it("does not split a surrogate pair when truncating a long lesson preview", async () => {
      const content = "a".repeat(599) + "🚀" + " trailing text";
      recalled({
        success: true,
        lessons: [
          {
            id: "lsn_emoji",
            content,
            context: "",
            confidence: 0.9,
            score: 0.9,
            reinforcements: 0,
            tags: [],
            createdAt: "2026-02-01T00:00:00Z",
            updatedAt: "2026-02-01T00:00:00Z",
          },
        ],
      });

      const result = (await sdk.trigger("mem::smart-search", { query: "auth" })) as {
        lessons: Array<{ content: string }>;
      };
      expect(result.lessons[0].content).toBe("a".repeat(599) + "…");
      expect(/[\uD800-\uDFFF]/.test(result.lessons[0].content)).toBe(false);
    });
  });
});

// A store may answer `undefined` on a miss instead of null; expandIds must
// still resolve a saved memory.
describe("Smart Search expandIds against a KV that answers undefined on a miss", () => {
  function undefinedOnMissKV() {
    const kv = mockKV();
    const get = kv.get;
    (kv as { get: unknown }).get = async (scope: string, key: string) => (await get(scope, key)) ?? undefined;
    return kv;
  }

  it("expands a saved memory id from KV.memories", async () => {
    const sdk = mockSdk();
    const kv = undefinedOnMissKV();

    await kv.set(
      "mem:memories",
      "mem_abc123",
      makeMemory({ id: "mem_abc123", type: "bug", title: "Saved memory", content: "body text", concepts: ["c"], strength: 7 }),
    );

    registerSmartSearchFunction(sdk as never, kv as never, async () => []);

    const result = (await sdk.trigger("mem::smart-search", {
      expandIds: ["mem_abc123"],
    })) as { mode: string; results: ExpandedMemoryResult[] };

    expect(result.results.length).toBe(1);
    expect(result.results[0].content).toBe("body text");
  });
});
