import { testKV } from "./helpers/stores.js";
import { describe, it, expect, beforeEach, vi } from "vitest";

import { pruneLessons, recallLessons, registerLessonsFunctions, resetLessonIndex, withLessonLock } from "../src/functions/lessons.js";
import { logger } from "../src/logger.js";
import { KV, fingerprintId } from "../src/state/schema.js";
import type { Lesson } from "../src/types.js";
import { mockSdk, settle } from "./helpers/mocks.js";

describe("Lessons", () => {
  let sdk: ReturnType<typeof mockSdk>;
  let kv: ReturnType<typeof testKV>;

  beforeEach(() => {
    resetLessonIndex();
    vi.mocked(logger.audit).mockClear();
    sdk = mockSdk();
    kv = testKV();
    registerLessonsFunctions(sdk as never, kv);
  });

  describe("mem::lesson-save", () => {
    it("creates a lesson with default confidence 0.5", async () => {
      const result = (await sdk.trigger("mem::lesson-save", {
        content: "Always use execFile instead of exec",
        context: "Security best practice",
        project: "/test",
        tags: ["security"],
      })) as { success: boolean; action: string; lesson: Lesson };

      expect(result.success).toBe(true);
      expect(result.action).toBe("created");
      expect(result.lesson.confidence).toBe(0.5);
      expect(result.lesson.content).toBe("Always use execFile instead of exec");
      expect(result.lesson.reinforcements).toBe(0);
    });

    it("accepts custom confidence", async () => {
      const result = (await sdk.trigger("mem::lesson-save", {
        content: "Test lesson",
        confidence: 0.8,
      })) as { lesson: Lesson };

      expect(result.lesson.confidence).toBe(0.8);
    });

    it("clamps invalid confidence to default", async () => {
      const result = (await sdk.trigger("mem::lesson-save", {
        content: "Bad confidence",
        confidence: 5.0,
      })) as { lesson: Lesson };

      expect(result.lesson.confidence).toBe(0.5);
    });

    it("strengthens existing lesson on duplicate content", async () => {
      const first = (await sdk.trigger("mem::lesson-save", {
        content: "Duplicate lesson",
      })) as { action: string; lesson: Lesson };

      expect(first.action).toBe("created");
      const originalId = first.lesson.id;

      const second = (await sdk.trigger("mem::lesson-save", {
        content: "Duplicate lesson",
      })) as { action: string; lesson: Lesson };

      expect(second.action).toBe("strengthened");
      expect(second.lesson.id).toBe(originalId);
      expect(second.lesson.reinforcements).toBe(1);
      expect(second.lesson.confidence).toBeGreaterThan(0.5);
    });

    it("rejects empty content", async () => {
      const result = (await sdk.trigger("mem::lesson-save", {
        content: "",
      })) as { success: boolean };

      expect(result.success).toBe(false);
    });

    it("strengthening raises confidence with diminishing returns and stamps lastReinforcedAt", async () => {
      await sdk.trigger("mem::lesson-save", { content: "Strengthen me", confidence: 0.5 });

      const again = (await sdk.trigger("mem::lesson-save", { content: "Strengthen me" })) as {
        action: string;
        lesson: Lesson;
      };

      expect(again.action).toBe("strengthened");
      expect(again.lesson.reinforcements).toBe(1);
      expect(again.lesson.confidence).toBeCloseTo(0.55, 2);
      expect(again.lesson.lastReinforcedAt).toBeDefined();
    });

    it("strengthening trims context and ignores whitespace-only context", async () => {
      await sdk.trigger("mem::lesson-save", { content: "Trim context lesson" });
      const blank = (await sdk.trigger("mem::lesson-save", {
        content: "Trim context lesson",
        context: "   ",
      })) as { lesson: Lesson };
      expect(blank.lesson.context).toBe("");

      const filled = (await sdk.trigger("mem::lesson-save", {
        content: "Trim context lesson",
        context: "  when migrating tables  ",
      })) as { lesson: Lesson };
      expect(filled.lesson.context).toBe("when migrating tables");
    });

    it("caps confidence at 1.0 when strengthened", async () => {
      await sdk.trigger("mem::lesson-save", { content: "High confidence", confidence: 0.95 });

      const again = (await sdk.trigger("mem::lesson-save", { content: "High confidence" })) as { lesson: Lesson };

      expect(again.lesson.confidence).toBeLessThanOrEqual(1.0);
    });

    it("writes nothing to the audit journal for a save or a strengthen", async () => {
      await sdk.trigger("mem::lesson-save", { content: "Not audited" });
      await sdk.trigger("mem::lesson-save", { content: "Not audited" });

      expect(logger.audit).not.toHaveBeenCalled();
    });

    it("stores none of the fields older builds wrote", async () => {
      const result = (await sdk.trigger("mem::lesson-save", {
        content: "A current lesson",
        source: "crystal",
        confidence: 0.6,
      })) as { lesson: Lesson };

      expect(result.lesson.confidence).toBe(0.6);
      const stored = await kv.get<Lesson>(KV.lessons, result.lesson.id);
      const fields = ["id", "content", "context", "confidence", "reinforcements", "project", "tags", "createdAt", "updatedAt"];
      expect(Object.keys(result.lesson).sort()).toEqual([...fields].sort());
      expect(Object.keys(stored!).sort()).toEqual(fields.filter((f) => f !== "project").sort());
    });

    it("recalls and strengthens a lesson row an older build wrote, with its source and source ids", async () => {
      const at = "2026-05-01T00:00:00.000Z";
      const id = fingerprintId("lsn", "old derived lesson about tracing");
      await kv.set(KV.lessons, id, {
        id, content: "Old derived lesson about tracing", context: "", confidence: 0.7, reinforcements: 1,
        source: "crystal", sourceIds: ["obs_1", "obs_2"], tags: [], createdAt: at, updatedAt: at,
      });
      resetLessonIndex();

      const recalled = (await recallLessons(kv, { query: "tracing" })) as { lessons: Lesson[] };
      expect(recalled.lessons.map((l) => l.id)).toEqual([id]);

      const again = (await sdk.trigger("mem::lesson-save", { content: "Old derived lesson about tracing" })) as {
        action: string;
        lesson: Lesson;
      };
      expect(again.action).toBe("strengthened");
      expect(again.lesson).toMatchObject({ id, reinforcements: 2, source: "crystal", sourceIds: ["obs_1", "obs_2"] });
    });

    it("serializes concurrent saves of the same lesson so reinforcements are not lost", async () => {
      const content = "Concurrent lesson lock test";
      const gate = Promise.withResolvers<void>();
      const held = withLessonLock(fingerprintId("lsn", content.toLowerCase()), () => gate.promise);
      const writes = Promise.all([sdk.trigger("mem::lesson-save", { content }), sdk.trigger("mem::lesson-save", { content })]);
      await settle();
      gate.resolve();
      await held;
      const [a, b] = await writes as Array<{ action: string; lesson: Lesson }>;

      expect([a.action, b.action].sort()).toEqual(["created", "strengthened"]);
      const stored = await kv.get<Lesson>(KV.lessons, a.lesson.id);
      expect(stored!.reinforcements).toBe(1);
    });

    it("keeps identical lesson content separate across projects and unscoped saves", async () => {
      const content = "Validate migration order";
      const requests = ["lib", "app", undefined].map((project) => ({ content, project }));
      const rows = (await Promise.all(
        requests.map((data) => sdk.trigger("mem::lesson-save", data)),
      )) as Array<{ success: boolean; action: string; lesson: Lesson }>;

      expect(new Set(rows.map((r) => r.lesson.id)).size).toBe(3);
      for (const [i, data] of requests.entries()) {
        expect(rows[i].action).toBe("created");
        expect(rows[i].lesson.id.startsWith("lsn_v1_")).toBe(true);
        expect(rows[i].lesson.project).toBe(data.project);
        const again = (await sdk.trigger("mem::lesson-save", {
          content: "  VALIDATE MIGRATION ORDER  ",
          project: data.project ? `  ${data.project}  ` : undefined,
        })) as { action: string; lesson: Lesson };
        expect(again.action).toBe("strengthened");
        expect(again.lesson.id).toBe(rows[i].lesson.id);
        expect(again.lesson.reinforcements).toBe(1);
      }

      const recall = (await recallLessons(kv, { project: "app", query: "migration" })) as {
        lessons: Lesson[];
      };
      expect(recall.lessons.map((l) => l.id)).toEqual([rows[1].lesson.id]);
    });

    it.each(["lib", undefined])("keeps a legacy ID in its original project scope (%s)", async (project) => {
      const content = "Recheck imports";
      const id = fingerprintId("lsn", content.toLowerCase());
      const at = "2026-05-01T00:00:00.000Z";
      await kv.set(KV.lessons, id, {
        id,
        content,
        context: "",
        confidence: 0.5,
        reinforcements: 0,
        project,
        tags: [],
        createdAt: at,
        updatedAt: at,
      });

      const strengthened = (await sdk.trigger("mem::lesson-save", { content, project })) as {
        action: string;
        lesson: Lesson;
      };
      expect(strengthened.action).toBe("strengthened");
      expect(strengthened.lesson.id).toBe(id);
      expect(strengthened.lesson.reinforcements).toBe(1);

      for (const other of ["app", project ? undefined : "lib"]) {
        const separate = (await sdk.trigger("mem::lesson-save", { content, project: other })) as {
          action: string;
          lesson: Lesson;
        };
        expect(separate.action).toBe("created");
        expect(separate.lesson.id).not.toBe(id);
      }

      await sdk.trigger("mem::lesson-delete", { lessonId: id });
      const fresh = (await sdk.trigger("mem::lesson-save", { content, project })) as {
        action: string;
        lesson: Lesson;
      };
      expect(fresh.action).toBe("created");
      expect(fresh.lesson.id).toBe(id);
    });

    it("does not alias legacy rules that look like serialized project pairs", async () => {
      const project = "lib:core";
      const content = "lint";
      const legacyContent = JSON.stringify([project, content]);
      const legacyId = fingerprintId("lsn", legacyContent);
      const at = "2026-05-01T00:00:00.000Z";
      await kv.set(KV.lessons, legacyId, {
        id: legacyId,
        content: legacyContent,
        context: "",
        confidence: 0.5,
        reinforcements: 0,
        tags: [],
        createdAt: at,
        updatedAt: at,
      });

      const scoped = (await sdk.trigger("mem::lesson-save", { content, project })) as { lesson: Lesson };
      const other = (await sdk.trigger("mem::lesson-save", { content: "core:lint", project: "lib" })) as {
        lesson: Lesson;
      };
      expect(new Set([legacyId, scoped.lesson.id, other.lesson.id]).size).toBe(3);
      expect((await kv.get<Lesson>(KV.lessons, legacyId))?.content).toBe(legacyContent);
    });

    it("refuses to expose or mutate a scoped lesson whose stored project disagrees with its ID", async () => {
      const data = { project: "app", content: "Check the lockfile" };
      const created = (await sdk.trigger("mem::lesson-save", data)) as { lesson: Lesson };
      const mismatched = { ...created.lesson, project: "other" };
      await kv.set(KV.lessons, created.lesson.id, mismatched);

      const result = (await sdk.trigger("mem::lesson-save", data)) as {
        success: boolean;
        error?: string;
        lesson?: Lesson;
      };
      expect(result.success).toBe(false);
      expect(result.error).toMatch(/different project/);
      expect(result).not.toHaveProperty("lesson");
      expect(await kv.get(KV.lessons, created.lesson.id)).toEqual(mismatched);
    });
  });

  describe("recallLessons", () => {
    beforeEach(async () => {
      await sdk.trigger("mem::lesson-save", {
        content: "Database indexing improves query performance",
        project: "/app",
        tags: ["database"],
        confidence: 0.9,
      });
      await sdk.trigger("mem::lesson-save", {
        content: "Always validate user input at boundaries",
        project: "/app",
        tags: ["security"],
        confidence: 0.3,
      });
      await sdk.trigger("mem::lesson-save", {
        content: "Use TypeScript strict mode for type safety",
        project: "/other",
        tags: ["typescript"],
      });
    });

    it("finds lessons matching query", async () => {
      const result = (await recallLessons(kv, {
        query: "database performance",
      })) as { success: boolean; lessons: Array<Lesson & { score: number }> };

      expect(result.success).toBe(true);
      expect(result.lessons.length).toBeGreaterThan(0);
      expect(result.lessons[0].content).toContain("Database indexing");
    });

    it("finds a project's lesson that ranks below the old 100-row window", async () => {
      const at = "2026-11-09T00:00:00.000Z";
      const lesson = (id: string, project: string, content: string): Lesson => ({
        id, content, context: "", confidence: 0.5, reinforcements: 0,
        project, tags: [], createdAt: at, updatedAt: at,
      });
      for (let i = 0; i < 120; i++) {
        await kv.set(KV.lessons, `lsn_o${i}`, lesson(`lsn_o${i}`, "/crowd", "wombat burrow wombat burrow wombat"));
      }
      await kv.set(
        KV.lessons,
        "lsn_mine",
        lesson("lsn_mine", "/mine", "a wombat appears once among many unrelated words about routers, firmware, printers and backups"),
      );
      resetLessonIndex();

      try {
        const result = (await recallLessons(kv, { query: "wombat burrow", project: "/mine" })) as {
          lessons: Lesson[];
        };
        expect(result.lessons.map((l) => l.id)).toEqual(["lsn_mine"]);
      } finally {
        resetLessonIndex();
      }
    });

    it("filters by project", async () => {
      const result = (await recallLessons(kv, {
        query: "type safety typescript",
        project: "/other",
      })) as { lessons: Lesson[] };

      expect(result.lessons.length).toBe(1);
      expect(result.lessons[0].project).toBe("/other");
    });

    it("omits a lesson below the default confidence threshold", async () => {
      await sdk.trigger("mem::lesson-save", { content: "chicory", confidence: 0.05 });
      expect(await recallLessons(kv, { query: "chicory" })).toMatchObject({ success: true, lessons: [] });
    });

    it("returns empty for no matches", async () => {
      const result = (await recallLessons(kv, {
        query: "xyznonexistent",
      })) as { lessons: Lesson[] };

      expect(result.lessons.length).toBe(0);
    });

    it("rejects empty query", async () => {
      const result = (await recallLessons(kv, {
        query: "",
      })) as { success: boolean };

      expect(result.success).toBe(false);
    });

    it("skips a malformed stored lesson row when building the lesson index and still recalls healthy rows", async () => {
      vi.mocked(logger.warn).mockClear();
      await kv.set(KV.lessons, "lsn_bad_content", {
        id: "lsn_bad_content", content: 123 as never, context: "", confidence: 0.8,
        reinforcements: 0, tags: [], createdAt: "2026-05-01T00:00:00.000Z", updatedAt: "2026-05-01T00:00:00.000Z",
      });
      await kv.set(KV.lessons, "lsn_bad_tags", {
        id: "lsn_bad_tags", content: "broken tags database performance", context: "", confidence: 0.8,
        reinforcements: 0, tags: "not-an-array" as never, createdAt: "2026-05-01T00:00:00.000Z", updatedAt: "2026-05-01T00:00:00.000Z",
      });
      resetLessonIndex();

      const result = (await recallLessons(kv, {
        query: "database performance",
      })) as { success: boolean; lessons: Array<Lesson & { score: number }> };

      expect(result.success).toBe(true);
      expect(result.lessons.some((l) => l.content.includes("Database indexing"))).toBe(true);
      expect(result.lessons.some((l) => l.id === "lsn_bad_content" || l.id === "lsn_bad_tags")).toBe(false);
      expect(logger.warn).toHaveBeenCalledWith("lesson index: row not indexable, skipped", expect.objectContaining({ id: "lsn_bad_content" }));
      expect(logger.warn).toHaveBeenCalledWith("lesson index: row not indexable, skipped", expect.objectContaining({ id: "lsn_bad_tags" }));
    });

    it("guards invalid and future timestamps in ungated recall without producing NaN scores", async () => {
      await kv.set(KV.lessons, "lsn_nan_date", {
        id: "lsn_nan_date", content: "quokka invalid date lesson", context: "", confidence: 0.8,
        reinforcements: 0, tags: [], createdAt: "not-a-date", updatedAt: "not-a-date",
      });
      await kv.set(KV.lessons, "lsn_future_date", {
        id: "lsn_future_date", content: "quokka future date lesson", context: "", confidence: 0.8,
        reinforcements: 0, tags: [], createdAt: "2099-01-01T00:00:00.000Z", updatedAt: "2099-01-01T00:00:00.000Z",
      });
      resetLessonIndex();

      const result = (await recallLessons(kv, {
        query: "quokka",
      })) as { success: boolean; lessons: Array<Lesson & { score: number }> };

      expect(result.success).toBe(true);
      expect(result.lessons).toHaveLength(2);
      for (const l of result.lessons) {
        expect(Number.isFinite(l.score)).toBe(true);
        expect(l.score).toBeGreaterThan(0);
      }
    });
  });

  describe("mem::lesson-delete", () => {
    it("soft-deletes an existing lesson", async () => {
      const saved = (await sdk.trigger("mem::lesson-save", {
        content: "Delete me",
        confidence: 0.7,
      })) as { lesson: Lesson };

      const result = (await sdk.trigger("mem::lesson-delete", {
        lessonId: saved.lesson.id,
      })) as { success: boolean; lesson: Lesson };

      expect(result.success).toBe(true);
      expect(result.lesson.deleted).toBe(true);

      const stored = await kv.get<Lesson>("mem:lessons", saved.lesson.id);
      expect(stored!.deleted).toBe(true);
    });

    it("excludes a soft-deleted lesson from recall", async () => {
      const saved = (await sdk.trigger("mem::lesson-save", {
        content: "Hide me from recall",
        confidence: 0.9,
      })) as { lesson: Lesson };

      await sdk.trigger("mem::lesson-delete", { lessonId: saved.lesson.id });

      const recall = (await recallLessons(kv, {
        query: "hide recall",
      })) as { lessons: Lesson[] };
      expect(recall.lessons.some((l) => l.id === saved.lesson.id)).toBe(false);
    });

    it("returns not found for an already-deleted lesson", async () => {
      const saved = (await sdk.trigger("mem::lesson-save", {
        content: "Double delete",
      })) as { lesson: Lesson };

      await sdk.trigger("mem::lesson-delete", { lessonId: saved.lesson.id });
      const second = (await sdk.trigger("mem::lesson-delete", {
        lessonId: saved.lesson.id,
      })) as { success: boolean; error?: string };

      expect(second.success).toBe(false);
      expect(second.error).toBe("lesson not found");
    });

    it("returns not found for a nonexistent lessonId", async () => {
      const result = (await sdk.trigger("mem::lesson-delete", {
        lessonId: "lsn_nonexistent",
      })) as { success: boolean; error?: string };

      expect(result.success).toBe(false);
      expect(result.error).toBe("lesson not found");
    });

    it("rejects a missing lessonId", async () => {
      const result = (await sdk.trigger("mem::lesson-delete", {})) as {
        success: boolean;
        error?: string;
      };

      expect(result.success).toBe(false);
      expect(result.error).toBe("lessonId is required");
    });

    it("creates a fresh lesson when deleted content is re-saved", async () => {
      const saved = (await sdk.trigger("mem::lesson-save", {
        content: "Resave after delete",
      })) as { lesson: Lesson };

      await sdk.trigger("mem::lesson-delete", { lessonId: saved.lesson.id });

      const resaved = (await sdk.trigger("mem::lesson-save", {
        content: "Resave after delete",
      })) as { action: string; lesson: Lesson };

      expect(resaved.action).toBe("created");
      expect(resaved.lesson.id).toBe(saved.lesson.id);
      expect(resaved.lesson.deleted).toBeUndefined();
    });

    it("writes a lesson_delete audit line", async () => {
      const saved = (await sdk.trigger("mem::lesson-save", {
        content: "Audited delete",
      })) as { lesson: Lesson };

      await sdk.trigger("mem::lesson-delete", { lessonId: saved.lesson.id });

      expect(logger.audit).toHaveBeenCalledTimes(1);
      expect(logger.audit).toHaveBeenCalledWith("lesson_delete", expect.objectContaining({
        functionId: "mem::lesson-delete",
        targetIds: [saved.lesson.id],
      }));
    });

    it("serializes concurrent deletes of the same lesson so only one succeeds and audits", async () => {
      const saved = (await sdk.trigger("mem::lesson-save", {
        content: "Concurrent delete lock test",
      })) as { lesson: Lesson };

      const realGet = kv.get.bind(kv);
      let release!: () => void;
      let paused = false;
      (kv as { get: unknown }).get = async (scope: string, key: string) => {
        const val = await realGet(scope, key);
        if (!paused && scope === KV.lessons && key === saved.lesson.id) {
          paused = true;
          await new Promise<void>((r) => (release = r));
        }
        return val;
      };

      const first = sdk.trigger("mem::lesson-delete", { lessonId: saved.lesson.id }) as Promise<{ success: boolean; error?: string }>;
      await settle();
      const second = sdk.trigger("mem::lesson-delete", { lessonId: saved.lesson.id }) as Promise<{ success: boolean; error?: string }>;
      await settle();
      release();

      const [r1, r2] = await Promise.all([first, second]);
      expect([r1.success, r2.success].sort()).toEqual([false, true]);
      expect(logger.audit).toHaveBeenCalledTimes(1);
    });

    it("serializes delete against save so KV and recall stay consistent", async () => {
      const content = "Delete vs save serialization test";
      const saved = (await sdk.trigger("mem::lesson-save", { content })) as { lesson: Lesson };

      let release!: () => void;
      const held = withLessonLock(saved.lesson.id, () => new Promise<void>((r) => (release = r)));
      await settle();

      const del = sdk.trigger("mem::lesson-delete", { lessonId: saved.lesson.id }) as Promise<{ success: boolean }>;
      const resave = sdk.trigger("mem::lesson-save", { content }) as Promise<{ action: string; lesson: Lesson }>;
      await settle();
      expect((await kv.get<Lesson>(KV.lessons, saved.lesson.id))?.deleted).toBeUndefined();

      release();
      await held;
      const [delRes, saveRes] = await Promise.all([del, resave]);
      expect(delRes.success).toBe(true);
      expect(saveRes.action).toBe("created");
      const stored = await kv.get<Lesson>(KV.lessons, saved.lesson.id);
      expect(stored?.deleted).toBeUndefined();
      const recalled = (await recallLessons(kv, { query: "serialization" })) as { lessons: Lesson[] };
      expect(recalled.lessons.map((l) => l.id)).toEqual([saved.lesson.id]);
    });

    it("pruneLessons waits on the lesson lock and keeps a lesson strengthened before it runs", async () => {
      const content = "Idle lesson rescued under lock";
      const old = new Date(Date.now() - 300 * 86_400_000).toISOString();
      const id = fingerprintId("lsn", content.toLowerCase());
      await kv.set(KV.lessons, id, {
        id, content, context: "", confidence: 0.5, reinforcements: 0,
        tags: [], createdAt: old, updatedAt: old,
      });

      let release!: () => void;
      const held = withLessonLock(id, async () => {
        await new Promise<void>((r) => (release = r));
        const current = (await kv.get<Lesson>(KV.lessons, id))!;
        const freshAt = new Date().toISOString();
        await kv.set(KV.lessons, id, { ...current, reinforcements: 1, lastReinforcedAt: freshAt, updatedAt: freshAt });
      });
      await settle();

      const cutoff = Date.now() - 180 * 86_400_000;
      let done = false;
      const pruning = pruneLessons(kv, cutoff, false).then((r) => {
        done = true;
        return r;
      });
      await settle();
      await settle();
      expect(done).toBe(false);
      expect(await kv.get(KV.lessons, id)).not.toBeNull();

      release();
      await held;
      const pruned = await pruning;
      expect(pruned).toEqual({ idle: [], purged: [] });
      const stored = await kv.get<Lesson>(KV.lessons, id);
      expect(stored?.reinforcements).toBe(1);
    });
  });
});
