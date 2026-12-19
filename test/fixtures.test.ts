import { readFileSync } from "node:fs";
import { expect, it, onTestFinished } from "vitest";
import { registerExportImportFunction } from "../src/functions/export-import.js";
import { registerLessonsFunctions, resetLessonIndex } from "../src/functions/lessons.js";
import { getSearchIndex } from "../src/functions/search.js";
import type { Lesson, Memory } from "../src/types.js";
import { mockSdk } from "./helpers/mocks.js";
import { testKV } from "./helpers/stores.js";

function fixture<T>(name: string): T {
  return JSON.parse(readFileSync(new URL(`../fixtures/${name}.json`, import.meta.url), "utf8"));
}

type Grades = Record<string, number>;
const sample = fixture<{ memories: Memory[]; lessons: Lesson[]; accessLogs: { memoryId: string }[] }>("export");

it("grades each current memory and lesson and links paraphrases to the sample lessons", () => {
  const { queries } = fixture<{ queries: { query: string; labels: Grades }[] }>("queries");
  const { labels } = fixture<{ labels: Record<string, Grades> }>("lesson-grades");
  const paraphrases = fixture<{ queries: { query: string; lessonId: string }[] }>("paraphrases");
  const memoryIds = sample.memories.filter((m) => m.isLatest).map((m) => m.id).sort();
  const lessonIds = sample.lessons.filter((l) => !l.deleted).map((l) => l.id).sort();
  expect(queries.length).toBeGreaterThan(0);
  expect(queries.map((q) => q.query).sort()).toEqual(Object.keys(labels).sort());
  expect(paraphrases.queries.map((p) => p.lessonId).sort()).toEqual(lessonIds);
  for (const q of queries) {
    expect(Object.keys(q.labels).sort()).toEqual(memoryIds);
    expect(Object.keys(labels[q.query]).sort()).toEqual(lessonIds);
    for (const grades of [q.labels, labels[q.query]]) {
      expect(Object.values(grades)).toContain(2);
      for (const grade of Object.values(grades)) expect([0, 1, 2]).toContain(grade);
    }
  }
});

it("imports the sample, indexes only current versions and reinforces the original lesson IDs", async () => {
  const kv = testKV();
  const sdk = mockSdk();
  const index = getSearchIndex();
  onTestFinished(() => {
    index.clear();
    resetLessonIndex();
  });
  registerExportImportFunction(sdk as never, kv.store);
  registerLessonsFunctions(sdk as never, kv);
  expect(await sdk.trigger("mem::import", { exportData: sample })).toMatchObject({
    success: true,
    memories: sample.memories.length,
    lessons: sample.lessons.length,
    accessLogs: sample.accessLogs.length,
  });
  const hits = index.search("loan renewals", 20).map((hit) => hit.obsId);
  expect(hits).toContain("mem_renewals");
  expect(hits).not.toContain("mem_renewals_first");
  for (const { id, content, project } of sample.lessons) {
    expect(await sdk.trigger("mem::lesson-save", { content, project })).toMatchObject({
      action: "strengthened", lesson: { id },
    });
  }
});
