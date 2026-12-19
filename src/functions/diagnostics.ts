import type { ISdk } from "../runtime/sdk.js";
import type { StateKV } from "../state/kv.js";
import { KV } from "../state/schema.js";
import { isLatestEligible, withMemoryLock, withMemoryLocks, withVersionLock } from "../state/memory-utils.js";
import { analyzeVersions } from "../state/versions.js";
import { lastUseMs } from "./access-tracker.js";
import { exclusiveMaintenance } from "./maintenance-guard.js";
import { writeIndexedMemory } from "./search.js";
import { getIndexState } from "./index-fill.js";
import type { DiagnosticCheck, Lesson, Memory } from "../types.js";

const DIAGNOSE_CATEGORIES = ["memories", "lessons", "index"];

// The message for a category list that names something diagnose does not check,
// or null when every name is known. The MCP tool reports it as an argument error.
export function unknownCategoriesError(requested: string[]): string | null {
  const unknown = requested.filter((c) => !DIAGNOSE_CATEGORIES.includes(c));
  return unknown.length > 0
    ? `unknown categories: ${unknown.join(", ")} (known: ${DIAGNOSE_CATEGORIES.join(", ")})`
    : null;
}

export function registerDiagnosticsFunction(sdk: ISdk, kv: StateKV): void {
  sdk.registerFunction("mem::diagnose",
    async (data: { categories?: string[] }) => {
      const requested = data?.categories ?? [];
      const error = unknownCategoriesError(requested);
      if (error) return { success: false, error };
      const categories = requested.length > 0 ? requested : DIAGNOSE_CATEGORIES;

      const checks: DiagnosticCheck[] = [];

      if (categories.includes("memories")) {
        const memories = await kv.list<Memory>(KV.memories);
        const memoryIds = new Set(memories.map((m) => m.id));
        const { next: supersededBy, problems } = analyzeVersions(memories);
        let memoryIssues = 0;

        for (const memory of memories) {
          const problem = problems.get(memory.id);
          if (problem) {
            checks.push({ name: `memory-version:${memory.id}`, category: "memories", status: "warn",
              message: `Memory ${memory.id} - ${problem}`, fixable: false });
            memoryIssues++;
          }
          if (lastUseMs([memory.createdAt, memory.updatedAt]) === null) {
            checks.push({ name: `memory-date:${memory.id}`, category: "memories", status: "warn",
              message: `Memory ${memory.id} has no valid creation or update date`, fixable: false });
            memoryIssues++;
          }
          if (Array.isArray(memory.supersedes) && memory.supersedes.length > 0) {
            for (const sid of memory.supersedes) {
              if (!memoryIds.has(sid)) {
                checks.push({
                  name: `memory-missing-supersedes:${memory.id}:${sid}`,
                  category: "memories",
                  status: "warn",
                  message: `Memory "${memory.title}" supersedes non-existent memory ${sid}`,
                  fixable: true,
                });
                memoryIssues++;
              }
            }
          }
        }

        for (const memory of memories) {
          if (isLatestEligible(memory) && supersededBy.has(memory.id)) {
            checks.push({
              name: `memory-stale-latest:${memory.id}`,
              category: "memories",
              status: "fail",
              message: `Memory "${memory.title}" has isLatest=true but is superseded by ${supersededBy.get(memory.id)}`,
              fixable: true,
            });
            memoryIssues++;
          }
        }

        // No project-coverage check: this build never scopes memories by
        // project, so a count of unscoped ones is always "fail" and carries
        // no information.
        if (memoryIssues === 0) {
          checks.push({
            name: "memories-ok",
            category: "memories",
            status: "pass",
            message: `All ${memories.length} memories are structurally consistent`,
            fixable: false,
          });
        }
      }

      if (categories.includes("lessons")) {
        // Counts only live lessons (deleted=true rows are tombstoned).
        // Catches bad confidence values that would silently break the ranking
        // of lesson recall, which multiplies by confidence.
        const lessons = await kv.list<Lesson>(KV.lessons);
        const live = lessons.filter((l) => !l.deleted);
        let lessonIssues = 0;
        for (const l of live) {
          if (lastUseMs([l.createdAt, l.updatedAt, l.lastReinforcedAt]) === null) {
            checks.push({ name: `lesson-date:${l.id}`, category: "lessons", status: "warn",
              message: `Lesson ${l.id} has no valid creation, update or reinforcement date`, fixable: false });
            lessonIssues++;
          }
          // Number.isFinite rejects NaN / Infinity / non-numbers; a
          // corrupted row passing those would silently survive the < / >
          // range check (e.g. NaN < 0 is false, NaN > 1 is false, so the
          // bad row would be "healthy") and skew that ranking downstream.
          // Surface as warning.
          if (
            !Number.isFinite(l.confidence) ||
            l.confidence < 0 ||
            l.confidence > 1
          ) {
            checks.push({
              name: `lesson-bad-confidence:${l.id}`,
              category: "lessons",
              status: "warn",
              message: `Lesson ${l.id} has confidence ${l.confidence} (expected finite number in 0..1)`,
              fixable: false,
            });
            lessonIssues++;
          }
        }
        if (lessonIssues === 0) {
          checks.push({
            name: "lessons-ok",
            category: "lessons",
            status: "pass",
            message: `All ${live.length} lessons are healthy (${lessons.length - live.length} tombstoned)`,
            fixable: false,
          });
        }
      }

      if (categories.includes("index")) {
        const { bm25, vector, lastFill } = getIndexState();
        const check = (name: string, status: DiagnosticCheck["status"], message: string) =>
          checks.push({ name, category: "index", status, message, fixable: false });

        if (bm25.ready) check("bm25-ok", "pass", `BM25 ready with ${bm25.docs} docs`);
        else check("bm25-not-ready", "fail", "BM25 index has not finished building");

        if (!vector.provider) {
          check("vector-disabled", "warn", "No embedding provider configured: search is BM25-only");
        } else if (!lastFill) {
          check("vector-fill-pending", "warn", `No vector fill pass has finished since boot (${vector.rows} vector rows loaded)`);
        } else {
          const unresolved = lastFill.missing - lastFill.embedded;
          const detail = `${lastFill.present + lastFill.embedded} of ${lastFill.expected} expected vectors, ` +
            `${vector.rows} rows loaded (${vector.provider}, ${vector.dimensions} dims), ` +
            `last fill pass at ${lastFill.at} (${lastFill.pruned} pruned)`;
          if (lastFill.aborted || lastFill.failed > 0 || unresolved > 0) {
            check("vector-incomplete", "warn", `${unresolved} vectors still missing: ${detail}`);
          } else {
            check("vector-ok", "pass", `Vector index complete: ${detail}`);
          }
        }
      }

      const summary = {
        pass: checks.filter((c) => c.status === "pass").length,
        warn: checks.filter((c) => c.status === "warn").length,
        fail: checks.filter((c) => c.status === "fail").length,
        fixable: checks.filter((c) => c.fixable).length,
      };

      return { success: true, checks, summary };
    },
  );

  sdk.registerFunction("mem::heal", exclusiveMaintenance(kv.store, "heal",
    async (data: { categories?: string[]; dryRun?: boolean }) => {
      const requested = data?.categories ?? [];
      const error = unknownCategoriesError(requested);
      if (error) return { success: false, error };
      const dryRun = data?.dryRun ?? false;
      // Memories are the only category with anything to repair.
      const healMemories = requested.length === 0 || requested.includes("memories");

      let fixed = 0;
      let skipped = 0;
      const details: string[] = [];

      if (healMemories) {
        // A supersedes entry whose memory is gone is dropped from the list.
        // updatedAt stays: the edit is maintenance, not a use of the memory.
        // The listing and the repairs run under the version lock, so a version
        // written meanwhile is in the listing or copies a list already repaired.
        await withVersionLock(async () => {
          const listed = await kv.list<Memory>(KV.memories);
          const memoryIds = new Set(listed.map((m) => m.id));
          for (const memory of listed) {
            if (!Array.isArray(memory.supersedes)) continue;
            const missing = [...new Set(memory.supersedes)].filter((sid) => !memoryIds.has(sid));
            if (missing.length === 0) continue;
            if (dryRun) {
              for (const sid of missing) {
                details.push(
                  `[dry-run] Would drop missing ${sid} from the supersedes list of memory "${memory.title}" (${memory.id})`,
                );
                fixed++;
              }
              continue;
            }
            const dropped = await withMemoryLock(memory.id, async () => {
              const fresh = await kv.get<Memory>(KV.memories, memory.id);
              if (!fresh || !Array.isArray(fresh.supersedes)) return [];
              const stillMissing: string[] = [];
              for (const sid of missing) {
                if (fresh.supersedes.includes(sid) && !(await kv.get<Memory>(KV.memories, sid))) {
                  stillMissing.push(sid);
                }
              }
              if (stillMissing.length === 0) return [];
              fresh.supersedes = fresh.supersedes.filter((s) => !stillMissing.includes(s));
              await kv.set(KV.memories, fresh.id, fresh);
              return stillMissing;
            });
            for (const sid of dropped) {
              details.push(`Dropped missing ${sid} from the supersedes list of memory "${memory.title}" (${memory.id})`);
              fixed++;
            }
            skipped += missing.length - dropped.length;
          }
          const { next } = analyzeVersions(listed);
          for (const memory of listed) {
            const successor = next.get(memory.id);
            if (!isLatestEligible(memory) || !successor) continue;
            if (dryRun) {
              details.push(
                `[dry-run] Would set isLatest=false on memory "${memory.title}" (${memory.id})`,
              );
              fixed++;
              continue;
            }
            const didFix = await withMemoryLocks([memory.id, successor], async () => {
              const fresh = await kv.get<Memory>(KV.memories, memory.id);
              if (!fresh || !isLatestEligible(fresh)) return false;
              // Deletion can shorten a chain while we wait for a lock. No
              // writer can interleave the final synchronous walk and commit.
              let id = fresh.id;
              while (next.has(id)) {
                const childId = next.get(id)!;
                const child = kv.store.get(KV.memories, childId) as Memory | null;
                if (!child || child.id !== childId || !Array.isArray(child.supersedes) || !child.supersedes.includes(id)) return false;
                id = child.id;
                if (!next.has(id) && !isLatestEligible(child)) return false;
              }
              fresh.isLatest = false;
              kv.store.transaction(() => writeIndexedMemory(kv.store, fresh));
              return true;
            });
            if (didFix) {
              details.push(
                `Set isLatest=false on memory "${memory.title}" (${memory.id})`,
              );
              fixed++;
            } else {
              skipped++;
            }
          }
        });
      }

      return { success: true, fixed, skipped, details };
    }),
  );
}
