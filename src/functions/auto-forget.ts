import type { ISdk } from "../runtime/sdk.js";
import type { Memory } from "../types.js";
import { KV } from "../state/schema.js";
import type { StateKV } from "../state/kv.js";
import { recordAudit } from "./audit.js";
import { deleteMemories } from "./search.js";
import { logger } from "../logger.js";
import { flushAccess, flushAccessOrThrow, lastUseMs, normalizeAccessLog } from "./access-tracker.js";
import { exclusiveMaintenance } from "./maintenance-guard.js";
import { pruneLessons } from "./lessons.js";

const MS_PER_DAY = 24 * 60 * 60 * 1000;

interface AutoForgetResult {
  replacedDeleted: string[];
  idleDeleted: string[];
  idleLessonsDeleted: string[];
  softDeletedLessonsPurged: string[];
  dryRun: boolean;
}

// One audit entry per deleted memory, written right after its delete.
const auditEach = (reason: string) => ({
  each: (id: string) => recordAudit("delete", "mem::auto-forget", [id], { resource: "memory", reason }),
});

export function registerAutoForgetFunction(sdk: ISdk, kv: StateKV): void {
  sdk.registerFunction("mem::auto-forget", exclusiveMaintenance(kv.store, "auto-forget",
    async (data: { dryRun?: boolean }): Promise<AutoForgetResult> => {
      const dryRun = data?.dryRun ?? false;
      const now = Date.now();
      const idleDays = Number(process.env["AGENTMEMORY_IDLE_DAYS"]);
      if (idleDays > 0) flushAccessOrThrow();
      else flushAccess();

      const result: AutoForgetResult = {
        replacedDeleted: [],
        idleDeleted: [],
        idleLessonsDeleted: [],
        softDeletedLessonsPurged: [],
        dryRun,
      };

      const memories = await kv.list<Memory>(KV.memories);
      const deletedIds = new Set<string>();

      // Weekly pruning, run by agentmemory-forget.timer through POST auto-forget:
      // AGENTMEMORY_DELETE_REPLACED=on deletes every memory a newer version
      // replaced (isLatest false). Each delete step, this one included, goes
      // through deleteMemories: every row is audited right after its delete, and
      // the ids the step deleted are dropped from the newer versions' supersedes
      // lists even when the step fails part way, because no later pass has those
      // ids.
      // AGENTMEMORY_IDLE_DAYS=N deletes a current memory
      // not used for N days: its last use is the latest of createdAt,
      // updatedAt and the access log's lastAt, which every search hit and
      // every expandIds open updates (written within a minute, and at the start
      // of this pass). Lessons get the same idle rule
      // (idleLessonsDeleted), and soft-deleted lessons are purged
      // (softDeletedLessonsPurged), both by pruneLessons. Each record is
      // re-read right before its delete, so a restore or a use during the
      // pass keeps it; an access read or a flush of the log that fails throws and
      // ends the pass.
      // Unset = nothing of this runs.
      if (process.env["AGENTMEMORY_DELETE_REPLACED"] === "on") {
        await deleteMemories(
          kv,
          async (remove) => {
            for (const mem of memories) {
              if (mem.isLatest !== false || deletedIds.has(mem.id)) continue;
              if (!dryRun && !(await remove(mem.id, (fresh) => fresh.isLatest === false))) continue;
              result.replacedDeleted.push(mem.id);
              deletedIds.add(mem.id);
            }
          },
          auditEach("replaced by a newer version"),
        );
      }

      if (idleDays > 0) {
        const cutoff = now - idleDays * MS_PER_DAY;
        const lastAt = new Map<string, number>();
        for (const row of await kv.list(KV.accessLog)) {
          const a = normalizeAccessLog(row);
          if (a) lastAt.set(a.memoryId, Date.parse(a.lastAt));
        }
        const lastUse = (m: Memory, access: number | undefined) =>
          lastUseMs([m.createdAt, m.updatedAt], access);
        await deleteMemories(
          kv,
          async (remove) => {
            for (const mem of memories) {
              if (mem.isLatest === false || deletedIds.has(mem.id)) continue;
              if ((lastUse(mem, lastAt.get(mem.id)) ?? Infinity) >= cutoff) continue;
              if (!dryRun) {
                const removed = await remove(mem.id, (fresh) => {
                  flushAccessOrThrow();
                  const access = normalizeAccessLog(kv.store.get(KV.accessLog, mem.id));
                  return fresh.isLatest !== false && (lastUse(fresh, Date.parse(access?.lastAt ?? "")) ?? Infinity) < cutoff;
                });
                if (!removed) continue;
              }
              result.idleDeleted.push(mem.id);
              deletedIds.add(mem.id);
            }
          },
          auditEach(`not used for ${idleDays} days`),
        );
        const lessons = await pruneLessons(kv, cutoff, dryRun);
        result.idleLessonsDeleted = lessons.idle;
        result.softDeletedLessonsPurged = lessons.purged;
      }

      logger.info("Auto-forget complete", {
        replacedDeleted: result.replacedDeleted.length,
        idleDeleted: result.idleDeleted.length,
        idleLessonsDeleted: result.idleLessonsDeleted.length,
        softDeletedLessonsPurged: result.softDeletedLessonsPurged.length,
        dryRun,
      });
      return result;
    }),
  );
}
