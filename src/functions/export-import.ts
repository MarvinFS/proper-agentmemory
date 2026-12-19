import type { ISdk } from "../runtime/sdk.js";
import type { SqliteState } from "../runtime/state.js";
import type { Lesson, Memory } from "../types.js";
import { KV } from "../state/schema.js";
import { analyzeVersions } from "../state/versions.js";
import { exclusiveMaintenance } from "./maintenance-guard.js";
import { withMemoryLocks, withVersionLock } from "../state/memory-utils.js";
import { logger } from "../logger.js";
import { VERSION } from "../version.js";
import { flushAccessOrThrow, normalizeAccessLog, writeAccessIfNewer, type AccessLog } from "./access-tracker.js";
import { recordAudit } from "./audit.js";
import { writeLesson, withLessonLocks } from "./lessons.js";
import { writeIndexedMemory } from "./search.js";

// Every 0.x or 1.x export this daemon or an upstream release before it wrote.
// Older files also carry relations, sessions, observations and graph
// collections; those are ignored on import.
const SUPPORTED_VERSION = /^(?:0|1)\.\d+\.\d+$/;

const LIMITS = { memories: 50_000, lessons: 50_000, accessLogs: 100_000 } as const;

// Rows per transaction and per turn of the event loop.
const CHUNK = 100;

const fail = (error: string) => ({ success: false as const, error });

function* chunks<T>(rows: readonly T[]): Generator<T[]> {
  for (let i = 0; i < rows.length; i += CHUNK) yield rows.slice(i, i + CHUNK);
}

const nextTurn = () => new Promise<void>((resolve) => setImmediate(resolve));

function validId(id: string, lesson: boolean): boolean {
  return !!id && id.trim() === id && !/[#,]/.test(id) && id.startsWith("lsn_") === lesson;
}

function rowProblem(rows: unknown[], what: "memory" | "lesson"): string | null {
  const seen = new Set<string>();
  const arrayFields = what === "memory" ? ["concepts", "files", "sessionIds", "supersedes"] : ["tags"];
  for (const row of rows) {
    const rec = (row ?? {}) as Record<string, unknown>;
    const { id, content } = rec;
    if (typeof id !== "string" || !id || typeof content !== "string") {
      return `every ${what} needs a string id and a string content`;
    }
    if (id.includes("#")) return "a " + what + " id must not contain #";
    if (!validId(id, what === "lesson")) return `invalid ${what} id`;
    if (!content.trim()) return `${what} ${id} has empty content`;
    for (const field of arrayFields) {
      if (rec[field] !== undefined && !Array.isArray(rec[field])) {
        return `${what} ${id} has non-array ${field}`;
      }
      const values = rec[field] as unknown[] | undefined;
      if (values?.some((v) => typeof v !== "string" || (field === "supersedes" && !validId(v, false)))) {
        return `${what} ${id} has invalid ${field}`;
      }
    }
    for (const key of ["createdAt", "updatedAt", ...(what === "lesson" ? ["lastReinforcedAt"] : [])]) {
      const date = rec[key];
      if (date === undefined && key === "lastReinforcedAt") continue;
      if (typeof date !== "string" || !Number.isFinite(Date.parse(date))) return `${what} ${id} has invalid ${key}`;
    }
    for (const key of what === "memory" ? ["type", "agentId", "project"] : ["context", "project"]) {
      if (rec[key] !== undefined && typeof rec[key] !== "string") return `${what} ${id} has invalid ${key}`;
    }
    if (what === "memory") {
      if (typeof rec.title !== "string" || !rec.title.trim()) return `memory ${id} has invalid title`;
      if (rec.isLatest !== undefined && typeof rec.isLatest !== "boolean") return `memory ${id} has invalid isLatest`;
      if (rec.version !== undefined && (!Number.isSafeInteger(rec.version) || Number(rec.version) < 1)) return `memory ${id} has invalid version`;
      if (rec.strength !== undefined && !Number.isFinite(rec.strength)) return `memory ${id} has invalid strength`;
    } else {
      if (rec.deleted !== undefined && typeof rec.deleted !== "boolean") return `lesson ${id} has invalid deleted flag`;
      if (!Number.isFinite(rec.confidence) || Number(rec.confidence) < 0 || Number(rec.confidence) > 1) return `lesson ${id} has invalid confidence`;
      if (!Number.isSafeInteger(rec.reinforcements) || Number(rec.reinforcements) < 0) return `lesson ${id} has invalid reinforcements`;
    }
    if (seen.has(id)) return `${what} id ${id} appears more than once`;
    seen.add(id);
  }
  return null;
}

// `onMemoriesWritten` runs after an import that wrote memories: their vectors
// are built by the fill pass, which index.ts starts from it.
export function registerExportImportFunction(
  sdk: ISdk,
  state: SqliteState,
  onMemoriesWritten?: () => void,
): void {
  // Nothing awaits, so the three reads are one snapshot.
  sdk.registerFunction("mem::export", async () => {
    flushAccessOrThrow();
    return {
      version: VERSION,
      exportedAt: new Date().toISOString(),
      memories: state.list(KV.memories),
      lessons: state.list(KV.lessons),
      accessLogs: state.list(KV.accessLog).flatMap((raw) => normalizeAccessLog(raw) ?? []),
    };
  });

  const importFile = async (data: { exportData?: unknown; strategy?: unknown }) => {
    const strategy = data?.strategy ?? "merge";
    if (strategy === "replace") return fail("strategy replace is not supported: no single import may wipe the store");
    if (strategy !== "merge" && strategy !== "skip") return fail("strategy must be one of: merge, skip");

    const file = data?.exportData as Record<string, unknown> | null | undefined;
    if (!file || typeof file !== "object" || typeof file.version !== "string") {
      return fail("exportData with string version is required");
    }
    if (!SUPPORTED_VERSION.test(file.version) && file.version !== VERSION) {
      return fail(`Unsupported export version: ${file.version}`);
    }
    for (const [field, max] of Object.entries(LIMITS)) {
      const value = file[field];
      if (value === undefined && field !== "memories") continue;
      if (!Array.isArray(value)) return fail(`${field} must be an array`);
      if (value.length > max) return fail(`Too many ${field} (max ${max})`);
    }
    const memories = file.memories as Memory[];
    const lessons = (file.lessons ?? []) as Lesson[];
    const problem = rowProblem(memories, "memory") ?? rowProblem(lessons, "lesson");
    if (problem) return fail(problem);
    const access = new Map<string, AccessLog>();
    for (const raw of (file.accessLogs ?? []) as unknown[]) {
      const row = normalizeAccessLog(raw);
      if (!row) continue;
      const previous = access.get(row.memoryId);
      if (!previous || Date.parse(previous.lastAt) < Date.parse(row.lastAt)) access.set(row.memoryId, row);
    }

    const stats = { memories: 0, lessons: 0, accessLogs: 0, skipped: 0 };
    function commit<T extends Memory | Lesson>(
      kind: "memories" | "lessons", rows: T[], write: (row: T, stored: T | null) => void,
    ) {
      let written = 0;
      let touches = 0;
      state.transaction(() => {
        for (const row of rows) {
          const stored = state.get(KV[kind], row.id) as T | null;
          if (stored && strategy === "skip") continue;
          write(row, stored);
          written++;
          const use = access.get(row.id);
          const tombstone = kind === "lessons" && "deleted" in row && row.deleted;
          if (use && !tombstone && writeAccessIfNewer(state, use)) touches++;
        }
      });
      stats[kind] += written;
      stats.skipped += rows.length - written;
      stats.accessLogs += touches;
    }

    flushAccessOrThrow();
    let partial = false;
    try {
      const error = await withVersionLock(async () => {
        let pending = memories;
        if (memories.some((m) => m.supersedes?.length)) {
          const effective = new Map((state.list(KV.memories) as Memory[]).map((m) => [m.id, m]));
          // Freeze skip decisions for the graph being validated. A concurrent
          // delete must not cause a previously skipped edge to be installed.
          pending = memories.filter((m) => strategy !== "skip" || !effective.has(m.id));
          stats.skipped += memories.length - pending.length;
          const replacingEdges = pending.some((m) => effective.get(m.id)?.supersedes?.length);
          for (const m of pending) effective.set(m.id, m);
          const { cyclic, newestFirst } = analyzeVersions([...effective.values()]);
          if (pending.some((m) => cyclic.has(m.id))) return "version cycle in imported memories";
          if (replacingEdges && pending.length > CHUNK) {
            // Replace older links first so a partially committed reversal
            // cannot leave the old and new directions in the same graph.
            const order = new Map(newestFirst.map((id, i) => [id, i]));
            pending.sort((a, b) => order.get(b.id)! - order.get(a.id)!);
          }
        }
        for (const chunk of chunks(pending)) {
          await withMemoryLocks(chunk.map((m) => m.id), async () => {
            commit("memories", chunk, (row, stored) => writeIndexedMemory(state, row, stored));
          });
          await nextTurn();
        }
      });
      if (error) return fail(error);
      for (const chunk of chunks(lessons)) {
        await withLessonLocks(chunk.map((l) => l.id), async () => {
          commit("lessons", chunk, (lesson) => writeLesson(state, lesson));
        });
        await nextTurn();
      }
    } catch (error) {
      if (!stats.memories && !stats.lessons) throw error;
      logger.error("Import stopped after committed batches", { ...stats, error: error instanceof Error ? error.message : String(error) });
      partial = true;
    }
    recordAudit("import", "mem::import", [], { strategy, ...stats, ...(partial && { partial }) });
    if (stats.memories) onMemoriesWritten?.();
    if (partial) return {
      success: false, partial, strategy, ...stats,
      error: "Import stopped after the reported rows committed. Check storage and retry the file.",
    };
    return { success: true as const, strategy, ...stats };
  };

  sdk.registerFunction("mem::import", exclusiveMaintenance(state, "import", importFile));
}
