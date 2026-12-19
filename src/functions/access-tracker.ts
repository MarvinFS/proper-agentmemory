import { KV } from "../state/schema.js";
import { logger } from "../logger.js";
import type { SqliteState } from "../runtime/state.js";

// The only consumer of the access log is the idle rule (AGENTMEMORY_IDLE_DAYS),
// and it reads `lastAt` alone: rows written by older builds also carry `count`
// and `recent`, which nothing reads.
export interface AccessLog {
  memoryId: string;
  lastAt: string;
}

// A row as today's flush writes it, or as an older build did (`count` and
// `recent` besides): `{ memoryId, lastAt }` with `lastAt` as a canonical ISO
// date, or null for a row that names no memory or no parseable last use.
export function normalizeAccessLog(raw: unknown): AccessLog | null {
  const { memoryId, lastAt } = (raw ?? {}) as Partial<Record<keyof AccessLog, unknown>>;
  if (typeof memoryId !== "string" || !memoryId || typeof lastAt !== "string") return null;
  const ms = Date.parse(lastAt);
  return Number.isFinite(ms) ? { memoryId, lastAt: new Date(ms).toISOString() } : null;
}

const FLUSH_INTERVAL_MS = 60_000;

let store: SqliteState | null = null;
let timer: ReturnType<typeof setInterval> | null = null;
// id -> time (ms) of its latest use since the last flush.
const pending = new Map<string, number>();

// Set at boot (src/index.ts). A search only notes its hits in `pending`; the
// map is written in one transaction every minute, at shutdown and before an
// auto-forget pass reads the log.
export function initAccessTracker(s: SqliteState): void {
  if (timer) clearInterval(timer);
  store = s;
  // A crash loses up to a minute of touches. Accepted: the idle rule counts days.
  timer = setInterval(flushAccess, FLUSH_INTERVAL_MS);
  timer.unref();
}

// Writes what is pending, then forgets the store: nothing is written after it.
export function stopAccessTracker(): void {
  if (timer) clearInterval(timer);
  timer = null;
  flushAccess();
  store = null;
  pending.clear();
}

export function recordAccessBatch(memoryIds: string[], timestampMs: number = Date.now()): void {
  for (const id of memoryIds) if (id && timestampMs > (pending.get(id) ?? -Infinity)) pending.set(id, timestampMs);
}

export function writeAccessIfNewer(s: SqliteState, row: AccessLog): boolean {
  const stored = normalizeAccessLog(s.get(KV.accessLog, row.memoryId));
  if (stored && Date.parse(stored.lastAt) >= Date.parse(row.lastAt)) return false;
  s.set(KV.accessLog, row.memoryId, row);
  return true;
}

// Keep pending touches until the transaction commits.
export function flushAccess(): boolean {
  const s = store;
  if (!s || pending.size === 0) return true;
  // A nested transaction could still roll back after pending.clear().
  if (s.db.isTransaction) return false;
  try {
    s.transaction(() => {
      for (const [id, ms] of pending) {
        // A hit whose memory or lesson was deleted after the search picked it
        // must not leave an orphan access row behind.
        if (!s.has(KV.memories, id)) {
          const lesson = s.get(KV.lessons, id) as { deleted?: boolean } | null;
          if (!lesson || lesson.deleted) continue;
        }
        writeAccessIfNewer(s, { memoryId: id, lastAt: new Date(ms).toISOString() });
      }
    });
    pending.clear();
    return true;
  } catch (err) {
    logger.warn("access flush failed", {
      pending: pending.size,
      error: err instanceof Error ? err.message : String(err),
    });
    return false;
  }
}

// For a pass that reads the log to decide a delete: a use that could not be
// written must not read as no use, so a failed flush ends the pass, as a failed
// read of the log does.
export function flushAccessOrThrow(): void {
  if (!flushAccess()) throw new Error("access log could not be written: a use not yet on disk would read as idle");
}

// The idle rule's "last use": the latest of the given ISO dates and an access
// time in ms. An unknown date must never qualify a record for idle deletion.
export function lastUseMs(dates: Array<string | undefined>, accessMs?: number): number | null {
  const latest = Math.max(
    ...[...dates.map((d) => (typeof d === "string" ? Date.parse(d) : NaN)), accessMs ?? NaN].filter(Number.isFinite),
  );
  return Number.isFinite(latest) ? latest : null;
}
