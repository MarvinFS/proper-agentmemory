import type { CompressedObservation, Lesson, Memory } from "../types.js";
import { chunkText } from "./chunker.js";
import type { StateKV } from "./kv.js";
import { KV } from "./schema.js";
import { withKeyedLock, withKeyedLocks } from "./keyed-mutex.js";

// Synthetic sessionId every saved memory is indexed under. Memories live
// in KV.memories, outside any per-session observation scope, so there is
// no real session to attribute them to. Callers that need to recognise
// "this row is a memory, not an observation" key off this.
export const MEMORY_SESSION = "memory";

// A1: is this memory eligible to be surfaced to a caller?
//
// DO NOT "simplify" this to `Boolean(memory.isLatest)` or `memory.isLatest`.
// types.ts declares `isLatest: boolean` as REQUIRED, so a required boolean
// compared against `false` reads like a redundant check - it is not. Rows
// written before the field existed carry NO value at runtime, and the type
// declaration does not retroactively give them one. The corpus is ~2765
// memories of which only ~67 are explicitly demoted; truthiness would hide
// every old row, i.e. suppress the entire corpus to remove 67 rows.
//
// The predicate is therefore total by construction: exclude ONLY rows
// explicitly marked non-latest, treat absent as visible.
export function isLatestEligible(memory: Pick<Memory, "isLatest">): boolean {
  return memory.isLatest !== false;
}

// Resolve an index hit to the memory behind it and the observation-shaped
// record callers receive. The eligibility check MUST run on the Memory:
// memoryToObservation drops isLatest, so a check after coercion has nothing
// left to test. With the A1 filter off, a non-latest memory is still returned.
export async function resolveMemoryHit(
  kv: StateKV,
  id: string,
  filterNonLatest: boolean,
): Promise<ResolvedHit | null> {
  const memory = await kv.get<Memory>(KV.memories, id).catch(() => null);
  if (!memory) return null;
  if (filterNonLatest && !isLatestEligible(memory)) return null;
  return { memory, observation: memoryToObservation(memory) };
}

type ResolvedHit = { memory: Memory; observation: CompressedObservation };

// The smallest batch a filtered walk resolves at once.
const FILTERED_BATCH = 32;

// Resolves ranked index hits in order until `limit` are accepted. Unfiltered,
// each batch is the shortfall: a page whose hits all resolve costs exactly
// `limit` reads, and later batches only cover rows that did not resolve.
// Filtered, a batch is at least FILTERED_BATCH rows and the walk may cover the
// whole ranked list, so a filter whose matches rank low still fills its page;
// each row is read at most once, so the cost is bounded by the list's length.
// Unresolved and rejected rows are skipped, never read again.
export async function fillPage<T extends { obsId: string }>(
  kv: StateKV,
  ranked: readonly T[],
  limit: number,
  accept?: (hit: ResolvedHit) => boolean,
): Promise<Array<{ item: T; hit: ResolvedHit }>> {
  const page: Array<{ item: T; hit: ResolvedHit }> = [];
  let cursor = 0;
  while (cursor < ranked.length && page.length < limit) {
    const shortfall = limit - page.length;
    const batch = ranked.slice(cursor, cursor + (accept ? Math.max(shortfall, FILTERED_BATCH) : shortfall));
    cursor += batch.length;
    const hits = await Promise.all(batch.map((r) => resolveMemoryHit(kv, r.obsId, true)));
    for (let i = 0; i < batch.length && page.length < limit; i++) {
      const hit = hits[i];
      if (!hit || (accept && !accept(hit))) continue;
      page.push({ item: batch[i], hit });
    }
  }
  return page;
}

// Every writer of a memory row takes this lock and re-reads the row under it,
// so a write never puts back a copy read before someone else's change.
export function withMemoryLock<T>(id: string, fn: () => Promise<T>): Promise<T> {
  return withKeyedLock(`mem:memory:${id}`, fn);
}

export function withMemoryLocks<T>(ids: readonly string[], fn: () => Promise<T>): Promise<T> {
  return withKeyedLocks(ids.map((id) => `mem:memory:${id}`), fn);
}

// Held by every writer that creates a version (mem::remember) while
// saveNewVersion re-reads the previous row and writes the new one, and by
// the two repairs of the supersedes lists (dropSupersedesRefs and heal) around
// their listing and rewrites. A version writer is then wholly before such a
// repair, and its row is in the listing, or wholly after it and copies a list
// that is already clean. Order: this lock first, then a memory lock, never the
// other way round. It is not reentrant: nothing that holds it may call a
// function that takes it.
export function withVersionLock<T>(fn: () => Promise<T>): Promise<T> {
  return withKeyedLock("mem:remember", fn);
}

// Re-reads the row under its lock, applies `mutate` and writes it back.
// `mutate` returns false to skip the write. updatedAt stays: a maintenance edit
// is not a use of the memory, and updatedAt counts as a use for the idle rule.
// Resolves to the written row, or null when the row is gone or nothing was
// written.
async function updateMemory(
  kv: StateKV,
  id: string,
  mutate: (memory: Memory) => boolean | void,
): Promise<Memory | null> {
  return withMemoryLock(id, async () => {
    const fresh = await kv.get<Memory>(KV.memories, id);
    if (!fresh || mutate(fresh) === false) return null;
    await kv.set(KV.memories, id, fresh);
    return fresh;
  });
}

// Every delete of a memory calls this afterwards with the ids it removed: a
// newer version keeps the ids it replaced in `supersedes`, and a list that
// names a row that is gone is what mem::diagnose reports as
// memory-missing-supersedes. Only rows that still name one of the ids are
// rewritten, each under its lock with updatedAt left alone (a maintenance edit
// must not count as a use for the idle rule), and a row among the deleted ids
// is skipped. The rows that name an id are looked up here, after the caller's
// deletes, in SQL and not by reading every memory, and the whole pass runs
// under the version lock, so a version being written while the caller deleted
// is either among them or copies a list that is already clean; each row is
// re-read under its own lock, and checked again, before it is rewritten.
// Resolves to the number of rows rewritten.
export async function dropSupersedesRefs(
  kv: StateKV,
  deletedIds: Iterable<string>,
): Promise<number> {
  const gone = new Set(deletedIds);
  if (gone.size === 0) return 0;
  const namesGone = (m: Memory) => Array.isArray(m.supersedes) && m.supersedes.some((s) => gone.has(s));
  return withVersionLock(async () => {
    for (const id of gone) if (kv.store.has(KV.memories, id)) gone.delete(id);
    if (!gone.size) return 0;
    let rewritten = 0;
    for (const id of await kv.keysWithArrayMember(KV.memories, "supersedes", [...gone])) {
      if (gone.has(id)) continue;
      const written = await updateMemory(kv, id, (fresh) => {
        if (!namesGone(fresh)) return false;
        fresh.supersedes = fresh.supersedes!.filter((s) => !gone.has(s));
      });
      if (written) rewritten++;
    }
    return rewritten;
  });
}

// Distinct-date guard for the path that hides one memory behind another on a
// similarity score: `remember` (supersede above 0.7 Jaccard).
//
// Every failure we have measured has the same shape: two RECURRING REPORTS of
// two different days, written from the same template, whose wording collides
// above the threshold. The 2026-07-12 digest ate 2026-07-11 at 0.774, and the
// 07-15 run ate 07-14 at 0.908. Two daily reports of two different days
// are not a paraphrase - they are two facts.
//
// So: if BOTH rows carry ISO dates and they have NO date in common, they are
// about different days and neither may replace the other. Deliberately narrow.
// It does not fire when only one side is dated (a dated note genuinely can
// supersede an undated one), nor when the rows share a date (a same-day
// correction is exactly what supersession is for).
const ISO_DATE = /\b(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b/g;

export function datesIn(text: string): Set<string> {
  const found = new Set<string>();
  for (const m of text.matchAll(ISO_DATE)) found.add(m[0]);
  return found;
}

export function refersToDifferentDates(a: string, b: string): boolean {
  const da = datesIn(a);
  if (da.size === 0) return false;
  const db = datesIn(b);
  if (db.size === 0) return false;
  for (const d of da) if (db.has(d)) return false;
  return true;
}

// Wraps a Memory record in the CompressedObservation shape that
// SearchIndex / VectorIndex / enrichment paths consume: title + content +
// concepts + files, with the saved type in memoryType. The sessionId is
// "memory", or the first session id of a row an older build wrote with one.
// The content sits in both `facts` and `narrative` and BM25 indexes both, so
// the term frequencies and document length depend on it.
export function memoryToObservation(memory: Memory): CompressedObservation {
  return {
    id: memory.id,
    sessionId: memory.sessionIds?.[0] ?? MEMORY_SESSION,
    timestamp: memory.createdAt,
    memoryType: memory.type,
    title: memory.title,
    facts: [memory.content],
    narrative: memory.content,
    concepts: memory.concepts ?? [],
    files: memory.files ?? [],
    // Carry the owning agent through so agent-scoped search filters see
    // memories, not just raw observations. Dropping it made every memory
    // invisible to any agentId-scoped query.
    ...(memory.agentId ? { agentId: memory.agentId } : {}),
  };
}

// Same adapter for lessons, kept beside memoryToObservation so a new
// CompressedObservation field has one obvious place to be threaded
// through both record kinds.
export function lessonToObservation(l: Lesson): CompressedObservation {
  if (l.tags != null && !Array.isArray(l.tags)) {
    throw new TypeError("lesson.tags must be an array");
  }
  return {
    id: l.id,
    sessionId: "lesson",
    timestamp: l.createdAt,
    title: l.content.slice(0, 120),
    facts: [l.content],
    narrative: l.context || "",
    concepts: l.tags ?? [],
    files: [],
  };
}

export function envNumber(key: string, fallback: number): number {
  const raw = process.env[key];
  if (!raw) return fallback;
  const n = Number(raw);
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

/**
 * The vector-index writes for one memory: one job per chunk.
 *
 * Chunk ids are `${memoryId}#${i}` and are only used when the memory
 * actually produced more than one chunk, so a single-chunk memory keeps
 * its bare id. `#` is collision-free against generateId's
 * `prefix_base36_hex`.
 *
 * Every chunk is prefixed with the title and the concepts. Concepts are
 * the hand-curated tags and are invisible to the vector leg otherwise.
 * Files are deliberately excluded: paths are noise to an embedder, and
 * they already reach BM25 via SearchIndex.add.
 */
export function memoryChunkJobs(
  memory: Memory,
): Array<{ id: string; text: string }> {
  const header = chunkHeader(memory);
  const chunks = chunkText(
    memory.content,
    envNumber("AGENTMEMORY_CHUNK_MAX_CHARS", 1200),
    envNumber("AGENTMEMORY_CHUNK_OVERLAP_CHARS", 150),
  );
  return chunks.map((chunk, i) => ({
    id: chunks.length > 1 ? `${memory.id}#${i}` : memory.id,
    text: header + "\n\n" + chunk,
  }));
}

// The title and concepts every chunk of the memory starts with. Throws on a row
// whose `concepts` is neither absent nor a list.
export function chunkHeader(memory: Memory): string {
  return [memory.title, (memory.concepts ?? []).join(", ")]
    .filter((p) => p.length > 0)
    .join(" | ");
}

// Slicing by UTF-16 code unit can cut an astral character (emoji, some CJK
// extensions) mid surrogate pair, leaving a lone high surrogate that renders
// as a replacement glyph. Drop a dangling trailing high surrogate so titles
// and previews stay valid.
export function safeSlice(text: string, length: number): string {
  const sliced = text.slice(0, length);
  return /[\uD800-\uDBFF]$/.test(sliced) ? sliced.slice(0, -1) : sliced;
}
