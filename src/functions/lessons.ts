import type { ISdk } from "../runtime/sdk.js";
import type { SqliteState } from "../runtime/state.js";
import type { StateKV } from "../state/kv.js";
import { KV, fingerprintId } from "../state/schema.js";
import type { Lesson } from "../types.js";
import { SearchIndex } from "../state/search-index.js";
import { lessonToObservation } from "../state/memory-utils.js";
import { recordAudit } from "./audit.js";
import { VectorIndex } from "../state/vector-index.js";
import { getEmbeddingProvider } from "./search.js";
import { EMBED_BATCH, clipEmbedInput, embedInputHash } from "../state/index-corpus.js";
import { withKeyedLock, withKeyedLocks } from "../state/keyed-mutex.js";
import { logger } from "../logger.js";
import { flushAccessOrThrow, lastUseMs, normalizeAccessLog } from "./access-tracker.js";
import { currentTraceContext, redactText, withSpan } from "../telemetry/otlp.js";

// Dedicated BM25 index for lessons, with the full records cached
// alongside it. Recall previously listed every lesson from KV and
// substring-matched per query — O(corpus) per call with no term
// weighting. Index and record cache are built lazily from one KV list
// (the same cost a single recall used to pay) and kept current
// incrementally on save and delete. The index supplies the relevance term
// and the record cache keeps recall at zero KV round-trips.
let lessonIndex: SearchIndex | null = null;
const lessonRecords = new Map<string, Lesson>();
let lessonIndexBuild: Promise<void> | null = null;
let lessonIndexGeneration = 0;

export function withLessonLock<T>(id: string, fn: () => Promise<T>): Promise<T> {
  return withKeyedLock(`mem:lesson:${id}`, fn);
}

export function withLessonLocks<T>(ids: readonly string[], fn: () => Promise<T>): Promise<T> {
  return withKeyedLocks(ids.map((id) => `mem:lesson:${id}`), fn);
}

function normalizeProject(project: string | undefined): string | undefined {
  const trimmed = typeof project === "string" ? project.trim() : "";
  return trimmed.length > 0 ? trimmed : undefined;
}

// Lock both the project-scoped ID and the legacy content-only ID so concurrent
// saves, deletes, or prunes cannot race a lookup across ID generations.
function withProjectLesson<T>(
  kv: StateKV,
  project: string | undefined,
  content: string,
  write: (id: string, existing: Lesson | null) => Promise<T>,
): Promise<T | null> {
  const normalized = content.trim().toLowerCase();
  const scopedId = fingerprintId("lsn_v1", JSON.stringify([project, normalized]));
  const legacyId = fingerprintId("lsn", normalized);
  return withLessonLocks([scopedId, legacyId], async () => {
    const scoped = await kv.get<Lesson>(KV.lessons, scopedId);
    if (scoped && normalizeProject(scoped.project) !== project) return null;
    if (scoped) return write(scopedId, scoped);
    const legacy = await kv.get<Lesson>(KV.lessons, legacyId);
    if (legacy && normalizeProject(legacy.project) === project) return write(legacyId, legacy);
    return write(scopedId, null);
  });
}

export function resetLessonIndex(): void {
  lessonIndexGeneration++;
  lessonIndex = null;
  lessonRecords.clear();
  lessonVectorsDirty = true;
  lessonVectorRetryAt = 0;
}

// `vectorsChanged`: a lesson was added or removed, or its indexed text changed,
// so the stored vectors may no longer match. A mutation that leaves the text
// alone (a confidence-only strengthen) must not start a fill that would list
// every lesson to find nothing to embed.
function noteLessonMutation(vectorsChanged: boolean): void {
  if (vectorsChanged) lessonVectorsDirty = true;
  if (!lessonIndex && lessonIndexBuild) resetLessonIndex();
}

// AGENTMEMORY_LESSON_VECTORS=on adds a vector leg to lesson recall, fused with
// the BM25 leg by reciprocal rank; lessons stay their own list. Unset = BM25
// only, as before. The vectors sit in their own in-memory index, never the
// memory index, and persist in KV.lessonVectors with the hash of the embedded
// text, so a restart re-embeds only what changed. A fill starts on the first
// save or recall after any lesson change and never blocks that call. A gated
// recall does wait for the stored vectors to load, so its first search after a
// restart can still measure similarity.
const lessonVectorIndex = new VectorIndex();
const lessonVectorHash = new Map<string, string>();
let lessonVectorsLoaded = false;
let lessonVectorGeneration = 0;
let lessonVectorsDirty = true;
let lessonVectorFillFailed = false;
// A failed fill is not retried before this time, so a provider outage costs one
// attempt per window and not one per recall.
const LESSON_FILL_RETRY_MS = 30_000;
let lessonVectorRetryAt = 0;
let lessonVectorFill: Promise<void> | null = null;
let lessonPruning = 0;

type StoredLessonVector = { id: string; hash: string; vec: string };

function lessonVectorsOn(): boolean {
  return process.env["AGENTMEMORY_LESSON_VECTORS"] === "on";
}

export function lessonEmbedText(l: Lesson): string {
  const parts = [l.content];
  if (l.context) parts.push(l.context);
  const project = l.project?.trim();
  if (project) parts.push(`project: ${project}`);
  const tags = (l.tags ?? []).map((t) => t.trim()).filter((t) => t.length > 0);
  if (tags.length > 0) parts.push(`tags: ${tags.join(", ")}`);
  return clipEmbedInput(parts.join("\n"));
}

// The embedding model's revision changed (watchEmbeddingRevision has marked the
// stored rows stale). A cosine against an old vector means nothing to an
// absolute threshold, so the old vectors go now: until the fill reaches a lesson
// it counts as having no vector. What a running fill embedded is dropped too.
export function invalidateLessonVectors(kv: StateKV): void {
  lessonVectorGeneration++;
  lessonVectorIndex.clear();
  lessonVectorHash.clear();
  lessonVectorsDirty = true;
  lessonVectorRetryAt = 0;
  void (lessonVectorFill ?? Promise.resolve()).then(() => scheduleLessonVectorFill(kv));
}

function evictLessonVector(id: string): void {
  lessonVectorIndex.remove(id);
  lessonVectorHash.delete(id);
}

// Save, import and tombstone all publish the same caches after the outer commit.
export function writeLesson(s: SqliteState, lesson: Lesson, textChanged = true): void {
  const { id, deleted } = lesson;
  const doc = !deleted && textChanged ? lessonToObservation(lesson) : null;
  s.transaction(() => {
    s.set(KV.lessons, id, lesson);
    if (textChanged || deleted) s.delete(KV.lessonVectors, id);
    if (deleted) s.delete(KV.accessLog, id);
    s.afterCommit(() => {
      if (textChanged || deleted) evictLessonVector(id);
      if (deleted) {
        lessonRecords.delete(id);
        lessonIndex?.remove(id);
      } else {
        lessonRecords.set(id, lesson);
        if (doc) lessonIndex?.add(doc);
      }
      noteLessonMutation(!deleted && textChanged);
    });
  });
}

const orphanVectors = new Set<string>();

function loadStoredLessonVectors(kv: StateKV, dimensions: number): void {
  if (lessonVectorsLoaded) return;
  // A restore can evict even a matching vector. Publish the SQLite snapshot
  // before yielding so an eviction can never be undone by this initial load.
  const rows = kv.store.list(KV.lessonVectors) as StoredLessonVector[];
  for (const r of rows) {
    if (!r || typeof r.id !== "string") continue;
    const live = kv.store.get(KV.lessons, r.id) as Lesson | null;
    if (!live || live.deleted) {
      orphanVectors.add(r.id);
      continue;
    }
    if (!r.hash || typeof r.vec !== "string") continue;
    try {
      if (r.hash !== embedInputHash(lessonEmbedText(live))) continue;
    } catch {
      continue;
    }
    const b = Buffer.from(r.vec, "base64");
    if (b.length !== dimensions * Float32Array.BYTES_PER_ELEMENT) continue;
    const v = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
    if (!v.every(Number.isFinite)) continue;
    lessonVectorIndex.add(r.id, "lesson", v);
    lessonVectorHash.set(r.id, r.hash);
  }
  lessonVectorsLoaded = true;
}

async function fillLessonVectors(kv: StateKV): Promise<void> {
  const ep = getEmbeddingProvider();
  if (!ep) return;
  const generation = lessonVectorGeneration;
  loadStoredLessonVectors(kv, ep.dimensions);
  const live = (await kv.list<Lesson>(KV.lessons)).filter((l) => !l.deleted);
  const liveIds = new Set(live.map((l) => l.id));
  for (const id of lessonVectorHash.keys()) if (!liveIds.has(id)) orphanVectors.add(id);
  const orphanIds = [...orphanVectors];
  if (orphanIds.length > 0) {
    await withLessonLocks(orphanIds, async () => {
      const orphans: Array<{ scope: string; key: string }> = [];
      for (const id of orphanIds) {
        const still = await kv.get<Lesson>(KV.lessons, id);
        if (still && !still.deleted) continue;
        orphans.push({ scope: KV.lessonVectors, key: id });
      }
      if (orphans.length > 0) await kv.deleteMany(orphans);
      for (const { key } of orphans) evictLessonVector(key);
      for (const id of orphanIds) orphanVectors.delete(id);
    });
  }
  let missing = 0;
  const todo = live.filter((l) => {
    try {
      return lessonVectorHash.get(l.id) !== embedInputHash(lessonEmbedText(l));
    } catch {
      missing++;
      return false;
    }
  });
  for (let i = 0; i < todo.length; i += EMBED_BATCH) {
    const batch = todo.slice(i, i + EMBED_BATCH);
    const texts = batch.map(lessonEmbedText);
    if (generation !== lessonVectorGeneration) return;
    const vecs = await ep.embedBatch(texts);
    if (generation !== lessonVectorGeneration) return;
    if (vecs.length !== batch.length) throw new Error("lesson embedding count mismatch");
    const candidates: Array<{ id: string; hash: string; v: Float32Array }> = [];
    for (let j = 0; j < batch.length; j++) {
      const v = vecs[j];
      if (!v || v.length !== ep.dimensions || !v.every(Number.isFinite)) {
        missing++;
        continue;
      }
      candidates.push({ id: batch[j].id, hash: embedInputHash(texts[j]), v });
    }
    if (candidates.length === 0) continue;
    const invalidated = await withLessonLocks(
      candidates.map((c) => c.id),
      async () => {
        if (generation !== lessonVectorGeneration) return true;
        const kept: Array<{ id: string; hash: string; v: Float32Array }> = [];
        for (const c of candidates) {
          // A prune, delete, or text edit during the embed call must not get a stale vector back.
          const still = await kv.get<Lesson>(KV.lessons, c.id);
          if (!still || still.deleted || embedInputHash(lessonEmbedText(still)) !== c.hash) continue;
          kept.push(c);
        }
        // A revision change seen at any await above voids this batch, so nothing
        // may wait between this check and the index holding the vectors.
        if (generation !== lessonVectorGeneration) return true;
        if (kept.length === 0) return false;
        const rows: Array<{ key: string; value: StoredLessonVector }> = [];
        for (const { id, hash, v } of kept) {
          rows.push({
            key: id,
            value: { id, hash, vec: Buffer.from(v.buffer, v.byteOffset, v.byteLength).toString("base64") },
          });
        }
        kv.store.setMany(KV.lessonVectors, rows);
        for (const { id, hash, v } of kept) {
          lessonVectorIndex.add(id, "lesson", v);
          lessonVectorHash.set(id, hash);
        }
        return false;
      },
    );
    if (invalidated) return;
  }
  if (missing > 0) throw new Error(`the provider returned no usable vector for ${missing} lessons`);
}

function scheduleLessonVectorFill(kv: StateKV): Promise<void> | null {
  if (!getEmbeddingProvider() || !lessonVectorsOn() || !lessonVectorsDirty || lessonVectorFill || lessonPruning) return lessonVectorFill;
  if (Date.now() < lessonVectorRetryAt) return lessonVectorFill;
  lessonVectorsDirty = false;
  lessonVectorFill = fillLessonVectors(kv)
    .then(() => {
      lessonVectorFillFailed = false;
    })
    .catch((err) => {
      lessonVectorsDirty = true;
      lessonVectorFillFailed = true;
      lessonVectorRetryAt = Date.now() + LESSON_FILL_RETRY_MS;
      logger.warn("lesson vectors: fill failed", {
        error: err instanceof Error ? err.message : String(err),
      });
    })
    .finally(() => {
      lessonVectorFill = null;
      if (!lessonVectorFillFailed && lessonVectorsDirty) void scheduleLessonVectorFill(kv);
    });
  return lessonVectorFill;
}

function lastUse(l: Lesson, accessAt: string): number {
  return lastUseMs([l.createdAt, l.updatedAt, l.lastReinforcedAt, accessAt]) ?? Infinity;
}

// Pruning waits for any running fill. Each committed deletion removes the
// lesson, its access time and its vector before the caches drop the id.
type LessonPrune = { idle: string[]; purged: string[] };

export async function pruneLessons(kv: StateKV, cutoff: number, dryRun: boolean): Promise<LessonPrune> {
  if (dryRun) return pruneLessonsNow(kv, cutoff, true);
  while (lessonVectorFill) await lessonVectorFill;
  lessonPruning++;
  try {
    return await pruneLessonsNow(kv, cutoff, false);
  } finally {
    lessonPruning--;
    void scheduleLessonVectorFill(kv);
  }
}

// `idle`: live lessons unused within the window; `purged`: lessons that were
// already soft-deleted.
async function pruneLessonsNow(kv: StateKV, cutoff: number, dryRun: boolean): Promise<LessonPrune> {
  const pruned: LessonPrune = { idle: [], purged: [] };
  const accessAt = (id: string) => normalizeAccessLog(kv.store.get(KV.accessLog, id))?.lastAt ?? "";
  for (const l of await kv.list<Lesson>(KV.lessons)) {
    if (!l.deleted && lastUse(l, accessAt(l.id)) >= cutoff) continue;
    if (dryRun) {
      (l.deleted ? pruned.purged : pruned.idle).push(l.id);
      continue;
    }
    const outcome = await withLessonLock(l.id, async () => {
      const fresh = await kv.get<Lesson>(KV.lessons, l.id);
      if (!fresh) return null;
      flushAccessOrThrow();
      if (!fresh.deleted && lastUse(fresh, accessAt(l.id)) >= cutoff) return null;
      kv.store.transaction(() => {
        kv.store.delete(KV.lessonVectors, l.id);
        kv.store.delete(KV.accessLog, l.id);
        kv.store.delete(KV.lessons, l.id);
        kv.store.afterCommit(() => {
          lessonRecords.delete(l.id);
          lessonIndex?.remove(l.id);
          evictLessonVector(l.id);
          noteLessonMutation(false);
        });
      });
      return fresh.deleted ? "purged" : "idle";
    });
    if (!outcome) continue;
    recordAudit("delete", "mem::auto-forget", [l.id], {
      resource: "lesson",
      reason: outcome === "purged" ? "soft-deleted lesson purged" : "not used within the idle window",
    });
    (outcome === "purged" ? pruned.purged : pruned.idle).push(l.id);
  }
  return pruned;
}

// For tests: wait for the fill a recall started.
export async function lessonVectorFillDone(): Promise<void> {
  while (lessonVectorFill) await lessonVectorFill;
}

// How many lessons may cover a query for the lexical rule to fire. Above it the
// query terms are too common to justify a match by themselves.
// AGENTMEMORY_LESSON_LEXICAL_CAP=0 turns the rule off.
const DEFAULT_LESSON_LEXICAL_CAP = 50;

function lessonLexicalCap(): number {
  const raw = process.env["AGENTMEMORY_LESSON_LEXICAL_CAP"];
  const cap = raw === undefined || raw === "" ? DEFAULT_LESSON_LEXICAL_CAP : Number(raw);
  return Number.isFinite(cap) && cap >= 0 ? cap : DEFAULT_LESSON_LEXICAL_CAP;
}

// Middle conjunction gate: admits a lesson whose cosine sits in
// [conjunctionMinSimilarity, minSimilarity) when it also matches at least
// LESSON_CONJUNCTION_MIN_TOKENS distinct rare query tokens (df <= lexicalCap).
// AGENTMEMORY_LESSON_CONJUNCTION_MIN_SIMILARITY=0 turns the conjunction gate off.
const DEFAULT_LESSON_CONJUNCTION_MIN_SIMILARITY = 0.40;
const LESSON_CONJUNCTION_MIN_TOKENS = 2;

function lessonConjunctionMinSimilarity(): number {
  const raw = process.env["AGENTMEMORY_LESSON_CONJUNCTION_MIN_SIMILARITY"];
  const val = raw === undefined || raw === "" ? DEFAULT_LESSON_CONJUNCTION_MIN_SIMILARITY : Number(raw);
  return Number.isFinite(val) && val >= 0 ? val : DEFAULT_LESSON_CONJUNCTION_MIN_SIMILARITY;
}

// What a degraded gated recall shows: enough to keep an outage useful, little
// enough not to pass for a result.
const LESSON_OUTAGE_LIMIT = 3;

// Lessons awaiting a vector that still count as a normal state: the last few
// saves, which the fill is already on. Beyond this the gate is not measuring
// most of what it would show: a re-embed, or a fill that has not caught up.
const LESSON_UNMEASURED_TOLERANCE = 10;

function unmeasuredLessons(): number {
  let n = 0;
  for (const id of lessonRecords.keys()) if (!lessonVectorHash.has(id)) n++;
  return n;
}

type LessonRelevance = {
  // BM25 relevance (score over the top score) or, with the vector leg on and
  // filled, the reciprocal-rank fusion of both legs over the top fused score.
  relevance: Map<string, number>;
  // Cosine of every stored vector against the query; null when the leg could
  // not measure it (off, no provider, a failed load or embed, a query of
  // another length). An empty map means it worked and no lesson has a vector.
  similarity: Map<string, number> | null;
};

async function lessonRelevance(
  kv: StateKV,
  query: string,
  hits: Array<{ obsId: string; score: number }>,
  depth: number,
  gated: boolean,
): Promise<LessonRelevance> {
  const relevance = new Map<string, number>();
  const ep = getEmbeddingProvider();
  let similarity: Map<string, number> | null = null;
  let vhits: Array<{ obsId: string }> = [];
  if (lessonVectorsOn() && ep) {
    try {
      if (gated) loadStoredLessonVectors(kv, ep.dimensions);
      if (gated || lessonVectorIndex.size > 0) {
        const q = await ep.embed(query);
        // A query of another length scores 0 everywhere; a 0 is no match.
        if (q.length === (lessonVectorIndex.dims ?? ep.dimensions)) {
          const all = lessonVectorIndex.search(q, lessonVectorIndex.size);
          similarity = new Map(all.map((h) => [h.obsId, h.score]));
          vhits = all.slice(0, depth).filter((h) => h.score > 0);
        }
      }
    } catch (err) {
      logger.warn("lesson vectors: query embed failed, BM25 only", {
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }
  if (vhits.length === 0) {
    const max = hits.length > 0 ? hits[0].score : 0;
    for (const h of hits) relevance.set(h.obsId, max > 0 ? h.score / max : 0);
    return { relevance, similarity };
  }
  for (const leg of [hits, vhits]) {
    leg.forEach((h, i) => relevance.set(h.obsId, (relevance.get(h.obsId) ?? 0) + 1 / (61 + i)));
  }
  const max = Math.max(...relevance.values());
  for (const [id, s] of relevance) relevance.set(id, s / max);
  return { relevance, similarity };
}

async function ensureLessonIndex(kv: StateKV): Promise<SearchIndex> {
  if (lessonIndex) return lessonIndex;
  if (!lessonIndexBuild) {
    const generation = lessonIndexGeneration;
    lessonIndexBuild = (async () => {
      const idx = new SearchIndex();
      const all = await kv.list<Lesson>(KV.lessons);
      if (generation !== lessonIndexGeneration) return;
      for (const l of all) {
        if (!l || l.deleted) continue;
        try {
          idx.add(lessonToObservation(l));
          lessonRecords.set(l.id, l);
        } catch (err) {
          logger.warn("lesson index: row not indexable, skipped", {
            id: l.id,
            error: err instanceof Error ? err.message : String(err),
          });
        }
      }
      lessonIndex = idx;
    })().finally(() => {
      lessonIndexBuild = null;
    });
  }
  await lessonIndexBuild;
  return lessonIndex ?? ensureLessonIndex(kv);
}

function reinforceLesson(lesson: Lesson): void {
  const now = new Date().toISOString();
  lesson.reinforcements++;
  lesson.confidence = Math.min(
    1.0,
    lesson.confidence + 0.1 * (1 - lesson.confidence),
  );
  lesson.lastReinforcedAt = now;
  lesson.updatedAt = now;
}

type RecalledLesson = Lesson & { score: number; similarity?: number; lexical?: true };

type LessonRecallResult =
  | { success: false; error: string }
  | { success: true; degraded?: true; lessons: RecalledLesson[] };

export async function recallLessons(
  kv: StateKV,
  data: {
    query: string;
    project?: string;
    limit?: number;
    // Set by smart-search: a lesson qualifies only by how well it matches the
    // query, measured the same way for every query, and qualifiers rank by
    // relevance. Unset: nothing is gated and confidence x relevance x recency
    // ranks them.
    minSimilarity?: number;
  },
): Promise<LessonRecallResult> {
  if (typeof data.query !== "string" || !data.query.trim()) {
    return { success: false, error: "query is required" };
  }

  const minSimilarity =
    typeof data.minSimilarity === "number" && Number.isFinite(data.minSimilarity) ? data.minSimilarity : null;
  const gated = minSimilarity !== null;
  const minConfidence = gated ? 0 : 0.1;
  const limit =
    typeof data.limit === "number" && Number.isFinite(data.limit)
      ? Math.min(100, Math.max(1, Math.floor(data.limit)))
      : 10;

  const filterProject = normalizeProject(data.project);

  const run = async (span?: import("../telemetry/otlp.js").SpanHandle): Promise<LessonRecallResult> => {
    const idx = await ensureLessonIndex(kv);
    // A filter runs after scoring, so a filtered recall scores the whole
    // lesson index (it is in memory and small) instead of a fixed window.
    const fetchLimit = filterProject ? Math.max(idx.size, 1) : Math.max(limit * 5, 50);
    const hits = idx.search(data.query, fetchLimit);
    void scheduleLessonVectorFill(kv);
    const { relevance: relevanceById, similarity } = await lessonRelevance(kv, data.query, hits, fetchLimit, gated);

    // Without a similarity measure the gate cannot be applied, and showing
    // everything would hide the outage. The caller records no access for
    // it: a lesson surfaced by this fallback has not been used.
    const unmeasured = gated ? unmeasuredLessons() : 0;
    const degraded =
      gated &&
      (similarity === null ||
        unmeasured > LESSON_UNMEASURED_TOLERANCE ||
        (lessonVectorFillFailed && unmeasured > 0));
    if (degraded) {
      logger.warn("lesson gate: cannot measure similarity, showing the BM25 top hits", {
        limit: LESSON_OUTAGE_LIMIT,
        unmeasured,
        fillFailed: lessonVectorFillFailed,
      });
    }

    const bm25Hits = new Set(hits.map((h) => h.obsId));
    const lexicalCap = lessonLexicalCap();
    const covering = gated && !degraded ? idx.coveringDocs(data.query) : new Set<string>();
    const lexicalHits = covering.size <= lexicalCap ? covering : new Set<string>();
    const conjunctionMin = lessonConjunctionMinSimilarity();
    const conjunctionActive = gated && !degraded && conjunctionMin > 0 && conjunctionMin < minSimilarity;
    const conjunctionLexical = conjunctionActive
      ? idx.rareTokenOverlapDocs(data.query, lexicalCap, LESSON_CONJUNCTION_MIN_TOKENS)
      : new Set<string>();

    const nowMs = Date.now();
    const scored: Array<{ lesson: Lesson; score: number; similarity?: number; lexical: boolean }> = [];
    const qualifiedIds = new Set<string>();
    let topRejectedCosine: number | undefined;
    let topRejectedLessonId: string | undefined;
    let cosineHitsCount = 0;
    let lexicalHitsCount = 0;
    let conjunctionHitsCount = 0;

    for (const id of new Set([...relevanceById.keys(), ...lexicalHits, ...conjunctionLexical])) {
      const relevance = relevanceById.get(id) ?? 0;
      const l = lessonRecords.get(id);
      if (!l || l.deleted || l.confidence < minConfidence) continue;
      if (filterProject && normalizeProject(l.project) !== filterProject) continue;

      const cosine = similarity?.get(id);
      const lexical = lexicalHits.has(id);
      const cosineHit = cosine !== undefined && minSimilarity !== null && cosine >= minSimilarity;
      const conjunction =
        conjunctionActive &&
        cosine !== undefined &&
        cosine >= conjunctionMin &&
        conjunctionLexical.has(id);
      if (gated) {
        // A lesson the fill has not reached yet has no cosine to fail.
        const qualifies = degraded
          ? bm25Hits.has(id)
          : lexical || conjunction || (cosine !== undefined ? cosineHit : bm25Hits.has(id));
        if (!qualifies) {
          if (cosine !== undefined && (topRejectedCosine === undefined || cosine > topRejectedCosine)) {
            topRejectedCosine = cosine;
            topRejectedLessonId = id;
          }
          continue;
        }
        qualifiedIds.add(id);
        if (lexical) lexicalHitsCount++;
        if (cosineHit) cosineHitsCount++;
        if (conjunction && !cosineHit && !lexical) conjunctionHitsCount++;
        scored.push({ lesson: l, score: relevance, similarity: cosine, lexical });
        continue;
      }

      const refMs = Date.parse(l.lastReinforcedAt || l.createdAt);
      const daysSinceReinforced = Number.isFinite(refMs)
        ? Math.max(0, (nowMs - refMs) / (1000 * 60 * 60 * 24))
        : 0;
      const recencyBoost = 1 / (1 + daysSinceReinforced * 0.01);
      scored.push({ lesson: l, score: l.confidence * relevance * recencyBoost, lexical: false });
    }

    // Also inspect stored lesson similarities outside the candidate pool when nothing qualified,
    // so near-misses just below minSimilarity are still captured for threshold tuning.
    if (span && gated && !degraded && similarity) {
      for (const [id, cosine] of similarity) {
        if (cosine >= minSimilarity || qualifiedIds.has(id)) continue;
        const l = lessonRecords.get(id);
        if (!l || l.deleted || l.confidence < minConfidence) continue;
        if (filterProject && normalizeProject(l.project) !== filterProject) continue;
        if (topRejectedCosine === undefined || cosine > topRejectedCosine) {
          topRejectedCosine = cosine;
          topRejectedLessonId = id;
        }
      }
    }

    scored.sort(
      (a, b) =>
        b.score - a.score ||
        (a.lesson.id < b.lesson.id ? -1 : a.lesson.id > b.lesson.id ? 1 : 0),
    );

    const returned = scored.slice(0, degraded ? Math.min(limit, LESSON_OUTAGE_LIMIT) : limit);
    if (span) {
      span.setMeta("gated", gated);
      if (minSimilarity !== null) span.setMeta("minSimilarity", minSimilarity);
      if (conjunctionActive) span.setMeta("conjunctionMinSimilarity", conjunctionMin);
      span.setMeta("lessonsReturned", returned.length);
      span.setMeta("lessonsDegraded", degraded);
      span.setMeta("lexicalHitsCount", lexicalHitsCount);
      span.setMeta("conjunctionHitsCount", conjunctionHitsCount);
      span.setMeta("cosineHitsCount", cosineHitsCount);
      if (topRejectedCosine !== undefined) {
        span.setMeta("topRejectedCosine", Math.round(topRejectedCosine * 10000) / 10000);
        span.setMeta("topRejectedLessonId", topRejectedLessonId);
      }
      if (degraded) span.setLevel("WARNING", "lesson gate degraded");
      span.setOutput({
        lessonsReturned: returned.length,
        lessonIds: returned.map((s) => s.lesson.id),
      });
    }

    return {
      success: true,
      ...(degraded && { degraded: true }),
      lessons: returned.map((s) => ({
        ...s.lesson,
        score: Math.round(s.score * 1000) / 1000,
        ...(s.similarity !== undefined && { similarity: Math.round(s.similarity * 10000) / 10000 }),
        ...(s.lexical && { lexical: true }),
      })),
    };
  };

  if (!currentTraceContext()) return run();
  return withSpan(
    {
      name: "agentmemory.lesson_recall",
      type: "retriever",
      input: { query: redactText(data.query), limit, gated, minSimilarity },
    },
    (span) => run(span),
  );
}

export function registerLessonsFunctions(sdk: ISdk, kv: StateKV): void {
  sdk.registerFunction("mem::lesson-save",
    async (data: {
      content: string;
      context?: string;
      confidence?: number;
      project?: string;
      tags?: string[];
    }) => {
      if (!data.content?.trim()) {
        return { success: false, error: "content is required" };
      }

      const project = normalizeProject(data.project);
      const result = await withProjectLesson(kv, project, data.content, async (id, existing) => {
        if (existing && !existing.deleted) {
          reinforceLesson(existing);
          let indexedTextChanged = false;
          const trimmedContext = data.context?.trim();
          if (trimmedContext && !existing.context) {
            existing.context = trimmedContext;
            indexedTextChanged = true;
          }
          writeLesson(kv.store, existing, indexedTextChanged);
          if (indexedTextChanged) void scheduleLessonVectorFill(kv);

          return {
            success: true,
            action: "strengthened",
            lesson: existing,
          };
        }

        const confidence =
          typeof data.confidence === "number" &&
          data.confidence >= 0 &&
          data.confidence <= 1
            ? data.confidence
            : 0.5;

        const now = new Date().toISOString();
        const lesson: Lesson = {
          id,
          content: data.content.trim(),
          context: data.context?.trim() || "",
          confidence,
          reinforcements: 0,
          project,
          tags: data.tags || [],
          createdAt: now,
          updatedAt: now,
        };

        writeLesson(kv.store, lesson);
        void scheduleLessonVectorFill(kv);

        return { success: true, action: "created", lesson };
      });
      return result ?? { success: false, error: "lesson ID belongs to a different project" };
    },
  );

  sdk.registerFunction("mem::lesson-delete",
    async (data: { lessonId: string }) => {
      if (!data.lessonId) {
        return { success: false, error: "lessonId is required" };
      }

      const lesson = await withLessonLock(data.lessonId, async () => {
        const current = await kv.get<Lesson>(KV.lessons, data.lessonId);
        if (!current || current.deleted) return null;

        current.deleted = true;
        current.updatedAt = new Date().toISOString();

        writeLesson(kv.store, current);
        return current;
      });
      if (!lesson) {
        return { success: false, error: "lesson not found" };
      }

      recordAudit("lesson_delete", "mem::lesson-delete", [lesson.id]);

      return { success: true, lesson };
    },
  );
}
