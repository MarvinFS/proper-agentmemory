import type { ISdk } from "../runtime/sdk.js";
import type {
  CompactLessonResult,
  CompactSearchResult,
  CompressedObservation,
  ExpandedLessonResult,
  ExpandedMemoryResult,
  HybridSearchResult,
  Lesson,
  Memory,
} from "../types.js";
import { envNumber, resolveMemoryHit, safeSlice } from "../state/memory-utils.js";
import { StateKV } from "../state/kv.js";
import { KV } from "../state/schema.js";
import { recordAccessBatch } from "./access-tracker.js";
import { recallLessons } from "./lessons.js";
import { resolveAgentFilter } from "../config.js";
import { logger } from "../logger.js";
import type { HybridSearch } from "../state/hybrid-search.js";

// Compact mode trims each lesson's content for at-a-glance display. Passing
// the lesson id in expandIds returns it in full.
const LESSON_CONTENT_PREVIEW_CHARS = 600;

type SmartSearchFn = (
  query: string,
  limit: number,
  accept?: (observation: CompressedObservation) => boolean,
) => Promise<HybridSearchResult[]>;

// The searchFn the daemon registers. The agent scope reaches the search only
// through `accept`, so this is the one place that must pass it on.
export function hybridSearchFn(hybrid: Pick<HybridSearch, "search">): SmartSearchFn {
  return (query, limit, accept) => hybrid.search(query, limit, accept);
}

// Preserve first-seen order while dropping non-strings, blank entries, and
// repeated IDs so callers do not get duplicate bodies or burn slots of the
// 20-ID cap on repeats.
export function dedupeExpandIds(raw: readonly unknown[]): string[] {
  const unique: string[] = [];
  const seen = new Set<string>();
  for (const id of raw) {
    if (typeof id !== "string") continue;
    const trimmed = id.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    unique.push(trimmed);
  }
  return unique;
}

export function registerSmartSearchFunction(
  sdk: ISdk,
  kv: StateKV,
  searchFn: SmartSearchFn,
): void {
  sdk.registerFunction("mem::smart-search",
    async (data: {
      query?: string;
      expandIds?: string[];
      limit?: number;
      project?: string;
      includeLessons?: boolean;
      // optional per-call agent filter for runtimes routing many
      // roles through one server. "*" opts out of the env-default
      // scope and returns hits from every agent.
      agentId?: string;
    }) => {

      if (data.expandIds && data.expandIds.length > 0) {
        const uniqueIds = dedupeExpandIds(data.expandIds);
        const ids = uniqueIds.slice(0, 20);
        const lessonIds = ids.filter((id) => id.startsWith("lsn_"));
        const memoryIds = ids.filter((id) => !id.startsWith("lsn_"));
        // Lessons carry no agent id, so a lesson-only expand needs no agent scope.
        const filterAgentId =
          memoryIds.length > 0 ? resolveAgentFilter(data.agentId, "mem::smart-search") : undefined;

        const [hits, lessons] = await Promise.all([
          Promise.all(memoryIds.map((id) => resolveMemoryHit(kv, id, false))),
          expandLessons(kv, lessonIds),
        ]);
        const found = hits.flatMap((hit) => (hit ? [hit.memory] : []));
        const scoped = filterAgentId ? found.filter((m) => m.agentId === filterAgentId) : found;

        recordAccessBatch([
          ...scoped.map((m) => m.id),
          ...lessons.map((l) => l.lessonId),
        ]);

        const truncated = uniqueIds.length > 20;
        logger.info("Smart search expanded", {
          requested: data.expandIds.length,
          unique: uniqueIds.length,
          attempted: ids.length,
          returned: scoped.length,
          lessons: lessons.length,
          filteredOutOfScope: found.length - scoped.length,
          truncated,
        });
        return {
          mode: "expanded",
          results: scoped.map(expandedMemory),
          ...(lessonIds.length > 0 && { lessons }),
          truncated,
        };
      }

      const filterAgentId = resolveAgentFilter(data.agentId, "mem::smart-search");

      if (!data.query || typeof data.query !== "string" || !data.query.trim()) {
        return { mode: "compact", results: [], error: "query is required" };
      }

      const limit =
        typeof data.limit === "number" && Number.isFinite(data.limit)
          ? Math.max(1, Math.min(Math.floor(data.limit), 100))
          : 20;
      // Lesson recall stays capped: lessons are denser than raw
      // observations so 10 covers most recall flows. The replica rig widens
      // it to re-cut similarity thresholds offline from one run.
      const lessonLimit = Math.min(limit, envNumber("AGENTMEMORY_LESSON_SEARCH_CAP", 10));
      const includeLessons = data.includeLessons !== false;

      // The indexes do not carry agentId, so the scope is applied to resolved
      // rows inside the search, which keeps walking the pool until the page
      // is full.
      const accept = filterAgentId
        ? (observation: CompressedObservation) => observation.agentId === filterAgentId
        : undefined;

      const [hybridResults, { lessons, degraded: lessonsDegraded }] = await Promise.all([
        searchFn(data.query, limit, accept),
        includeLessons
          ? compactLessonRecall(kv, data.query, lessonLimit, data.project)
          : Promise.resolve({ lessons: [], degraded: false }),
      ]);

      const compact: CompactSearchResult[] = hybridResults.slice(0, limit).map((r) => ({
        obsId: r.observation.id,
        title: r.observation.title,
        ...(r.observation.memoryType ? { memoryType: r.observation.memoryType } : {}),
        score: r.combinedScore,
        timestamp: r.observation.timestamp,
      }));

      // One access batch for the page's memories and lessons. An outage's
      // fallback lessons do not count as use.
      recordAccessBatch([
        ...compact.map((r) => r.obsId),
        ...(lessonsDegraded ? [] : lessons.map((l) => l.lessonId)),
      ]);

      logger.info("Smart search compact", {
        query: data.query,
        results: compact.length,
        lessons: lessons.length,
      });
      const response: {
        mode: "compact";
        results: CompactSearchResult[];
        lessons?: CompactLessonResult[];
        lessonsDegraded?: boolean;
      } = { mode: "compact", results: compact };
      if (includeLessons) response.lessons = lessons;
      if (lessonsDegraded) response.lessonsDegraded = true;
      return response;
    },
  );
}

const expandedMemory = (m: Memory): ExpandedMemoryResult => ({
  obsId: m.id,
  title: m.title,
  memoryType: m.type,
  timestamp: m.createdAt,
  content: m.content,
  concepts: m.concepts,
  files: m.files,
  ...(m.project ? { project: m.project } : {}),
  ...(m.agentId ? { agentId: m.agentId } : {}),
});

// Lessons carry no agent id, so the agent filter does not apply to them.
async function expandLessons(kv: StateKV, ids: string[]): Promise<ExpandedLessonResult[]> {
  const rows = await Promise.all(ids.map((id) => kv.get<Lesson>(KV.lessons, id)));
  return rows
    .filter((l): l is Lesson => !!l && !l.deleted)
    .map((l) => ({
      lessonId: l.id,
      content: l.content,
      context: l.context,
      confidence: l.confidence,
      reinforcements: l.reinforcements,
      createdAt: l.createdAt,
      updatedAt: l.updatedAt,
      project: l.project,
      tags: l.tags ?? [],
    }));
}

async function compactLessonRecall(
  kv: StateKV,
  query: string,
  limit: number,
  project?: string,
): Promise<{ lessons: CompactLessonResult[]; degraded: boolean }> {
  // AGENTMEMORY_LESSON_MIN_SIMILARITY set = the absolute relevance gate of
  // recallLessons decides, and confidence takes no part. Unset = nothing is
  // filtered.
  const minSimilarity = envNumber("AGENTMEMORY_LESSON_MIN_SIMILARITY", 0);
  const gated = minSimilarity > 0;
  try {
    const result = await recallLessons(kv, {
      query,
      limit,
      project,
      ...(gated && { minSimilarity }),
    });
    if (!result.success) return { lessons: [], degraded: gated };
    const lessons = result.lessons.map((l) => ({
      lessonId: l.id,
      content:
        l.content.length > LESSON_CONTENT_PREVIEW_CHARS
          ? safeSlice(l.content, LESSON_CONTENT_PREVIEW_CHARS) + "…"
          : l.content,
      confidence: l.confidence,
      score: l.score,
      ...(l.similarity !== undefined && { similarity: l.similarity }),
      ...(l.lexical && { lexical: true }),
      createdAt: l.createdAt,
      project: l.project,
      tags: l.tags ?? [],
    }));
    return { lessons, degraded: result.degraded === true };
  } catch (err) {
    logger.warn("Smart search: lesson recall failed; returning empty lesson list", {
      error: err instanceof Error ? err.message : String(err),
    });
    return { lessons: [], degraded: gated };
  }
}
