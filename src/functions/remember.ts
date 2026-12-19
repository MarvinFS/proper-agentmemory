import type { ISdk } from "../runtime/sdk.js";
import type { Memory } from "../types.js";
import { KV, generateId, jaccardAgainst } from "../state/schema.js";
import { StateKV } from "../state/kv.js";
import { refersToDifferentDates, safeSlice, withMemoryLocks, withVersionLock } from "../state/memory-utils.js";
import { getSearchIndex, writeIndexedMemory, embedMemoryJobs } from "./search.js";
import { getAgentId, normalizeAgentId, resolveAgentFilter } from "../config.js";
import { logger } from "../logger.js";
import { currentTraceContext, withSpan } from "../telemetry/otlp.js";

// The title remember derives from a memory's content.
const TITLE_CHARS = 80;

// Saves a new version of a memory: under the previous row's lock it re-reads
// that row, and only if it is still current demotes it and writes both in one
// transaction, then moves BM25 and the vector removal over. `build` receives
// the current previous row (null when there is none, it is gone, or it was
// already replaced) and returns the row to save.
// Callers that create versions hold the version lock first, so two of them
// cannot fork one memory, and await `embed` only after releasing it: the
// next save's duplicate check reads BM25, never the vectors, and a stalled
// embedder must not queue every save behind it.
type SaveVersionResult =
  | { ok: true; memory: Memory; previous: Memory | null; embed: () => Promise<void> }
  | { ok: false; error: string };

async function saveNewVersion(
  kv: StateKV,
  id: string,
  previousId: string | undefined,
  build: (previous: Memory | null) => Memory,
  matches: (fresh: Memory) => boolean,
  validatePrevious?: (fresh: Memory | null) => string | null,
): Promise<SaveVersionResult> {
  return withMemoryLocks(previousId ? [id, previousId] : [id], async (): Promise<SaveVersionResult> => {
    const fresh = previousId ? await kv.get<Memory>(KV.memories, previousId) : null;
    if (validatePrevious) {
      const error = validatePrevious(fresh);
      if (error) return { ok: false, error };
    }
    const previous = fresh && fresh.isLatest !== false && (validatePrevious || matches(fresh)) ? fresh : null;
    const memory = build(previous);
    const jobs = kv.store.transaction(() => {
      if (previous) {
        previous.isLatest = false;
        previous.updatedAt = memory.createdAt;
        writeIndexedMemory(kv.store, previous);
      }
      return writeIndexedMemory(kv.store, memory);
    });
    return { ok: true, memory, previous, embed: () => embedMemoryJobs(jobs) };
  });
}

// A busy project or agent can otherwise take all 50 slots before filtering.
async function* candidates(kv: StateKV, content: string, scoped: boolean) {
  const index = getSearchIndex();
  const hits = index.search(content, scoped ? index.size : 50);
  for (let i = 0; i < hits.length; i += 50) {
    const rows = await Promise.all(hits.slice(i, i + 50).map((hit) => kv.get<Memory>(KV.memories, hit.obsId)));
    for (const row of rows) if (row) yield row;
  }
}

export function registerRememberFunction(sdk: ISdk, kv: StateKV): void {
  sdk.registerFunction("mem::remember",
    async (data: {
      content: string;
      type?: string;
      concepts?: string[];
      files?: string[];
      agentId?: string;
      project?: string;
      supersedesId?: string;
    }) => {
      if (
        !data.content ||
        typeof data.content !== "string" ||
        !data.content.trim()
      ) {
        return { success: false, error: "content is required" };
      }
      if (data.files && !Array.isArray(data.files)) {
        return { success: false, error: "files must be an array" };
      }
      if (data.concepts && !Array.isArray(data.concepts)) {
        return { success: false, error: "concepts must be an array" };
      }
      let explicitSupersedesId: string | undefined;
      if (data.supersedesId !== undefined) {
        if (typeof data.supersedesId !== "string" || !data.supersedesId.trim()) {
          return { success: false, error: "supersedesId must be a non-empty string" };
        }
        explicitSupersedesId = data.supersedesId.trim();
        if (explicitSupersedesId.startsWith("lsn_")) {
          return {
            success: false,
            error: `supersedesId must reference a memory (mem_*), not a lesson: ${explicitSupersedesId}`,
          };
        }
      }
      const validTypes = new Set([
        "pattern",
        "preference",
        "architecture",
        "bug",
        "workflow",
        "fact",
      ]);
      const memType = validTypes.has(data.type || "")
        ? (data.type as Memory["type"])
        : "fact";

      const filterAgentId = resolveAgentFilter(data.agentId, "mem::remember", { allowWildcard: false });
      const callAgentId = normalizeAgentId(data.agentId) ?? getAgentId();

      const now = new Date().toISOString();
      // Normalize project early so every subsequent comparison and storage
      // operation uses the same cleaned value. Raw data.project must not be
      // referenced below this point.
      const project =
        typeof data.project === "string" && data.project.trim().length > 0
          ? data.project.trim()
          : undefined;

      let refusedAcrossDates = false;
      let candidatesChecked = 0;
      const { response, embed, dedupMeta } = await withVersionLock(async () => {
        let supersededId: string | undefined = explicitSupersedesId;
        // Track the closest sub-threshold match: not similar enough to
        // supersede, but similar enough that the caller may want to
        // consolidate. Reported back as a hint; never acted on here.
        let nearMatch: { id: string; title: string; similarity: number } | undefined;

        // Legacy rows without a project remain visible across projects.
        const eligible = (row: Memory) =>
          row.isLatest !== false && typeof row.content === "string" &&
          (!filterAgentId || row.agentId === filterAgentId) &&
          (!project || !row.project || row.project === project);
        const similarityTo = jaccardAgainst(data.content.toLowerCase());
        if (!explicitSupersedesId) {
          for await (const existing of candidates(kv, data.content, !!(filterAgentId || project))) {
            if (!eligible(existing)) continue;
            candidatesChecked++;
            const similarity = similarityTo(existing.content.toLowerCase());
            if (
              similarity > 0.7 &&
              refersToDifferentDates(data.content, existing.content)
            ) {
              // Daily reports can share a template across dates. Keep looking
              // for a valid candidate farther down the list.
              refusedAcrossDates = true;
              logger.info("remember: refusing to supersede across dates", {
                candidateId: existing.id,
                similarity,
              });
            } else if (similarity > 0.7) {
              supersededId = existing.id;
              break;
            } else if (
              similarity > 0.4 &&
              (!nearMatch || similarity > nearMatch.similarity)
            ) {
              nearMatch = { id: existing.id, title: existing.title, similarity };
            }
            if (candidatesChecked >= 50) break;
          }
        }

        const validateExplicitTarget = (fresh: Memory | null): string | null => {
          if (!fresh) {
            return `supersedesId not found: ${explicitSupersedesId}`;
          }
          if (filterAgentId && fresh.agentId !== filterAgentId) {
            return `supersedesId is outside current agent scope: ${explicitSupersedesId}`;
          }
          if (project && fresh.project && fresh.project !== project) {
            return `cannot supersede memory from a different project (${fresh.project} !== ${project}): ${explicitSupersedesId}`;
          }
          if (fresh.isLatest === false) {
            return `supersedesId is already superseded: ${explicitSupersedesId}`;
          }
          return null;
        };

        const id = generateId("mem");
        const buildMemory = (superseded: Memory | null): Memory => ({
          id,
          createdAt: now,
          updatedAt: now,
          type: memType,
          title: safeSlice(data.content, TITLE_CHARS),
          content: data.content,
          concepts: data.concepts || [],
          files: data.files || [],
          version: superseded ? (superseded.version ?? 1) + 1 : 1,
          supersedes: superseded ? [superseded.id] : [],
          isLatest: true,
          ...(callAgentId ? { agentId: callAgentId } : {}),
          ...(project !== undefined && { project }),
        });

        // Demote and save in one transaction, so a crash cannot leave the old
        // version hidden with no replacement.
        const versioned = await saveNewVersion(
          kv,
          id,
          supersededId,
          buildMemory,
          (row) => eligible(row) && similarityTo(row.content.toLowerCase()) > 0.7 &&
            !refersToDifferentDates(data.content, row.content),
          explicitSupersedesId ? validateExplicitTarget : undefined,
        );
        if (!versioned.ok) {
          return {
            response: { success: false, error: versioned.error },
            embed: null,
            dedupMeta: null,
          };
        }
        const { memory, previous, embed } = versioned;

        logger.info("Memory saved", {
          memId: memory.id,
          type: memory.type,
          project: memory.project,
          ...(previous ? { supersedesId: previous.id } : {}),
        });
        // The caller sent the content, so the reply carries the new id and
        // version only. similarTo is advisory only: a close-but-not-superseding
        // match the caller may want to consolidate or delete.
        const response = {
          success: true,
          id: memory.id,
          version: memory.version,
          ...(memory.supersedes?.length ? { supersedes: memory.supersedes } : {}),
          ...(nearMatch && !previous
            ? {
                similarTo: {
                  ...nearMatch,
                  similarity: Math.round(nearMatch.similarity * 100) / 100,
                },
              }
            : {}),
        };
        return {
          response,
          embed,
          dedupMeta: {
            version: memory.version,
            candidatesChecked,
            refusedAcrossDates,
            ...(explicitSupersedesId ? { explicitSupersede: true } : {}),
            ...(previous ? { supersededId: previous.id } : {}),
            ...(nearMatch && !previous
              ? {
                  nearMatchId: nearMatch.id,
                  nearMatchSimilarity: Math.round(nearMatch.similarity * 100) / 100,
                }
              : {}),
          },
        };
      });
      if (!embed || !dedupMeta) {
        return response;
      }
      if (currentTraceContext()) {
        await withSpan(
          {
            name: "agentmemory.remember_dedup",
            type: "span",
            metadata: dedupMeta,
          },
          async (span) => {
            await embed();
            span.setOutput(dedupMeta);
          },
        );
      } else {
        await embed();
      }
      return response;
    },
  );
}
