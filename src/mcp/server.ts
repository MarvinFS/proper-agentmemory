import type { ISdk } from "../runtime/sdk.js";
import { isKnownTool } from "./tools-registry.js";
import type { MetricsStore } from "../health/metrics-store.js";
import { unknownCategoriesError } from "../functions/diagnostics.js";
import { isAgentScopeIsolated, resolveAgentFilter } from "../config.js";
import { logger } from "../logger.js";
import { csvList, nonEmpty, optionalPositiveInt } from "../http/params.js";
import { isOtlpEnabled, isOtlpRedactValues, querySha256, withSpan } from "../telemetry/otlp.js";

export type ToolResult = { content: Array<{ type: "text"; text: string }>; isError?: true };
export type CallToolMeta = { traceparent?: string; sessionId?: string; client?: string; peer?: string };
export type CallTool = (
  name: string,
  args: Record<string, unknown>,
  meta?: CallToolMeta,
) => Promise<ToolResult>;

// The caller got an argument wrong. Anything else a tool throws is an internal
// failure; the MCP endpoint reports the two differently.
export class ToolArgError extends Error {}

const text = (value: string): ToolResult => ({
  content: [{ type: "text", text: value }],
});

const ISO_Z = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$/;
const pad = (n: number, w = 2) => String(n).padStart(w, "0");

// A whole string value that is an ISO-8601 UTC instant becomes the same instant
// with the process's local offset. Only whole values are touched, so a memory
// body that merely quotes a timestamp is left alone.
function localIso(_key: string, value: unknown): unknown {
  if (typeof value !== "string" || !ISO_Z.test(value)) return value;
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return value;
  const off = -d.getTimezoneOffset();
  const abs = Math.abs(off);
  return (
    `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:` +
    `${pad(d.getMinutes())}:${pad(d.getSeconds())}.${pad(d.getMilliseconds(), 3)}` +
    `${off < 0 ? "-" : "+"}${pad(Math.floor(abs / 60))}:${pad(abs % 60)}`
  );
}

// Every tool answers with one compact JSON text, serialized once, with its
// timestamps in the daemon's local timezone (stored data stays UTC).
const json = (value: unknown): ToolResult => text(JSON.stringify(value, localIso));

// The one place a tool call is validated, run and counted; the MCP endpoint
// (http.ts) goes through it. A name that is not a tool is refused here too,
// though the endpoint answers it first, with its own protocol error.
export function createCallTool(
  sdk: ISdk,
  // Per-tool call counts (tool name only, never arguments), surfaced on /health.
  metricsStore?: MetricsStore,
): CallTool {
  const call = (functionId: string, payload: unknown) =>
    sdk.trigger({ function_id: functionId, payload });

  const readAgentId = (isolated: boolean, raw: unknown): string | undefined => {
    const value = nonEmpty(raw);
    if (!isolated && value !== undefined) {
      throw new ToolArgError("agentId requires AGENTMEMORY_AGENT_SCOPE=isolated");
    }
    return value;
  };

  const checkAgentScope = (explicit: unknown, tool: string, allowWildcard = true): void => {
    try {
      resolveAgentFilter(explicit, tool, { allowWildcard });
    } catch (err) {
      throw new ToolArgError(err instanceof Error ? err.message : String(err));
    }
  };

  const sanitizeArgs = (args: Record<string, unknown>, hash?: string) => {
    const out: Record<string, unknown> = isOtlpRedactValues() ? {} : { ...args };
    if (hash) out.query_sha256 = hash;
    if (isOtlpRedactValues()) {
      for (const key of ["query", "content", "context", "reason"]) {
        const value = args[key];
        if (typeof value === "string") out[key + "Length"] = value.length;
      }
      for (const key of ["files", "tags", "concepts", "ids", "expandIds", "categories"]) {
        if (args[key] !== undefined) out[key + "Count"] = csvList(args[key]).length;
      }
      if (typeof args.limit === "number") out.limit = args.limit;
    }
    return out;
  };

  const summarizeMatch = (value: unknown) => {
    if (!isOtlpRedactValues()) return value;
    const { id, similarity } = value as Record<string, unknown>;
    return { id, similarity };
  };

  const summarizeOutput = (tool: string, result: unknown): unknown => {
    if (!result || typeof result !== "object") return result;
    const r = result as Record<string, unknown>;
    if (tool === "memory_smart_search") {
      const results = Array.isArray(r.results) ? (r.results as Array<Record<string, unknown>>) : [];
      const lessons = Array.isArray(r.lessons) ? (r.lessons as Array<Record<string, unknown>>) : [];
      return {
        mode: r.mode,
        resultCount: results.length,
        lessonCount: lessons.length,
        ...(r.lessonsDegraded ? { lessonsDegraded: true } : {}),
        ...(r.truncated ? { truncated: true } : {}),
        obsIds: results.slice(0, 20).map((x) => x.obsId),
        lessonIds: lessons.slice(0, 10).map((x) => x.lessonId),
        ...(!isOtlpRedactValues() && r.mode === "compact"
          ? { topTitles: results.slice(0, 5).map((x) => x.title) }
          : {}),
      };
    }
    if (tool === "memory_save") {
      return {
        success: r.success,
        id: r.id,
        version: r.version,
        ...(r.supersedes ? { supersedes: r.supersedes } : {}),
        ...(r.similarTo ? { similarTo: summarizeMatch(r.similarTo) } : {}),
      };
    }
    if (tool === "memory_lesson_save") {
      const lesson = r.lesson as Record<string, unknown> | undefined;
      return {
        success: r.success,
        action: r.action,
        lessonId: lesson?.id,
        confidence: lesson?.confidence,
        reinforcements: lesson?.reinforcements,
      };
    }
    if (!isOtlpRedactValues()) return result;
    if (tool === "memory_delete") {
      const memories = r.memories as { deleted?: number } | undefined;
      const lessons = Array.isArray(r.lessons) ? r.lessons : [];
      return { memoriesDeleted: memories?.deleted ?? 0, lessonsDeleted: lessons.filter(l => l?.success).length };
    }
    if (tool === "memory_diagnose") return { success: r.success, summary: r.summary };
    return undefined;
  };

  return async (name, args, meta) => {
    if (!isKnownTool(name)) throw new ToolArgError(`Unknown tool: ${name}`);
    // Counted before dispatch so a failing call still registers.
    metricsStore?.record(name);

    const traced = isOtlpEnabled();
    const redact = traced && isOtlpRedactValues();
    const rawQuery = traced && name === "memory_smart_search" && typeof args.query === "string" && args.query.trim()
      ? args.query
      : undefined;

    const hash = rawQuery ? querySha256(rawQuery) : undefined;
    return await withSpan(
      {
        name: `mcp.${name}`,
        type: "tool",
        input: traced ? sanitizeArgs(args, hash) : undefined,
        traceparent: meta?.traceparent,
        sessionId: redact ? undefined : meta?.sessionId,
        tags: ["agentmemory", name],
        metadata: {
          tool: name,
          ...(!redact && meta?.client ? { client: meta.client } : {}),
          ...(!redact && meta?.peer ? { client_host: meta.peer.replace(/^::ffff:/, "") } : {}),
          ...(hash ? { query_sha256: hash } : {}),
        },
      },
      async (span) => {
        try {
          const isolated = isAgentScopeIsolated();
          switch (name) {
            case "memory_save": {
              if (!nonEmpty(args.content)) throw new ToolArgError("content is required for memory_save");
              let supersedesId: string | undefined;
              if (args.supersedesId !== undefined) {
                supersedesId = nonEmpty(args.supersedesId);
                if (!supersedesId) {
                  throw new ToolArgError("supersedesId must be a non-empty string");
                }
                if (supersedesId.startsWith("lsn_")) {
                  throw new ToolArgError(
                    `supersedesId must reference a memory (mem_*), not a lesson: ${supersedesId}`,
                  );
                }
              }
              const project = nonEmpty(args.project);
              const agentId = readAgentId(isolated, args.agentId);
              checkAgentScope(agentId, "memory_save", false);
              const result = await call("mem::remember", {
                content: args.content,
                type: typeof args.type === "string" && args.type ? args.type : "fact",
                concepts: csvList(args.concepts),
                files: csvList(args.files),
                ...(project !== undefined && { project }),
                ...(agentId !== undefined && { agentId }),
                ...(supersedesId !== undefined && { supersedesId }),
              });
              const r = result as Record<string, unknown>;
              if (r?.success === false && typeof r.error === "string") {
                throw new ToolArgError(r.error);
              }
              if (r?.similarTo) span.setMeta("similarTo", summarizeMatch(r.similarTo));
              if (Array.isArray(r?.supersedes) && r.supersedes.length > 0) {
                span.setMeta("supersededCount", r.supersedes.length);
              }
              if (supersedesId !== undefined) {
                span.setMeta("explicitSupersede", true);
              }
              span.setOutput(summarizeOutput(name, result));
              return json(result);
            }

            case "memory_smart_search": {
              const query = nonEmpty(args.query);
              const rawExpandIds = csvList(args.expandIds);
              const expandIds = [...new Set(rawExpandIds)];
              if (!query && expandIds.length === 0) {
                throw new ToolArgError("query or expandIds is required for memory_smart_search");
              }
              const limit = optionalPositiveInt(args.limit);
              if (limit === null) throw new ToolArgError("limit must be a positive integer");
              const agentId = readAgentId(isolated, args.agentId);
              const lessonOnlyExpand =
                expandIds.length > 0 && expandIds.slice(0, 20).every((id) => id.startsWith("lsn_"));
              if (!lessonOnlyExpand) checkAgentScope(agentId, "memory_smart_search");
              if (expandIds.length > 0) {
                span.setMeta("mode", "expanded");
                span.setMeta("expandRequested", expandIds.length);
                if (rawExpandIds.length > expandIds.length) {
                  span.setMeta("expandDuplicatesDropped", rawExpandIds.length - expandIds.length);
                }
              } else {
                span.setMeta("mode", "compact");
              }
              const result = await call("mem::smart-search", {
                query,
                expandIds,
                limit: Math.min(100, limit ?? 10),
                ...(agentId !== undefined && { agentId }),
              });
              const r = result as Record<string, unknown>;
              const resArr = Array.isArray(r?.results) ? (r.results as Array<Record<string, unknown>>) : [];
              const lesArr = Array.isArray(r?.lessons) ? (r.lessons as Array<Record<string, unknown>>) : [];
              span.setMeta("resultCount", resArr.length);
              span.setMeta("lessonCount", lesArr.length);
              if (expandIds.length === 0) {
                span.setMeta("zeroResults", resArr.length === 0);
              }
              if (lesArr.length > 0) {
                span.setMeta(
                  "returnedLessonIds",
                  lesArr.slice(0, 10).map((x) => String(x.lessonId ?? "")).filter(Boolean),
                );
              }
              if (r?.lessonsDegraded) {
                span.setMeta("lessonsDegraded", true);
                span.setLevel("WARNING", "lessonsDegraded");
              }
              if (expandIds.length > 0) {
                const returnedTotal = resArr.length + lesArr.length;
                span.setMeta("expandReturned", returnedTotal);
                if (returnedTotal < Math.min(expandIds.length, 20)) {
                  span.setMeta("expandMiss", true);
                }
              }
              span.setOutput(summarizeOutput(name, result));
              return json(result);
            }

            case "memory_delete": {
              const ids = csvList(args.ids);
              if (ids.length === 0) throw new ToolArgError("ids is required");
              const lessonIds = ids.filter((id) => id.startsWith("lsn_"));
              const memoryIds = ids.filter((id) => !id.startsWith("lsn_"));
              const agentId = readAgentId(isolated, args.agentId);
              if (memoryIds.length > 0) checkAgentScope(agentId, "memory_delete");
              const [memories, ...lessons] = await Promise.all([
                memoryIds.length
                  ? call("mem::governance-delete", {
                      memoryIds,
                      reason: typeof args.reason === "string" ? args.reason : undefined,
                      ...(agentId !== undefined && { agentId }),
                    })
                  : undefined,
                ...lessonIds.map((lessonId) => call("mem::lesson-delete", { lessonId })),
              ]);
              const result = { memories, lessons: lessonIds.length ? lessons : undefined };
              span.setOutput(summarizeOutput(name, result));
              return json(result);
            }

            case "memory_diagnose": {
              const categories = csvList(args.categories);
              const unknown = unknownCategoriesError(categories);
              if (unknown) throw new ToolArgError(unknown);
              const result = await call("mem::diagnose", {
                categories: categories.length ? categories : undefined,
              });
              span.setOutput(summarizeOutput(name, result));
              return json(result);
            }

            case "memory_lesson_save": {
              if (!nonEmpty(args.content)) throw new ToolArgError("content is required");
              const result = await call("mem::lesson-save", {
                content: args.content,
                context: typeof args.context === "string" ? args.context : "",
                confidence: typeof args.confidence === "number" ? args.confidence : undefined,
                project: nonEmpty(args.project),
                tags: csvList(args.tags),
              });
              span.setOutput(summarizeOutput(name, result));
              return json(result);
            }
          }
        } catch (err) {
          if (err instanceof ToolArgError) {
            span.setMeta("errorType", "ToolArgError");
            span.setLevel("WARNING", err.message);
          } else {
            span.setMeta("errorType", !redact && err instanceof Error ? err.name : "Error");
            logger.warn("MCP tool call failed", {
              tool: name,
              error: err instanceof Error ? err.message : String(err),
            });
          }
          throw err;
        }
      },
    );
  };
}
