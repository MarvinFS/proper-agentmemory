import type { ApiRequest, ApiResponse, ISdk, RouteHandler, RouteOptions } from "../runtime/sdk.js";
import { getLatestHealth } from "../health/monitor.js";
import type { MetricsStore } from "../health/metrics-store.js";
import { VERSION } from "../version.js";
import { getIndexState } from "../functions/index-fill.js";
import { unknownCategoriesError } from "../functions/diagnostics.js";
import { dedupeExpandIds } from "../functions/smart-search.js";
import { resolveAgentFilter } from "../config.js";
import { csvList, nonEmpty, optionalBoolean, optionalPositiveInt } from "./params.js";

const ok = (body: unknown, status_code = 200): ApiResponse => ({ status_code, body });
function maintenanceResponse(body: unknown): ApiResponse {
  if (isPlainObject(body) && body.busy) return ok(body, 409);
  if (isPlainObject(body) && body.partial) return ok(body, 500);
  return ok(body);
}

const bad = (error: string): ApiResponse => ({ status_code: 400, body: { error } });

const isPlainObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

// Parses an optional JSON object body for REST POST routes: an empty body
// defaults to {}, while a non-empty unparsed body (wrong Content-Type or bad
// JSON) or a non-object JSON value answers 400 instead of silently falling
// back to {} (which would turn dryRun: true into a live prune or heal).
export function jsonBody(
  req: ApiRequest<any>,
): { ok: true; body: Record<string, unknown> } | { ok: false; response: ApiResponse } {
  if (!req.hasBody && (req.body === null || req.body === undefined)) {
    return { ok: true, body: {} };
  }
  if (isPlainObject(req.body)) return { ok: true, body: req.body };
  return { ok: false, response: bad("request body must be a JSON object") };
}

// An export can exceed the normal request limit. The body is buffered and parsed
// in memory, so the limit is also what a single import can cost.
export const IMPORT_MAX_BODY_BYTES = 64 * 1024 * 1024;

let endpointCount = 0;
export function getRestEndpointCount(): number {
  return endpointCount;
}

// Registers one HTTP route under `/agentmemory/`. The server authorizes every
// route but an `open` one before its body is read. `counted: false` keeps a
// route out of the REST endpoint count (the MCP routes are counted apart).
// `remote` routes are the only ones a non-loopback peer can reach.
export function registerRoute(
  sdk: ISdk,
  method: "GET" | "POST" | "DELETE",
  path: string,
  handler: RouteHandler,
  opts: RouteOptions & { counted?: boolean } = {},
): void {
  const { counted, ...routeOptions } = opts;
  sdk.route(method, `/agentmemory/${path}`, handler, routeOptions);
  if (counted !== false) endpointCount++;
}

export function registerRestRoutes(sdk: ISdk, metricsStore?: MetricsStore): void {
  endpointCount = 0;
  const route = (method: "GET" | "POST", path: string, handler: RouteHandler, opts: RouteOptions = {}) =>
    registerRoute(sdk, method, path, handler, opts);
  const call = (functionId: string, payload: unknown) =>
    sdk.trigger({ function_id: functionId, payload });
  const query = (req: ApiRequest<any>) => (req.query_params ?? {}) as Record<string, string | undefined>;

  route("GET", "livez", async () => ok({ status: "ok", service: "agentmemory" }), { open: true, remote: true });

  route("GET", "health", async () => {
    const health = getLatestHealth();
    const status = health?.status || "healthy";
    return ok(
      {
        status,
        version: VERSION,
        health,
        functionMetrics: metricsStore ? await metricsStore.getAll() : [],
        index: getIndexState(),
        service: "agentmemory",
      },
      status === "critical" ? 503 : 200,
    );
  });

  route("POST", "smart-search", async (req) => {
    const parsed = jsonBody(req);
    if (!parsed.ok) return parsed.response;
    const b = parsed.body;
    const expandIds = Array.isArray(b.expandIds) ? b.expandIds : undefined;
    if (b.query !== undefined && typeof b.query !== "string") return bad("query must be a string");
    if (!nonEmpty(b.query) && (!expandIds || expandIds.length === 0)) return bad("query or expandIds is required");
    const limit = optionalPositiveInt(b.limit);
    if (limit === null) return bad("limit must be a positive integer");
    const includeLessons = b.includeLessons == null ? undefined : optionalBoolean(b.includeLessons);
    if (includeLessons === null) return bad("includeLessons must be a boolean");
    const uniqueExpandIds = expandIds ? dedupeExpandIds(expandIds) : [];
    const lessonOnlyExpand =
      uniqueExpandIds.length > 0 &&
      uniqueExpandIds.slice(0, 20).every((id) => id.startsWith("lsn_"));
    if (!lessonOnlyExpand) {
      try {
        resolveAgentFilter(b.agentId, "POST /agentmemory/smart-search");
      } catch (err) {
        return bad(err instanceof Error ? err.message : String(err));
      }
    }
    return ok(
      await call("mem::smart-search", {
        query: b.query,
        expandIds,
        limit,
        project: typeof b.project === "string" ? b.project : undefined,
        includeLessons,
        agentId: b.agentId,
      }),
    );
  });

  route("POST", "auto-forget", async (req) => {
    const parsed = jsonBody(req);
    if (!parsed.ok) return parsed.response;
    const qDryRun = optionalBoolean(query(req).dryRun);
    const bDryRun = optionalBoolean(parsed.body.dryRun);
    if (qDryRun === null || bDryRun === null) return bad("dryRun must be a boolean");
    return maintenanceResponse(await call("mem::auto-forget", { dryRun: qDryRun || bDryRun }));
  });

  route("GET", "export", async () => ok(await call("mem::export", {})));

  route(
    "POST",
    "import",
    async (req) => {
      const parsed = jsonBody(req);
      if (!parsed.ok) return parsed.response;
      const b = parsed.body;
      const out = (await call("mem::import", { exportData: b.exportData, strategy: b.strategy })) as {
        success: boolean;
        error?: string;
      };
      return out.success || "busy" in out || "partial" in out ? maintenanceResponse(out) : bad(out.error ?? "import failed");
    },
    { maxBodyBytes: IMPORT_MAX_BODY_BYTES },
  );

  route("POST", "diagnostics/heal", async (req) => {
    const parsed = jsonBody(req);
    if (!parsed.ok) return parsed.response;
    const b = parsed.body;
    const dryRun = optionalBoolean(b.dryRun);
    if (dryRun === null) return bad("dryRun must be a boolean");
    const categories = csvList(b.categories);
    const unknown = unknownCategoriesError(categories);
    if (unknown) return bad(unknown);
    return maintenanceResponse(await call("mem::heal", { categories: categories.length ? categories : undefined, dryRun }));
  });
}
