// The daemon's own MCP endpoint: `POST /agentmemory/mcp`, plain JSON responses.
//
// Dual era on one URL, no sessions:
//   - modern (2026-07-28): stateless; every request carries its version in
//     `params._meta` and mirrors version, method and tool name in headers;
//   - legacy (2025-11-25, 2025-06-18, 2025-03-26): `initialize` negotiates a
//     version, nothing is remembered between requests (no Mcp-Session-Id).
// Tool results carry timestamps in the daemon's local timezone (server.ts);
// stored data stays UTC.
import type { ApiRequest, ApiResponse, ISdk } from "../runtime/sdk.js";
import { registerRoute } from "../http/api.js";
import { VERSION } from "../version.js";
import { ToolArgError, type CallTool, type CallToolMeta, type ToolResult } from "./server.js";
import { getAllTools, isKnownTool } from "./tools-registry.js";

const MODERN_VERSIONS = ["2026-07-28"];
const LEGACY_VERSIONS = ["2025-11-25", "2025-06-18", "2025-03-26"];
const SUPPORTED_VERSIONS = [...MODERN_VERSIONS, ...LEGACY_VERSIONS];

const META_VERSION = "io.modelcontextprotocol/protocolVersion";
const META_SERVER_INFO = "io.modelcontextprotocol/serverInfo";
const SERVER_INFO = { name: "pam", version: VERSION };
const INSTRUCTIONS =
  "Persistent long-term memory. Search with memory_smart_search (pass expandIds to read full bodies), " +
  "save facts with memory_save and heuristics with memory_lesson_save, remove with memory_delete, " +
  "check search-index health with memory_diagnose.";
const CACHE = { ttlMs: 60_000, cacheScope: "private" };
const ECHO_LIMIT = 128;
const BASE64_HEADER = /^=\?base64\?((?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?)\?=$/;

const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

const isValidId = (id: unknown): id is string | number =>
  typeof id === "string" || (typeof id === "number" && Number.isInteger(id));

const clip = (value: string): string =>
  value.length > ECHO_LIMIT ? `${value.slice(0, ECHO_LIMIT)}...` : value;

// `Mcp-Name` carries a name that is not plain ASCII as `=?base64?<utf8>?=`.
// Returns null when the sentinel wraps invalid Base64 so callers reject it.
function decodeMcpName(value: string | undefined): string | null | undefined {
  if (value === undefined) return undefined;
  if (!value.startsWith("=?base64?") || !value.endsWith("?=")) return value;
  const m = BASE64_HEADER.exec(value);
  return m ? Buffer.from(m[1], "base64").toString("utf8") : null;
}

const rpcResult = (id: unknown, result: unknown): ApiResponse => ({
  status_code: 200,
  body: { jsonrpc: "2.0", id, result },
});
const rpcError = (status: number, id: unknown, code: number, message: string, data?: unknown): ApiResponse => ({
  status_code: status,
  body: { jsonrpc: "2.0", id: id ?? null, error: { code, message, ...(data === undefined ? {} : { data }) } },
});

export function registerMcpHttp(sdk: ISdk, callTool: CallTool): void {
  // Runs `tools/call`; returns a JSON-RPC error on an unknown tool or non-object arguments.
  async function runTool(
    params: Record<string, unknown>,
    headers: Record<string, string>,
    peer?: string,
  ): Promise<{ ok: true; result: ToolResult } | { ok: false; message: string }> {
    const name = params.name;
    if (!isKnownTool(name)) return { ok: false, message: `Unknown tool: ${clip(String(name))}` };
    const rawArgs = params.arguments;
    if (rawArgs !== undefined && rawArgs !== null && !isObject(rawArgs)) {
      return { ok: false, message: "arguments must be an object" };
    }
    const args = rawArgs ?? {};
    const pMeta = isObject(params._meta) ? params._meta : {};
    const callMeta: CallToolMeta = {
      traceparent:
        (typeof pMeta.traceparent === "string" ? pMeta.traceparent : undefined) ??
        headers["traceparent"],
      sessionId:
        (typeof pMeta.sessionId === "string" ? pMeta.sessionId : undefined) ??
        headers["x-session-id"],
      client: headers["x-agent-client"] ?? headers["user-agent"],
      peer: headers["x-client-host"] ?? peer,
    };
    try {
      return { ok: true, result: await callTool(name, args, callMeta) };
    } catch (err) {
      return {
        ok: true,
        result: { content: [{ type: "text", text: err instanceof ToolArgError ? err.message : "Internal error" }], isError: true },
      };
    }
  }

  async function legacy(
    id: unknown,
    method: string,
    params: Record<string, unknown>,
    headers: Record<string, string>,
    peer?: string,
  ): Promise<ApiResponse> {
    switch (method) {
      case "ping":
        return rpcResult(id, {});
      case "tools/list":
        return rpcResult(id, { tools: getAllTools() });
      case "tools/call": {
        const outcome = await runTool(params, headers, peer);
        return outcome.ok ? rpcResult(id, outcome.result) : rpcError(200, id, -32602, outcome.message);
      }
      default:
        return rpcError(200, id, -32601, `Method not found: ${clip(method)}`);
    }
  }

  async function modern(
    id: unknown,
    method: string,
    params: Record<string, unknown>,
    headers: Record<string, string>,
    version: unknown,
    peer?: string,
  ): Promise<ApiResponse> {
    if (typeof version !== "string" || !MODERN_VERSIONS.includes(version)) {
      return rpcError(400, id, -32022, "Unsupported protocol version", {
        supported: SUPPORTED_VERSIONS,
        requested: clip(typeof version === "string" ? version : String(version)),
      });
    }
    const mismatch = (header: string) => rpcError(400, id, -32020, `Header mismatch: ${header}`);
    if (headers["mcp-protocol-version"] !== version) return mismatch("MCP-Protocol-Version");
    if (headers["mcp-method"] !== method) return mismatch("Mcp-Method");
    if (method === "tools/call") {
      const headerName = decodeMcpName(headers["mcp-name"]);
      if (headerName === null) return rpcError(400, id, -32020, "Malformed Mcp-Name header: invalid Base64 value");
      if (headerName === undefined || headerName !== params.name) return mismatch("Mcp-Name");
    }

    const done = (result: Record<string, unknown>) =>
      rpcResult(id, { resultType: "complete", ...result, _meta: { [META_SERVER_INFO]: SERVER_INFO } });
    switch (method) {
      case "server/discover":
        return done({
          supportedVersions: SUPPORTED_VERSIONS,
          capabilities: { tools: {} },
          instructions: INSTRUCTIONS,
          ...CACHE,
        });
      case "ping":
        return done({});
      case "tools/list":
        return done({ tools: getAllTools(), ...CACHE });
      case "tools/call": {
        const outcome = await runTool(params, headers, peer);
        return outcome.ok ? done({ ...outcome.result }) : rpcError(200, id, -32602, outcome.message);
      }
      default:
        return rpcError(404, id, -32601, `Method not found: ${clip(method)}`);
    }
  }

  registerRoute(
    sdk,
    "POST",
    "mcp",
    async (req: ApiRequest<unknown>) => {
      const headers = req.headers ?? {};
      // DNS-rebinding guard: CLI and SDK clients send no Origin; a browser always does.
      if (headers["origin"] !== undefined) return rpcError(403, null, -32600, "Origin header not allowed");

      const msg = req.body;
      if (
        !isObject(msg) ||
        msg.jsonrpc !== "2.0" ||
        typeof msg.method !== "string" ||
        (msg.id !== undefined && !isValidId(msg.id))
      ) {
        return rpcError(400, null, -32600, "Body must be a single JSON-RPC 2.0 request or notification");
      }
      if (msg.id === undefined) return { status_code: 202, body: null, noBody: true };

      const { id, method } = msg;
      if (msg.params !== undefined && !isObject(msg.params)) {
        return rpcError(400, id, -32602, "params must be an object");
      }
      const params = msg.params ?? {};
      const meta = isObject(params._meta) ? params._meta : {};

      if (method === "initialize") {
        const wanted = params.protocolVersion;
        return rpcResult(id, {
          protocolVersion: typeof wanted === "string" && LEGACY_VERSIONS.includes(wanted) ? wanted : LEGACY_VERSIONS[0],
          capabilities: { tools: { listChanged: false } },
          serverInfo: SERVER_INFO,
          instructions: INSTRUCTIONS,
        });
      }
      if (meta[META_VERSION] !== undefined) return modern(id, method, params, headers, meta[META_VERSION], req.peer);

      // Legacy request. 2025-03-26 clients send no version header.
      const header = headers["mcp-protocol-version"];
      if (header !== undefined && !LEGACY_VERSIONS.includes(header)) {
        return MODERN_VERSIONS.includes(header)
          ? rpcError(400, id, -32020, "Header mismatch: MCP-Protocol-Version without _meta")
          : rpcError(400, id, -32022, "Unsupported protocol version", { supported: SUPPORTED_VERSIONS, requested: clip(header) });
      }
      return legacy(id, method, params, headers, req.peer);
    },
    { counted: false, remote: true },
  );

  const notAllowed = async (): Promise<ApiResponse> => ({
    status_code: 405,
    headers: { allow: "POST" },
    body: { error: "method not allowed" },
  });
  registerRoute(sdk, "GET", "mcp", notAllowed, { counted: false, remote: true });
  registerRoute(sdk, "DELETE", "mcp", notAllowed, { counted: false, remote: true });
}
