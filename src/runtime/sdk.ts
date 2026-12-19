// The daemon's in-process runtime: a function registry and an HTTP server.
//
// `createInprocSdk()` returns the `ISdk` below, which every module registers
// against. `registerFunction` / `trigger` is the registry the two front doors
// (the MCP handler and the REST routes) reach the `mem::*` functions through; a
// failed invocation rejects with an error carrying `code`
// (`function_not_found` / `invocation_failed`) and `function_id`. `route`
// serves a handler over `node:http`, under this contract:
//
//   - a handler receives `{ body, query_params, headers, path, method }`;
//     `query_params` and `headers` are SCALAR maps: a repeated query key or
//     header collapses to its last value;
//   - the body is parsed only when the media type is exactly `application/json`:
//     the part of `Content-Type` before `;`, trimmed, compared without regard
//     to case, so `application/json; charset=utf-8` parses and
//     `text/plain; x=application/json` does not (invalid JSON and every other
//     content type arrive as `null`);
//   - a handler returns `{ status_code, body, headers?, noBody? }`: string
//     `headers` are sent (content-type and content-length are always the
//     server's) and `noBody: true` sends the status with an empty body (a 202);
//     the response is otherwise always JSON;
//   - a route that is neither `open` nor `remote` (a loopback-only one) is for
//     programs, not browsers: before `authorize` runs it answers 403
//     `{"error":"forbidden"}` to a request that carries an `Origin` header (a
//     browser adds one to a cross-site POST) or whose `Host` names anything but
//     `localhost`, `127.0.0.1` or `[::1]`, with any port (a page that rebinds
//     its own DNS name to the loopback address sends that name);
//   - every route but an `open` one runs `authorize(headers)` before its body
//     is read and answers 401 `{"error":"unauthorized"}` with
//     `WWW-Authenticate: Bearer realm="agentmemory"` when it refuses;
//   - a body above the route's limit (`maxBodyBytes` of the server, or of the
//     route when it sets its own) is refused with a 413: at once, without
//     reading the body, when `Content-Length` declares more than the limit,
//     and otherwise as soon as the bytes received pass it;
//   - a request from a non-loopback peer reaches only routes registered with
//     `remote: true` (and `livez` / `readyz`); everything else is a 404;
//   - until `setReady()` every route but `livez` answers 503, and so does
//     `readyz`.
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { randomUUID } from "node:crypto";

import { SqliteState } from "./state.js";
import { logger } from "../logger.js";

type Handler = (payload: any) => Promise<unknown>;

// The request a route handler receives.
export type ApiRequest<TBody = unknown> = {
  body: TBody;
  hasBody?: boolean;
  query_params?: Record<string, string>;
  headers?: Record<string, string>;
  path?: string;
  method?: string;
  peer?: string;
};

export type ApiResponse = { status_code: number; body: unknown; headers?: Record<string, string>; noBody?: boolean };
export type RouteHandler = (req: ApiRequest<any>) => Promise<ApiResponse>;
export type RouteOptions = { open?: boolean; remote?: boolean; maxBodyBytes?: number };

// The registration surface every module registers against.
export interface ISdk {
  registerFunction(functionId: string, handler: Handler): void;
  route(method: "GET" | "POST" | "DELETE", path: string, handler: RouteHandler, opts?: RouteOptions): void;
  trigger<TInput = unknown, TOutput = unknown>(request: {
    function_id: string;
    payload?: TInput;
  }): Promise<TOutput>;
}

// Rejections carry an error code and the function id alongside a real Error,
// so `err instanceof Error` still yields a usable message in the daemon's log
// lines while `err.code` / `err.function_id` stay exactly what the
// unhandledRejection handler in `src/index.ts` reads.
class InprocInvocationError extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly function_id: string,
    readonly stacktrace?: string,
  ) {
    super(message);
    this.name = "InprocInvocationError";
  }
}

type HttpRoute = {
  handler: RouteHandler;
  path: string;
  open: boolean;
  remote: boolean;
  maxBodyBytes: number;
};

// Requests larger than this are refused with a 413, unless the route sets its own limit.
const DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024;

export type InprocSdkOptions = {
  restPort: number;
  sqlitePath: string;
  host?: string;
  maxBodyBytes?: number;
  // Decides, from the request headers, whether a non-open route may run. There
  // is no default: every server states whether it is open.
  authorize: (headers: Record<string, string>) => boolean;
  // Test seam: the peer address the loopback gate sees. Defaults to the socket's.
  peerAddress?: (req: IncomingMessage) => string | undefined;
};

export type InprocSdk = ISdk & {
  /** The SQLite store behind `StateKV`. */
  readonly store: SqliteState;
  /** Resolves once the listener is bound (or rejects if it cannot be). */
  listening(): Promise<void>;
  /**
   * Opens the gate: until called, `/agentmemory/readyz` answers 503 and every
   * other route except `/agentmemory/livez` answers 503 too.
   */
  setReady(): void;
  /** Actually-bound port. Meaningful after `listening()` resolves. */
  ports(): { rest: number };
  shutdown(beforeStoreClose?: () => Promise<void> | void): Promise<void>;
};

// A repeated header takes its LAST value. Node's parsed `req.headers` cannot
// give that: it keeps the FIRST `authorization` (and a few others) and
// comma-joins the rest, so a request carrying a good bearer followed by a bad
// one would authenticate on the first. Walk the wire-order pairs instead.
function scalarHeaders(req: IncomingMessage): Record<string, string> {
  const out: Record<string, string> = {};
  const raw = req.rawHeaders;
  for (let i = 0; i + 1 < raw.length; i += 2) out[raw[i].toLowerCase()] = raw[i + 1];
  return out;
}

// 127.0.0.0/8, ::1 and the IPv4-mapped forms of both.
export function isLoopbackAddress(addr: string | undefined): boolean {
  if (!addr) return false;
  const a = addr.startsWith("::ffff:") ? addr.slice(7) : addr;
  return a === "::1" || a.startsWith("127.");
}

// `localhost`, `127.0.0.1` or `[::1]`, with or without a port, in any case.
const LOOPBACK_HOST = /^(?:localhost|127\.0\.0\.1|\[::1\])(?::\d*)?$/i;

// Header values a handler may set; content-type and content-length are always
// the server's.
function extraHeaders(headers: unknown): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries((headers ?? {}) as Record<string, unknown>)) {
    if (typeof v === "string" && !/^content-(type|length)$/i.test(k)) out[k] = v;
  }
  return out;
}

// `new URL()` throws on request targets like `//[/`; a throw here must become
// a 400 (or a dropped upgrade), never an uncaught exception.
function parseRequestUrl(req: IncomingMessage): URL | null {
  try {
    return new URL(req.url ?? "/", "http://localhost");
  } catch {
    return null;
  }
}

export function createInprocSdk(opts: InprocSdkOptions): InprocSdk {
  const host = opts.host ?? "127.0.0.1";
  const maxBodyBytes = opts.maxBodyBytes ?? DEFAULT_MAX_BODY_BYTES;
  const peerAddress = opts.peerAddress ?? ((req: IncomingMessage) => req.socket.remoteAddress);

  const { authorize } = opts;

  const functions = new Map<string, Handler>();
  // Keyed "METHOD /path".
  const routes = new Map<string, HttpRoute>();

  const store = new SqliteState(opts.sqlitePath);

  // Readiness: index.ts flips this after the DB write probe, vector hydration
  // and the BM25 rebuild. Routes register after the port binds, so without the
  // gate an early client would get 404s and empty search results.
  let ready = false;
  const READYZ = "/agentmemory/readyz";
  const LIVEZ = "/agentmemory/livez";

  // ---------------------------------------------------------------- invoke

  async function invoke(functionId: string, payload: unknown): Promise<unknown> {
    const handler = functions.get(functionId);
    if (!handler) throw new InprocInvocationError("Function not found", "function_not_found", functionId);
    try {
      return await handler(payload);
    } catch (err) {
      throw new InprocInvocationError(
        err instanceof Error ? err.message : String(err),
        "invocation_failed",
        functionId,
        err instanceof Error ? err.stack : undefined,
      );
    }
  }

  // ----------------------------------------------------------------- http

  async function readBody(req: IncomingMessage, limit: number): Promise<Buffer | null> {
    const chunks: Buffer[] = [];
    let size = 0;
    for await (const chunk of req) {
      size += chunk.length;
      if (size > limit) return null;
      chunks.push(chunk as Buffer);
    }
    return Buffer.concat(chunks);
  }

  function respond(
    res: ServerResponse,
    status: number,
    body: unknown,
    extra: Record<string, string> = {},
  ): void {
    if (body === undefined) {
      // A status with an empty body.
      res.writeHead(status, extra);
      res.end();
      return;
    }
    const payload = JSON.stringify(body) ?? "null";
    res.writeHead(status, {
      ...extra,
      "content-type": "application/json",
      "content-length": Buffer.byteLength(payload),
    });
    res.end(payload);
  }

  const httpServer = createServer((req, res) => {
    void handleRequest(req, res).catch((err) => {
      logger.error("inproc http handler crashed", {
        url: req.url,
        error: err instanceof Error ? err.message : String(err),
      });
      if (!res.headersSent) respond(res, 500, { error: "internal server error" });
      else res.end();
    });
  });

  async function handleRequest(
    req: IncomingMessage,
    res: ServerResponse,
  ): Promise<void> {
    const method = (req.method ?? "GET").toUpperCase();
    const url = parseRequestUrl(req);
    if (!url) {
      respond(res, 400, { error: "invalid request target" });
      return;
    }
    if (url.pathname === READYZ) {
      respond(res, ready ? 200 : 503, { status: ready ? "ready" : "starting" });
      return;
    }
    const route = routes.get(`${method} ${url.pathname}`);
    if (!isLoopbackAddress(peerAddress(req)) && !(route?.remote || url.pathname === LIVEZ)) {
      respond(res, 404, { error: "not found" });
      return;
    }
    if (!ready && url.pathname !== LIVEZ) {
      respond(res, 503, { error: "starting" });
      return;
    }
    if (!route) {
      respond(res, 404, { error: "not found" });
      return;
    }

    const query_params: Record<string, string> = {};
    // A repeated key keeps its last value.
    for (const [k, v] of url.searchParams) query_params[k] = v;
    const headers = scalarHeaders(req);

    const fromBrowser = headers["origin"] !== undefined || !LOOPBACK_HOST.test(headers["host"] ?? "");
    if (!route.open && !route.remote && fromBrowser) {
      respond(res, 403, { error: "forbidden" });
      return;
    }
    if (!route.open && !authorize(headers)) {
      respond(res, 401, { error: "unauthorized" }, { "www-authenticate": 'Bearer realm="agentmemory"' });
      return;
    }

    const tooLarge = (extra?: Record<string, string>) =>
      respond(res, 413, { error: "request body too large" }, extra);
    if (Number(headers["content-length"]) > route.maxBodyBytes) {
      tooLarge({ connection: "close" });
      return;
    }
    const raw = await readBody(req, route.maxBodyBytes);
    if (raw === null) {
      tooLarge();
      return;
    }
    let body: unknown = null;
    if ((headers["content-type"] ?? "").split(";")[0].trim().toLowerCase() === "application/json") {
      try {
        body = JSON.parse(raw.toString("utf8"));
      } catch {
        body = null;
      }
    }

    let result: ApiResponse;
    try {
      result = await route.handler({ query_params, headers, path: route.path, method, body, hasBody: raw.length > 0, peer: peerAddress(req) });
    } catch (err) {
      const errorId = randomUUID();
      logger.error("Internal server error", {
        route: `${method} ${route.path}`,
        error_id: errorId,
        error: err instanceof Error ? err.message : String(err),
        stacktrace: err instanceof InprocInvocationError ? err.stacktrace : err instanceof Error ? err.stack : undefined,
      });
      respond(res, 500, {
        error: err instanceof Error ? err.message : String(err),
        error_id: errorId,
      });
      return;
    }

    const out = result.noBody ? undefined : result.body === undefined ? {} : result.body;
    respond(res, result.status_code, out, extraHeaders(result.headers));
  }

  // -------------------------------------------------------------- listen

  const bound = bind(httpServer, opts.restPort, host, "REST API");
  // A bind failure must surface through `listening()`, not as an unhandled
  // rejection that the daemon's suppressing handler swallows.
  bound.catch(() => {});

  const boundPort = (server: Server, requested: number): number => {
    const addr = server.address();
    return addr && typeof addr === "object" ? addr.port : requested;
  };

  const sdk: InprocSdk = {
    store,
    listening: () => bound,
    ports: () => ({ rest: boundPort(httpServer, opts.restPort) }),

    registerFunction(functionId: string, handler: Handler) {
      if (typeof handler !== "function") {
        throw new Error(
          `registerFunction needs a handler function: ${functionId}`,
        );
      }
      functions.set(functionId, handler);
    },

    route(method, path, handler, routeOpts = {}) {
      routes.set(`${method} ${path}`, {
        handler,
        path,
        open: routeOpts.open === true,
        remote: routeOpts.remote === true,
        maxBodyBytes: routeOpts.maxBodyBytes ?? maxBodyBytes,
      });
    },

    trigger<_TInput, TOutput>(request: { function_id: string; payload?: unknown }): Promise<TOutput> {
      return invoke(request.function_id, request.payload) as Promise<TOutput>;
    },

    setReady() {
      ready = true;
    },

    async shutdown(beforeStoreClose?: () => Promise<void> | void) {
      try {
        await new Promise<void>((resolve) => httpServer.close(() => resolve()));
        await beforeStoreClose?.();
      } finally {
        store.close();
      }
    },
  };

  return sdk;
}

function bind(
  server: Server,
  port: number,
  host: string,
  what: string,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const onError = (err: Error) => {
      server.off("listening", onListening);
      reject(new Error(`inproc ${what} could not bind ${host}:${port}: ${err.message}`));
    };
    const onListening = () => {
      server.off("error", onError);
      resolve();
    };
    server.once("error", onError);
    server.once("listening", onListening);
    server.listen(port, host);
  });
}
