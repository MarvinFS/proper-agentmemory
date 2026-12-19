import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { request } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { bearerAuthorizer } from "../src/auth.js";
import { registerRestRoutes } from "../src/http/api.js";
import { logger } from "../src/logger.js";
import {
  createInprocSdk,
  isLoopbackAddress,
  type ApiResponse,
  type InprocSdk,
  type InprocSdkOptions,
  type RouteHandler,
  type RouteOptions,
} from "../src/runtime/sdk.js";
import { send } from "./helpers/http.js";
import { allowAll } from "./helpers/mocks.js";

// The daemon's routes and clients are written against this request and
// response contract; a change that looks nicer here is a production bug.
describe("http server", () => {
  let dir: string;
  let sdk: InprocSdk;
  let base: string;
  let stores = 0;

  async function start(opts: Partial<InprocSdkOptions> = {}, ready = true) {
    sdk = createInprocSdk({ restPort: 0, sqlitePath: join(dir, `state-${++stores}.sqlite`), authorize: allowAll, ...opts });
    await sdk.listening();
    base = `http://127.0.0.1:${sdk.ports().rest}`;
    if (ready) sdk.setReady();
  }

  const route = (method: "GET" | "POST", path: string, handler: RouteHandler, opts?: RouteOptions) =>
    sdk.route(method, `/agentmemory/${path}`, handler, opts);
  const answer = (body: unknown = {}, status_code = 200): RouteHandler => async () => ({ status_code, body });

  beforeEach(async () => {
    dir = mkdtempSync(join(tmpdir(), "am-http-"));
    await start();
  });

  afterEach(async () => {
    await sdk.shutdown();
    rmSync(dir, { recursive: true, force: true });
  });

  it("answers 503 on readyz and every route but livez until setReady()", async () => {
    await sdk.shutdown();
    await start({}, false);
    route("GET", "livez", answer({ status: "ok" }));
    route("GET", "x", answer({ ok: true }));

    let res = await fetch(`${base}/agentmemory/readyz`);
    expect(res.status).toBe(503);
    expect(await res.json()).toEqual({ status: "starting" });
    res = await fetch(`${base}/agentmemory/x`);
    expect(res.status).toBe(503);
    expect(await res.json()).toEqual({ error: "starting" });
    res = await fetch(`${base}/agentmemory/nope`);
    expect(res.status).toBe(503);
    res = await fetch(`${base}/agentmemory/livez`);
    expect(res.status).toBe(200);

    sdk.setReady();
    res = await fetch(`${base}/agentmemory/readyz`);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ status: "ready" });
    res = await fetch(`${base}/agentmemory/x`);
    expect(res.status).toBe(200);
    res = await fetch(`${base}/agentmemory/nope`);
    expect(res.status).toBe(404);
  });

  it("maps a request into the handler's request shape", async () => {
    let seen: any;
    route("POST", "echo", async (req) => {
      seen = req;
      return { status_code: 200, body: { ok: true } };
    });

    const res = await fetch(`${base}/agentmemory/echo?limit=5`, {
      method: "POST",
      headers: { "content-type": "application/json", "x-probe": "yes" },
      body: JSON.stringify({ hello: "world" }),
    });

    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toBe("application/json");
    expect(await res.json()).toEqual({ ok: true });

    expect(seen.method).toBe("POST");
    expect(seen.path).toBe("/agentmemory/echo");
    expect(seen.query_params).toEqual({ limit: "5" });
    expect(seen.body).toEqual({ hello: "world" });
    expect(seen.headers["x-probe"]).toBe("yes");
  });

  it("collapses a repeated query key to its last value", async () => {
    let seen: any;
    route("GET", "q", async (req) => {
      seen = req;
      return { status_code: 200, body: {} };
    });

    await fetch(`${base}/agentmemory/q?tag=a&tag=b&one=1`);
    // The last value wins, never an array.
    expect(seen.query_params).toEqual({ tag: "b", one: "1" });
    expect(Array.isArray(seen.query_params.tag)).toBe(false);
  });

  it("matches a route on its method and exact path", async () => {
    route("GET", "memories/fixed", answer({ fixed: true }));

    expect(await (await fetch(`${base}/agentmemory/memories/fixed`)).json()).toEqual({ fixed: true });
    expect((await fetch(`${base}/agentmemory/memories/fixed`, { method: "POST" })).status).toBe(404);
    expect((await fetch(`${base}/agentmemory/memories/other`)).status).toBe(404);
    expect((await fetch(`${base}/agentmemory/memories/fixed/extra`)).status).toBe(404);
  });

  it("answers 400 for an unparseable request target and keeps serving", async () => {
    const rawStatus = (port: number, target: string, headers: Record<string, string>) =>
      new Promise<number | "closed">((resolve) => {
        const req = request({ host: "127.0.0.1", port, method: "GET", path: target, headers }, (res) => {
          resolve(res.statusCode ?? 0);
          res.resume();
        });
        req.on("error", () => resolve("closed"));
        req.on("upgrade", () => resolve(101));
        req.end();
      });

    expect(await rawStatus(sdk.ports().rest, "//[/", {})).toBe(400);
    // Still alive afterwards.
    expect((await fetch(`${base}/agentmemory/livez-probe`)).status).toBe(404);
  });

  it("ignores a handler's content-type and always answers JSON", async () => {
    route("GET", "html", async () => ({
      status_code: 200,
      headers: { "Content-Type": "text/html" },
      body: "<h1>hi</h1>",
    }));

    const res = await fetch(`${base}/agentmemory/html`);
    expect(res.headers.get("content-type")).toBe("application/json");
    expect(await res.text()).toBe('"<h1>hi</h1>"');
  });

  it("parses a body only for application/json", async () => {
    let seen: any;
    route("POST", "body", async (req) => {
      seen = req;
      return { status_code: 200, body: {} };
    });

    await fetch(`${base}/agentmemory/body`, {
      method: "POST",
      headers: { "content-type": "text/plain" },
      body: '{"a":1}',
    });
    expect(seen.body).toBeNull();

    await fetch(`${base}/agentmemory/body`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: "not json",
    });
    expect(seen.body).toBeNull();
  });

  it.each([
    ["application/json", true],
    ["application/json; charset=utf-8", true],
    ["  Application/JSON ;charset=utf-8", true],
    ["text/plain; x=application/json", false],
    ["text/plain;application/json", false],
    ["multipart/form-data; boundary=application/json", false],
    ["application/jsonx", false],
    ["x-application/json", false],
    ["application/vnd.api+json", false],
    ["", false],
  ])("parses a body of media type %j: %s", async (contentType, parsed) => {
    let seen: any;
    route("POST", "media", async (req) => {
      seen = req;
      return { status_code: 200, body: {} };
    });

    const res = await send(sdk.ports().rest, {
      method: "POST",
      path: "/agentmemory/media",
      headers: { "content-type": contentType },
      chunks: ['{"a":1}'],
    });

    expect(res.status).toBe(200);
    expect(seen.body).toEqual(parsed ? { a: 1 } : null);
  });

  it("answers 404 for an unknown route and 500, with an error id and a logged stack, for a throwing handler", async () => {
    route("GET", "boom", async () => {
      throw new Error("kaboom");
    });

    expect((await fetch(`${base}/agentmemory/nope`)).status).toBe(404);

    const res = await fetch(`${base}/agentmemory/boom`);
    expect(res.status).toBe(500);
    const body = (await res.json()) as { error: string; error_id: string };
    expect(body.error).toBe("kaboom");
    expect(body.error_id).toBeTruthy();
    expect(logger.error).toHaveBeenCalledWith(
      "Internal server error",
      expect.objectContaining({
        route: "GET /agentmemory/boom",
        error_id: body.error_id,
        stacktrace: expect.stringContaining("kaboom"),
      }),
    );
  });

  it("answers 500 for a handler that throws before returning a promise", async () => {
    route("GET", "sync-boom", (() => {
      throw new Error("sync kaboom");
    }) as never);
    const res = await fetch(`${base}/agentmemory/sync-boom`);
    expect(res.status).toBe(500);
    expect(((await res.json()) as { error: string }).error).toBe("sync kaboom");
  });

  it("answers 413 for a body over the limit", async () => {
    await sdk.shutdown();
    await start({ maxBodyBytes: 100 });
    route("POST", "sink", answer());
    const post = (body: string) =>
      fetch(`${base}/agentmemory/sink`, { method: "POST", headers: { "content-type": "application/json" }, body });

    expect((await post(JSON.stringify({ a: "x".repeat(10) }))).status).toBe(200);
    const res = await post(JSON.stringify({ a: "x".repeat(500) }));
    expect(res.status).toBe(413);
    expect(await res.json()).toEqual({ error: "request body too large" });
  });

  it("lets a route set its own body limit, and keeps the server's limit for every other route", async () => {
    await sdk.shutdown();
    await start({ maxBodyBytes: 100 });
    route("POST", "sink", answer());
    route("POST", "bulk", answer(), { maxBodyBytes: 1000 });
    const post = (path: string, size: number) =>
      fetch(`${base}/agentmemory/${path}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ a: "x".repeat(size) }),
      });

    expect((await post("sink", 500)).status).toBe(413);
    expect((await post("bulk", 500)).status).toBe(200);
    expect((await post("bulk", 2000)).status).toBe(413);
    expect((await post("sink", 10)).status).toBe(200);
  });

  describe("body size", () => {
    let runs: number;

    beforeEach(async () => {
      await sdk.shutdown();
      await start({ maxBodyBytes: 100 });
      runs = 0;
      const counted: RouteHandler = async () => {
        runs++;
        return { status_code: 200, body: {} };
      };
      route("POST", "sink", counted);
      route("POST", "bulk", counted, { maxBodyBytes: 1000 });
    });

    const post = (path: string, headers: Record<string, string>, chunks: string[], complete = true) =>
      send(sdk.ports().rest, {
        method: "POST",
        path: `/agentmemory/${path}`,
        headers: { "content-type": "application/json", ...headers },
        chunks,
        complete,
      });

    it("answers 413 without reading the body when Content-Length is above the limit", async () => {
      // One byte of the 101 declared is written and the body is left open: a server that read it would wait here.
      const res = await post("sink", { "content-length": "101" }, ["{"], false);
      expect(res.status).toBe(413);
      expect(JSON.parse(res.text)).toEqual({ error: "request body too large" });

      const bulk = await post("bulk", { "content-length": "1001" }, ["{"], false);
      expect(bulk.status).toBe(413);
      expect(runs).toBe(0);

      const connection = await new Promise<string | undefined>((resolve) => {
        const req = request(
          {
            host: "127.0.0.1",
            port: sdk.ports().rest,
            method: "POST",
            path: "/agentmemory/sink",
            headers: { "content-type": "application/json", "content-length": "101" },
          },
          (r) => {
            resolve(r.headers.connection);
            r.resume();
            req.destroy();
          },
        );
        req.on("error", () => {});
        req.write("{");
      });
      expect(connection).toBe("close");
    });

    it("takes the limit of the route for a declared Content-Length", async () => {
      const body = JSON.stringify({ a: "x".repeat(200) });
      expect(body.length).toBeGreaterThan(100);

      expect((await post("bulk", { "content-length": String(body.length) }, [body])).status).toBe(200);
      expect(runs).toBe(1);
    });

    it("accepts a body of exactly the limit and refuses one a byte over", async () => {
      const exact = JSON.stringify({ a: "x".repeat(100 - 8) });
      expect(exact.length).toBe(100);

      expect((await post("sink", { "content-length": "100" }, [exact])).status).toBe(200);
      expect((await post("sink", { "content-length": "101" }, [`${exact} `])).status).toBe(413);
      expect(runs).toBe(1);
    });

    it("counts the bytes of a body that declares no length, and never runs the handler for one over the limit", async () => {
      const chunk = "x".repeat(60);
      const res = await post("sink", {}, [chunk, chunk, chunk]);

      expect(res.status).toBe(413);
      expect(runs).toBe(0);
      expect((await post("sink", {}, ['{"a":1}'])).status).toBe(200);
    });
  });

  describe("browser guard on loopback-only routes", () => {
    let runs: number;
    const counted: RouteHandler = async () => {
      runs++;
      return { status_code: 200, body: { ran: true } };
    };
    const call = (method: "GET" | "POST", path: string, headers: Record<string, string> = {}) =>
      send(sdk.ports().rest, {
        method,
        path: `/agentmemory/${path}`,
        headers: method === "POST" ? { "content-type": "text/plain", ...headers } : headers,
        chunks: method === "POST" ? ['{"a":1}'] : [],
      });

    beforeEach(() => {
      runs = 0;
      route("GET", "local", counted);
      route("POST", "local", counted);
      route("GET", "remote", counted, { remote: true });
      route("GET", "open", counted, { open: true });
      route("GET", "livez", counted, { open: true, remote: true });
    });

    it.each(["http://evil.example", "http://127.0.0.1:3111", "null", ""])(
      "answers 403 to an Origin header of %j, on a GET and on a POST, and does not run the handler",
      async (origin) => {
        for (const method of ["GET", "POST"] as const) {
          const res = await call(method, "local", { origin });
          expect(res.status).toBe(403);
          expect(JSON.parse(res.text)).toEqual({ error: "forbidden" });
        }
        expect(runs).toBe(0);
      },
    );

    it.each(["evil.example:3111", "evil.example", "localhost.evil.example:3111", "127.0.0.1.evil.example", "192.0.2.10:3111", "[::2]:3111", "localhost:3111@evil.example", "localhostx"])(
      "answers 403 to a Host of %s and does not run the handler",
      async (host) => {
        const res = await call("GET", "local", { host });
        expect(res.status).toBe(403);
        expect(JSON.parse(res.text)).toEqual({ error: "forbidden" });
        expect(runs).toBe(0);
      },
    );

    it("serves localhost, 127.0.0.1 and [::1], with or without a port and in any case", async () => {
      const port = sdk.ports().rest;
      for (const host of [`localhost:${port}`, `127.0.0.1:${port}`, `[::1]:${port}`, `LocalHost:${port}`, "localhost", "127.0.0.1", "[::1]"]) {
        const res = await call("GET", "local", { host });
        expect(res.status, host).toBe(200);
      }
      expect(runs).toBe(7);
    });

    it("leaves a remote route, an open route, livez and readyz to their own rules", async () => {
      const browser = { origin: "http://evil.example", host: "evil.example:3111" };
      for (const path of ["remote", "open", "livez", "readyz"]) {
        const res = await call("GET", path, browser);
        expect(res.status, path).toBe(200);
      }
      expect(runs).toBe(3);
    });

    it("refuses before authorize, so a server with no secret and one with a secret answer alike", async () => {
      await sdk.shutdown();
      await start({ authorize: bearerAuthorizer("s3cret") });
      route("GET", "local", counted);

      expect((await call("GET", "local", { origin: "http://evil.example" })).status).toBe(403);
      expect((await call("GET", "local", { host: "evil.example" })).status).toBe(403);
      expect((await call("GET", "local")).status).toBe(401);
      expect((await call("GET", "local", { authorization: "Bearer s3cret" })).status).toBe(200);
      expect(runs).toBe(1);
    });

    it("answers 404 to a LAN peer before it asks about Origin or Host", async () => {
      await sdk.shutdown();
      await start({ peerAddress: () => "192.0.2.20" });
      route("GET", "local", counted);

      expect((await call("GET", "local", { origin: "http://evil.example" })).status).toBe(404);
      expect(runs).toBe(0);
    });
  });

  describe("authorization", () => {
    const SECRET = "s3cret";
    let handlerRuns: number;

    beforeEach(async () => {
      await sdk.shutdown();
      await start({ authorize: bearerAuthorizer(SECRET), maxBodyBytes: 100 });
      handlerRuns = 0;
      route("GET", "guarded", async () => {
        handlerRuns++;
        return { status_code: 200, body: { ok: true } };
      });
      route("POST", "sink", async () => {
        handlerRuns++;
        return { status_code: 200, body: {} };
      });
      route("GET", "livez", answer({ status: "ok" }), { open: true });
    });

    it("runs authorize before the handler and answers 401 when it refuses", async () => {
      const missing = await fetch(`${base}/agentmemory/guarded`);
      expect(missing.status).toBe(401);
      expect(missing.headers.get("www-authenticate")).toBe('Bearer realm="agentmemory"');
      expect(await missing.json()).toEqual({ error: "unauthorized" });

      const wrong = await fetch(`${base}/agentmemory/guarded`, { headers: { authorization: "Bearer nope" } });
      expect(wrong.status).toBe(401);
      expect(wrong.headers.get("www-authenticate")).toBe('Bearer realm="agentmemory"');
      expect(handlerRuns).toBe(0);

      const ok = await fetch(`${base}/agentmemory/guarded`, { headers: { authorization: `Bearer ${SECRET}` } });
      expect(ok.status).toBe(200);
      expect(handlerRuns).toBe(1);
    });

    it("never gates an open route or readyz", async () => {
      expect((await fetch(`${base}/agentmemory/livez`)).status).toBe(200);
      expect((await fetch(`${base}/agentmemory/readyz`)).status).toBe(200);
    });

    it("answers an unknown route 404, not 401", async () => {
      expect((await fetch(`${base}/agentmemory/nope`)).status).toBe(404);
    });

    it("refuses before the body is read: an oversized unauthenticated POST is a 401, not a 413", async () => {
      const post = (headers: Record<string, string>) =>
        fetch(`${base}/agentmemory/sink`, {
          method: "POST",
          headers: { "content-type": "application/json", ...headers },
          body: JSON.stringify({ a: "x".repeat(500) }),
        });

      expect((await post({})).status).toBe(401);
      expect((await post({ authorization: `Bearer ${SECRET}` })).status).toBe(413);
      expect(handlerRuns).toBe(0);
    });

    it("refuses before the body is read on a route with a raised limit too", async () => {
      route("POST", "bulk", async () => {
        handlerRuns++;
        return { status_code: 200, body: {} };
      }, { maxBodyBytes: 1000 });
      const post = (headers: Record<string, string>, size: number) =>
        fetch(`${base}/agentmemory/bulk`, {
          method: "POST",
          headers: { "content-type": "application/json", ...headers },
          body: JSON.stringify({ a: "x".repeat(size) }),
        });

      expect((await post({}, 500)).status).toBe(401);
      expect((await post({ authorization: `Bearer ${SECRET}` }, 500)).status).toBe(200);
      expect(handlerRuns).toBe(1);
    });

    it("keeps the LAST of a repeated header", async () => {
      const statusWith = (headers: string[]) =>
        new Promise<number>((resolve) => {
          const req = request(
            { host: "127.0.0.1", port: sdk.ports().rest, method: "GET", path: "/agentmemory/guarded" },
            (res) => {
              resolve(res.statusCode ?? 0);
              res.resume();
            },
          );
          // setHeader with an array writes one line per value, in order.
          req.setHeader("Authorization", headers);
          req.end();
        });
      expect(await statusWith([`Bearer ${SECRET}`, "Bearer wrong"])).toBe(401);
      expect(await statusWith(["Bearer wrong", `Bearer ${SECRET}`])).toBe(200);
    });
  });

  describe("function registry", () => {
    it("invokes a registered function through trigger", async () => {
      sdk.registerFunction("event::observation", (async (payload: { n: number }) => ({ ok: true, n: payload.n })) as never);
      await expect(sdk.trigger({ function_id: "event::observation", payload: { n: 7 } })).resolves.toEqual({
        ok: true,
        n: 7,
      });
    });

    it("rejects an unknown function id with function_not_found", async () => {
      await expect(sdk.trigger({ function_id: "mem::nope", payload: {} })).rejects.toMatchObject({
        code: "function_not_found",
        message: "Function not found",
        function_id: "mem::nope",
      });
    });

    it("rejects a failing function with invocation_failed, keeping its message and the original stack", async () => {
      sdk.registerFunction("mem::boom", (async () => {
        throw new Error("nope");
      }) as never);
      await expect(sdk.trigger({ function_id: "mem::boom", payload: {} })).rejects.toMatchObject({
        code: "invocation_failed",
        message: "nope",
        function_id: "mem::boom",
        stacktrace: expect.stringContaining("nope"),
      });
    });

    it("runs a function's synchronous part before trigger returns", async () => {
      let ran = false;
      sdk.registerFunction("mem::sync-part", (async () => {
        ran = true;
        await Promise.resolve();
      }) as never);
      const pending = sdk.trigger({ function_id: "mem::sync-part", payload: {} });
      expect(ran).toBe(true);
      await pending;
    });
  });
});

describe("isLoopbackAddress", () => {
  it.each(["127.0.0.1", "127.8.9.10", "::1", "::ffff:127.0.0.1"])("%s is loopback", (a) => {
    expect(isLoopbackAddress(a)).toBe(true);
  });
  it.each(["192.0.2.10", "198.51.100.10", "::ffff:198.51.100.10", "fe80::1", "", undefined])("%s is not", (a) => {
    expect(isLoopbackAddress(a)).toBe(false);
  });
});

// Peers are injected, so the suite never depends on DNS, IPv6 or the OS routing table.
describe("remote route gating, handler headers and noBody", () => {
  let dir: string;
  let sdk: InprocSdk;
  let base: string;
  let peer = "127.0.0.1";

  const route = (path: string, method: "GET" | "POST", opts: RouteOptions, result: ApiResponse) =>
    sdk.route(method, `/agentmemory/${path}`, async () => result, opts);

  beforeEach(async () => {
    dir = mkdtempSync(join(tmpdir(), "am-http-remote-"));
    sdk = createInprocSdk({ restPort: 0, sqlitePath: join(dir, "s.sqlite"), authorize: allowAll, peerAddress: () => peer });
    await sdk.listening();
    base = `http://127.0.0.1:${sdk.ports().rest}`;
    sdk.setReady();
    peer = "127.0.0.1";
    route("local", "GET", {}, { status_code: 200, body: { who: "local" } });
    route("open", "GET", { remote: true }, { status_code: 200, body: { who: "remote" } });
    route("livez", "GET", {}, { status_code: 200, body: { status: "ok" } });
  });

  afterEach(async () => {
    await sdk.shutdown();
    rmSync(dir, { recursive: true, force: true });
  });

  it("serves every route to a loopback peer", async () => {
    expect((await fetch(`${base}/agentmemory/local`)).status).toBe(200);
    expect((await fetch(`${base}/agentmemory/open`)).status).toBe(200);
  });

  it("hides every route but the remote ones, livez and readyz from a LAN peer", async () => {
    peer = "192.0.2.20";
    expect((await fetch(`${base}/agentmemory/local`)).status).toBe(404);
    expect((await fetch(`${base}/agentmemory/nope`)).status).toBe(404);
    expect((await fetch(`${base}/agentmemory/open`)).status).toBe(200);
    expect((await fetch(`${base}/agentmemory/livez`)).status).toBe(200);
    expect((await fetch(`${base}/agentmemory/readyz`)).status).toBe(200);
  });

  it("answers 404, not 503, to a LAN peer before the daemon is ready", async () => {
    const closed = createInprocSdk({ restPort: 0, sqlitePath: join(dir, "c.sqlite"), authorize: allowAll, peerAddress: () => "192.0.2.20" });
    await closed.listening();
    closed.route("GET", "/agentmemory/local", async () => ({ status_code: 200, body: {} }));
    const url = `http://127.0.0.1:${closed.ports().rest}/agentmemory/local`;
    expect((await fetch(url)).status).toBe(404);
    await closed.shutdown();
  });

  it("applies string headers a handler returns, but never content-type or content-length", async () => {
    route(
      "hdr",
      "GET",
      {},
      { status_code: 405, headers: { allow: "POST", "Content-Type": "text/plain", "content-length": "1", bad: 3 as never }, body: { e: 1 } },
    );
    const res = await fetch(`${base}/agentmemory/hdr`);
    expect(res.status).toBe(405);
    expect(res.headers.get("allow")).toBe("POST");
    expect(res.headers.get("content-type")).toBe("application/json");
    expect(res.headers.get("bad")).toBeNull();
    expect(await res.json()).toEqual({ e: 1 });
  });

  it("sends a status with an empty body for noBody", async () => {
    route("nb", "POST", {}, { status_code: 202, noBody: true, body: { ignored: true } });
    const res = await fetch(`${base}/agentmemory/nb`, { method: "POST" });
    expect(res.status).toBe(202);
    expect(await res.text()).toBe("");
  });
});

// A second daemon started on the port of a live one (same SQLite file) must
// fail its boot through listening() and leave the first daemon and the store
// untouched: src/index.ts turns that rejection into a non-zero exit.
describe("http server bind on a busy port", () => {
  let dir: string;
  const open: InprocSdk[] = [];

  afterEach(async () => {
    for (const sdk of open.splice(0)) await sdk.shutdown();
    rmSync(dir, { recursive: true, force: true });
  });

  it("rejects listening() with a clear bind error and leaves the first instance and its store intact", async () => {
    dir = mkdtempSync(join(tmpdir(), "am-http-busy-"));
    const sqlitePath = join(dir, "state.sqlite");

    const first = createInprocSdk({ restPort: 0, sqlitePath, authorize: allowAll });
    open.push(first);
    await first.listening();
    first.setReady();
    first.store.set("scope", "k", { v: 1 });
    const port = first.ports().rest;

    const second = createInprocSdk({ restPort: port, sqlitePath, authorize: allowAll });
    open.push(second);
    await expect(second.listening()).rejects.toThrow(
      new RegExp(`inproc REST API could not bind 127\.0\.0\.1:${port}: .*EADDRINUSE`),
    );
    await second.shutdown();
    open.pop();

    expect(first.store.get("scope", "k")).toEqual({ v: 1 });
    first.store.set("scope", "k2", { v: 2 });
    expect(first.store.get("scope", "k2")).toEqual({ v: 2 });
    const res = await fetch(`http://127.0.0.1:${port}/agentmemory/readyz`);
    expect(res.status).toBe(200);
  });
});

describe("REST JSON body enforcement over HTTP and shutdown ordering", () => {
  let dir: string;
  let sdk: InprocSdk;
  let base: string;

  beforeEach(async () => {
    dir = mkdtempSync(join(tmpdir(), "am-http-json-"));
    sdk = createInprocSdk({ restPort: 0, sqlitePath: join(dir, "state.sqlite"), authorize: allowAll });
    await sdk.listening();
    base = `http://127.0.0.1:${sdk.ports().rest}`;
    sdk.setReady();
  });

  afterEach(async () => {
    await sdk.shutdown();
    rmSync(dir, { recursive: true, force: true });
  });

  it("rejects malformed JSON, non-JSON content-type, arrays, primitives, and null on JSON REST endpoints without running handlers", async () => {
    const calls: string[] = [];
    for (const fnId of ["mem::auto-forget", "mem::heal", "mem::smart-search"]) {
      sdk.registerFunction(fnId, async () => {
        calls.push(fnId);
        return { success: true };
      });
    }
    registerRestRoutes(sdk);

    const badBodies: Array<[string, Record<string, string>, string]> = [
      ["malformed json", { "content-type": "application/json" }, "{bad"],
      ["wrong content-type", { "content-type": "text/plain" }, '{"dryRun":true}'],
      ["json array", { "content-type": "application/json" }, "[]"],
      ["json string", { "content-type": "application/json" }, '"hi"'],
      ["json null", { "content-type": "application/json" }, "null"],
    ];

    for (const path of ["auto-forget", "diagnostics/heal", "smart-search"]) {
      for (const [label, headers, body] of badBodies) {
        const res = await fetch(`${base}/agentmemory/${path}`, { method: "POST", headers, body });
        expect(res.status, `${path} / ${label}`).toBe(400);
        expect(((await res.json()) as { error: string }).error).toMatch(/request body must be a JSON object/);
      }
    }
    expect(calls).toEqual([]);

    // Empty body is accepted as {} on endpoints with optional body parameters.
    expect((await fetch(`${base}/agentmemory/auto-forget`, { method: "POST" })).status).toBe(200);
    expect((await fetch(`${base}/agentmemory/diagnostics/heal`, { method: "POST" })).status).toBe(200);
    expect(calls).toEqual(["mem::auto-forget", "mem::heal"]);
  });

  it("shutdown runs beforeStoreClose after HTTP closes while the store is open, and closes the store even if the hook throws", async () => {
    const events: string[] = [];
    const first = createInprocSdk({ restPort: 0, sqlitePath: join(dir, "state1.sqlite"), authorize: allowAll });
    await first.listening();
    const port = first.ports().rest;
    await first.shutdown(async () => {
      events.push("hook-start");
      // Store is still open during the hook.
      first.store.set("scope", "during_shutdown", { ok: true });
      expect(first.store.get("scope", "during_shutdown")).toEqual({ ok: true });
      // HTTP server is already closed.
      await expect(fetch(`http://127.0.0.1:${port}/agentmemory/readyz`)).rejects.toThrow();
      events.push("hook-done");
    });
    expect(events).toEqual(["hook-start", "hook-done"]);
    expect(() => first.store.get("scope", "during_shutdown")).toThrow();

    // Even if beforeStoreClose throws, the store still closes in finally.
    const second = createInprocSdk({ restPort: 0, sqlitePath: join(dir, "state2.sqlite"), authorize: allowAll });
    await second.listening();
    await expect(
      second.shutdown(async () => {
        throw new Error("flush failed");
      }),
    ).rejects.toThrow("flush failed");
    expect(() => second.store.get("scope", "x")).toThrow();
  });
});
