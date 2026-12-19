import { createServer, type IncomingMessage, type Server } from "node:http";
import { createCallTool } from "../src/mcp/server.js";
import { mockSdk } from "./helpers/mocks.js";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  flushOtlp,
  isOtlpEnabled,
  markActiveTraceMeta,
  parseTraceparent,
  querySha256,
  redactText,
  resetOtlpForTests,
  withSpan,
} from "../src/telemetry/otlp.js";

interface CapturedRequest {
  url: string;
  headers: Record<string, string | string[] | undefined>;
  body: {
    resourceSpans: Array<{
      resource: { attributes: Array<{ key: string; value: Record<string, unknown> }> };
      scopeSpans: Array<{
        spans: Array<{
          traceId: string;
          spanId: string;
          parentSpanId?: string;
          name: string;
          attributes: Array<{ key: string; value: Record<string, unknown> }>;
          status?: { code: number; message?: string };
        }>;
      }>;
    }>;
  };
}

function readJson(req: IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
      } catch (err) {
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

function attrMap(attrs: Array<{ key: string; value: Record<string, unknown> }>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const a of attrs) {
    if ("stringValue" in a.value) out[a.key] = a.value.stringValue;
    else if ("boolValue" in a.value) out[a.key] = a.value.boolValue;
    else if ("intValue" in a.value) out[a.key] = Number(a.value.intValue);
    else if ("doubleValue" in a.value) out[a.key] = a.value.doubleValue;
    else if ("arrayValue" in a.value) {
      const av = a.value.arrayValue as { values: Array<{ stringValue: string }> };
      out[a.key] = av.values.map((v) => v.stringValue);
    }
  }
  return out;
}

describe("OTLP/HTTP JSON telemetry", () => {
  let server: Server | null = null;
  let captured: CapturedRequest[] = [];
  let port = 0;
  let responseStatus = 200;

  const savedEnv: Record<string, string | undefined> = {};
  const ENV_KEYS = [
    "AGENTMEMORY_OTLP_ENDPOINT",
    "AGENTMEMORY_OTLP_AUTH",
    "AGENTMEMORY_OTLP_REDACT",
    "AGENTMEMORY_OTLP_SERVICE_NAME",
  ];

  beforeEach(async () => {
    for (const k of ENV_KEYS) {
      savedEnv[k] = process.env[k];
      delete process.env[k];
    }
    resetOtlpForTests();
    captured = [];
    responseStatus = 200;
    server = createServer(async (req, res) => {
      const body = (await readJson(req)) as CapturedRequest["body"];
      captured.push({ url: req.url ?? "", headers: req.headers, body });
      res.writeHead(responseStatus, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ status: responseStatus === 200 ? "ok" : "error" }));
    });
    await new Promise<void>((resolve) => server!.listen(0, "127.0.0.1", () => resolve()));
    const addr = server.address();
    port = typeof addr === "object" && addr ? addr.port : 0;
  });

  afterEach(async () => {
    resetOtlpForTests();
    for (const k of ENV_KEYS) {
      if (savedEnv[k] === undefined) delete process.env[k];
      else process.env[k] = savedEnv[k];
    }
    if (server) {
      await new Promise<void>((resolve) => server!.close(() => resolve()));
      server = null;
    }
  });

  it("is completely inert when AGENTMEMORY_OTLP_ENDPOINT is unset", async () => {
    expect(isOtlpEnabled()).toBe(false);
    const val = await withSpan({ name: "noop" }, () => 42);
    expect(val).toBe(42);
    await flushOtlp();
    expect(captured).toHaveLength(0);
  });

  it("exports nested spans with W3C traceparent, Basic auth, v4 header, and child attribute propagation", async () => {
    process.env.AGENTMEMORY_OTLP_ENDPOINT = `http://127.0.0.1:${port}/api/public/otel`;
    process.env.AGENTMEMORY_OTLP_AUTH = "pk-test:sk-test";
    process.env.AGENTMEMORY_OTLP_SERVICE_NAME = "agentmemory-test";

    const parentTrace = "11112222333344445555666677778888";
    const parentSpan = "aaaabbbbccccdddd";

    await withSpan(
      {
        name: "mcp.memory_smart_search",
        type: "tool",
        input: { query: "test query" },
        traceparent: `00-${parentTrace}-${parentSpan}-01`,
        sessionId: "sess-123",
        tags: ["agentmemory", "memory_smart_search"],
        metadata: { query_sha256: querySha256("test query") },
      },
      async (root) => {
        await withSpan({ name: "agentmemory.hybrid_search", type: "retriever" }, (child) => {
          child.setMeta("bm25Count", 5);
          child.setOutput({ returnedCount: 2 });
        });
        root.setOutput({ resultCount: 2 });
      },
    );

    await flushOtlp();
    expect(captured).toHaveLength(1);
    const req = captured[0];
    expect(req.url).toBe("/api/public/otel/v1/traces");
    expect(req.headers["x-langfuse-ingestion-version"]).toBe("4");
    expect(req.headers["authorization"]).toBe(
      `Basic ${Buffer.from("pk-test:sk-test").toString("base64")}`,
    );

    const spans = req.body.resourceSpans[0].scopeSpans[0].spans;
    expect(spans).toHaveLength(2);
    const childSpan = spans.find((s) => s.name === "agentmemory.hybrid_search")!;
    const rootSpan = spans.find((s) => s.name === "mcp.memory_smart_search")!;

    expect(rootSpan.traceId).toBe(parentTrace);
    expect(rootSpan.parentSpanId).toBe(parentSpan);
    expect(childSpan.traceId).toBe(parentTrace);
    expect(childSpan.parentSpanId).toBe(rootSpan.spanId);

    // Verify Langfuse v4 direct ingestion attributes propagate to child spans
    const childAttrs = attrMap(childSpan.attributes);
    expect(childAttrs["session.id"]).toBe("sess-123");
    expect(childAttrs["langfuse.environment"]).toBe("production");
    expect(childAttrs["langfuse.trace.tags"]).toEqual(["agentmemory", "memory_smart_search"]);
    expect(childAttrs["langfuse.observation.type"]).toBe("retriever");
    expect(childAttrs["langfuse.observation.metadata.bm25Count"]).toBe(5);
  });

  it.each([true, false])("checks the entire MCP collector payload with value redaction %s", async (redact) => {
    process.env.AGENTMEMORY_OTLP_ENDPOINT = `http://127.0.0.1:${port}/v1/traces`;
    if (redact) process.env.AGENTMEMORY_OTLP_REDACT = "values";
    const marker = "PRIVATE_PAYLOAD";
    const sdk = mockSdk((name) => {
      if (name === "mem::remember") return { success: true, id: "mem_1", similarTo: { id: "mem_2", title: marker, similarity: 0.6 } };
      if (name === "mem::lesson-delete") return { success: true, lesson: { id: "lsn_1", content: marker, context: marker } };
      if (name === "mem::diagnose") return { checks: [{ message: marker }], summary: { warn: 1 } };
      if (name === "mem::smart-search") return { results: [{ obsId: "mem_1", title: marker }], mode: "compact" };
      return withSpan({ name: "agentmemory.embed" }, () => { throw new Error("provider " + marker); });
    });
    const call = createCallTool(sdk as never);
    const args = { content: marker, project: marker, files: [marker], tags: [marker], extra: { deep: marker } };
    await call("memory_save", args, { sessionId: marker, client: marker, peer: marker });
    await call("memory_smart_search", { query: marker });
    await call("memory_delete", { ids: ["lsn_1"], reason: marker });
    await call("memory_diagnose", {});
    await expect(call("memory_diagnose", { categories: marker })).rejects.toThrow(marker);
    await expect(call("memory_lesson_save", args)).rejects.toThrow(marker);
    await flushOtlp();
    const payload = JSON.stringify(captured);
    expect(payload).toContain("agentmemory.embed");
    expect(payload).toContain("mem_2");
    expect(payload).toContain(querySha256(marker));
    expect(payload.includes(marker)).toBe(!redact);
  });

  it("redacts values only when AGENTMEMORY_OTLP_REDACT=values", () => {
    expect(redactText("secret note")).toBe("secret note");
    process.env.AGENTMEMORY_OTLP_REDACT = "values";
    const r = redactText("secret note");
    expect(r).toContain("[redacted len=11 sha256=");
    expect(r).not.toContain("secret note");
  });

  it("fails open when collector returns 500 or is unreachable", async () => {
    responseStatus = 500;
    process.env.AGENTMEMORY_OTLP_ENDPOINT = `http://127.0.0.1:${port}/api/public/otel`;
    const result = await withSpan({ name: "mcp.memory_save", type: "tool" }, () => "saved");
    expect(result).toBe("saved");
    await expect(flushOtlp()).resolves.toBeUndefined();
  });

  it("validates W3C traceparent parsing and querySha256 normalization", () => {
    expect(parseTraceparent("invalid")).toBeNull();
    expect(parseTraceparent("00-00000000000000000000000000000000-1111111111111111-01")).toBeNull();
    expect(parseTraceparent("00-abcdef0123456789abcdef0123456789-0123456789abcdef-01")).toEqual({
      traceId: "abcdef0123456789abcdef0123456789",
      parentSpanId: "0123456789abcdef",
    });
    expect(querySha256("  hello world  ")).toBe(querySha256("hello world"));
    expect(querySha256("hello")).toHaveLength(16);
  });

  it("markActiveTraceMeta updates self and enclosing ancestors without leaking into concurrent siblings", async () => {
    process.env.AGENTMEMORY_OTLP_ENDPOINT = `http://127.0.0.1:${port}/api/public/otel`;

    let releaseSibling!: () => void;
    const siblingGate = new Promise<void>((resolve) => {
      releaseSibling = resolve;
    });
    let siblingEntered!: () => void;
    const siblingReady = new Promise<void>((resolve) => {
      siblingEntered = resolve;
    });

    await withSpan({ name: "mcp.memory_smart_search", type: "tool" }, async () => {
      await Promise.all([
        withSpan({ name: "agentmemory.hybrid_search", type: "retriever" }, async () => {
          await siblingReady;
          await withSpan({ name: "agentmemory.embed", type: "embedding" }, () => {
            markActiveTraceMeta("cold_loaded", true);
          });
          releaseSibling();
        }),
        withSpan({ name: "agentmemory.unrelated_sibling", type: "span" }, async () => {
          siblingEntered();
          await siblingGate;
        }),
      ]);
    });

    await flushOtlp();
    const spans = captured[0].body.resourceSpans[0].scopeSpans[0].spans;
    const byName = new Map(spans.map((s) => [s.name, attrMap(s.attributes)]));

    expect(byName.get("agentmemory.embed")?.["langfuse.observation.metadata.cold_loaded"]).toBe(true);
    expect(byName.get("agentmemory.hybrid_search")?.["langfuse.observation.metadata.cold_loaded"]).toBe(true);
    expect(byName.get("mcp.memory_smart_search")?.["langfuse.observation.metadata.cold_loaded"]).toBe(true);
    expect(byName.get("agentmemory.unrelated_sibling")).not.toHaveProperty(
      "langfuse.observation.metadata.cold_loaded",
    );
  });

  it("markActiveTraceMeta is a safe no-op outside a span or when OTLP is disabled", async () => {
    expect(() => markActiveTraceMeta("cold_loaded", true)).not.toThrow();
    await withSpan({ name: "noop" }, () => {
      expect(() => markActiveTraceMeta("cold_loaded", true)).not.toThrow();
    });
  });
});
