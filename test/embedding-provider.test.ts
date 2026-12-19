import { describe, it, expect, vi, afterEach } from "vitest";
import { createEmbeddingProvider } from "../src/providers/embedding.js";
import { flushOtlp, resetOtlpForTests, withSpan } from "../src/telemetry/otlp.js";

const ENV: Record<string, string | undefined> = {
  OPENAI_EMBEDDING_API_KEY: "test-key",
  OPENAI_EMBEDDING_BASE_URL: "http://127.0.0.1:8901/v1",
  OPENAI_EMBEDDING_MODEL: "voyage-4-nano",
  OPENAI_EMBEDDING_DIMENSIONS: "3",
  OPENAI_EMBEDDING_QUERY_INPUT_TYPE: undefined,
  AGENTMEMORY_EMBED_TIMEOUT_MS: undefined,
  AGENTMEMORY_EMBED_INTERACTIVE_TIMEOUT_MS: undefined,
};

function stubEnv(over: Record<string, string | undefined> = {}) {
  for (const [key, value] of Object.entries({ ...ENV, ...over })) vi.stubEnv(key, value);
}

const vector = (...xs: number[]) => ({ embedding: xs });

// Answers every request with one vector of `dims` zeros per input, and records
// what was sent.
function stubFetch(respond: (input: string[]) => object = (input) => ({ data: input.map(() => vector(0, 0, 0)) })) {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, init) => {
    const { input } = JSON.parse(String(init?.body)) as { input: string[] };
    return new Response(JSON.stringify(respond(input)), { status: 200 });
  });
}
const sent = (spy: ReturnType<typeof stubFetch>, i = 0) => ({
  url: String(spy.mock.calls[i][0]),
  init: spy.mock.calls[i][1] as RequestInit,
  body: JSON.parse(String((spy.mock.calls[i][1] as RequestInit).body)),
});

afterEach(() => {
  resetOtlpForTests();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("createEmbeddingProvider", () => {
  it("returns null, BM25-only, when the key is unset or empty", () => {
    stubEnv({ OPENAI_EMBEDDING_API_KEY: undefined });
    expect(createEmbeddingProvider()).toBeNull();
    stubEnv({ OPENAI_EMBEDDING_API_KEY: "" });
    expect(createEmbeddingProvider()).toBeNull();
  });

  it("throws for a whitespace-only key instead of dropping the vector leg", () => {
    stubEnv({ OPENAI_EMBEDDING_API_KEY: "   " });
    expect(() => createEmbeddingProvider()).toThrow("OPENAI_EMBEDDING_API_KEY is set but blank");
    stubEnv({ OPENAI_EMBEDDING_API_KEY: "\t" });
    expect(() => createEmbeddingProvider()).toThrow("OPENAI_EMBEDDING_API_KEY is set but blank");
  });

  it("reads no other key or base URL variable", () => {
    stubEnv({ OPENAI_EMBEDDING_API_KEY: undefined });
    vi.stubEnv("OPENAI_API_KEY", "sk-chat-key");
    vi.stubEnv("OPENAI_BASE_URL", "https://api.openai.com");
    expect(createEmbeddingProvider()).toBeNull();

    stubEnv({ OPENAI_EMBEDDING_BASE_URL: undefined });
    expect(() => createEmbeddingProvider()).toThrow(/OPENAI_EMBEDDING_BASE_URL is required/);
  });

  it.each(["OPENAI_EMBEDDING_BASE_URL", "OPENAI_EMBEDDING_MODEL", "OPENAI_EMBEDDING_DIMENSIONS"])(
    "fails the boot naming %s when it is missing or blank",
    (name) => {
      stubEnv({ [name]: undefined });
      expect(() => createEmbeddingProvider()).toThrow(new RegExp(`^${name} is required when OPENAI_EMBEDDING_API_KEY is set`));
      stubEnv({ [name]: "  " });
      expect(() => createEmbeddingProvider()).toThrow(new RegExp(`^${name} is required`));
    },
  );

  it("rejects invalid OPENAI_EMBEDDING_DIMENSIONS values", () => {
    for (const bad of ["not-a-number", "-5", "0"]) {
      stubEnv({ OPENAI_EMBEDDING_DIMENSIONS: bad });
      expect(() => createEmbeddingProvider()).toThrow(
        new RegExp(`OPENAI_EMBEDDING_DIMENSIONS must be a positive integer, got: ${bad}`),
      );
    }
  });

  it("is named openai and declares the configured dimensions, whatever the model", () => {
    stubEnv({ OPENAI_EMBEDDING_MODEL: "text-embedding-3-large", OPENAI_EMBEDDING_DIMENSIONS: "768" });
    const provider = createEmbeddingProvider()!;
    expect(provider.name).toBe("openai");
    expect(provider.dimensions).toBe(768);
  });
});

describe("the request", () => {
  it("posts the model and the inputs with a bearer key, trimmed", async () => {
    stubEnv({ OPENAI_EMBEDDING_API_KEY: " sk-test\n" });
    const spy = stubFetch();
    await createEmbeddingProvider()!.embedBatch(["hello", "world"]);

    const { url, init, body } = sent(spy);
    expect(url).toBe("http://127.0.0.1:8901/v1/embeddings");
    expect(init.method).toBe("POST");
    expect(new Headers(init.headers).get("Authorization")).toBe("Bearer sk-test");
    expect(new Headers(init.headers).get("api-key")).toBeNull();
    expect(body).toEqual({ model: "voyage-4-nano", input: ["hello", "world"] });
  });

  it.each([
    ["https://api.openai.com", "https://api.openai.com/v1/embeddings"],
    ["https://api.deepseek.com/v1", "https://api.deepseek.com/v1/embeddings"],
    ["https://api.deepseek.com/v1/", "https://api.deepseek.com/v1/embeddings"],
    ["https://api.deepseek.com/v1///", "https://api.deepseek.com/v1/embeddings"],
    ["https://open.bigmodel.cn/api/paas/v4", "https://open.bigmodel.cn/api/paas/v4/embeddings"],
    ["http://localhost:11434/v1", "http://localhost:11434/v1/embeddings"],
    ["http://127.0.0.1:8901", "http://127.0.0.1:8901/v1/embeddings"],
  ])("appends the route to %s without doubling a version segment", async (base, expected) => {
    stubEnv({ OPENAI_EMBEDDING_BASE_URL: base });
    const spy = stubFetch();
    await createEmbeddingProvider()!.embedBatch(["hello"]);
    expect(sent(spy).url).toBe(expected);
  });

  it("raises the status and the reply of a failed request", async () => {
    stubEnv();
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("model not loaded", { status: 500 }));
    await expect(createEmbeddingProvider()!.embedBatch(["hello"])).rejects.toThrow(
      "OpenAI embedding failed (500): model not loaded",
    );
  });

  it.each([[1], [1, 1], [0, 2], [-1, 0], [0, 0.5], [0, undefined], [0, 1, 2]].map(indices => ({ indices })))(
    "rejects ambiguous positions $indices", async ({ indices }) => {
      stubEnv();
      stubFetch(() => ({ data: indices.map(index => ({ index, embedding: [1, 2, 3] })) }));
      await expect(createEmbeddingProvider()!.embedBatch(["a", "b"])).rejects.toThrow(/count|index/);
    },
  );

  it("rejects malformed or overflowing values without shifting valid siblings", async () => {
    stubEnv();
    stubFetch(() => ({ data: [vector(1, 1e100, 1), { embedding: [1, "2", null] }, vector(1, 2, 3)] }));
    const rows = await createEmbeddingProvider()!.embedBatch(["a", "b", "c"]);
    expect(rows.map(row => [...row])).toEqual([[], [], [1, 2, 3]]);
  });

  it("orders the vectors by their index, which the API does not promise to keep", async () => {
    stubEnv();
    stubFetch(() => ({
      data: [
        { index: 1, embedding: [2, 2, 2] },
        { index: 0, embedding: [1, 1, 1] },
      ],
    }));
    const out = await createEmbeddingProvider()!.embedBatch(["a", "b"]);
    expect(out.map((v) => v[0])).toEqual([1, 2]);
  });

  describe("OPENAI_EMBEDDING_QUERY_INPUT_TYPE", () => {
    it("unset: neither path sends input_type, so strict endpoints keep working", async () => {
      stubEnv();
      const spy = stubFetch();
      const provider = createEmbeddingProvider()!;
      await provider.embed("how do I");
      await provider.embedBatch(["a lesson"]);
      expect(sent(spy, 0).body).not.toHaveProperty("input_type");
      expect(sent(spy, 1).body).not.toHaveProperty("input_type");
    });

    it("set: a query embed carries it and a stored-text batch does not", async () => {
      stubEnv({ OPENAI_EMBEDDING_QUERY_INPUT_TYPE: "query" });
      const spy = stubFetch();
      const provider = createEmbeddingProvider()!;
      await provider.embed("how do I");
      await provider.embedBatch(["a lesson"]);
      expect(sent(spy, 0).body).toMatchObject({ input: ["how do I"], input_type: "query" });
      expect(sent(spy, 1).body.input).toEqual(["a lesson"]);
      expect(sent(spy, 1).body).not.toHaveProperty("input_type");
    });
  });

  it("reports the model revision an embedding response carries, and only then", async () => {
    stubEnv();
    const seen: string[] = [];
    const provider = createEmbeddingProvider((r) => seen.push(r))!;
    for (const extra of [{ revision: "abc123" }, {}, { revision: "" }, { revision: 7 }]) {
      stubFetch(() => ({ data: [vector(0, 0, 0)], ...extra }));
      await provider.embed(`q ${JSON.stringify(extra)}`);
      vi.restoreAllMocks();
    }
    expect(seen).toEqual(["abc123"]);
  });
});

describe("the dimension check", () => {
  it("rejects a query vector of the wrong length", async () => {
    stubEnv({ OPENAI_EMBEDDING_DIMENSIONS: "4" });
    stubFetch();
    await expect(createEmbeddingProvider()!.embed("x")).rejects.toThrow(
      /dimension mismatch in openai\.embed: expected 4, got 3/,
    );
  });

  it("passes a query vector of the declared length", async () => {
    stubEnv();
    stubFetch(() => ({ data: [vector(1, 2, 3)] }));
    await expect(createEmbeddingProvider()!.embed("x")).resolves.toEqual(new Float32Array([1, 2, 3]));
  });

  it("leaves embedBatch results to the caller's per-item check", async () => {
    stubEnv();
    stubFetch(() => ({ data: [vector(1, 2, 3), vector(1, 2)] }));
    const out = await createEmbeddingProvider()!.embedBatch(["a", "b"]);
    expect(out.map((v) => v.length)).toEqual([3, 2]);
  });

  it("rejects a numeric embedding equal to the configured dimension instead of allocating zeros", async () => {
    stubEnv({ OPENAI_EMBEDDING_DIMENSIONS: "3" });
    stubFetch(() => ({ data: [{ index: 0, embedding: 3 }] }));
    await expect(createEmbeddingProvider()!.embed("x")).rejects.toThrow(
      /dimension mismatch in openai\.embed: expected 3, got 0/,
    );
    const batch = await createEmbeddingProvider()!.embedBatch(["x"]);
    expect(batch[0].length).toBe(0);
  });
});

describe("concurrent query embeds", () => {
  it("share one request when the text is the same", async () => {
    stubEnv();
    let release!: () => void;
    const gate = new Promise<void>((resolve) => (release = resolve));
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async () => {
      await gate;
      return new Response(JSON.stringify({ data: [vector(1, 2, 3)] }), { status: 200 });
    });
    const provider = createEmbeddingProvider()!;

    const a = provider.embed("q");
    const b = provider.embed("q");
    const other = provider.embed("another");
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    release();
    expect(await a).toBe(await b);
    await other;

    // Once settled, the next embed of the text is a new request.
    await provider.embed("q");
    expect(fetchSpy).toHaveBeenCalledTimes(3);
  });

  it("all see the failure, and a failed request is not remembered", async () => {
    stubEnv();
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockRejectedValueOnce(new Error("down"));
    const provider = createEmbeddingProvider()!;

    const first = [provider.embed("q"), provider.embed("q")];
    await expect(first[0]).rejects.toThrow("down");
    await expect(first[1]).rejects.toThrow("down");
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    fetchSpy.mockResolvedValue(new Response(JSON.stringify({ data: [vector(1, 2, 3)] }), { status: 200 }));
    await expect(provider.embed("q")).resolves.toHaveLength(3);
  });
});

describe("request budgets", () => {
  // AbortSignal.timeout is given the budget of each request.
  async function budgets(over: Record<string, string | undefined>) {
    vi.restoreAllMocks();
    stubEnv(over);
    stubFetch();
    const timeout = vi.spyOn(AbortSignal, "timeout");
    const provider = createEmbeddingProvider()!;
    await provider.embed("query text");
    await provider.embedBatch(["stored text"]);
    return { interactive: timeout.mock.calls[0][0], total: timeout.mock.calls[1][0] };
  }

  it("defaults to 60 s for stored text and 10 s for query embeds", async () => {
    expect(await budgets({})).toEqual({ total: 60000, interactive: 10000 });
  });

  it("caps the default query budget at a shorter total", async () => {
    expect(await budgets({ AGENTMEMORY_EMBED_TIMEOUT_MS: "3000" })).toEqual({ total: 3000, interactive: 3000 });
    expect(await budgets({ AGENTMEMORY_EMBED_TIMEOUT_MS: "120000" })).toEqual({ total: 120000, interactive: 10000 });
  });

  it("lets an explicit query budget win", async () => {
    expect(
      await budgets({ AGENTMEMORY_EMBED_TIMEOUT_MS: "3000", AGENTMEMORY_EMBED_INTERACTIVE_TIMEOUT_MS: "20000" }),
    ).toEqual({ total: 3000, interactive: 20000 });
  });

  it("rejects a unit suffix and reads exponent notation", async () => {
    expect(
      await budgets({ AGENTMEMORY_EMBED_TIMEOUT_MS: "10s", AGENTMEMORY_EMBED_INTERACTIVE_TIMEOUT_MS: "10s" }),
    ).toEqual({ total: 60000, interactive: 10000 });
    expect(
      await budgets({ AGENTMEMORY_EMBED_TIMEOUT_MS: "1e4", AGENTMEMORY_EMBED_INTERACTIVE_TIMEOUT_MS: "1e4" }),
    ).toEqual({ total: 10000, interactive: 10000 });
    expect(await budgets({ AGENTMEMORY_EMBED_INTERACTIVE_TIMEOUT_MS: "2e3" })).toEqual({ total: 60000, interactive: 2000 });
  });

  it("falls back on zero, negative, infinite and empty values", async () => {
    for (const bad of ["0", "-1", "Infinity", ""]) {
      expect(
        await budgets({ AGENTMEMORY_EMBED_TIMEOUT_MS: bad, AGENTMEMORY_EMBED_INTERACTIVE_TIMEOUT_MS: bad }),
      ).toEqual({ total: 60000, interactive: 10000 });
    }
  });

  it("never runs a request past the 170 s ceiling, whatever the variables say", async () => {
    expect(
      await budgets({ AGENTMEMORY_EMBED_TIMEOUT_MS: "300000", AGENTMEMORY_EMBED_INTERACTIVE_TIMEOUT_MS: "250000" }),
    ).toEqual({ total: 170000, interactive: 170000 });
  });

  it("aborts a request that hangs beyond the budget", async () => {
    stubEnv({ AGENTMEMORY_EMBED_TIMEOUT_MS: "50" });
    vi.spyOn(globalThis, "fetch").mockImplementation((_url, init) =>
      new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener("abort", () => reject(new DOMException("AbortError", "AbortError")));
      }),
    );
    await expect(createEmbeddingProvider()!.embedBatch(["hello"])).rejects.toThrow();
  });
});

describe("cold_loaded OTLP telemetry", () => {
  type OtlpSpan = {
    name: string;
    attributes: Array<{ key: string; value: Record<string, unknown> }>;
  };

  function spanAttrs(spans: OtlpSpan[], name: string): Record<string, unknown> {
    const span = spans.find((s) => s.name === name);
    expect(span, `expected span ${name}`).toBeDefined();
    const out: Record<string, unknown> = {};
    for (const a of span!.attributes) {
      if ("boolValue" in a.value) out[a.key] = a.value.boolValue;
      else if ("stringValue" in a.value) out[a.key] = a.value.stringValue;
      else if ("intValue" in a.value) out[a.key] = Number(a.value.intValue);
      else if ("doubleValue" in a.value) out[a.key] = a.value.doubleValue;
    }
    return out;
  }

  function mockEmbedAndOtlp(
    embedResponder: (input: string[]) => Promise<Response> | Response,
  ) {
    const exportedSpans: OtlpSpan[] = [];
    let embedCalls = 0;
    const spy = vi.spyOn(globalThis, "fetch").mockImplementation(async (url, init) => {
      if (String(url).startsWith("http://otlp.test/")) {
        const payload = JSON.parse(String(init?.body)) as {
          resourceSpans: Array<{ scopeSpans: Array<{ spans: OtlpSpan[] }> }>;
        };
        for (const rs of payload.resourceSpans) {
          for (const ss of rs.scopeSpans) exportedSpans.push(...ss.spans);
        }
        return new Response(JSON.stringify({ status: "ok" }), { status: 200 });
      }
      embedCalls++;
      const { input } = JSON.parse(String(init?.body)) as { input: string[] };
      return embedResponder(input);
    });
    return { exportedSpans, spy, getEmbedCalls: () => embedCalls };
  }

  it("marks embed and enclosing spans when response carries cold_loaded: true", async () => {
    stubEnv({ AGENTMEMORY_OTLP_ENDPOINT: "http://otlp.test/api/public/otel" });
    const { exportedSpans } = mockEmbedAndOtlp(
      (input) =>
        new Response(JSON.stringify({ data: input.map(() => vector(1, 2, 3)), cold_loaded: true }), {
          status: 200,
        }),
    );

    const provider = createEmbeddingProvider()!;
    await withSpan({ name: "mcp.memory_smart_search", type: "tool" }, async () => {
      await withSpan({ name: "agentmemory.hybrid_search", type: "retriever" }, async () => {
        await provider.embed("cold query");
      });
    });

    await flushOtlp();
    expect(spanAttrs(exportedSpans, "agentmemory.embed")["langfuse.observation.metadata.cold_loaded"]).toBe(true);
    expect(spanAttrs(exportedSpans, "agentmemory.hybrid_search")["langfuse.observation.metadata.cold_loaded"]).toBe(
      true,
    );
    expect(spanAttrs(exportedSpans, "mcp.memory_smart_search")["langfuse.observation.metadata.cold_loaded"]).toBe(true);
  });

  it("sets cold_loaded: false on embed and does not mark ancestors on warm response", async () => {
    stubEnv({ AGENTMEMORY_OTLP_ENDPOINT: "http://otlp.test/api/public/otel" });
    const { exportedSpans } = mockEmbedAndOtlp(
      (input) =>
        new Response(JSON.stringify({ data: input.map(() => vector(1, 2, 3)), cold_loaded: false }), {
          status: 200,
        }),
    );

    const provider = createEmbeddingProvider()!;
    await withSpan({ name: "mcp.memory_smart_search", type: "tool" }, async () => {
      await withSpan({ name: "agentmemory.hybrid_search", type: "retriever" }, async () => {
        await provider.embed("warm query");
      });
    });

    await flushOtlp();
    expect(spanAttrs(exportedSpans, "agentmemory.embed")["langfuse.observation.metadata.cold_loaded"]).toBe(false);
    expect(spanAttrs(exportedSpans, "agentmemory.hybrid_search")).not.toHaveProperty(
      "langfuse.observation.metadata.cold_loaded",
    );
    expect(spanAttrs(exportedSpans, "mcp.memory_smart_search")).not.toHaveProperty(
      "langfuse.observation.metadata.cold_loaded",
    );
  });

  it.each(["1", "true", "YES", "on"])("detects x-lazy-gate-cold-start: %s header", async (headerVal) => {
    stubEnv({ AGENTMEMORY_OTLP_ENDPOINT: "http://otlp.test/api/public/otel" });
    const { exportedSpans } = mockEmbedAndOtlp(
      (input) =>
        new Response(JSON.stringify({ data: input.map(() => vector(1, 2, 3)) }), {
          status: 200,
          headers: { "x-lazy-gate-cold-start": headerVal },
        }),
    );

    const provider = createEmbeddingProvider()!;
    await withSpan({ name: "mcp.memory_smart_search", type: "tool" }, async () => {
      await withSpan({ name: "agentmemory.hybrid_search", type: "retriever" }, async () => {
        await provider.embed("header cold query");
      });
    });

    await flushOtlp();
    expect(spanAttrs(exportedSpans, "agentmemory.embed")["langfuse.observation.metadata.cold_loaded"]).toBe(true);
    expect(spanAttrs(exportedSpans, "agentmemory.hybrid_search")["langfuse.observation.metadata.cold_loaded"]).toBe(
      true,
    );
    expect(spanAttrs(exportedSpans, "mcp.memory_smart_search")["langfuse.observation.metadata.cold_loaded"]).toBe(true);
  });

  it("propagates cold_loaded: true to both concurrent deduplicated inflight callers", async () => {
    stubEnv({ AGENTMEMORY_OTLP_ENDPOINT: "http://otlp.test/api/public/otel" });
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const { exportedSpans, getEmbedCalls } = mockEmbedAndOtlp(async (input) => {
      await gate;
      return new Response(JSON.stringify({ data: input.map(() => vector(1, 2, 3)), cold_loaded: true }), {
        status: 200,
      });
    });

    const provider = createEmbeddingProvider()!;
    await withSpan({ name: "mcp.memory_smart_search", type: "tool" }, async () => {
      const hybridPromise = withSpan({ name: "agentmemory.hybrid_search", type: "retriever" }, async () => {
        return provider.embed("shared cold query");
      });
      const lessonPromise = withSpan({ name: "agentmemory.lesson_recall", type: "retriever" }, async () => {
        return provider.embed("shared cold query");
      });
      release();
      const [v1, v2] = await Promise.all([hybridPromise, lessonPromise]);
      expect(v1).toBe(v2);
    });

    await flushOtlp();
    expect(getEmbedCalls()).toBe(1);
    expect(spanAttrs(exportedSpans, "agentmemory.embed")["langfuse.observation.metadata.cold_loaded"]).toBe(true);
    expect(spanAttrs(exportedSpans, "agentmemory.hybrid_search")["langfuse.observation.metadata.cold_loaded"]).toBe(
      true,
    );
    expect(spanAttrs(exportedSpans, "agentmemory.lesson_recall")["langfuse.observation.metadata.cold_loaded"]).toBe(
      true,
    );
    expect(spanAttrs(exportedSpans, "mcp.memory_smart_search")["langfuse.observation.metadata.cold_loaded"]).toBe(true);
  });

  it("keeps warm concurrent deduplicated inflight callers unmarked on ancestors", async () => {
    stubEnv({ AGENTMEMORY_OTLP_ENDPOINT: "http://otlp.test/api/public/otel" });
    let release!: () => void;
    const gate = new Promise<void>((resolve) => {
      release = resolve;
    });
    const { exportedSpans, getEmbedCalls } = mockEmbedAndOtlp(async (input) => {
      await gate;
      return new Response(JSON.stringify({ data: input.map(() => vector(1, 2, 3)), cold_loaded: false }), {
        status: 200,
      });
    });

    const provider = createEmbeddingProvider()!;
    await withSpan({ name: "mcp.memory_smart_search", type: "tool" }, async () => {
      const hybridPromise = withSpan({ name: "agentmemory.hybrid_search", type: "retriever" }, async () => {
        return provider.embed("shared warm query");
      });
      const lessonPromise = withSpan({ name: "agentmemory.lesson_recall", type: "retriever" }, async () => {
        return provider.embed("shared warm query");
      });
      release();
      await Promise.all([hybridPromise, lessonPromise]);
    });

    await flushOtlp();
    expect(getEmbedCalls()).toBe(1);
    expect(spanAttrs(exportedSpans, "agentmemory.embed")["langfuse.observation.metadata.cold_loaded"]).toBe(false);
    expect(spanAttrs(exportedSpans, "agentmemory.hybrid_search")).not.toHaveProperty(
      "langfuse.observation.metadata.cold_loaded",
    );
    expect(spanAttrs(exportedSpans, "agentmemory.lesson_recall")).not.toHaveProperty(
      "langfuse.observation.metadata.cold_loaded",
    );
    expect(spanAttrs(exportedSpans, "mcp.memory_smart_search")).not.toHaveProperty(
      "langfuse.observation.metadata.cold_loaded",
    );
  });
});
