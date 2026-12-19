import type { EmbeddingProvider } from "../types.js";
import { getEnvVar, requireEnv } from "../config.js";
import { currentTraceContext, markActiveTraceMeta, withSpan } from "../telemetry/otlp.js";

// The embedding provider: an OpenAI-compatible `/embeddings` endpoint (in
// the example setup, the local voyage-4-nano server). It is on when
// OPENAI_EMBEDDING_API_KEY is set, and then these are required, with no
// defaults, so a vector store is never written by a model nobody named:
//
//   OPENAI_EMBEDDING_BASE_URL    base URL, the `/embeddings` route is appended
//   OPENAI_EMBEDDING_MODEL       model name
//   OPENAI_EMBEDDING_DIMENSIONS  vector size
//
// Optional:
//
//   OPENAI_EMBEDDING_QUERY_INPUT_TYPE  sent as `input_type` on query embeds, for
//                                models with separate query and document prompts;
//                                unset sends nothing, since a strict endpoint may
//                                reject the field. Stored text is embedded without
//                                it, so it needs no re-index on a server that
//                                defaults to its document prompt, as nano-embed does.
//   AGENTMEMORY_EMBED_TIMEOUT_MS              budget for stored text (default 60000)
//   AGENTMEMORY_EMBED_INTERACTIVE_TIMEOUT_MS  budget for query embeds (default 10000,
//                                or the budget above when that is shorter)
const REQUIRED_WHEN = "when OPENAI_EMBEDDING_API_KEY is set";

const DEFAULT_TOTAL_TIMEOUT_MS = 60000;
const DEFAULT_INTERACTIVE_TIMEOUT_MS = 10000;
// No budget runs longer than this, whatever the variables say.
const MAX_BUDGET_MS = 170000;

// A positive, finite millisecond count, or undefined. Number(), not parseInt:
// "1e4" reads as 10000, and "10s" is rejected instead of becoming 10 ms.
function positiveMs(raw: string | undefined): number | undefined {
  if (raw === undefined) return undefined;
  const ms = Number(raw);
  return Number.isFinite(ms) && ms > 0 ? ms : undefined;
}

const totalBudgetMs = (): number =>
  positiveMs(getEnvVar("AGENTMEMORY_EMBED_TIMEOUT_MS")) ?? DEFAULT_TOTAL_TIMEOUT_MS;

// A query embed is what a search waits on before it can fall back to BM25;
// stored text (saves, the fill passes) gets the total budget.
const interactiveBudgetMs = (): number =>
  positiveMs(getEnvVar("AGENTMEMORY_EMBED_INTERACTIVE_TIMEOUT_MS")) ??
  Math.min(DEFAULT_INTERACTIVE_TIMEOUT_MS, totalBudgetMs());

// `<base>/embeddings`, with `/v1` first only when the base has no path at all
// (https://api.openai.com); a base that carries one (`/v1`, `/api/paas/v4`)
// is the version anchor.
function embeddingsUrl(baseUrl: string): string {
  const base = baseUrl.replace(/\/+$/, "");
  try {
    if (new URL(base).pathname.replace(/\/+$/, "") !== "") return `${base}/embeddings`;
  } catch {
    // Not a URL: let fetch report it.
  }
  return `${base}/v1/embeddings`;
}

function embeddingDimensions(raw: string): number {
  const dimensions = parseInt(raw, 10);
  if (!Number.isFinite(dimensions) || dimensions <= 0) {
    throw new Error(`OPENAI_EMBEDDING_DIMENSIONS must be a positive integer, got: ${raw}`);
  }
  return dimensions;
}

// Null when the provider is off. An unset or empty key is BM25-only by choice;
// whitespace is a broken secret and stops the boot rather than quietly dropping
// the vector leg.
function embeddingApiKey(): string | null {
  const raw = getEnvVar("OPENAI_EMBEDDING_API_KEY");
  if (!raw) return null;
  const key = raw.trim();
  if (!key) throw new Error("OPENAI_EMBEDDING_API_KEY is set but blank");
  return key;
}

// `onRevision` hears the model revision an embedding server reports in its
// response (a non-standard `revision` field); servers that send none never
// call it.
export function createEmbeddingProvider(onRevision?: (revision: string) => void): EmbeddingProvider | null {
  const apiKey = embeddingApiKey();
  if (apiKey === null) return null;
  const url = embeddingsUrl(requireEnv("OPENAI_EMBEDDING_BASE_URL", REQUIRED_WHEN));
  const model = requireEnv("OPENAI_EMBEDDING_MODEL", REQUIRED_WHEN);
  const dimensions = embeddingDimensions(requireEnv("OPENAI_EMBEDDING_DIMENSIONS", REQUIRED_WHEN));
  const queryInputType = getEnvVar("OPENAI_EMBEDDING_QUERY_INPUT_TYPE")?.trim() || undefined;

  async function request(
    texts: string[],
    budgetMs: number,
    inputType?: string,
  ): Promise<{ vectors: Float32Array[]; coldLoaded: boolean }> {
    const run = async (): Promise<{ vectors: Float32Array[]; coldLoaded: boolean }> => {
      // One deadline, never cleared: fetch resolves at the headers, and a stalled
      // body would otherwise hang the caller (and the memory save lock) forever.
      // AbortSignal.timeout is unref'd, so it does not hold the process open.
      const signal = AbortSignal.timeout(Math.max(1, Math.floor(Math.min(budgetMs, MAX_BUDGET_MS))));
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
        body: JSON.stringify({ model, input: texts, ...(inputType && { input_type: inputType }) }),
        signal,
      });
      if (!response.ok) {
        throw new Error(`OpenAI embedding failed (${response.status}): ${await response.text()}`);
      }
      const data = (await response.json()) as {
        data: Array<{ embedding: number[]; index?: number }>;
        revision?: unknown;
        cold_loaded?: unknown;
      };
      if (typeof data.revision === "string" && data.revision) onRevision?.(data.revision);
      const coldLoaded =
        Boolean(data.cold_loaded) ||
        /^(1|true|yes|on)$/i.test(response.headers?.get("x-lazy-gate-cold-start")?.trim() ?? "");
      if (!Array.isArray(data.data) || data.data.length !== texts.length) {
        throw new Error("embedding response count mismatch");
      }
      const indexed = data.data.some((row) => row?.index !== undefined);
      const vectors: Float32Array[] = new Array(texts.length);
      for (const [offset, row] of data.data.entries()) {
        const pos = indexed ? row?.index : offset;
        if (pos === undefined || !Number.isInteger(pos) || pos < 0 || pos >= texts.length || vectors[pos]) {
          throw new Error("invalid or duplicate embedding index");
        }
        const values = row?.embedding;
        vectors[pos] = Array.isArray(values) && values.every((n) => Number.isFinite(n) && Number.isFinite(Math.fround(n)))
          ? new Float32Array(values) : new Float32Array();
      }
      return { vectors, coldLoaded };
    };

    if (!currentTraceContext()) return run();
    return withSpan(
      {
        name: "agentmemory.embed",
        type: "embedding",
        model,
        metadata: {
          batchSize: texts.length,
          inputType: inputType ?? "document",
          budgetMs,
          dimensions,
        },
      },
      async (span) => {
        const result = await run();
        span.setMeta("cold_loaded", result.coldLoaded);
        if (result.coldLoaded) markActiveTraceMeta("cold_loaded", true);
        span.setOutput({ count: result.vectors.length, dimensions });
        return result;
      },
    );
  }

  // smart_search embeds the same query for the memory leg and the lesson leg at
  // the same moment; concurrent embeds of one text share one request.
  const inflight = new Map<string, Promise<{ vector: Float32Array; coldLoaded: boolean }>>();

  return {
    name: "openai",
    dimensions,
    // A wrong-dimension vector corrupts the index silently: cosine scores 0 on
    // a length mismatch instead of throwing, so a bad vector is stored, never
    // matches anything, and the memory becomes invisible without an error. A
    // query embed is checked here; batch results are checked per item by their
    // callers (vectorIndexAddBatchGuarded, the lesson vector fill), which skip
    // the bad one and keep the rest.
    async embed(text) {
      let pending = inflight.get(text);
      if (!pending) {
        pending = request([text], interactiveBudgetMs(), queryInputType)
          .then(({ vectors, coldLoaded }) => {
            const vector = vectors[0];
            if (vector?.length !== dimensions) {
              throw new Error(
                `Embedding dimension mismatch in openai.embed: expected ${dimensions}, got ${vector?.length}`,
              );
            }
            return { vector, coldLoaded };
          })
          .finally(() => inflight.delete(text));
        inflight.set(text, pending);
      }
      const { vector, coldLoaded } = await pending;
      if (coldLoaded) markActiveTraceMeta("cold_loaded", true);
      return vector;
    },
    embedBatch: async (texts) => (await request(texts, totalBudgetMs())).vectors,
  };
}
