import { AsyncLocalStorage } from "node:async_hooks";
import { createHash, randomBytes } from "node:crypto";
import { getEnvVar } from "../config.js";
import { logger } from "../logger.js";

type ObservationType =
  | "span"
  | "tool"
  | "retriever"
  | "embedding";

type ObservationLevel = "DEFAULT" | "WARNING" | "ERROR";

interface TraceContext {
  traceId: string;
  spanId: string;
  sessionId?: string;
  tags?: string[];
  environment?: string;
  activeSpans?: readonly SpanHandle[];
}

interface SpanOptions {
  name: string;
  type?: ObservationType;
  input?: unknown;
  model?: string;
  metadata?: Record<string, unknown>;
  traceparent?: string;
  sessionId?: string;
  tags?: string[];
  environment?: string;
}

export interface SpanHandle {
  setOutput(value: unknown): void;
  setMeta(key: string, value: unknown): void;
  setLevel(level: ObservationLevel, statusMessage?: string): void;
}

interface OtlpAttrValue {
  stringValue?: string;
  intValue?: string;
  doubleValue?: number;
  boolValue?: boolean;
  arrayValue?: { values: Array<{ stringValue: string }> };
}

interface OtlpSpan {
  traceId: string;
  spanId: string;
  parentSpanId?: string;
  name: string;
  kind: number;
  startTimeUnixNano: string;
  endTimeUnixNano: string;
  attributes: Array<{ key: string; value: OtlpAttrValue }>;
  status?: { code: number; message?: string };
}

const MAX_QUEUE = 500;
const FLUSH_BATCH = 50;
const FLUSH_INTERVAL_MS = 5_000;
const HTTP_TIMEOUT_MS = 3_000;
const WARN_THROTTLE_MS = 60_000;
const MAX_SERIALIZED_CHARS = 32_768;

const W3C_TRACEPARENT = /^00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$/i;

const ctxStorage = new AsyncLocalStorage<TraceContext>();
let spanQueue: OtlpSpan[] = [];
let flushTimer: NodeJS.Timeout | null = null;
let lastWarnAt = 0;
let inflightFlush: Promise<void> | null = null;

function resolvedEndpoint(): string | null {
  const raw = getEnvVar("AGENTMEMORY_OTLP_ENDPOINT")?.trim();
  if (!raw) return null;
  const clean = raw.replace(/\/+$/, "");
  return clean.endsWith("/v1/traces") ? clean : `${clean}/v1/traces`;
}

function resolvedAuthHeader(): string | null {
  const raw = getEnvVar("AGENTMEMORY_OTLP_AUTH")?.trim();
  if (!raw) return null;
  if (/^(Basic|Bearer)\s+/i.test(raw)) return raw;
  return `Basic ${Buffer.from(raw, "utf8").toString("base64")}`;
}

export function isOtlpRedactValues(): boolean {
  return getEnvVar("AGENTMEMORY_OTLP_REDACT")?.trim().toLowerCase() === "values";
}

function otlpServiceName(): string {
  return getEnvVar("AGENTMEMORY_OTLP_SERVICE_NAME")?.trim() || "agentmemory";
}

export function isOtlpEnabled(): boolean {
  return resolvedEndpoint() !== null;
}

export function querySha256(text: string): string {
  return createHash("sha256")
    .update(text.trim().normalize("NFKC"), "utf8")
    .digest("hex")
    .slice(0, 16);
}

export function redactText(text: string): string {
  if (!isOtlpRedactValues()) return text;
  return `[redacted len=${text.length} sha256=${querySha256(text)}]`;
}

export function parseTraceparent(
  header: unknown,
): { traceId: string; parentSpanId: string } | null {
  if (typeof header !== "string") return null;
  const m = W3C_TRACEPARENT.exec(header.trim());
  if (!m) return null;
  const traceId = m[1].toLowerCase();
  const parentSpanId = m[2].toLowerCase();
  if (/^0+$/.test(traceId) || /^0+$/.test(parentSpanId)) return null;
  return { traceId, parentSpanId };
}

function randomHex(bytes: number): string {
  return randomBytes(bytes).toString("hex");
}

function nowUnixNano(): bigint {
  return BigInt(Date.now()) * 1_000_000n;
}

function safeJson(value: unknown): string {
  let out: string;
  try {
    out = typeof value === "string" ? value : JSON.stringify(value);
  } catch {
    out = String(value);
  }
  if (out.length > MAX_SERIALIZED_CHARS) {
    return out.slice(0, MAX_SERIALIZED_CHARS) + "...[truncated]";
  }
  return out;
}

function toAttr(key: string, value: unknown): { key: string; value: OtlpAttrValue } | null {
  if (value === undefined || value === null) return null;
  if (typeof value === "boolean") return { key, value: { boolValue: value } };
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return null;
    if (Number.isInteger(value)) return { key, value: { intValue: String(value) } };
    return { key, value: { doubleValue: value } };
  }
  if (typeof value === "string") return { key, value: { stringValue: value } };
  if (Array.isArray(value) && value.every((v) => typeof v === "string")) {
    return {
      key,
      value: { arrayValue: { values: value.map((v) => ({ stringValue: v })) } },
    };
  }
  return { key, value: { stringValue: safeJson(value) } };
}

function warnThrottled(message: string, details: Record<string, unknown>): void {
  const now = Date.now();
  if (now - lastWarnAt < WARN_THROTTLE_MS) return;
  lastWarnAt = now;
  logger.warn(message, details);
}

function scheduleFlush(): void {
  if (flushTimer) return;
  flushTimer = setTimeout(() => {
    flushTimer = null;
    void flushOtlp();
  }, FLUSH_INTERVAL_MS);
  flushTimer.unref();
}

function enqueueSpan(span: OtlpSpan): void {
  if (spanQueue.length >= MAX_QUEUE) {
    spanQueue.shift();
  }
  spanQueue.push(span);
  if (spanQueue.length >= FLUSH_BATCH) {
    void flushOtlp();
  } else {
    scheduleFlush();
  }
}

async function sendBatch(endpoint: string, auth: string | null, spans: OtlpSpan[]): Promise<void> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    "x-langfuse-ingestion-version": "4",
  };
  if (auth) headers["Authorization"] = auth;

  const payload = {
    resourceSpans: [
      {
        resource: {
          attributes: [
            { key: "service.name", value: { stringValue: otlpServiceName() } },
          ],
        },
        scopeSpans: [
          {
            scope: { name: "agentmemory.otlp", version: "1.0.0" },
            spans,
          },
        ],
      },
    ],
  };

  try {
    const res = await fetch(endpoint, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
      signal: AbortSignal.timeout(HTTP_TIMEOUT_MS),
    });
    if (!res.ok) {
      warnThrottled("otlp: export rejected by collector", {
        status: res.status,
        spans: spans.length,
      });
    }
  } catch (err) {
    warnThrottled("otlp: export failed, dropping batch", {
      error: err instanceof Error ? err.message : String(err),
      spans: spans.length,
    });
  }
}

export async function flushOtlp(): Promise<void> {
  if (flushTimer) {
    clearTimeout(flushTimer);
    flushTimer = null;
  }
  if (inflightFlush) {
    await inflightFlush;
  }
  const endpoint = resolvedEndpoint();
  if (!endpoint || spanQueue.length === 0) {
    spanQueue = [];
    return;
  }
  const auth = resolvedAuthHeader();
  const batch = spanQueue;
  spanQueue = [];
  const task = sendBatch(endpoint, auth, batch).finally(() => {
    if (inflightFlush === task) inflightFlush = null;
  });
  inflightFlush = task;
  await task;
}

export function resetOtlpForTests(): void {
  if (flushTimer) {
    clearTimeout(flushTimer);
    flushTimer = null;
  }
  spanQueue = [];
  lastWarnAt = 0;
  inflightFlush = null;
}

export function currentTraceContext(): TraceContext | undefined {
  return ctxStorage.getStore();
}

export function markActiveTraceMeta(key: string, value: string | number | boolean): void {
  const ctx = ctxStorage.getStore();
  if (!ctx?.activeSpans) return;
  for (const span of ctx.activeSpans) {
    span.setMeta(key, value);
  }
}

const NOOP_HANDLE: SpanHandle = {
  setOutput() {},
  setMeta() {},
  setLevel() {},
};

export async function withSpan<T>(
  opts: SpanOptions,
  fn: (span: SpanHandle) => Promise<T> | T,
): Promise<T> {
  if (!isOtlpEnabled()) {
    return await fn(NOOP_HANDLE);
  }

  const parent = ctxStorage.getStore();
  const parsed = !parent ? parseTraceparent(opts.traceparent) : null;
  const traceId = parent?.traceId ?? parsed?.traceId ?? randomHex(16);
  const parentSpanId = parent?.spanId ?? parsed?.parentSpanId;
  const spanId = randomHex(8);

  const environment = opts.environment ?? parent?.environment ?? "production";
  const sessionId = opts.sessionId ?? parent?.sessionId;
  const tags = opts.tags ?? parent?.tags ?? [otlpServiceName()];

  let outputVal: unknown = undefined;
  let levelVal: ObservationLevel = "DEFAULT";
  let statusMessage: string | undefined;
  const meta: Record<string, unknown> = {
    service: otlpServiceName(),
    ...(opts.metadata ?? {}),
  };

  const handle: SpanHandle = {
    setOutput(v) {
      outputVal = v;
    },
    setMeta(k, v) {
      meta[k] = v;
    },
    setLevel(l, msg) {
      levelVal = l;
      if (msg !== undefined) statusMessage = msg;
    },
  };

  const nextCtx: TraceContext = {
    traceId,
    spanId,
    sessionId,
    tags,
    environment,
    activeSpans: [...(parent?.activeSpans ?? []), handle],
  };

  const startNs = nowUnixNano();
  const startHr = process.hrtime.bigint();
  let failed = false;

  try {
    return await ctxStorage.run(nextCtx, () => fn(handle));
  } catch (err) {
    failed = true;
    levelVal = "ERROR";
    statusMessage = err instanceof Error ? err.message : String(err);
    throw err;
  } finally {
    if (statusMessage && isOtlpRedactValues()) statusMessage = failed ? "Operation failed" : levelVal;
    const endNs = startNs + (process.hrtime.bigint() - startHr);
    const attrs: Array<{ key: string; value: OtlpAttrValue }> = [];
    const push = (k: string, v: unknown) => {
      const a = toAttr(k, v);
      if (a) attrs.push(a);
    };

    push("langfuse.observation.type", opts.type ?? "span");
    push("langfuse.environment", environment);
    if (tags.length > 0) push("langfuse.trace.tags", tags);
    if (sessionId) push("session.id", sessionId);
    if (!parentSpanId) push("langfuse.trace.name", opts.name);
    if (opts.input !== undefined) push("langfuse.observation.input", safeJson(opts.input));
    if (outputVal !== undefined) push("langfuse.observation.output", safeJson(outputVal));
    if (opts.model) push("langfuse.observation.model.name", opts.model);
    if (levelVal !== "DEFAULT") push("langfuse.observation.level", levelVal);
    if (statusMessage) push("langfuse.observation.status_message", statusMessage);
    for (const [k, v] of Object.entries(meta)) {
      push(`langfuse.observation.metadata.${k}`, v);
    }

    const span: OtlpSpan = {
      traceId,
      spanId,
      ...(parentSpanId ? { parentSpanId } : {}),
      name: opts.name,
      kind: 1,
      startTimeUnixNano: startNs.toString(),
      endTimeUnixNano: endNs.toString(),
      attributes: attrs,
      ...(failed ? { status: { code: 2, message: statusMessage } } : { status: { code: 1 } }),
    };
    enqueueSpan(span);
  }
}
