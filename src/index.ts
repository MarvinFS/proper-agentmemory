import {
  getRestPort,
  getEnvVar,
  loadEmbeddingConfig,
  isDropStaleIndexEnabled,
  getSqlitePath,
  validateAgentScopeConfig,
} from "./config.js";
import { createInprocSdk, isLoopbackAddress } from "./runtime/sdk.js";
import { SqliteVectorStore } from "./runtime/vectors.js";
import { createIndexFill, watchEmbeddingRevision } from "./functions/index-fill.js";
import { registerMaintenanceFunctions } from "./functions/maintenance.js";
import { createEmbeddingProvider } from "./providers/embedding.js";
import { StateKV } from "./state/kv.js";
import { KV } from "./state/schema.js";
import { VectorIndex } from "./state/vector-index.js";
import { HybridSearch } from "./state/hybrid-search.js";
import {
  getSearchIndex,
  setVectorIndex,
  setEmbeddingProvider,
  setVectorStore,
  rebuildBm25FromContent,
} from "./functions/search.js";
import { initAccessTracker, stopAccessTracker } from "./functions/access-tracker.js";
import { registerRememberFunction } from "./functions/remember.js";
import { hybridSearchFn, registerSmartSearchFunction } from "./functions/smart-search.js";
import { registerAutoForgetFunction } from "./functions/auto-forget.js";
import { registerGovernanceFunction } from "./functions/governance.js";
import { registerDiagnosticsFunction } from "./functions/diagnostics.js";
import { registerExportImportFunction } from "./functions/export-import.js";
import { invalidateLessonVectors, registerLessonsFunctions } from "./functions/lessons.js";
import { registerRestRoutes, getRestEndpointCount } from "./http/api.js";
import { createCallTool } from "./mcp/server.js";
import { registerMcpHttp } from "./mcp/http.js";
import { getAllTools } from "./mcp/tools-registry.js";
import { MetricsStore } from "./health/metrics-store.js";
import { registerHealthMonitor } from "./health/monitor.js";
import { VERSION } from "./version.js";
import { bearerAuthorizer } from "./auth.js";
import { bootLog, logger } from "./logger.js";
import { flushOtlp } from "./telemetry/otlp.js";

// A rejection nobody handled must not terminate the long-lived memory
// service; log it, throttled to one line a minute.
let lastUnhandledLogAt = 0;
process.on("unhandledRejection", (reason) => {
  const now = Date.now();
  if (now - lastUnhandledLogAt < 60_000) return;
  lastUnhandledLogAt = now;
  const r = reason as { code?: string; function_id?: string; message?: string };
  console.warn(
    `[agentmemory] unhandledRejection (suppressed):`,
    r?.code ? `${r.code} ${r.function_id ?? ""} ${r.message ?? ""}`.trim() : reason,
  );
});

async function main() {
  validateAgentScopeConfig();
  const restPort = getRestPort();
  const embeddingConfig = loadEmbeddingConfig();
  let onEmbeddingRevision: ((revision: string) => void) | undefined;
  let fillAfterImport: (() => void) | undefined;
  const embeddingProvider = createEmbeddingProvider((revision) => onEmbeddingRevision?.(revision));
  const sqlitePath = getSqlitePath();

  bootLog(`Starting agentmemory v${VERSION}...`);
  bootLog(`Store: ${sqlitePath}`);
  bootLog(
    embeddingProvider
      ? `Embedding provider: ${embeddingProvider.name} (${embeddingProvider.dimensions} dims)`
      : `Embedding provider: none (BM25-only mode)`,
  );

  // A bind failure (a daemon already on the port) is fatal: it fails the boot
  // rather than leaving a daemon up with no listener.
  const host = getEnvVar("AGENTMEMORY_HOST") || "127.0.0.1";
  const secret = getEnvVar("AGENTMEMORY_SECRET");
  // A listener on the LAN is only safe behind the bearer secret.
  if (!isLoopbackAddress(host) && !secret) {
    throw new Error(`AGENTMEMORY_HOST=${host} listens beyond loopback and needs AGENTMEMORY_SECRET`);
  }
  const sdk = createInprocSdk({
    restPort,
    host,
    sqlitePath,
    authorize: bearerAuthorizer(secret),
    maxBodyBytes: parseInt(getEnvVar("AGENTMEMORY_MAX_BODY_BYTES") || "", 10) || undefined,
  });
  await sdk.listening();

  const kv = new StateKV(sdk.store);
  const metricsStore = new MetricsStore(kv);

  // Vectors are rows in the same SQLite file as the state. Every map mutation
  // writes its rows first and every embedding completion commits through the
  // store's content-revalidating transaction (src/runtime/vectors.ts).
  // The store exists even without an embedding provider so memory deletes
  // still take their persisted vector rows with them.
  const vectorIndex = embeddingProvider ? new VectorIndex() : null;
  const vectorStore = new SqliteVectorStore(sdk.store);
  vectorIndex?.attachStore(vectorStore);
  setVectorStore(vectorStore);
  initAccessTracker(sdk.store);
  setVectorIndex(vectorIndex);
  setEmbeddingProvider(embeddingProvider);

  registerRememberFunction(sdk, kv);
  registerAutoForgetFunction(sdk, kv);
  registerGovernanceFunction(sdk, kv);
  registerDiagnosticsFunction(sdk, kv);
  registerLessonsFunctions(sdk, kv);
  registerExportImportFunction(sdk, sdk.store, () => fillAfterImport?.());

  const hybridSearch = new HybridSearch(
    getSearchIndex(),
    vectorIndex,
    embeddingProvider,
    kv,
    embeddingConfig.bm25Weight,
    embeddingConfig.vectorWeight,
  );
  registerSmartSearchFunction(sdk, kv, hybridSearchFn(hybridSearch));

  registerRestRoutes(sdk, metricsStore);
  registerMcpHttp(sdk, createCallTool(sdk, metricsStore));
  registerMaintenanceFunctions(sdk, sdk.store);

  if (vectorIndex) {
    const hydrated = vectorStore.hydrate(vectorIndex);
    if (hydrated > 0) bootLog(`Hydrated ${hydrated} vectors from SQLite`);
  }
  if (vectorIndex && embeddingProvider && vectorIndex.size > 0) {
    // Stored vectors carry whatever dimension the provider had when they were
    // written. A different active dimension would silently corrupt search:
    // cosine returns 0 on cross-dim pairs, so affected memories stop matching
    // without an error. Refuse to serve unless told to discard them.
    const activeDim = embeddingProvider.dimensions;
    const { mismatches, seenDimensions } = vectorIndex.validateDimensions(activeDim);
    if (mismatches.length > 0) {
      const sample = mismatches
        .slice(0, 5)
        .map((m) => `${m.obsId} (dim=${m.dim})`)
        .join(", ");
      const distinct = Array.from(seenDimensions).sort((a, b) => a - b).join(", ");
      if (isDropStaleIndexEnabled()) {
        console.warn(
          `[agentmemory] ${mismatches.length} of ${vectorIndex.size} stored vectors have the ` +
            `wrong dimension (provider ${embeddingProvider.name} declares ${activeDim}; seen ${distinct}). ` +
            `AGENTMEMORY_DROP_STALE_INDEX=true is set — deleting them; the fill pass re-embeds.`,
        );
        vectorIndex.clear();
      } else {
        throw new Error(
          `[agentmemory] Refusing to start: ${mismatches.length} of ${vectorIndex.size} stored ` +
            `vectors have the wrong dimension. Active provider (${embeddingProvider.name}) ` +
            `declares ${activeDim}; dimensions seen: ${distinct}. First mismatched ids: ${sample}. ` +
            `Choose one:\n` +
            `  - Set AGENTMEMORY_DROP_STALE_INDEX=true to discard the stored vectors (the fill pass re-embeds).\n` +
            `  - Switch the embedding provider back to the one that wrote them.`,
        );
      }
    }
  }

  // BM25 is not persisted: it is rebuilt from the memory rows on every boot.
  const t0 = performance.now();
  const r = await rebuildBm25FromContent(sdk.store.db);
  bootLog(
    `BM25 rebuilt from content: ${r.docs} docs of ${r.rows} rows in ` +
      `${Math.round(performance.now() - t0)} ms (read ${Math.round(r.readMs)} ms, ` +
      `index ${Math.round(r.indexMs)} ms${r.skipped ? `, ${r.skipped} rows skipped` : ""})`,
  );

  // Readiness: DB opened, a write probe round-tripped, vectors hydrated, BM25
  // rebuilt -> readyz 200 and the 503 gate opens. A failure here is fatal on
  // purpose: systemd restarts a daemon that cannot write its store.
  const stamp = Date.now();
  sdk.store.set(KV.health, "_probe", { ts: stamp });
  const back = sdk.store.get(KV.health, "_probe") as { ts?: number } | null;
  if (back?.ts !== stamp) throw new Error("readiness write probe did not round-trip");
  sdk.setReady();
  bootLog("Ready: /agentmemory/readyz -> 200, routes open");

  // Started after vector hydration and BM25 rebuild so the first event-loop
  // lag sample does not measure the boot rebuild and report critical for 30 s.
  const healthMonitor = registerHealthMonitor(kv);

  // The vector fill/repair pass closes the gap between the memory rows and
  // the vectors table: missing or stale rows are embedded, orphans pruned.
  // Once at boot after readiness (deferred one tick so its initial scan does
  // not race the first health sample) and hourly.
  if (vectorIndex) {
    const fill = createIndexFill(sdk.store, vectorStore, vectorIndex);
    const runFill = (op: () => Promise<unknown>) =>
      void op().catch((err) =>
        logger.error("vector fill pass failed", {
          error: err instanceof Error ? err.message : String(err),
        }),
      );
    onEmbeddingRevision = watchEmbeddingRevision(sdk.store, () => {
      runFill(() => fill.rerun());
      invalidateLessonVectors(kv);
    });
    fillAfterImport = () => runFill(() => fill.rerun());
    setImmediate(() => runFill(() => fill.run()));
    setInterval(() => runFill(() => fill.run()), 3_600_000).unref();
    bootLog("Vector fill pass: at boot and hourly");
  }

  bootLog(
    `Ready. ${embeddingProvider ? "Hybrid (BM25+vector)" : "BM25-only"} search active.`,
  );
  bootLog(
    `REST API: ${getRestEndpointCount()} endpoints at http://localhost:${restPort}/agentmemory/*`,
  );
  bootLog(
    `MCP: POST http://${host}:${restPort}/agentmemory/mcp, ${getAllTools().length} tools`,
  );

  let shuttingDown = false;
  const shutdown = async () => {
    if (shuttingDown) return;
    shuttingDown = true;
    console.error(`\n[agentmemory] Shutting down...`);
    let exitCode = 0;
    try {
      healthMonitor.stop();
      await sdk.shutdown(async () => {
        try {
          await metricsStore.flush();
          await flushOtlp();
        } finally {
          stopAccessTracker();
        }
      });
    } catch (err) {
      exitCode = 1;
      console.error(`[agentmemory] Shutdown error:`, err);
    } finally {
      process.exit(exitCode);
    }
  };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
}

main().catch((err) => {
  console.error(`[agentmemory] Fatal:`, err);
  process.exit(1);
});
