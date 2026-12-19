// Vector fill and repair pass, run at boot and hourly. Compares what the
// memory rows call for with what the `vectors` table holds and closes the gap
// in both directions:
//
//   - a job with no row, or with a row whose `input_hash` differs from the
//     current text, is embedded and committed through the same revalidating
//     store method every live completion uses;
//   - a row whose id no current job claims is pruned, inside a transaction
//     that re-reads the memory row at that moment, so an interleaved save
//     between enumeration and apply is respected.
//
// Single-flight: a second invocation while one runs returns immediately with
// `skipped: true`.
import type { SqliteState } from "../runtime/state.js";
import type { SqliteVectorStore } from "../runtime/vectors.js";
import type { VectorIndex } from "../state/vector-index.js";
import { parentIdOf } from "../state/vector-index.js";
import { KV } from "../state/schema.js";
import {
  EMBED_BATCH as BATCH,
  embedInputHash,
  enumerateIndexCorpus,
  memoryEmbedJobs,
  type EmbedJob,
} from "../state/index-corpus.js";
import type { EmbeddingRevisionRecord, Memory } from "../types.js";
import {
  getEmbeddingProvider,
  getSearchIndex,
  getVectorIndex,
  isMemoryIndexReady,
  vectorIndexAddBatchGuarded,
} from "./search.js";
import { logger } from "../logger.js";

type FillReport = {
  skipped: boolean;
  expected: number;
  present: number;
  missing: number;
  embedded: number;
  failed: number;
  pruned: number;
  aborted: boolean;
  durationMs: number;
};

let lastFill: (FillReport & { at: string }) | null = null;

// What /health and memory_diagnose report about the search indexes: BM25
// readiness and size, the vector index size and provider, and the last
// finished fill pass (null until the boot pass completes).
export function getIndexState() {
  const provider = getEmbeddingProvider();
  return {
    bm25: { ready: isMemoryIndexReady(), docs: getSearchIndex().size },
    vector: {
      provider: provider?.name ?? null,
      dimensions: provider?.dimensions ?? null,
      rows: getVectorIndex()?.size ?? 0,
    },
    lastFill,
  };
}

// Called with the model revision each embedding response reports. The first
// revision seen is adopted as the one the stored vectors were built with; a
// different one makes every stored vector stale and starts a fill pass. A
// stale row is a row with an empty `input_hash`: no text hashes to it, so the
// pass re-embeds it, and a crash mid-pass resumes where it stopped. Stored lesson vectors live in the kv table and are
// marked the same way, in the same transaction, for the lesson fill to pick up.
export function watchEmbeddingRevision(
  state: SqliteState,
  refill: () => void,
): (revision: string) => void {
  let known = (state.get(KV.embeddingMeta, "revision") as EmbeddingRevisionRecord | null)?.revision;
  return (revision) => {
    if (revision === known) return;
    const changed = known !== undefined;
    state.transaction(() => {
      if (changed) {
        state.db.exec("UPDATE vectors SET input_hash = ''");
        state.db
          .prepare("UPDATE kv SET value = json_set(value, '$.hash', '') WHERE scope = ?")
          .run(KV.lessonVectors);
      }
      state.set(KV.embeddingMeta, "revision", { revision, adoptedAt: new Date().toISOString() });
    });
    const previous = known;
    known = revision;
    if (changed) {
      logger.warn("embedding revision changed: re-embedding every vector", { from: previous, to: revision });
      refill();
    }
  };
}

// Whole-batch failures in a row before the pass gives up for this run. A
// provider outage would otherwise produce one warning per batch across the
// entire backlog; the next hourly run picks up where this one stopped.
const MAX_CONSECUTIVE_BATCH_FAILURES = 3;

// Whether the memory row calls for the vector `vectorId` RIGHT NOW.
export function claimedNow(state: SqliteState, vectorId: string): boolean {
  try {
    const memory = state.get(KV.memories, parentIdOf(vectorId)) as Memory | null;
    return memoryEmbedJobs(memory).some((j) => j.id === vectorId);
  } catch {
    // A row we cannot evaluate is not a row we may prune.
    return true;
  }
}

const emptyReport = (skipped: boolean): FillReport => ({
  skipped,
  expected: 0,
  present: 0,
  missing: 0,
  embedded: 0,
  failed: 0,
  pruned: 0,
  aborted: false,
  durationMs: 0,
});

export function createIndexFill(
  state: SqliteState,
  vectors: SqliteVectorStore,
  index: VectorIndex,
): { run: () => Promise<FillReport>; rerun: () => Promise<FillReport> } {
  let running: Promise<FillReport> | null = null;
  let pendingRerun: {
    promise: Promise<FillReport>;
    resolve: (report: FillReport) => void;
    reject: (err: unknown) => void;
  } | null = null;

  function finish(report: FillReport | null, err: unknown): FillReport {
    if (pendingRerun) {
      const next = pendingRerun;
      pendingRerun = null;
      running = start();
      running.then(next.resolve, next.reject);
    } else {
      running = null;
    }
    if (err !== null) throw err;
    return report!;
  }

  function start(): Promise<FillReport> {
    return pass().then(
      (report) => finish(report, null),
      (err) => finish(null, err),
    );
  }

  async function pass(): Promise<FillReport> {
    const t0 = performance.now();
    const report = emptyReport(false);

    // Served by the covering index vectors_meta, so the scan never walks the
    // embedding blobs' overflow pages.
    const rows = new Map<string, string>();
    for (const r of state.db
      .prepare("SELECT id, input_hash FROM vectors")
      .iterate() as Iterable<{ id: string; input_hash: string }>) {
      rows.set(r.id, r.input_hash);
    }

    const expectedIds = new Set<string>();
    const missing: EmbedJob[] = [];
    let n = 0;
    for (const item of enumerateIndexCorpus(state.db)) {
      for (const job of item.jobs) {
        report.expected++;
        expectedIds.add(job.id);
        if (rows.get(job.id) === embedInputHash(job.text)) {
          report.present++;
        } else {
          missing.push(job);
        }
      }
      if (++n % 2000 === 0) await new Promise((r) => setImmediate(r));
    }
    report.missing = missing.length;

    // Prune rows nothing claims. Each delete re-reads the vector row and the
    // memory behind it inside a batched transaction: a save that raced the
    // enumeration wins, and batching avoids one FULL fsync per orphan row.
    // Exact removal only - a stale bare-parent row must not cascade into the
    // memory's current chunk rows.
    const liveRow = state.db.prepare("SELECT 1 FROM vectors WHERE id = ?");
    const orphans = [...rows.keys()].filter((id) => !expectedIds.has(id));
    if (orphans.length > 0) {
      state.transaction(() => {
        for (const id of orphans) {
          if (!liveRow.get(id) || claimedNow(state, id)) continue;
          index.remove(id, true);
          report.pruned++;
        }
      });
    }

    if (missing.length > 0 && getEmbeddingProvider()) {
      let consecutiveFailures = 0;
      for (let i = 0; i < missing.length; i += BATCH) {
        const batch = missing.slice(i, i + BATCH);
        const { ok, fail, rejected } = await vectorIndexAddBatchGuarded(batch);
        report.embedded += ok;
        report.failed += fail + rejected;
        // Only a whole batch lost on the provider side counts towards the
        // abort; rejected completions say nothing about the provider.
        consecutiveFailures = ok === 0 && fail === batch.length ? consecutiveFailures + 1 : 0;
        if (consecutiveFailures >= MAX_CONSECUTIVE_BATCH_FAILURES) {
          report.aborted = true;
          report.failed += missing.length - i - batch.length;
          break;
        }
      }
    } else if (missing.length > 0) {
      report.failed = missing.length;
    }

    report.durationMs = Math.round(performance.now() - t0);
    lastFill = { ...report, at: new Date().toISOString() };
    // A pass that lost rows is a warning, so it still surfaces at AGENTMEMORY_LOG_LEVEL=warn.
    const level = report.failed > 0 || report.aborted ? "warn" : "info";
    logger[level]("index-fill-missing finished", { ...report, rows: vectors.count() });
    return report;
  }

  return {
    run: () => {
      if (running) return Promise.resolve(emptyReport(true));
      running = start();
      return running;
    },
    // Event-driven callers (model revision change, import) chain one follow-up
    // pass if one is already running instead of waiting for the hourly tick.
    rerun: () => {
      if (running) {
        if (!pendingRerun) {
          let resolve!: (report: FillReport) => void;
          let reject!: (err: unknown) => void;
          const promise = new Promise<FillReport>((res, rej) => {
            resolve = res;
            reject = rej;
          });
          pendingRerun = { promise, resolve, reject };
        }
        return pendingRerun.promise;
      }
      running = start();
      return running;
    },
  };
}
