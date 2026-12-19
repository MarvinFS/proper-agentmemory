import type { EmbeddingProvider, Memory } from '../types.js'
import { KV } from '../state/schema.js'
import { StateKV } from '../state/kv.js'
import { SearchIndex } from '../state/search-index.js'
import { VectorIndex } from '../state/vector-index.js'
import { dropSupersedesRefs, memoryToObservation, withMemoryLock } from '../state/memory-utils.js'
import { clipEmbedInput, enumerateIndexCorpus, memoryEmbedJobs, type EmbedJob } from '../state/index-corpus.js'
import type { SqliteState } from '../runtime/state.js'
import type { CommitOutcome, EmbedCompletion, SqliteVectorStore } from '../runtime/vectors.js'
import { logger } from "../logger.js";

let index: SearchIndex | null = null
let vectorIndex: VectorIndex | null = null
let currentEmbeddingProvider: EmbeddingProvider | null = null
let vectorStore: SqliteVectorStore | null = null

let memoryIndexReady = false
export function isMemoryIndexReady(): boolean {
  return memoryIndexReady
}

export function getSearchIndex(): SearchIndex {
  if (!index) index = new SearchIndex()
  return index
}

export function setVectorIndex(idx: VectorIndex | null): void {
  vectorIndex = idx
}

export function getVectorIndex(): VectorIndex | null {
  return vectorIndex
}

export function setEmbeddingProvider(provider: EmbeddingProvider | null): void {
  currentEmbeddingProvider = provider
}

export function getEmbeddingProvider(): EmbeddingProvider | null {
  return currentEmbeddingProvider
}

export function vectorIndexRemove(id: string): void {
  if (vectorIndex) vectorIndex.remove(id)
  else vectorStore?.remove(id)
}

export function setVectorStore(vectors: SqliteVectorStore | null): void {
  vectorStore = vectors
}

// Boot-time BM25 rebuild: one ordered walk of the memory rows through
// enumerateIndexCorpus(), BM25 only - the vector index is never touched (its
// rows hydrate separately). Yields to the event loop every 2000 rows so livez
// keeps answering.
export async function rebuildBm25FromContent(
  db: import('node:sqlite').DatabaseSync,
): Promise<{ docs: number; rows: number; skipped: number; readMs: number; indexMs: number }> {
  const idx = getSearchIndex()
  idx.clear()
  memoryIndexReady = false
  let docs = 0
  let rows = 0
  let skipped = 0
  let readMs = 0
  let indexMs = 0
  let t = performance.now()
  for (const item of enumerateIndexCorpus(db)) {
    const read = performance.now()
    readMs += read - t
    if (item.error) {
      skipped++
      if (skipped <= 20) {
        logger.warn('BM25 rebuild: row not indexable, skipped', { key: item.key, error: item.error })
      }
    }
    // One malformed row must not take the boot down with it: skip it,
    // say which, and keep going. The first few are logged individually.
    try {
      const doc = item.doc
      if (doc) {
        idx.add(doc)
        docs++
      }
    } catch (err) {
      skipped++
      if (skipped <= 20) {
        logger.warn('BM25 rebuild: row not indexable, skipped', {
          key: item.key,
          error: err instanceof Error ? err.message : String(err),
        })
      }
    }
    t = performance.now()
    indexMs += t - read
    if (++rows % 2000 === 0) {
      await new Promise((r) => setImmediate(r))
      t = performance.now()
    }
  }
  memoryIndexReady = true
  if (skipped > 20) logger.warn('BM25 rebuild: rows skipped in total', { skipped })
  return { docs, rows, skipped, readMs, indexMs }
}

// Content delete + access-log delete + BM25/vector de-index, shared by every
// delete path. The content row, the access-log row and the vector rows go in
// ONE transaction, so a crash cannot leave a vector for content that is gone.
// Returns true only when the memory row actually existed, so concurrent
// deletes never double-count or double-audit the same id.
type Eligible = (memory: Memory) => boolean

export async function deleteIndexed(kv: StateKV, id: string, eligible?: Eligible): Promise<boolean> {
  return withMemoryLock(id, async () => {
    const fresh = await kv.get<Memory>(KV.memories, id)
    if (!fresh || (eligible && !eligible(fresh))) return false
    const s = kv.store
    s.transaction(() => {
      s.delete(KV.memories, id)
      s.delete(KV.accessLog, id)
      vectorIndexRemove(id)
      s.afterCommit(() => getSearchIndex().remove(id))
    })
    return true
  })
}

// The delete paths of memories (mem::governance-delete and the two steps of
// mem::auto-forget) all run through this. `run` deletes rows through `remove`.
// A caller audits in one of two ways: `audit.each` hears every id right after
// that row's delete, before the next row is touched, so a sweep that dies part
// way has already journaled what it deleted; `audit.end` hears the ids actually
// deleted, and whether `run` finished, once `run` ends or throws. Either way the
// audit comes before the ids are dropped from the supersedes lists of the newer
// versions, so a failing cleanup cannot leave a delete unrecorded. A failure in
// `run` still cleans whatever it had already deleted: no later pass has those ids.
export async function deleteMemories(
  kv: StateKV,
  run: (remove: (id: string, eligible?: Eligible) => Promise<boolean>) => Promise<void>,
  audit: { each?: (id: string) => void; end?: (deleted: string[], finished: boolean) => void },
): Promise<string[]> {
  const deleted: string[] = [];
  let finished = false;
  try {
    await run(async (id, eligible) => {
      const removed = await deleteIndexed(kv, id, eligible);
      if (removed) {
        deleted.push(id);
        audit.each?.(id);
      }
      return removed;
    });
    finished = true;
  } finally {
    audit.end?.(deleted, finished);
    await dropSupersedesRefs(kv, deleted);
  }
  return deleted;
}

// Calls EmbeddingProvider.embedBatch ONCE for the whole batch, then writes
// every resulting vector in one transaction. Never throws, so a downed
// embedder doesn't break the save that called it.
//
// Per-item failure shape:
//   - whole-batch network/provider error → all skipped, single warn line
//   - per-item dimension mismatch → that item skipped, others continue
//   - a completion for content that changed meanwhile, or a row that cannot be
//     evaluated → that item dropped, others continue
//   - the transaction itself failing → every completion of the batch dropped
export async function vectorIndexAddBatchGuarded(
  items: EmbedJob[],
): Promise<{ ok: number; fail: number; rejected: number }> {
  // `fail` is provider-side (embed threw, wrong count, wrong dims);
  // `rejected` is content-side (the completion was dropped as stale or the
  // row could not be evaluated). Callers that abort on a failing provider
  // must look at `fail` only.
  const vi = vectorIndex
  const ep = currentEmbeddingProvider
  const vs = vectorStore
  if (!vi || !ep || !vs || items.length === 0) return { ok: 0, fail: 0, rejected: 0 }

  let embeddings: Float32Array[]
  try {
    embeddings = await ep.embedBatch(items.map((i) => clipEmbedInput(i.text)))
  } catch (err) {
    logger.warn("vector-index add batch: embed failed — skipping batch", {
      batchSize: items.length,
      provider: ep.name,
      error: err instanceof Error ? err.message : String(err),
    })
    return { ok: 0, fail: items.length, rejected: 0 }
  }

  if (embeddings.length !== items.length) {
    logger.warn(
      "vector-index add batch: provider returned wrong length — skipping batch",
      {
        batchSize: items.length,
        returned: embeddings.length,
        provider: ep.name,
      },
    )
    return { ok: 0, fail: items.length, rejected: 0 }
  }

  let fail = 0
  const completions: EmbedCompletion[] = []
  for (let i = 0; i < items.length; i++) {
    const item = items[i]
    const embedding = embeddings[i]
    if (embedding.length !== ep.dimensions || !embedding.every(Number.isFinite)) {
      logger.warn("vector-index add batch: dimension mismatch — skipping item", {
        id: item.id,
        provider: ep.name,
        expected: ep.dimensions,
        received: embedding.length,
      })
      fail++
      continue
    }
    completions.push({ job: item, embedding })
  }

  let outcomes: CommitOutcome[]
  try {
    outcomes = vs.commitEmbeddings(vi, completions)
  } catch (err) {
    logger.warn("vector-index add batch: index write failed — skipping batch", {
      batchSize: completions.length,
      error: err instanceof Error ? err.message : String(err),
    })
    return { ok: 0, fail, rejected: completions.length }
  }

  let ok = 0
  outcomes.forEach((outcome, i) => {
    const id = completions[i].job.id
    if (outcome === "committed") {
      ok++
    } else if (outcome === "stale") {
      logger.info("vector-index add: content changed since embed — dropped stale completion", { id })
    } else {
      // The memory row is unreadable as a document (malformed field); the
      // completion is dropped exactly as a stale one would be.
      logger.warn('vector-index add: content row not evaluable - dropped completion', { id, error: outcome.message })
    }
  })
  return { ok, fail, rejected: completions.length - ok }
}

// Call inside the same transaction as the rest of the version or import.
export function writeIndexedMemory(s: SqliteState, memory: Memory, stored?: Memory | null): EmbedJob[] {
  const jobs = memoryEmbedJobs(memory)
  const doc = jobs.length ? memoryToObservation(memory) : null
  let invalidate = !doc
  if (stored && doc) {
    try {
      invalidate = JSON.stringify(memoryEmbedJobs(stored)) !== JSON.stringify(jobs)
    } catch {
      invalidate = true
    }
  }
  s.set(KV.memories, memory.id, memory)
  if (invalidate) vectorIndexRemove(memory.id)
  s.afterCommit(() => {
    if (doc) getSearchIndex().add(doc)
    else getSearchIndex().remove(memory.id)
  })
  return jobs
}

// The awaited half. A completion for a row that was superseded, rewritten or
// deleted meanwhile is dropped at commit (commitEmbeddings), so this may run
// after the caller's locks are released.
export async function embedMemoryJobs(jobs: EmbedJob[]): Promise<void> {
  if (jobs.length > 0) await vectorIndexAddBatchGuarded(jobs)
}
