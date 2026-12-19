// Cosine similarity is split so the stored side's norm is computed once, at
// add time, instead of on every comparison. Each sum accumulates in the same
// order as the old single-loop version, so scores are bit-identical to it. A
// length mismatch still scores 0.
function l2norm(v: Float32Array): number {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  return Math.sqrt(n);
}

function cosineFromDot(dot: number, normA: number, normB: number): number {
  const denom = normA * normB;
  return denom === 0 ? 0 : dot / denom;
}

type VectorEntry = { parent: string; embedding: Float32Array; sessionId: string; norm: number };
type VectorHit = { obsId: string; sessionId: string; score: number };

// Top-`size` keeper with the exact tie behaviour of the original scan: fill in
// arrival order, then replace the minimum only on a strictly greater score.
class TopK {
  results: VectorHit[] = [];
  private minScore = -Infinity;
  constructor(private size: number) {}
  offer(obsId: string, sessionId: string, score: number): void {
    const results = this.results;
    if (results.length < this.size) {
      results.push({ obsId, sessionId, score });
      if (results.length === this.size) {
        results.sort((a, b) => a.score - b.score);
        this.minScore = results[0].score;
      }
    } else if (score > this.minScore) {
      // Drop the minimum and insert in order. Placing the new hit before any
      // equal scores is exactly where a stable re-sort of [new, ...rest]
      // would leave it, without sorting the whole window per replacement.
      let lo = 1;
      let hi = results.length;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (results[mid].score < score) lo = mid + 1;
        else hi = mid;
      }
      // A plain loop, not copyWithin: on an array of objects copyWithin took
      // ~10 ms of a 26 ms scan over 10.6k vectors (~870 shifts per query).
      for (let j = 1; j < lo; j++) results[j - 1] = results[j];
      results[lo - 1] = { obsId, sessionId, score };
      this.minScore = results[0].score;
    }
  }
}

// Chunked documents store one vector per chunk under `${parentId}#${i}`.
// `#` cannot appear in a generateId output (`prefix_base36_hex`), so the
// split is unambiguous.
export function parentIdOf(vectorId: string): string {
  const hash = vectorId.indexOf("#");
  return hash === -1 ? vectorId : vectorId.slice(0, hash);
}

export type VectorRow = {
  id: string;
  sessionId: string;
  embedding: Float32Array;
  // SHA-256 of the clipped text this vector was computed for; "" when the
  // caller has none (an index without a store).
  inputHash: string;
};

// Durable rows behind the in-memory map (src/runtime/vectors.ts). Each
// mutation of the map first goes to the store, and the map is changed only
// after the store's enclosing transaction commits, so the map never holds a
// vector the disk does not.
export interface VectorStore {
  // Upsert one row. A parent id (no `#`) also drops every `${id}#*` row.
  put(row: VectorRow): void;
  // Delete `id` and every `${id}#*` chunk row; with `exact`, only `id`.
  remove(id: string, exact?: boolean): void;
  clear(): void;
  // Run `fn` once the enclosing transaction has committed; immediately when
  // no transaction is open. Never runs after a rollback.
  afterCommit(fn: () => void): void;
}

export class VectorIndex {
  private vectors: Map<string, VectorEntry> = new Map();
  // parentId -> its chunk ids. Lets remove(parent) drop every `parent#*`
  // without an O(N) scan of the whole index on every delete.
  private chunkIds: Map<string, Set<string>> = new Map();
  private store: VectorStore | null = null;

  attachStore(store: VectorStore | null): void {
    this.store = store;
  }

  add(obsId: string, sessionId: string, embedding: Float32Array, inputHash = ""): void {
    this.mutate(
      (s) => s.put({ id: obsId, sessionId, embedding, inputHash }),
      () => this.applyAdd(obsId, sessionId, embedding),
    );
  }

  // Content deletion removes a parent and all its chunks. The fill pass prunes
  // one row at a time (`exact`): a stale bare-parent row must not take the
  // memory's current chunk rows with it.
  remove(obsId: string, exact = false): void {
    this.mutate(
      (s) => s.remove(obsId, exact),
      () => this.applyRemove(obsId, exact),
    );
  }

  // Fill the map from persisted rows without any store write. `rows` is in
  // `seq` order, so insertion order matches what was persisted.
  hydrate(rows: Iterable<Pick<VectorRow, "id" | "sessionId" | "embedding">>): void {
    for (const row of rows) this.applyAdd(row.id, row.sessionId, row.embedding);
  }

  private mutate(persist: (s: VectorStore) => void, apply: () => void): void {
    if (!this.store) {
      apply();
      return;
    }
    persist(this.store);
    this.store.afterCommit(apply);
  }

  private applyAdd(obsId: string, sessionId: string, embedding: Float32Array): void {
    const parent = parentIdOf(obsId);
    this.vectors.set(obsId, { parent, embedding, sessionId, norm: l2norm(embedding) });
    if (parent === obsId) {
      // Re-adding a document as a SINGLE vector must drop any chunk
      // vectors it previously had, or the stale chunks keep matching and
      // can outrank the current content. Same re-add hazard SearchIndex
      // has; keeping add() idempotent closes it here too.
      const stale = this.chunkIds.get(obsId);
      if (stale) {
        for (const id of stale) this.vectors.delete(id);
        this.chunkIds.delete(obsId);
      }
    } else {
      let set = this.chunkIds.get(parent);
      if (!set) {
        set = new Set();
        this.chunkIds.set(parent, set);
      }
      set.add(obsId);
    }
  }

  private applyRemove(obsId: string, exact = false): void {
    this.vectors.delete(obsId);
    const parent = parentIdOf(obsId);
    if (parent !== obsId) {
      const set = this.chunkIds.get(parent);
      set?.delete(obsId);
      if (set?.size === 0) this.chunkIds.delete(parent);
      return;
    }
    if (exact) return;
    // Callers only ever know the parent id (a memory id, an observation
    // id). Without this, re-saving or forgetting a chunked memory leaves
    // its chunk vectors behind as orphans that still match queries.
    const chunks = this.chunkIds.get(obsId);
    if (chunks) {
      for (const id of chunks) this.vectors.delete(id);
      this.chunkIds.delete(obsId);
    }
  }

  search(query: Float32Array, limit = 20): VectorHit[] {
    if (limit <= 0) return [];
    const best = this.chunkIds.size ? new Map<string, VectorHit>() : null;
    const top = new TopK(limit);
    const qNorm = l2norm(query);
    for (const entry of this.vectors.values()) {
      const v = entry.embedding;
      const n = v.length;
      let score = 0;
      if (query.length === n) {
        let d = 0;
        for (let i = 0; i < n; i++) d += query[i] * v[i];
        score = cosineFromDot(d, qNorm, entry.norm);
      }
      if (!best) {
        top.offer(entry.parent, entry.sessionId, score);
        continue;
      }
      const parent = entry.parent;
      const old = best.get(parent);
      if (!old || score > old.score) {
        // At a tie, visit parents in the order of their winning chunks.
        if (old) best.delete(parent);
        best.set(parent, { obsId: parent, sessionId: entry.sessionId, score });
      }
    }
    if (best) {
      for (const hit of best.values()) top.offer(hit.obsId, hit.sessionId, hit.score);
    }
    return top.results.sort((a, b) => b.score - a.score);
  }

  get size(): number {
    return this.vectors.size;
  }

  // Dimension of the stored vectors (null while empty). A query vector of
  // another length scores 0 against every row and looks like a valid leg.
  get dims(): number | null {
    const first = this.vectors.values().next().value;
    return first ? first.embedding.length : null;
  }

  // Walks every stored vector and returns the obsIds whose dimension
  // doesn't match `expected`, plus the set of distinct dimensions seen.
  // Used by the boot guard in src/index.ts to refuse serving an index that
  // holds wrong-dimension vectors (a provider or model swap). Empty
  // `mismatches` plus a single-entry `seenDimensions` matching `expected` is
  // the only clean state.
  validateDimensions(
    expected: number,
  ): { mismatches: Array<{ obsId: string; dim: number }>; seenDimensions: Set<number> } {
    const mismatches: Array<{ obsId: string; dim: number }> = [];
    const seenDimensions = new Set<number>();
    for (const [obsId, entry] of this.vectors) {
      const dim = entry.embedding.length;
      seenDimensions.add(dim);
      if (dim !== expected) {
        mismatches.push({ obsId, dim });
      }
    }
    return { mismatches, seenDimensions };
  }

  clear(): void {
    this.mutate(
      (s) => s.clear(),
      () => {
        this.vectors.clear();
        this.chunkIds.clear();
      },
    );
  }
}
