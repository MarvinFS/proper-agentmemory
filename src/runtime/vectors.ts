// Durable vector rows behind the in-heap `VectorIndex`, in the same SQLite
// file as the state store so a content row and its vectors can change in one
// transaction. The map is the search structure, the table is its source of
// truth at boot.
//
//   - `put`/`remove`/`clear` are the `VectorStore` hooks `VectorIndex` calls
//     before it touches its map; the map update is queued on `afterCommit`.
//   - `commitEmbeddings` is the ONE path every embedding completion takes:
//     inside one transaction for the whole batch it re-reads each content row
//     once, derives the text that row would be embedded with today, and writes
//     a vector only if that is the text its embedding was computed for. A
//     completion for rewritten or deleted content is dropped as stale.
//   - `hydrate` loads the rows in `seq` order into an empty index.
import type { SqliteState } from "./state.js";
import type { VectorIndex, VectorRow, VectorStore } from "../state/vector-index.js";
import { KV } from "../state/schema.js";
import { parentIdOf } from "../state/vector-index.js";
import {
  clipEmbedInput,
  embedInputHash,
  memoryEmbedJobs,
  type EmbedJob,
} from "../state/index-corpus.js";
import type { Memory } from "../types.js";

const SCHEMA = `
CREATE TABLE IF NOT EXISTS vectors (
  seq        INTEGER PRIMARY KEY,
  id         TEXT    NOT NULL UNIQUE,
  session_id TEXT    NOT NULL,
  dims       INTEGER NOT NULL,
  embedding  BLOB    NOT NULL CHECK (length(embedding) = dims * 4),
  input_hash TEXT    NOT NULL,
  hash_state TEXT    NOT NULL CHECK (hash_state IN ('verified', 'legacy'))
);
CREATE INDEX IF NOT EXISTS vectors_meta ON vectors(id, input_hash, hash_state);
`;

// `hash_state` stays in the table because SQLite cannot alter its CHECK
// constraint without a rebuild; every row is written as 'verified'. A stale row
// is a verified row with an empty `input_hash`.
type StoredVector = {
  id: string;
  sessionId: string;
  dims: number;
  embedding: Float32Array;
  inputHash: string;
};

// `id >= 'X#' AND id < 'X$'` is the half-open range of every `X#...` id under
// BINARY collation ('$' is the code point after '#'), so the UNIQUE index
// serves it and no id character needs escaping.
const CHUNK_LO = "#";
const CHUNK_HI = "$";

type Statement = ReturnType<SqliteState["db"]["prepare"]>;

export type EmbedCompletion = { job: EmbedJob; embedding: Float32Array };

// What became of one completion: written, dropped because the content row no
// longer calls for exactly its text, or dropped with the error of a row that
// could not be evaluated.
export type CommitOutcome = "committed" | "stale" | Error;

export class SqliteVectorStore implements VectorStore {
  private readonly stmt: {
    dropChunks: Statement;
    upsert: Statement;
    removeExact: Statement;
    removeWithChunks: Statement;
    count: Statement;
    rows: Statement;
  };

  constructor(readonly state: SqliteState) {
    state.db.exec(SCHEMA);
    this.stmt = {
      dropChunks: state.db.prepare("DELETE FROM vectors WHERE id >= ? AND id < ?"),
      upsert: state.db.prepare(
        `INSERT INTO vectors (id, session_id, dims, embedding, input_hash, hash_state)
         VALUES (?, ?, ?, ?, ?, 'verified')
         ON CONFLICT(id) DO UPDATE SET
           session_id = excluded.session_id, dims = excluded.dims,
           embedding = excluded.embedding, input_hash = excluded.input_hash,
           hash_state = excluded.hash_state`,
      ),
      removeExact: state.db.prepare("DELETE FROM vectors WHERE id = ?"),
      removeWithChunks: state.db.prepare("DELETE FROM vectors WHERE id = ? OR (id >= ? AND id < ?)"),
      count: state.db.prepare("SELECT count(*) AS n FROM vectors"),
      rows: state.db.prepare(
        "SELECT id, session_id, dims, embedding, input_hash FROM vectors ORDER BY seq",
      ),
    };
  }

  put(row: VectorRow): void {
    const blob = Buffer.from(
      row.embedding.buffer,
      row.embedding.byteOffset,
      row.embedding.byteLength,
    );
    if (blob.byteLength !== row.embedding.length * 4) {
      throw new Error(`vector ${row.id}: byteLength ${blob.byteLength} != dims*4`);
    }
    this.state.transaction(() => {
      if (!row.id.includes("#")) {
        this.stmt.dropChunks.run(row.id + CHUNK_LO, row.id + CHUNK_HI);
      }
      this.stmt.upsert.run(row.id, row.sessionId, row.embedding.length, blob, row.inputHash);
    });
  }

  remove(id: string, exact = false): void {
    if (exact) {
      this.stmt.removeExact.run(id);
      return;
    }
    this.stmt.removeWithChunks.run(id, id + CHUNK_LO, id + CHUNK_HI);
  }

  clear(): void {
    this.state.db.exec("DELETE FROM vectors");
  }

  afterCommit(fn: () => void): void {
    this.state.afterCommit(fn);
  }

  count(): number {
    const row = this.stmt.count.get() as { n: number };
    return row.n;
  }

  // Every row in insertion order. Asserts the blob length on read: the CHECK
  // constraint guards the write side, so a violation here means the file was
  // altered outside the daemon and loading it would corrupt search silently.
  *rows(): IterableIterator<StoredVector> {
    for (const r of this.stmt.rows.iterate() as Iterable<{
      id: string;
      session_id: string;
      dims: number;
      embedding: Uint8Array;
      input_hash: string;
    }>) {
      if (r.embedding.byteLength !== r.dims * 4) {
        throw new Error(
          `vector ${r.id}: stored blob is ${r.embedding.byteLength} bytes, dims=${r.dims} needs ${r.dims * 4}`,
        );
      }
      // Copy into a fresh, 4-byte-aligned buffer; a Float32Array view over a
      // pooled Uint8Array with an odd byteOffset throws.
      const embedding = new Float32Array(
        r.embedding.buffer.slice(r.embedding.byteOffset, r.embedding.byteOffset + r.embedding.byteLength),
      );
      yield {
        id: r.id,
        sessionId: r.session_id,
        dims: r.dims,
        embedding,
        inputHash: r.input_hash,
      };
    }
  }

  hydrate(index: VectorIndex): number {
    let n = 0;
    for (const row of this.rows()) {
      index.hydrate([row]);
      n++;
    }
    return n;
  }

  // The single commit path for embedding completions: one transaction, so a
  // batch costs one fsync however many chunks it holds, and the in-memory index
  // changes only after that transaction commits, in completion order. A
  // completion is "stale" when the content row no longer calls for exactly its
  // text (deleted, superseded, rewritten, excluded); nothing is written for it.
  // A row that cannot be evaluated fails its own completions only. Throws when
  // the transaction itself fails, in which case nothing was written.
  commitEmbeddings(index: VectorIndex, completions: EmbedCompletion[]): CommitOutcome[] {
    return this.state.transaction(() => {
      // One read and one chunking per memory, however many of its chunks are here.
      const entitled = new Map<string, Map<string, EmbedJob>>();
      const entitledJobs = (memoryId: string): Map<string, EmbedJob> => {
        let jobs = entitled.get(memoryId);
        if (!jobs) {
          const row = this.state.get(KV.memories, memoryId) as Memory | null;
          jobs = new Map(memoryEmbedJobs(row).map((j) => [j.id, j]));
          entitled.set(memoryId, jobs);
        }
        return jobs;
      };
      return completions.map(({ job, embedding }): CommitOutcome => {
        try {
          const expected = entitledJobs(parentIdOf(job.id)).get(job.id);
          if (!expected || clipEmbedInput(expected.text) !== clipEmbedInput(job.text)) return "stale";
          index.add(job.id, expected.sessionId, embedding, embedInputHash(expected.text));
          return "committed";
        } catch (err) {
          return err instanceof Error ? err : new Error(String(err));
        }
      });
    });
  }
}
