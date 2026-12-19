// The key-value store behind `StateKV`, on node:sqlite. The semantics the daemon
// depends on:
//
//   - a `set` on an existing key keeps that key's insertion position, which
//     BM25 tie order reads as "insertion order";
//   - `delete` preserves the order of the remaining keys.
//
// `seq` is the rowid, so it is monotonic across inserts and untouched by an
// in-place update; `ORDER BY seq` reproduces the insertion order.
import { DatabaseSync } from "node:sqlite";
import { logger } from "../logger.js";

const SCHEMA = `
CREATE TABLE IF NOT EXISTS kv (
  seq        INTEGER PRIMARY KEY,
  scope      TEXT    NOT NULL,
  key        TEXT    NOT NULL,
  value      TEXT    NOT NULL,
  updated_at INTEGER NOT NULL,
  UNIQUE(scope, key)
);
CREATE INDEX IF NOT EXISTS kv_scope_seq ON kv(scope, seq);
`;

function encode(value: unknown): string {
  const json = JSON.stringify(value);
  // `undefined` has no JSON encoding; it is stored as null.
  return json === undefined ? "null" : json;
}

type Statement = ReturnType<DatabaseSync["prepare"]>;

export class SqliteState {
  readonly db: DatabaseSync;
  // Work deferred until the outermost COMMIT succeeds: the in-memory
  // vector-index updates that must never run ahead of their rows. Callbacks
  // registered by the open transaction; moved to `committed` on COMMIT,
  // dropped on ROLLBACK.
  private pending: Array<() => void> = [];
  // Committed callbacks awaiting delivery, drained FIFO and never re-entered:
  // a callback that opens its own transaction queues behind the work already
  // committed ahead of it, so map state follows commit order.
  private committed: Array<() => void> = [];
  private draining = false;
  // Prepared once: re-preparing per call cost ~2x on every point read.
  private readonly stmt: {
    read: Statement;
    exists: Statement;
    list: Statement;
    put: Statement;
    del: Statement;
    arrayMember: Statement;
  };

  constructor(readonly path: string) {
    this.db = new DatabaseSync(path);
    this.db.exec("PRAGMA journal_mode = WAL");
    // Authoritative store, tiny write rate: durability of an acknowledged
    // write beats the fsync it costs.
    this.db.exec("PRAGMA synchronous = FULL");
    this.db.exec("PRAGMA foreign_keys = ON");
    this.db.exec(SCHEMA);
    this.stmt = {
      read: this.db.prepare("SELECT value FROM kv WHERE scope = ? AND key = ?"),
      exists: this.db.prepare("SELECT 1 FROM kv WHERE scope = ? AND key = ?"),
      list: this.db.prepare("SELECT value FROM kv WHERE scope = ? ORDER BY seq"),
      put: this.db.prepare(
        `INSERT INTO kv (scope, key, value, updated_at) VALUES (?, ?, ?, ?)
         ON CONFLICT(scope, key) DO UPDATE SET
           value = excluded.value, updated_at = excluded.updated_at`,
      ),
      del: this.db.prepare("DELETE FROM kv WHERE scope = ? AND key = ?"),
      // The CASE keeps json_each from ever reading a row that is not a JSON
      // array at the path: a malformed value or a scalar must match nothing
      // instead of failing the query.
      arrayMember: this.db.prepare(
        `SELECT key FROM kv
         WHERE scope = ?1 AND CASE
           WHEN NOT json_valid(value) THEN 0
           WHEN json_type(value, ?2) IS NOT 'array' THEN 0
           ELSE EXISTS (
             SELECT 1 FROM json_each(kv.value, ?2) AS item
             WHERE item.type = 'text' AND item.value IN (SELECT value FROM json_each(?3))
           )
         END
         ORDER BY seq`,
      ),
    };
  }

  // Runs `fn` once the enclosing transaction has committed, or immediately
  // when none is open. Discarded on ROLLBACK.
  afterCommit(fn: () => void): void {
    if (this.db.isTransaction) {
      this.pending.push(fn);
    } else {
      // Through the queue even with no transaction open: a callback that runs
      // while an earlier commit is still draining must land behind it.
      this.committed.push(fn);
      this.drain();
    }
  }

  // Runs `fn` inside a transaction. Nested calls join the outer one so the
  // vector write paths can compose with these without a second BEGIN (SQLite
  // has no nested transactions).
  transaction<T>(fn: () => T): T {
    if (this.db.isTransaction) return fn();
    this.db.exec("BEGIN IMMEDIATE");
    let out: T;
    try {
      out = fn();
      this.db.exec("COMMIT");
    } catch (err) {
      try {
        this.db.exec("ROLLBACK");
      } catch {}
      this.pending.length = 0;
      throw err;
    }
    this.committed.push(...this.pending);
    this.pending = [];
    this.drain();
    return out;
  }

  private drain(): void {
    if (this.draining) return;
    this.draining = true;
    try {
      for (let fn = this.committed.shift(); fn; fn = this.committed.shift()) {
        try {
          fn();
        } catch (err) {
          // Deferred work must never fail the write that already committed.
          logger.warn("afterCommit callback failed", {
            error: err instanceof Error ? err.message : String(err),
          });
        }
      }
    } finally {
      this.draining = false;
    }
  }

  // A missing key and a stored JSON null both read as null.
  get(scope: string, key: string): unknown {
    const row = this.stmt.read.get(scope, key) as { value: string } | undefined;
    return row === undefined ? null : JSON.parse(row.value);
  }

  has(scope: string, key: string): boolean {
    return this.stmt.exists.get(scope, key) !== undefined;
  }

  list(scope: string): unknown[] {
    const rows = this.stmt.list.all(scope) as Array<{ value: string }>;
    return rows.map((r) => JSON.parse(r.value));
  }

  // An upsert keeps the existing row's `seq`.
  set(scope: string, key: string, value: unknown): void {
    this.stmt.put.run(scope, key, encode(value), Date.now());
  }

  // set() per row in one transaction, so a chunk costs one fsync instead of
  // one per row. Nothing here awaits, so BEGIN is never held across a turn of
  // the event loop; the caller bounds the chunk (StateKV.setMany, 100 rows).
  setMany(scope: string, entries: Array<{ key: string; value: unknown }>): number {
    return this.transaction(() => {
      for (const { key, value } of entries) this.set(scope, key, value);
      return entries.length;
    });
  }

  delete(scope: string, key: string): void {
    this.stmt.del.run(scope, key);
  }

  // One transaction, so the rows go together or not at all.
  deleteMany(entries: Array<{ scope: string; key: string }>): void {
    this.transaction(() => {
      for (const { scope, key } of entries) this.delete(scope, key);
    });
  }

  // The keys, in insertion order, of the rows in `scope` whose JSON array at
  // `$.<field>` holds one of `members` as a string element.
  keysWithArrayMember(scope: string, field: string, members: string[]): string[] {
    const rows = this.stmt.arrayMember.all(scope, `$.${field}`, JSON.stringify(members)) as Array<{ key: string }>;
    return rows.map((r) => r.key);
  }

  close(): void {
    try {
      this.db.exec("PRAGMA wal_checkpoint(TRUNCATE)");
    } catch {}
    this.db.close();
  }
}
