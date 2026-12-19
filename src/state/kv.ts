import type { SqliteState } from '../runtime/state.js'

const SET_MANY_CHUNK = 100

// The store is synchronous and an `async` wrapper settles in a microtask, so
// a loop of awaited kv calls never lets the event loop turn: a sweep of 45k
// writes held every request for 95 s. After each call, once ~20 ms of wall
// time has passed since the last yield, park on setImmediate so queued I/O
// gets a turn. The store call itself runs before the first await, so a caller
// that changes its value after the call never affects the write.
const BUSY_BUDGET_MS = 20
let lastYield = performance.now()
async function cooperate<T>(result: T): Promise<T> {
  if (performance.now() - lastYield >= BUSY_BUDGET_MS) {
    await new Promise<void>((resolve) => setImmediate(resolve))
    lastYield = performance.now()
  }
  return result
}

export class StateKV {
  constructor(readonly store: SqliteState) {}

  async get<T = unknown>(scope: string, key: string): Promise<T | null> {
    return cooperate(this.store.get(scope, key) as T | null)
  }

  async set<T = unknown>(scope: string, key: string, value: T): Promise<void> {
    return cooperate(this.store.set(scope, key, value))
  }

  async delete(scope: string, key: string): Promise<void> {
    return cooperate(this.store.delete(scope, key))
  }

  // The rows go in one transaction: all of them or none.
  async deleteMany(entries: Array<{ scope: string; key: string }>): Promise<void> {
    return cooperate(this.store.deleteMany(entries))
  }

  // Bounded batches: each chunk is one transaction and one fsync, and the
  // await between chunks lets the event loop turn; a `set` per row was 45k
  // fsyncs back to back.
  async setMany<T = unknown>(scope: string, entries: Array<{ key: string; value: T }>): Promise<number> {
    for (let i = 0; i < entries.length; i += SET_MANY_CHUNK) {
      await cooperate(this.store.setMany(scope, entries.slice(i, i + SET_MANY_CHUNK)))
    }
    return entries.length
  }

  async list<T = unknown>(scope: string): Promise<T[]> {
    return cooperate(this.store.list(scope) as T[])
  }

  // The keys of the rows in `scope` whose JSON array at `field` holds one of
  // `members` as a string, found in SQL without reading the rows out.
  async keysWithArrayMember(scope: string, field: string, members: string[]): Promise<string[]> {
    return cooperate(this.store.keysWithArrayMember(scope, field, members))
  }
}
