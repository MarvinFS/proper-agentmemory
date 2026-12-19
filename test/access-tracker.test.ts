import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";

import { SqliteState } from "../src/runtime/state.js";
import {
  flushAccess,
  initAccessTracker,
  recordAccessBatch,
  stopAccessTracker,
} from "../src/functions/access-tracker.js";
import { KV } from "../src/state/schema.js";
import { logger } from "../src/logger.js";
import { makeMemory } from "./helpers/mocks.js";

describe("access-tracker", () => {
  let state: SqliteState;

  const accessRows = () => state.db.prepare("SELECT key, value FROM kv WHERE scope = ? ORDER BY key").all(KV.accessLog) as Array<{ key: string; value: string }>;
  const commits = (exec: { mock: { calls: unknown[][] } }) => exec.mock.calls.filter((c) => c[0] === "COMMIT").length;

  beforeEach(() => {
    state = new SqliteState(":memory:");
    state.set(KV.memories, "mem_a", makeMemory({ id: "mem_a" }));
    state.set(KV.memories, "mem_b", makeMemory({ id: "mem_b" }));
    state.set(KV.lessons, "lsn_c", { id: "lsn_c" });
    initAccessTracker(state);
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
    stopAccessTracker();
    state.close();
  });

  it("keeps the newest access across flushes, imported dates and out-of-order events", () => {
    recordAccessBatch(["mem_a", "mem_b"], 3_000);
    recordAccessBatch(["mem_b"], 1_000);
    state.set(KV.accessLog, "mem_a", { memoryId: "mem_a", lastAt: new Date(4_000).toISOString() });
    state.set(KV.lessons, "lsn_c", { id: "lsn_c", deleted: true });
    recordAccessBatch(["lsn_c"], 2_000);
    expect(flushAccess()).toBe(true);
    expect(state.get(KV.accessLog, "mem_a")).toMatchObject({ lastAt: new Date(4_000).toISOString() });
    expect(state.get(KV.accessLog, "mem_b")).toMatchObject({ lastAt: new Date(3_000).toISOString() });
    expect(state.has(KV.accessLog, "lsn_c")).toBe(false);
  });

  it("a search records its hits in memory and writes nothing to the store", () => {
    const changes = () => (state.db.prepare("SELECT total_changes() AS n").get() as { n: number }).n;
    const before = changes();
    const exec = vi.spyOn(state.db, "exec");

    recordAccessBatch(["mem_a", "mem_b", "lsn_c", "mem_gone"]);

    expect(changes()).toBe(before);
    expect(exec).not.toHaveBeenCalled();
    expect(accessRows()).toEqual([]);
  });

  it("a flush writes every pending touch in one transaction and skips ids without a row", () => {
    recordAccessBatch(["mem_a", "lsn_c", "mem_gone", "mem_a", "mem_b"], 1_000);
    recordAccessBatch(["mem_a"], 2_000);
    const exec = vi.spyOn(state.db, "exec");

    flushAccess();

    expect(commits(exec)).toBe(1);
    expect(accessRows().map((r) => r.key)).toEqual(["lsn_c", "mem_a", "mem_b"]);
    expect(JSON.parse(accessRows()[1].value)).toEqual({ memoryId: "mem_a", lastAt: new Date(2_000).toISOString() });
    expect(JSON.parse(accessRows()[2].value)).toEqual({ memoryId: "mem_b", lastAt: new Date(1_000).toISOString() });
    expect(state.get(KV.accessLog, "mem_gone")).toBeNull();
  });

  it("a flush with nothing pending opens no transaction, and a touch is written once", () => {
    const exec = vi.spyOn(state.db, "exec");
    flushAccess();
    expect(exec).not.toHaveBeenCalled();

    recordAccessBatch(["mem_a"], 1_000);
    flushAccess();
    exec.mockClear();
    flushAccess();
    expect(exec).not.toHaveBeenCalled();
  });

  it("ignores empty ids", () => {
    recordAccessBatch(["", "mem_a", ""]);
    flushAccess();
    expect(accessRows().map((r) => r.key)).toEqual(["mem_a"]);
  });

  it("replaces a row an older build wrote, count and recent included, with the one-field row", () => {
    state.set(KV.accessLog, "mem_a", { memoryId: "mem_a", count: 7, lastAt: "1970-01-01T00:00:01.000Z", recent: [1, 2, 3] });
    recordAccessBatch(["mem_a"], 5_000);
    flushAccess();
    expect(state.get(KV.accessLog, "mem_a")).toEqual({ memoryId: "mem_a", lastAt: new Date(5_000).toISOString() });
  });

  it("keeps touches pending when called inside another transaction", () => {
    recordAccessBatch(["mem_a"]);
    expect(() => state.transaction(() => {
      expect(flushAccess()).toBe(false);
      throw new Error("rollback");
    })).toThrow("rollback");
    expect(accessRows()).toEqual([]);
    expect(flushAccess()).toBe(true);
    expect(accessRows().map(r => r.key)).toEqual(["mem_a"]);
  });

  it("a failed flush keeps the touches for the next one and warns", () => {
    recordAccessBatch(["mem_a", "mem_b"], 1_000);
    vi.spyOn(state, "transaction").mockImplementationOnce(() => {
      throw new Error("disk full");
    });
    vi.mocked(logger.warn).mockClear();

    expect(flushAccess()).toBe(false);
    expect(accessRows()).toEqual([]);
    expect(logger.warn).toHaveBeenCalledWith("access flush failed", expect.objectContaining({ pending: 2, error: "disk full" }));

    expect(flushAccess()).toBe(true);
    expect(accessRows().map((r) => r.key)).toEqual(["mem_a", "mem_b"]);
  });

  it("flushes every 60 seconds on a timer that does not hold the process open", () => {
    vi.useFakeTimers();
    const setInterval = vi.spyOn(globalThis, "setInterval");
    initAccessTracker(state);
    expect(setInterval).toHaveBeenCalledWith(expect.any(Function), 60_000);
    expect((setInterval.mock.results[0].value as { hasRef(): boolean }).hasRef()).toBe(false);

    recordAccessBatch(["mem_a"], 1_000);
    vi.advanceTimersByTime(59_999);
    expect(accessRows()).toEqual([]);
    vi.advanceTimersByTime(1);
    expect(accessRows().map((r) => r.key)).toEqual(["mem_a"]);
  });

  it("stopping writes what is pending and nothing after it", () => {
    recordAccessBatch(["mem_a"], 1_000);
    stopAccessTracker();
    expect(accessRows().map((r) => r.key)).toEqual(["mem_a"]);

    recordAccessBatch(["mem_b"], 2_000);
    flushAccess();
    expect(accessRows().map((r) => r.key)).toEqual(["mem_a"]);
  });
});
