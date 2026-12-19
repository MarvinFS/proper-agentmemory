import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { logger } from "../src/logger.js";
import { SqliteState } from "../src/runtime/state.js";

// The daemon depends on this behaviour; a change that "looks nicer" here is a
// data bug.
describe("sqlite state store", () => {
  let dir: string;
  let store: SqliteState;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "am-state-"));
    store = new SqliteState(join(dir, "state.sqlite"));
  });

  afterEach(() => {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  });

  it("round-trips get, set, list and delete, a missing key reading as null", () => {
    expect(store.get("s", "missing")).toBeNull();

    store.set("s", "a", { n: 1 });
    expect(store.get("s", "a")).toEqual({ n: 1 });

    store.set("s", "a", { n: 2 });
    expect(store.get("s", "a")).toEqual({ n: 2 });

    expect(store.list("s")).toEqual([{ n: 2 }]);

    store.delete("s", "a");
    expect(store.get("s", "a")).toBeNull();
    expect(store.list("s")).toEqual([]);
  });

  it("list returns insertion order, and a re-set keeps its position", () => {
    store.set("s", "a", 1);
    store.set("s", "b", 2);
    store.set("s", "c", 3);
    expect(store.list("s")).toEqual([1, 2, 3]);

    // IndexMap::insert semantics: updating `a` must NOT move it to the end.
    store.set("s", "a", 99);
    expect(store.list("s")).toEqual([99, 2, 3]);
  });

  it("delete preserves the order of the remaining keys", () => {
    store.set("s", "a", 1);
    store.set("s", "b", 2);
    store.set("s", "c", 3);
    store.delete("s", "b");
    expect(store.list("s")).toEqual([1, 3]);
    // A re-added key is appended, not restored to its old slot.
    store.set("s", "b", 4);
    expect(store.list("s")).toEqual([1, 3, 4]);
  });

  it("scopes are isolated", () => {
    store.set("one", "a", 1);
    store.set("two", "a", 2);
    expect(store.list("one")).toEqual([1]);
    expect(store.list("two")).toEqual([2]);
    expect(store.get("one", "a")).toBe(1);
  });

  it("holds afterCommit work until the outermost commit and drops it on rollback", () => {
    const ran: string[] = [];

    store.transaction(() => {
      store.set("s", "s1", { a: 1 });
      store.afterCommit(() => ran.push("s1"));
      store.transaction(() => {
        store.afterCommit(() => ran.push("nested"));
      });
      // Still inside the outer transaction: nothing may have run yet.
      expect(ran).toEqual([]);
    });
    expect(ran).toEqual(["s1", "nested"]);

    expect(() =>
      store.transaction(() => {
        store.set("s", "s2", { a: 1 });
        store.afterCommit(() => ran.push("s2"));
        throw new Error("abort");
      }),
    ).toThrow("abort");
    // The row rolled back, so its deferred work must not run.
    expect(ran).toEqual(["s1", "nested"]);
    expect(store.get("s", "s2")).toBeNull();

    // Outside a transaction the work runs immediately.
    store.afterCommit(() => ran.push("now"));
    expect(ran).toEqual(["s1", "nested", "now"]);
  });

  it("logs a warning when an afterCommit callback throws without aborting the commit or later callbacks", () => {
    vi.mocked(logger.warn).mockClear();
    const ran: string[] = [];

    store.transaction(() => {
      store.set("s", "kept", { ok: true });
      store.afterCommit(() => {
        throw new Error("callback boom");
      });
      store.afterCommit(() => ran.push("second"));
    });

    expect(store.get("s", "kept")).toEqual({ ok: true });
    expect(ran).toEqual(["second"]);
    expect(logger.warn).toHaveBeenCalledWith("afterCommit callback failed", { error: "callback boom" });
  });

  it("a stored value does not alias the caller's object", () => {
    const value = { observationCount: 1 };
    store.set("s", "s1", value);
    value.observationCount = 99;

    expect(store.get("s", "s1")).toEqual({ observationCount: 1 });
  });

  it("mutating a value read back does not reach the stored row", () => {
    store.set("s", "s1", { n: 1 });
    const read = store.get("s", "s1") as { n: number };
    read.n = -1;
    expect(store.get("s", "s1")).toEqual({ n: 1 });
  });

  it("persists across a reopen with WAL enabled", () => {
    const path = join(dir, "reopen.sqlite");
    const first = new SqliteState(path);
    first.set("s", "a", { keep: true });
    expect(
      (first.db.prepare("PRAGMA journal_mode").get() as { journal_mode: string })
        .journal_mode,
    ).toBe("wal");
    first.close();

    const second = new SqliteState(path);
    expect(second.get("s", "a")).toEqual({ keep: true });
    second.close();
  });
});

describe("sqlite state store: rows whose list names a member", () => {
  let store: SqliteState;

  beforeEach(() => {
    store = new SqliteState(":memory:");
  });

  afterEach(() => {
    store.close();
  });

  it("finds the rows whose array holds one of the members, in insertion order", () => {
    store.set("m", "k1", { supersedes: ["a", "b"] });
    store.set("m", "k2", { supersedes: ["c"] });
    store.set("m", "k3", { supersedes: ["x", "c"] });
    store.set("m", "k4", { supersedes: [] });
    store.set("other", "k5", { supersedes: ["a"] });
    store.set("m", "k1", { supersedes: ["b", "a"] });

    expect(store.keysWithArrayMember("m", "supersedes", ["a", "c"])).toEqual(["k1", "k2", "k3"]);
    expect(store.keysWithArrayMember("m", "supersedes", ["b"])).toEqual(["k1"]);
    expect(store.keysWithArrayMember("m", "supersedes", ["nope"])).toEqual([]);
    expect(store.keysWithArrayMember("m", "supersedes", [])).toEqual([]);
  });

  it("matches only a string element of an array: not a scalar, an object, a number, or a missing field", () => {
    store.set("m", "scalar", { supersedes: "a" });
    store.set("m", "object", { supersedes: { 0: "a" } });
    store.set("m", "number", { supersedes: [7] });
    store.set("m", "nested", { supersedes: [["a"]] });
    store.set("m", "missing", { title: "a" });
    store.set("m", "null", null);
    store.set("m", "list", [{ supersedes: ["a"] }]);
    store.set("m", "hit", { supersedes: [null, "a"] });

    expect(store.keysWithArrayMember("m", "supersedes", ["a", "7"])).toEqual(["hit"]);
  });

  it("is exact for ids with quotes, backslashes and non-ASCII text, and ignores a row that is not valid JSON", () => {
    const odd = ['we"ird', "back\\slash", "caf\u00e9 \u{1F600}", "100%_match"];
    store.set("m", "odd", { supersedes: odd });
    store.set("m", "plain", { supersedes: ["100"] });
    store.db.prepare("INSERT INTO kv (scope, key, value, updated_at) VALUES (?, ?, ?, ?)").run("m", "bad", "{not json", 0);

    for (const id of odd) expect(store.keysWithArrayMember("m", "supersedes", [id])).toEqual(["odd"]);
    expect(store.keysWithArrayMember("m", "supersedes", ["100%_match", "100"])).toEqual(["odd", "plain"]);
    expect(store.keysWithArrayMember("m", "supersedes", ["we"])).toEqual([]);
  });

  it("deleteMany removes the rows of several scopes in one transaction", () => {
    store.set("a", "k", 1);
    store.set("b", "k", 2);
    store.set("c", "k", 3);
    const exec = vi.spyOn(store.db, "exec");

    store.deleteMany([
      { scope: "a", key: "k" },
      { scope: "b", key: "k" },
      { scope: "b", key: "absent" },
    ]);

    expect(exec.mock.calls.filter((c) => c[0] === "COMMIT")).toHaveLength(1);
    expect([store.get("a", "k"), store.get("b", "k"), store.get("c", "k")]).toEqual([null, null, 3]);
  });
});

describe("sqlite state store: batched writes", () => {
  let dir: string;
  let store: SqliteState;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "am-state-many-"));
    store = new SqliteState(join(dir, "state.sqlite"));
  });

  afterEach(() => {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  });

  it("setMany upserts the batch in one transaction, keeping existing positions", () => {
    store.set("s", "a", 1);

    const n = store.setMany("s", [
      { key: "a", value: 2 },
      { key: "b", value: 3 },
    ]);

    expect(n).toBe(2);
    expect(store.list("s")).toEqual([2, 3]);
    expect(store.db.isTransaction).toBe(false);
  });

  it("setMany rolls the whole batch back when one row cannot be encoded", () => {
    expect(() =>
      store.setMany("s", [
        { key: "x", value: 1 },
        { key: "y", value: 10n },
      ]),
    ).toThrow();
    expect(store.get("s", "x")).toBeNull();
    expect(store.db.isTransaction).toBe(false);
  });
});
