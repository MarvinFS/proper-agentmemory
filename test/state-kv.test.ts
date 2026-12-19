import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { SqliteState } from "../src/runtime/state.js";
import { StateKV } from "../src/state/kv.js";

const entries = (n: number) => Array.from({ length: n }, (_, i) => ({ key: "k" + i, value: i }));

describe("StateKV over a real store", () => {
  let dir: string;
  let store: SqliteState;
  let kv: StateKV;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "am-kv-"));
    store = new SqliteState(join(dir, "state.sqlite"));
    kv = new StateKV(store);
  });

  afterEach(() => {
    store.close();
    rmSync(dir, { recursive: true, force: true });
  });

  it("round-trips get, set, list and delete, a missing key reading as null", async () => {
    expect(await kv.get("s", "missing")).toBeNull();

    expect(await kv.set("s", "a", { n: 1 })).toBeUndefined();
    expect(await kv.get("s", "a")).toEqual({ n: 1 });

    await kv.set("s", "a", { n: 2 });
    expect(await kv.get("s", "a")).toEqual({ n: 2 });
    expect(await kv.list("s")).toEqual([{ n: 2 }]);

    expect(await kv.delete("s", "a")).toBeUndefined();
    expect(await kv.get("s", "a")).toBeNull();
    expect(await kv.list("s")).toEqual([]);
  });

  it("consumes the value synchronously, so a later mutation by the caller is not written", async () => {
    const value: Record<string, unknown> = { n: 1 };
    const pending = kv.set("mem:memories", "s", value);
    value.n = 2;
    await pending;
    expect(store.get("mem:memories", "s")).toEqual({ n: 1 });
  });

  it("keysWithArrayMember and deleteMany reach the store", async () => {
    await kv.set("m", "a", { supersedes: ["x"] });
    await kv.set("m", "b", { supersedes: ["y"] });
    await kv.set("n", "a", 1);

    expect(await kv.keysWithArrayMember("m", "supersedes", ["y"])).toEqual(["b"]);

    await kv.deleteMany([
      { scope: "m", key: "a" },
      { scope: "n", key: "a" },
    ]);
    expect(await kv.list("m")).toEqual([{ supersedes: ["y"] }]);
    expect(await kv.list("n")).toEqual([]);
  });

  it("setMany upserts the batch, keeping existing positions", async () => {
    await kv.set("s", "a", 1);
    expect(
      await kv.setMany("s", [
        { key: "a", value: 2 },
        { key: "b", value: 3 },
      ]),
    ).toBe(2);
    expect(await kv.list("s")).toEqual([2, 3]);
  });

  it("setMany commits a chunk at a time and rolls back the chunk holding a row that cannot be encoded", async () => {
    const batch: Array<{ key: string; value: unknown }> = entries(150);
    batch[120] = { key: "bad", value: 10n };
    await expect(kv.setMany("s", batch)).rejects.toThrow();
    expect(store.list("s")).toHaveLength(100);
    expect(store.get("s", "k99")).toBe(99);
    expect(store.get("s", "k100")).toBeNull();
    expect(store.db.isTransaction).toBe(false);
  });

  it("a long run of awaited calls lets a macrotask run before it finishes", async () => {
    await kv.set("s", "k", { n: 0 });
    let i = 0;
    let firedAt = -1;
    setImmediate(() => {
      firedAt = i;
    });
    const rounds = 20_000;
    for (i = 0; i < rounds; i++) {
      await kv.get("s", "k");
    }
    expect(firedAt).toBeGreaterThanOrEqual(0);
    expect(firedAt).toBeLessThan(rounds);
  });
});

describe("StateKV.setMany chunking", () => {
  it("hands the store chunks of 100, awaited in order", async () => {
    const setMany = vi.fn((_scope: string, batch: unknown[]) => batch.length);
    const n = await new StateKV({ setMany } as unknown as SqliteState).setMany("s", entries(250));
    expect(n).toBe(250);
    expect(setMany.mock.calls.map(([, batch]) => batch.length)).toEqual([100, 100, 50]);
    expect(setMany.mock.calls[2]).toEqual(["s", entries(250).slice(200)]);
  });

  it("an empty batch writes nothing", async () => {
    const setMany = vi.fn();
    expect(await new StateKV({ setMany } as unknown as SqliteState).setMany("s", [])).toBe(0);
    expect(setMany).not.toHaveBeenCalled();
  });
});
