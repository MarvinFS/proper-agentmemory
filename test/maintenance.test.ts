import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";

import { bearerAuthorizer } from "../src/auth.js";
import { createInprocSdk, type InprocSdk } from "../src/runtime/sdk.js";
import { SqliteState } from "../src/runtime/state.js";
import { SqliteVectorStore } from "../src/runtime/vectors.js";
import { enumerateIndexCorpus } from "../src/state/index-corpus.js";
import { VectorIndex } from "../src/state/vector-index.js";
import { KV } from "../src/state/schema.js";
import { registerMaintenanceFunctions, snapshotDatabase } from "../src/functions/maintenance.js";
import { makeMemory } from "./helpers/mocks.js";

const SECRET = "s3cret";
const v = (...xs: number[]) => new Float32Array(xs);

describe("maintenance functions", () => {
  let dir: string;
  let sdk: InprocSdk;
  let base: string;
  let vi: VectorIndex;

  const call = (path: string, body: unknown, token: string | null = SECRET) =>
    fetch(base + path, {
      method: "POST",
      headers: { "content-type": "application/json", ...(token ? { authorization: `Bearer ${token}` } : {}) },
      body: JSON.stringify(body),
    });

  beforeEach(async () => {
    dir = mkdtempSync(join(tmpdir(), "am-maint-"));
    sdk = createInprocSdk({ restPort: 0, sqlitePath: join(dir, "state.sqlite"), authorize: bearerAuthorizer(SECRET) });
    await sdk.listening();
    base = `http://127.0.0.1:${sdk.ports().rest}`;
    registerMaintenanceFunctions(sdk, sdk.store);
    sdk.setReady();

    const vectors = new SqliteVectorStore(sdk.store);
    vi = new VectorIndex();
    vi.attachStore(vectors);
    for (const [id, text, emb] of [
      ["mem_1", "zebras graze at dawn", v(1, 0)],
      ["mem_2", "zebras and lions", v(0.9, 0.1)],
      ["mem_3", "quarterly budget", v(0, 1)],
    ] as Array<[string, string, Float32Array]>) {
      sdk.store.set(KV.memories, id, makeMemory({ id, content: text }));
      vi.add(id, "memory", emb);
    }
  });

  afterEach(async () => {
    await sdk.shutdown();
    rmSync(dir, { recursive: true, force: true });
  });

  it("the backup route writes a verified snapshot that opens with the live counts, atomically renamed", async () => {
    const res = await call("/agentmemory/backup", { dir });
    expect(res.status).toBe(200);
    const r = (await res.json()) as { path: string; kvRows: number; vectorRows: number; integrity: string; bytes: number };
    expect(r).toMatchObject({ path: join(dir, "agentmemory-snapshot.sqlite"), kvRows: 3, vectorRows: 3, integrity: "ok" });
    expect(r.bytes).toBeGreaterThan(0);
    const snap = new DatabaseSync(r.path, { readOnly: true });
    try {
      expect((snap.prepare("SELECT count(*) AS n FROM kv WHERE scope = ?").get(KV.memories) as { n: number }).n).toBe(3);
      expect((snap.prepare("SELECT count(*) AS n FROM vectors").get() as { n: number }).n).toBe(3);
    } finally {
      snap.close();
    }
    // Only the snapshot (and the live store) are left behind: no unique-name temp, no sidecars of it.
    expect(readdirSync(dir).filter((f) => f.startsWith("agentmemory-snapshot.") && f !== "agentmemory-snapshot.sqlite" && !f.endsWith("-wal") && !f.endsWith("-shm"))).toEqual([]);
    // A second run replaces the first in place.
    sdk.store.set(KV.memories, "mem_4", makeMemory({ id: "mem_4", content: "later" }));
    const again = (await (await call("/agentmemory/backup", { dir })).json()) as { kvRows: number };
    expect(again.kvRows).toBe(4);
  });

  it("the backup route fails loudly and leaves nothing behind when the snapshot cannot be written", async () => {
    const bad = join(dir, "missing", "deeper");
    const res = await call("/agentmemory/backup", { dir: bad });
    expect(res.status).toBe(500);
    expect(((await res.json()) as { error: string }).error).toMatch(/./);
    expect(existsSync(bad)).toBe(false);
    expect(() => snapshotDatabase(sdk.store.db, bad)).toThrow();
  });

  it("refuses a dir outside the store's directory, and a non-string dir", async () => {
    const outside = mkdtempSync(join(tmpdir(), "am-maint-outside-"));
    try {
      const res = await call("/agentmemory/backup", { dir: outside });
      expect(res.status).toBe(400);
      expect(readdirSync(outside)).toEqual([]);
      expect((await call("/agentmemory/backup", { dir: join(dir, "..") })).status).toBe(400);
      expect((await call("/agentmemory/backup", { dir: 7 })).status).toBe(400);
    } finally {
      rmSync(outside, { recursive: true, force: true });
    }
  });

  it("writes next to the store when no dir is given", async () => {
    const res = await call("/agentmemory/backup", {});
    expect(res.status).toBe(200);
    expect(existsSync(join(dir, "agentmemory-snapshot.sqlite"))).toBe(true);
  });

  it("rejects malformed or non-object JSON bodies and accepts an empty body on backup", async () => {
    const auth = { authorization: `Bearer ${SECRET}` };
    for (const [headers, body] of [
      [{ ...auth, "content-type": "application/json" }, "{bad"],
      [{ ...auth, "content-type": "text/plain" }, JSON.stringify({ dir })],
      [{ ...auth, "content-type": "application/json" }, "[]"],
      [{ ...auth, "content-type": "application/json" }, "null"],
    ] as Array<[Record<string, string>, string]>) {
      const res = await fetch(base + "/agentmemory/backup", { method: "POST", headers, body });
      expect(res.status).toBe(400);
      expect(((await res.json()) as { error: string }).error).toMatch(/request body must be a JSON object/);
    }
    expect(existsSync(join(dir, "agentmemory-snapshot.sqlite"))).toBe(false);

    const emptyRes = await fetch(base + "/agentmemory/backup", { method: "POST", headers: auth });
    expect(emptyRes.status).toBe(200);
    expect(existsSync(join(dir, "agentmemory-snapshot.sqlite"))).toBe(true);
  });

  it("the backup route is behind the auth middleware", async () => {
    expect((await call("/agentmemory/backup", { dir }, null)).status).toBe(401);
    expect((await call("/agentmemory/backup", { dir }, "wrong")).status).toBe(401);
    expect(existsSync(join(dir, "agentmemory-snapshot.sqlite"))).toBe(false);
  });
});

describe("snapshotDatabase during a corpus walk", () => {
  let dir: string;
  let state: SqliteState;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "am-snap-walk-"));
    state = new SqliteState(join(dir, "state.sqlite"));
  });

  // The store is closed before its directory goes: Windows refuses to delete an
  // open SQLite file (EPERM).
  afterEach(() => {
    state.close();
    rmSync(dir, { recursive: true, force: true });
  });

  it("VACUUM INTO succeeds while enumerateIndexCorpus is suspended mid-page", () => {
    new SqliteVectorStore(state);
    state.transaction(() => {
      for (let i = 0; i < 600; i++) state.set(KV.memories, `mem_${i}`, makeMemory({ id: `mem_${i}` }));
    });

    const walk = enumerateIndexCorpus(state.db);
    expect(walk.next().done).toBe(false);

    const snapshotDir = join(dir, "snapshot");
    mkdirSync(snapshotDir);
    const r = snapshotDatabase(state.db, snapshotDir);
    expect(r.integrity).toBe("ok");
    expect(r.kvRows).toBe(600);
    expect(existsSync(r.path)).toBe(true);

    let rest = 0;
    while (!walk.next().done) rest++;
    expect(rest).toBe(599);
  });
});
