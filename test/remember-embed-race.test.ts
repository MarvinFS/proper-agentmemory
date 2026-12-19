import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { createInprocSdk, type InprocSdk } from "../src/runtime/sdk.js";
import { allowAll } from "./helpers/mocks.js";
import { SqliteVectorStore } from "../src/runtime/vectors.js";
import { StateKV } from "../src/state/kv.js";
import { KV } from "../src/state/schema.js";
import { VectorIndex } from "../src/state/vector-index.js";
import { registerExportImportFunction } from "../src/functions/export-import.js";
import { VERSION } from "../src/version.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import { registerGovernanceFunction } from "../src/functions/governance.js";
import { getSearchIndex, setEmbeddingProvider, setVectorStore, setVectorIndex } from "../src/functions/search.js";
import type { EmbeddingProvider, Memory } from "../src/types.js";

// The embed after a save runs once the save lock is released. A supersede or
// delete that lands while it is in flight must win: the late completion is
// dropped and no vector is left for a row that is no longer current.
describe("a save's embed completing after the row changed", () => {
  let dir: string;
  let sdk: InprocSdk;
  let kv: StateKV;
  let vectors: VectorIndex;
  let pending: Array<{ texts: string[]; resolve: (v: Float32Array[]) => void }>;

  const vectorIds = () =>
    (sdk.store.db.prepare("SELECT id FROM vectors ORDER BY id").all() as Array<{ id: string }>).map((r) => r.id);
  const memories = () => kv.list<Memory>(KV.memories);
  const completeEmbed = (i: number) => pending[i].resolve(pending[i].texts.map(() => new Float32Array([1, 0])));

  beforeEach(async () => {
    dir = mkdtempSync(join(tmpdir(), "am-embed-race-"));
    sdk = createInprocSdk({ restPort: 0, sqlitePath: join(dir, "s.sqlite"), authorize: allowAll });
    await sdk.listening();
    kv = new StateKV(sdk.store);
    const store = new SqliteVectorStore(sdk.store);
    vectors = new VectorIndex();
    vectors.attachStore(store);
    setVectorStore(store);
    setVectorIndex(vectors);
    pending = [];
    const provider: EmbeddingProvider = {
      name: "hand",
      dimensions: 2,
      embed: async () => new Float32Array([1, 0]),
      embedBatch: (texts) => new Promise((resolve) => pending.push({ texts, resolve })),
    };
    setEmbeddingProvider(provider);
    getSearchIndex().clear();
    registerRememberFunction(sdk, kv);
    registerGovernanceFunction(sdk, kv);
  });

  afterEach(async () => {
    setEmbeddingProvider(null);
    setVectorIndex(null);
    setVectorStore(null);
    getSearchIndex().clear();
    await sdk.shutdown();
    rmSync(dir, { recursive: true, force: true });
  });

  it("rejects a pending embedding after merging different text under its id", async () => {
    registerExportImportFunction(sdk, sdk.store);
    const saving = sdk.trigger({ function_id: "mem::remember", payload: { content: "estuary habitat" } });
    await vi.waitFor(() => expect(pending).toHaveLength(1));
    const [stored] = await memories();
    const merged = { ...stored, title: "woodland", content: "bluebells" };
    expect(await sdk.trigger({ function_id: "mem::import", payload: {
      exportData: { version: VERSION, memories: [merged] },
    } })).toMatchObject({ success: true });
    completeEmbed(0);
    await saving;
    expect(vectorIds()).toEqual([]);
    expect(vectors.size).toBe(0);
    expect(getSearchIndex().search("bluebells", 1)).toMatchObject([{ obsId: stored.id }]);
  });

  it("drops the embed of a memory superseded before the embed returned", async () => {
    const saving = sdk.trigger({ function_id: "mem::remember", payload: { content: "heron colony moved upstream" } });
    await vi.waitFor(() => expect(pending).toHaveLength(1));

    const superseding = sdk.trigger({
      function_id: "mem::remember",
      payload: { content: "heron colony moved upstream again" },
    }) as Promise<{ success: boolean; id: string }>;
    await vi.waitFor(() => expect(pending).toHaveLength(2));

    completeEmbed(0);
    expect(await saving).toMatchObject({ success: true });
    completeEmbed(1);
    const superseder = await superseding;

    expect(superseder.success).toBe(true);
    expect(vectorIds()).toEqual([superseder.id]);
    expect(vectors.size).toBe(1);
  });

  it("writes the superseding row and demotes the old one before its embed returns", async () => {
    const saving = sdk.trigger({ function_id: "mem::remember", payload: { content: "estuary pelican survey" } });
    await vi.waitFor(() => expect(pending).toHaveLength(1));
    completeEmbed(0);
    await saving;
    const [saved] = await memories();

    const superseding = sdk.trigger({
      function_id: "mem::remember",
      payload: { content: "estuary pelican survey again" },
    }) as Promise<{ success: boolean }>;
    await vi.waitFor(() => expect(pending).toHaveLength(2));
    const rows = await memories();
    expect(rows).toHaveLength(2);
    expect(rows.find((m) => m.id === saved.id)!.isLatest).toBe(false);
    expect(rows.find((m) => m.id !== saved.id)!.supersedes).toEqual([saved.id]);

    completeEmbed(1);
    expect((await superseding).success).toBe(true);
  });

  it("drops the embed of a memory deleted before the embed returned", async () => {
    const saving = sdk.trigger({ function_id: "mem::remember", payload: { content: "router firmware rollback steps" } });
    await vi.waitFor(() => expect(pending).toHaveLength(1));
    const [saved] = await memories();

    await sdk.trigger({ function_id: "mem::governance-delete", payload: { memoryIds: [saved.id] } });
    completeEmbed(0);

    expect(await saving).toMatchObject({ success: true });
    expect(vectorIds()).toEqual([]);
    expect(vectors.size).toBe(0);
  });
});
