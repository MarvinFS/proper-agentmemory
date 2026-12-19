import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { initAccessTracker, stopAccessTracker } from "../src/functions/access-tracker.js";
import { registerDiagnosticsFunction } from "../src/functions/diagnostics.js";
import { registerExportImportFunction } from "../src/functions/export-import.js";
import { registerLessonsFunctions, resetLessonIndex } from "../src/functions/lessons.js";
import { registerRememberFunction } from "../src/functions/remember.js";
import { registerGovernanceFunction } from "../src/functions/governance.js";
import { getSearchIndex, rebuildBm25FromContent } from "../src/functions/search.js";
import { hybridSearchFn, registerSmartSearchFunction } from "../src/functions/smart-search.js";
import { MetricsStore } from "../src/health/metrics-store.js";
import { snapshotDatabase } from "../src/functions/maintenance.js";
import { createCallTool } from "../src/mcp/server.js";
import { HybridSearch } from "../src/state/hybrid-search.js";
import { KV } from "../src/state/schema.js";
import { VERSION } from "../src/version.js";
import { makeMemory, mockSdk } from "./helpers/mocks.js";
import { vectorStores } from "./helpers/stores.js";

let dir: string;
let env: ReturnType<typeof vectorStores>;
let sdk: ReturnType<typeof mockSdk>;
let metrics: MetricsStore;

async function open(path: string) {
  env = vectorStores(path);
  const { kv, state, index } = env;
  initAccessTracker(state);
  resetLessonIndex();
  await rebuildBm25FromContent(state.db);
  sdk = mockSdk();
  metrics = new MetricsStore(kv);
  for (const register of [registerRememberFunction, registerLessonsFunctions, registerDiagnosticsFunction, registerGovernanceFunction]) {
    register(sdk as never, kv);
  }
  registerExportImportFunction(sdk as never, state);
  const provider = { name: "test", dimensions: 2, embed: async () => new Float32Array([1, 0]), embedBatch: async () => [] };
  const hybrid = new HybridSearch(getSearchIndex(), index, provider, kv);
  registerSmartSearchFunction(sdk as never, kv, hybridSearchFn(hybrid));
  const call = createCallTool(sdk as never, metrics);
  return async (name: string, args: Record<string, unknown>) => JSON.parse((await call(name, args)).content[0].text);
}

function close() {
  stopAccessTracker();
  env.close();
}

beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "am-storage-"));
});
afterEach(() => {
  close();
  vi.unstubAllEnvs();
  rmSync(dir, { recursive: true, force: true });
});

it("restores healed links, access times, tool counters and reinforced lessons from a checked snapshot", async () => {
  const call = await open(join(dir, "live.sqlite"));
  const m = await call("memory_save", { project: "field", content: "curlew population survey" });
  const lesson = { content: "record curlew locations", project: "field" };
  const { lesson: { id } } = await call("memory_lesson_save", lesson);
  await call("memory_lesson_save", lesson);
  const stored = env.state.get(KV.memories, m.id) as object;
  env.state.set(KV.memories, m.id, { ...stored, supersedes: ["missing"] });
  expect(await call("memory_diagnose", {})).toMatchObject({ summary: { fixable: 1 } });
  expect(await sdk.trigger("mem::heal", {})).toMatchObject({ fixed: 1 });
  await call("memory_smart_search", { expandIds: [id, m.id] });
  await sdk.trigger("mem::export", {});
  await metrics.flush();
  const copy = snapshotDatabase(env.state.db, dir);
  close();
  const restored = await open(copy.path);
  expect(await metrics.getAll()).toContainEqual({ functionId: "mcp_tool:memory_lesson_save", totalCalls: 2 });
  for (const key of [id, m.id]) expect(env.state.get(KV.accessLog, key)).toMatchObject({ memoryId: key });
  expect(env.state.get(KV.memories, m.id)).toMatchObject({ project: "field", supersedes: [] });
  expect(await restored("memory_smart_search", { query: "curlew" })).toMatchObject({
    results: [{ obsId: m.id }], lessons: [{ lessonId: id }],
  });
  expect(env.state.get(KV.lessons, id)).toMatchObject({ reinforcements: 1 });
  await restored("memory_delete", { ids: [id] });
  close();
  const reopened = await open(copy.path);
  expect(env.state.get(KV.lessons, id)).toMatchObject({ deleted: true });
  expect(await reopened("memory_lesson_save", lesson)).toMatchObject({ action: "created", lesson: { id, reinforcements: 0 } });
});

it("tracks vector-only accesses for the current owner and ignores zero evidence", async () => {
  vi.stubEnv("AGENTMEMORY_AGENT_SCOPE", "isolated");
  const call = await open(join(dir, "owner.sqlite"));
  const m = makeMemory({ id: "mem_only", agentId: "first" });
  env.state.set(KV.memories, m.id, m);
  env.index.add(m.id, "memory", new Float32Array([0, 1]));
  const search = (agentId: string) => call("memory_smart_search", { query: "unrelated", agentId });
  expect(await search("first")).toMatchObject({ results: [] });
  await sdk.trigger("mem::export", {});
  expect(env.state.has(KV.accessLog, m.id)).toBe(false);
  env.index.add(m.id, "memory", new Float32Array([1, 0]));
  expect(await search("first")).toMatchObject({ results: [{ obsId: m.id }] });
  await sdk.trigger("mem::export", {});
  expect(env.state.has(KV.accessLog, m.id)).toBe(true);
  const exportData = { version: VERSION, memories: [{ ...m, agentId: "second" }] };
  expect(await sdk.trigger("mem::import", { exportData })).toMatchObject({ success: true });
  expect(await search("first")).toMatchObject({ results: [] });
  expect(await search("second")).toMatchObject({ results: [{ obsId: m.id }] });
  const saved = await call("memory_save", { agentId: "second", content: "index ownership" });
  expect(env.state.get(KV.memories, saved.id)).toMatchObject({ agentId: "second" });
});
