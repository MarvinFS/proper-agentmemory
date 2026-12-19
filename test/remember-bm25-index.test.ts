import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { it, expect } from "vitest";
import { registerRememberFunction } from "../src/functions/remember.js";
import { getSearchIndex, rebuildBm25FromContent } from "../src/functions/search.js";
import { mockSdk } from "./helpers/mocks.js";
import { vectorStores } from "./helpers/stores.js";

it("finds a saved memory by content and concept before and after reopening SQLite", async () => {
  const dir = mkdtempSync(join(tmpdir(), "am-remember-"));
  const file = join(dir, "memory.sqlite");
  let env = vectorStores(file);
  const index = getSearchIndex();
  index.clear();
  try {
    const sdk = mockSdk();
    registerRememberFunction(sdk as never, env.kv);
    const { id } = await sdk.trigger("mem::remember", {
      content: "Confirmed BM25 indexing works for memories saved via memory_save", concepts: ["jose"],
    }) as { id: string };
    const check = () => {
      expect(index.has(id)).toBe(true);
      for (const query of ["BM25 indexing", "jose"]) expect(index.search(query, 5)).toMatchObject([{ obsId: id }]);
    };
    check();
    env.close();
    index.clear();
    env = vectorStores(file);
    await rebuildBm25FromContent(env.state.db);
    check();
  } finally {
    env.close();
    index.clear();
    rmSync(dir, { recursive: true, force: true });
  }
});
