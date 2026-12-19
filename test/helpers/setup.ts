import { vi } from "vitest";

// Only explicit test settings may choose a store, an endpoint or a retrieval mode.
for (const name of Object.keys(process.env)) {
  if (/^(AGENTMEMORY_|OPENAI_EMBEDDING_|AGENT_ID$|BM25_WEIGHT$|VECTOR_WEIGHT$|REBUILD_EMBED_BATCH_SIZE$)/.test(name)) {
    delete process.env[name];
  }
}

// Every test file gets a silent logger whose methods can be asserted on. A test
// that reads what the real logger writes calls vi.unmock("../src/logger.js").
vi.mock("../../src/logger.js", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../../src/logger.js")>()),
  logger: { info: vi.fn(), warn: vi.fn(), error: vi.fn(), audit: vi.fn() },
}));
