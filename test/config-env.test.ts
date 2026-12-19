import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { mkdtempSync, writeFileSync, mkdirSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const ORIGINAL_HOME = process.env["HOME"];
const ORIGINAL_USERPROFILE = process.env["USERPROFILE"];
const TOUCHED = [
  "AGENTMEMORY_PORT",
  "AGENTMEMORY_SQLITE_PATH",
  "AGENTMEMORY_DROP_STALE_INDEX",
  "AGENTMEMORY_FUSION_MODE",
  "ENV_PROBE",
];

let sandboxHome: string;

async function freshConfig() {
  vi.resetModules();
  return await import("../src/config.js");
}

describe("configuration comes from the process environment only", () => {
  beforeEach(() => {
    sandboxHome = mkdtempSync(join(tmpdir(), "agentmemory-env-"));
    process.env["HOME"] = sandboxHome;
    process.env["USERPROFILE"] = sandboxHome;
    for (const k of TOUCHED) delete process.env[k];
  });

  afterEach(() => {
    if (ORIGINAL_HOME === undefined) delete process.env["HOME"];
    else process.env["HOME"] = ORIGINAL_HOME;
    if (ORIGINAL_USERPROFILE === undefined) delete process.env["USERPROFILE"];
    else process.env["USERPROFILE"] = ORIGINAL_USERPROFILE;
    for (const k of TOUCHED) delete process.env[k];
    rmSync(sandboxHome, { recursive: true, force: true });
  });

  it("getEnvVar returns the live process.env value, read per call", async () => {
    const cfg = await freshConfig();
    expect(cfg.getEnvVar("ENV_PROBE")).toBeUndefined();
    process.env["ENV_PROBE"] = "first";
    expect(cfg.getEnvVar("ENV_PROBE")).toBe("first");
    process.env["ENV_PROBE"] = "second";
    expect(cfg.getEnvVar("ENV_PROBE")).toBe("second");
  });

  it("does not read a .env file under the data directory", async () => {
    const dir = join(sandboxHome, ".agentmemory");
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, ".env"), "ENV_PROBE=from-file\nAGENTMEMORY_DROP_STALE_INDEX=true\n");
    const cfg = await freshConfig();
    expect(cfg.getEnvVar("ENV_PROBE")).toBeUndefined();
    expect(cfg.isDropStaleIndexEnabled()).toBe(false);
    expect(process.env["ENV_PROBE"]).toBeUndefined();
  });

  it("getRestPort reads AGENTMEMORY_PORT and defaults to 3111", async () => {
    const cfg = await freshConfig();
    expect(cfg.getRestPort()).toBe(3111);
    process.env["AGENTMEMORY_PORT"] = "4222";
    expect(cfg.getRestPort()).toBe(4222);
    process.env["AGENTMEMORY_PORT"] = "not-a-port";
    expect(cfg.getRestPort()).toBe(3111);
  });

  it("getSqlitePath defaults under the home directory and AGENTMEMORY_SQLITE_PATH overrides it", async () => {
    const cfg = await freshConfig();
    expect(cfg.getSqlitePath()).toBe(join(sandboxHome, ".agentmemory", "agentmemory.sqlite"));
    process.env["AGENTMEMORY_SQLITE_PATH"] = join(sandboxHome, "elsewhere.sqlite");
    expect(cfg.getSqlitePath()).toBe(join(sandboxHome, "elsewhere.sqlite"));
    process.env["AGENTMEMORY_SQLITE_PATH"] = join(sandboxHome, "missing", "store.sqlite");
    expect(() => cfg.getSqlitePath()).toThrow(/existing parent directory/);
  });

  it("getFusionMode defaults to cc, accepts rrf, and rejects unknown values at boot validation", async () => {
    const cfg = await freshConfig();
    expect(cfg.getFusionMode()).toBe("cc");
    process.env["AGENTMEMORY_FUSION_MODE"] = " rrf ";
    expect(cfg.getFusionMode()).toBe("rrf");
    process.env["AGENTMEMORY_FUSION_MODE"] = "cc";
    expect(cfg.getFusionMode()).toBe("cc");
    process.env["AGENTMEMORY_FUSION_MODE"] = "invalid";
    expect(() => cfg.getFusionMode()).toThrow(/AGENTMEMORY_FUSION_MODE/);
    expect(() => cfg.validateAgentScopeConfig()).toThrow(/AGENTMEMORY_FUSION_MODE/);
  });
});

it("uses configured weights and clamps the extremes", async () => {
  const { loadEmbeddingConfig } = await import("../src/config.js");
  try {
    expect(loadEmbeddingConfig()).toEqual({ bm25Weight: 0.4, vectorWeight: 0.6 });
    process.env.VECTOR_WEIGHT = "0.73";
    process.env.BM25_WEIGHT = "1.5";
    expect(loadEmbeddingConfig()).toEqual({ bm25Weight: 1, vectorWeight: 0.73 });
  } finally {
    delete process.env.BM25_WEIGHT;
    delete process.env.VECTOR_WEIGHT;
  }
});
