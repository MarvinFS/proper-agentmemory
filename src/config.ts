import { mkdirSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { homedir } from "node:os";
import type { EmbeddingConfig } from "./types.js";

const DATA_DIR = join(homedir(), ".agentmemory");

// The one accessor for configuration: the process environment, read per call
// so a test can flip a variable and flag getters stay cheap on the search path.
export function getEnvVar(key: string): string | undefined {
  return process.env[key];
}

// A variable the daemon cannot run without once a feature is on. The error
// names it, so a boot that stops on it says what to set.
export function requireEnv(key: string, when: string): string {
  const value = getEnvVar(key)?.trim();
  if (!value) throw new Error(`${key} is required ${when}`);
  return value;
}

export function getRestPort(): number {
  return parseInt(getEnvVar("AGENTMEMORY_PORT") || "3111", 10) || 3111;
}

export function getSqlitePath(): string {
  const path = getEnvVar("AGENTMEMORY_SQLITE_PATH");
  if (!path) {
    mkdirSync(DATA_DIR, { recursive: true, mode: 0o700 });
    return join(DATA_DIR, "agentmemory.sqlite");
  }
  if (!statSync(dirname(path), { throwIfNoEntry: false })?.isDirectory()) {
    throw new Error(`AGENTMEMORY_SQLITE_PATH needs an existing parent directory: ${dirname(path)}`);
  }
  return path;
}

export function isDropStaleIndexEnabled(): boolean {
  return getEnvVar("AGENTMEMORY_DROP_STALE_INDEX") === "true";
}

export function loadEmbeddingConfig(): EmbeddingConfig {
  let bm25Weight = parseFloat(getEnvVar("BM25_WEIGHT") || "0.4");
  let vectorWeight = parseFloat(getEnvVar("VECTOR_WEIGHT") || "0.6");
  bm25Weight =
    isNaN(bm25Weight) || bm25Weight < 0 ? 0.4 : Math.min(bm25Weight, 1);
  vectorWeight =
    isNaN(vectorWeight) || vectorWeight < 0 ? 0.6 : Math.min(vectorWeight, 1);
  return {
    bm25Weight,
    vectorWeight,
  };
}

// Trims and caps an agent id to 128 chars; used identically on writes and reads
// so a long id is never stored under one key and queried under another.
export function normalizeAgentId(raw: unknown): string | undefined {
  if (typeof raw !== "string") return undefined;
  const trimmed = raw.trim().slice(0, 128);
  return trimmed.length > 0 ? trimmed : undefined;
}

function getAgentScopeMode(): "shared" | "isolated" {
  const raw = getEnvVar("AGENTMEMORY_AGENT_SCOPE")?.trim();
  if (!raw || raw === "shared") return "shared";
  if (raw === "isolated") return "isolated";
  throw new Error(
    `Invalid AGENTMEMORY_AGENT_SCOPE=${JSON.stringify(raw)} (expected "shared" or "isolated")`,
  );
}

type FusionMode = "cc" | "rrf";

export function getFusionMode(): FusionMode {
  const raw = getEnvVar("AGENTMEMORY_FUSION_MODE")?.trim();
  if (!raw || raw === "cc") return "cc";
  if (raw === "rrf") return "rrf";
  throw new Error(
    `Invalid AGENTMEMORY_FUSION_MODE=${JSON.stringify(raw)} (expected "cc" or "rrf")`,
  );
}

// Fail fast at boot on a typo in AGENTMEMORY_AGENT_SCOPE, AGENT_ID="*", or AGENTMEMORY_FUSION_MODE.
export function validateAgentScopeConfig(): void {
  getAgentScopeMode();
  getAgentId();
  getFusionMode();
}

// optional AGENT_ID env for cooperative multi-agent memory scoping.
// Returns null when unset so memory stays unscoped.
// Trimmed + length-capped to keep KV writes well-formed.
//
// Filtering is gated by AGENTMEMORY_AGENT_SCOPE:
//   "shared"   (default) - tag with AGENT_ID, do not filter recall paths
//   "isolated"           - tag AND filter recall, save-candidate and delete paths
export function loadAgentScope(): {
  agentId: string;
  mode: "shared" | "isolated";
} | null {
  const mode = getAgentScopeMode();
  const agentId = normalizeAgentId(getEnvVar("AGENT_ID"));
  if (!agentId) return null;
  if (agentId === "*") {
    throw new Error('AGENT_ID cannot be "*" ("*" is reserved as the wildcard filter)');
  }
  return { agentId, mode };
}

export function getAgentId(): string | undefined {
  return loadAgentScope()?.agentId;
}

export function isAgentScopeIsolated(): boolean {
  return getAgentScopeMode() === "isolated";
}

// The agent filter for recall, save-candidate and delete paths. "*" opts out on
// reads/deletes and is refused when `allowWildcard` is false (saves). An
// explicit id pins; isolated mode falls back to AGENT_ID and fails closed when
// no id is available from any source.
export function resolveAgentFilter(
  explicit: unknown,
  caller: string,
  opts?: { allowWildcard?: boolean },
): string | undefined {
  const allowWildcard = opts?.allowWildcard !== false;
  const isolated = isAgentScopeIsolated();
  const explicitAgentId = normalizeAgentId(explicit);
  if (explicitAgentId === "*") {
    if (!allowWildcard) {
      throw new Error(
        `${caller}: agentId "*" is not allowed on save ("*" is reserved as the wildcard filter)`,
      );
    }
    return undefined;
  }
  const envAgentId = isolated ? getAgentId() : undefined;
  if (isolated && !explicitAgentId && !envAgentId) {
    const hint = allowWildcard
      ? 'Pass an explicit agentId, set AGENT_ID, or pass agentId: "*" to opt out.'
      : "Refusing to save an untagged row in isolated mode. Pass an explicit agentId or set AGENT_ID.";
    throw new Error(
      `${caller}: AGENTMEMORY_AGENT_SCOPE=isolated is set but no agent id is ` +
        `available (env AGENT_ID unset and no explicit agentId in the call). ${hint}`,
    );
  }
  return explicitAgentId ?? envAgentId;
}
