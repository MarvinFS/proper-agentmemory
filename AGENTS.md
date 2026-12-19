# Proper AgentMemory (PAM) - Agent Instructions

## Architecture

Proper AgentMemory (PAM) is a persistent memory daemon for AI coding agents: memories and lessons, hybrid BM25 + vector
search, served over MCP, with a small REST surface for operations. It is an independent single-process project
originally derived from `rohitg00/agentmemory` `v0.9.29`, with its runtime, storage, transport, and retrieval layers
reworked. MCP `serverInfo.name` is `"pam"`; HTTP paths (`/agentmemory/mcp`, `/agentmemory/*`), tool names (`memory_*`),
and `AGENTMEMORY_*` environment variables keep their original names for wire compatibility.

- **Runtime**: one node process. `src/runtime/sdk.ts` is an in-process `ISdk`: functions live in a Map
  (`registerFunction` / `sdk.trigger()`, the seam between the MCP and REST front doors and the `mem::*` functions),
  HTTP routes are served by `node:http` (`sdk.route()`), and the `authorize` function given to `createInprocSdk`
  runs for every route that is not `open`, before the body is read.
- **State**: one SQLite file via `node:sqlite` (`src/runtime/state.ts`, table `kv`), vectors in the same file
  (`src/runtime/vectors.ts`, table `vectors`). `StateKV` (`src/state/kv.ts`) wraps the `SqliteState` store directly.
- **Indexes**: BM25 rebuilt from the memory rows at boot; vectors hydrated from their rows; an hourly fill pass
  embeds missing or stale rows (`src/functions/index-fill.ts`).
- **Where things live**: this repo is the single home of the daemon (`src/`), its ops tooling (`ops/`), the CPU
  embedding service (`nano-embed/`), and the user and deployment documentation ([README.md](README.md)).
- **Entry point**: `src/index.ts` -> `dist/index.mjs`, the only one. There is no CLI. Configuration is the process
  environment only (`getEnvVar` in `src/config.ts`); `.env.example` is the reference list of the variables.
- **Build**: TypeScript -> ESM via tsdown, output to `dist/`
- **Test**: vitest (`npm test` typechecks first, then runs every test)

## Consistency Rules

**When adding or removing MCP tools, you MUST update ALL of the following:**
1. `src/mcp/tools-registry.ts` - the name in `ToolName` and the definition in `TOOLS`
2. `src/mcp/server.ts` - handler case in the `createCallTool` switch (the one place a call is validated and counted)
3. `src/http/api.ts` - the REST endpoint the tool maps to, if any
4. `test/consistency.test.ts` and `test/mcp-http.test.ts` - tool counts and names
5. `README.md` - tool count (search for "MCP tools") and the tool table

**When adding REST endpoints, you MUST update:**
1. `src/http/api.ts` - register it with `route(...)` in `registerRestRoutes` (the count is derived from it)
2. `README.md` - endpoint count (search for "endpoints on port") and the endpoint list
3. `AGENTS.md` - the "REST endpoints" count below

**When bumping version, you MUST update ALL of the following:**
1. `package.json` - version field
2. `src/version.ts` - VERSION constant

**When adding new KV scopes:**
1. `src/state/schema.ts` - add to the KV object
2. `src/types.ts` - add the corresponding interface

**When adding new audit operations:**
1. `src/functions/audit.ts` - add to the `operation` type of `recordAudit`

## Code Patterns

### Function Registration
```typescript
sdk.registerFunction(
  "mem::your-function",
  async (data: { ... }) => {
    // validate inputs
    // do work via kv.get/kv.set/kv.list
    // record audit via recordAudit()
    return { success: true, ... };
  },
);
```

### REST Endpoint Registration
```typescript
// in registerRestRoutes (src/http/api.ts); the server authorizes every route that is not `open`
route("POST", "your-path", async (req) => {
  const b = body(req);
  // validate + whitelist fields (never pass raw body to sdk.trigger)
  if (typeof b.id !== "string") return bad("id is required");
  return ok(await call("mem::your-function", { id: b.id }));
});
```

### MCP Tool Handler
```typescript
case "memory_your_tool": {
  // validate args with the shared parsers in src/http/params.ts (csvList, optionalPositiveInt, ...)
  return json(await call("mem::your-function", { ... }));
}
```

## Coding Standards

- TypeScript, ESM only (`"type": "module"`)
- No code comments explaining WHAT - use clear naming instead
- Use `fingerprintId()` for content-addressable dedup, `generateId()` for unique IDs
- Parallel operations where possible (`Promise.all` for independent kv writes/reads)
- Input validation at system boundaries (MCP handlers, REST endpoints)
- REST endpoints must whitelist fields - never pass raw request body to `sdk.trigger()`
- Use `recordAudit()` for deletions and imports: it writes one `audit <operation>` journal line and nothing to the store
- Timestamps: capture once with `new Date().toISOString()` and reuse

## Testing

- All tests must pass before PR: `npm test`
- Shared helpers live in `test/helpers/mocks.ts`: `mockKV()` (an in-memory `get/set/setMany/delete/list` store), `mockSdk(fallback?)` (`registerFunction`, a `route` that records the HTTP routes in `routes` keyed "METHOD /path", and a `trigger` that runs the registered function; `fallback` answers a trigger to a function nobody registered, which otherwise throws), `makeMemory(overrides)`, `settle()` and `allowAll` (the `authorize` of a test server open to every request, which `createInprocSdk` requires). Import them; do not define a local copy. A test that needs a different default passes it as an override
- `test/helpers/setup.ts` mocks the logger for every test; a test that reads the real logger's stderr calls `vi.unmock("../src/logger.js")`
- Test files go in `test/` with `.test.ts` extension
- Use `testKV()` from `test/helpers/stores.ts` for writers, as in `test/governance.test.ts`. It wires SQLite and vector storage and closes them after the test. Use `vectorStores(path)` when testing persistence across restarts. Reserve `mockKV()` for isolated reads and unit tests.
- Name a test file after the behaviour or module it tests, never after a change or a review round
- `npm test` checks `.env.example` against `src/` (`scripts/check-env-example.mjs`), typechecks `src/` strictly (`tsconfig.json`) and `src/` + `test/` (`tsconfig.test.json`), then runs vitest; the pre-push hook runs it before the build and smoke test

## Current Stats

- 5 MCP tools, served at `POST /agentmemory/mcp` (`src/mcp/http.ts`); `src/mcp/server.ts` holds `createCallTool`
- 8 REST endpoints (plus `readyz` and the MCP endpoint)
- no client plugin, stdio shim or client hooks: a client config is the endpoint URL plus the bearer
