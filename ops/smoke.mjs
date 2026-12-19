#!/usr/bin/env node
// Boots the real daemon against a throwaway SQLite file and drives the write,
// version, delete, search, busy-port and restart paths over HTTP. Exits
// non-zero on the first failed assertion.
//
//   node ops/smoke.mjs            # tsx src/index.ts
//   node ops/smoke.mjs dist       # node --enable-source-maps dist/index.mjs, the unit's command
//
// A fake OpenAI-compatible /v1/embeddings endpoint (deterministic vectors
// from a hash of the input) stands in for the nano-embed server, so the real
// vector write, commit and hydration paths run.
import { execFileSync, spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtempSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";

const DIMS = 8;
function fakeEmbedding(text) {
  const h = createHash("sha256").update(text).digest();
  const v = Array.from({ length: DIMS }, (_, i) => (h[i] - 128) / 128);
  const n = Math.hypot(...v) || 1;
  return v.map((x) => x / n);
}
let embedCalls = 0;
// The model revision the fake server reports, as nano-embed does.
let revision = "smoke-rev-1";
const embedServer = createServer((req, res) => {
  embedCalls++;
  let body = "";
  req.on("data", (d) => (body += d));
  req.on("end", () => {
    const input = JSON.parse(body).input;
    const texts = Array.isArray(input) ? input : [input];
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ revision, data: texts.map((t, index) => ({ index, embedding: fakeEmbedding(t) })) }));
  });
});
await new Promise((r) => embedServer.listen(0, "127.0.0.1", r));
const EMBED_PORT = embedServer.address().port;

const REPO = resolve(import.meta.dirname, "..");
async function availablePort() {
  const probe = createServer();
  await new Promise((resolve, reject) => probe.once("error", reject).listen(0, "127.0.0.1", resolve));
  const port = probe.address().port;
  await new Promise((resolve) => probe.close(resolve));
  return port;
}
const PORT = Number(process.env.SMOKE_PORT) || await availablePort();
const SECRET = "smoke-secret";
const BASE = `http://127.0.0.1:${PORT}/agentmemory`;
const home = mkdtempSync(join(tmpdir(), "am-smoke-"));
const sqlitePath = join(home, ".agentmemory", "agentmemory.sqlite");
const useDist = process.argv[2] === "dist";

const env = { ...process.env };
for (const k of Object.keys(env)) {
  if (/^(AGENTMEMORY_|OPENAI_EMBEDDING_|AGENT_ID$|BM25_WEIGHT$|VECTOR_WEIGHT$|REBUILD_EMBED_BATCH_SIZE$)|_API_KEY$/.test(k)) delete env[k];
}
Object.assign(env, {
  HOME: home,
  USERPROFILE: home,
  AGENTMEMORY_LESSON_VECTORS: "on",
  AGENTMEMORY_SECRET: SECRET,
  AGENTMEMORY_PORT: String(PORT),
  AGENTMEMORY_VERBOSE: "1",
  OPENAI_EMBEDDING_API_KEY: "smoke",
  OPENAI_EMBEDDING_BASE_URL: `http://127.0.0.1:${EMBED_PORT}`,
  OPENAI_EMBEDDING_MODEL: "fake-embed",
  OPENAI_EMBEDDING_DIMENSIONS: String(DIMS),
});

let child = null;
let log = "";
let lastResponse = null;
const fail = (msg) => {
  console.error(`FAIL: ${msg}`);
  if (lastResponse) console.error(`last response: ${lastResponse.status} ${lastResponse.text.slice(0, 500)}`);
  console.error("--- daemon log tail ---");
  console.error(log.split("\n").slice(-40).join("\n"));
  throw new Error(msg);
};

const spawnDaemon = () =>
  spawn(
    process.execPath,
    useDist ? ["--enable-source-maps", "dist/index.mjs"] : ["--import", "tsx", "src/index.ts"],
    { cwd: REPO, env, stdio: ["ignore", "pipe", "pipe"] },
  );

function start() {
  log = "";
  child = spawnDaemon();
  child.stdout.on("data", (d) => (log += d));
  child.stderr.on("data", (d) => (log += d));
}

async function stop() {
  if (!child) return;
  const c = child;
  child = null;
  if (c.exitCode !== null || c.signalCode !== null) return;
  await new Promise((r) => {
    c.once("exit", r);
    c.kill();
  });
}

async function waitFor(fn, what, ms = 60_000) {
  const t0 = Date.now();
  let last;
  while (Date.now() - t0 < ms) {
    if (child && (child.exitCode !== null || child.signalCode !== null)) fail("daemon exited early");
    try {
      const v = await fn();
      if (v) return v;
    } catch (e) {
      last = e;
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  fail(`timed out waiting for ${what}${last ? `: ${last.message}` : ""}`);
}

async function call(method, path, body, auth = true, close = false) {
  const res = await fetch(`${BASE}${path}`, {
    method,
    headers: {
      ...(close ? { connection: "close" } : {}),
      ...(auth ? { authorization: `Bearer ${SECRET}` } : {}),
      ...(body !== undefined ? { "content-type": "application/json" } : {}),
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await res.text();
  let json = null;
  try {
    json = JSON.parse(text);
  } catch {}
  lastResponse = { status: res.status, json, text };
  return lastResponse;
}

// A tools/call through the MCP endpoint, the path the real clients use. The
// tool's JSON answer is parsed out of the first content item.
let rpcId = 100;
async function tool(name, args, close = false) {
  const res = await call("POST", "/mcp", { jsonrpc: "2.0", id: rpcId++, method: "tools/call", params: { name, arguments: args } }, true, close);
  const text = res.json?.result?.content?.[0]?.text;
  let json = null;
  try {
    json = JSON.parse(text);
  } catch {}
  return { status: res.status, isError: res.json?.result?.isError === true, json, text };
}
const expand = async (id) => (await tool("memory_smart_search", { expandIds: id })).json?.results?.[0]?.content;

function expect(cond, msg) {
  if (!cond) fail(msg);
  else console.log(`ok   ${msg}`);
}

// livez answers as soon as the port is bound; readyz only after the DB probe,
// hydration and the BM25 rebuild. Record whether the gate was ever observed
// closed (it is a race against a fast boot, so it is reported, not asserted).
let sawGateClosed = false;
const ready = async () => {
  await waitFor(async () => (await call("GET", "/livez", undefined, false)).status === 200, "livez");
  await waitFor(async () => {
    const r = await call("GET", "/readyz", undefined, false);
    if (r.status === 503) sawGateClosed = true;
    return r.status === 200 && r.json?.status === "ready";
  }, "readyz");
};

async function smoke() {
  // ------------------------------------------------------------------ run 1
  start();
  await ready();
  console.log(`daemon up on :${PORT}, sqlite ${sqlitePath}`);

  console.log(`     readyz gate observed closed before ready: ${sawGateClosed}`);
  let r = await call("GET", "/health", undefined, false);
  expect(r.status === 401, "health without bearer -> 401");
  r = await call("GET", "/health");
  expect(r.status === 200, "health with bearer -> 200");
  expect(r.json?.health?.kvConnectivity?.status === "ok", "health contains a successful SQLite probe");
  await waitFor(async () => (await call("GET", "/health")).json?.index?.lastFill, "boot fill pass in /health");
  expect(
    lastResponse.json.index.bm25.ready === true && lastResponse.json.index.vector.dimensions === DIMS,
    "health reports BM25 ready and the vector provider",
  );
  r = await call("POST", "/mcp", { jsonrpc: "2.0", id: 1, method: "initialize", params: { protocolVersion: "2025-11-25" } });
  expect(r.status === 200 && r.json?.result?.protocolVersion === "2025-11-25", "MCP initialize negotiates a version");
  r = await call("POST", "/mcp", {
    jsonrpc: "2.0",
    id: 2,
    method: "tools/call",
    params: { name: "memory_diagnose", arguments: { categories: "index" } },
  });
  expect(r.status === 200 && r.text.includes("bm25-ok") && r.text.includes("vector-ok"), "MCP tools/call memory_diagnose index checks pass");
  r = await call("POST", "/mcp", { jsonrpc: "2.0", id: 3, method: "tools/list" });
  expect(r.status === 200 && r.json?.result?.tools?.length === 5, "MCP tools/list returns the 5 tools");

  const content = "inproc smoke memory about sqlite wal checkpoints and durable state";
  let saved = await tool("memory_save", { content, type: "fact", concepts: "smoke,sqlite" });
  const memoryId = saved.json?.id;
  expect(saved.status === 200 && saved.json?.success === true && typeof memoryId === "string", "memory_save -> memory id");
  expect(saved.json?.version === 1 && !saved.text.includes(content), "memory_save answers with id and version, not the memory");

  expect((await expand(memoryId)) === content, "memory_smart_search expandIds returns the stored content");

  r = await call("POST", "/mcp", { jsonrpc: "2.0", id: 4, method: "tools/list" }, false);
  expect(r.status === 401, "MCP without bearer -> 401");

  // Read rows through a second connection so the checks are on disk, not on
  // anything the daemon holds in memory.
  const readRow = (scope, key) => {
    const db = new DatabaseSync(sqlitePath, { readOnly: true });
    const row = db.prepare("SELECT value FROM kv WHERE scope = ? AND key = ?").get(scope, key);
    db.close();
    return row ? JSON.parse(row.value) : null;
  };
  const vectorIds = () => {
    const db = new DatabaseSync(sqlitePath, { readOnly: true });
    const out = db.prepare("SELECT id FROM vectors").all().map((v) => v.id);
    db.close();
    return out;
  };

  const lessonText = "Check verdigris buildup before tightening connectors";
  const lesson = (await tool("memory_lesson_save", { content: lessonText })).json?.lesson;
  expect(lesson?.id?.startsWith("lsn_"), "memory_lesson_save returned an id");
  await tool("memory_lesson_save", { content: lessonText });
  expect(readRow("mem:lessons", lesson.id)?.reinforcements === 1, "reinforcement is durable");
  r = await tool("memory_smart_search", { query: "verdigris" });
  expect(r.json?.lessons?.some((l) => l.lessonId === lesson.id), "search finds the lesson");
  await waitFor(() => readRow("mem:lesson-vectors", lesson.id), "lesson vector persisted");

  // GET export carries the saved memory; importing that same file with "skip" writes nothing.
  const contentRows = () => {
    const db = new DatabaseSync(sqlitePath, { readOnly: true });
    const out = db
      .prepare("SELECT scope, count(*) AS n, max(updated_at) AS t FROM kv WHERE scope IN ('mem:memories', 'mem:lessons', 'mem:access') GROUP BY scope ORDER BY scope")
      .all();
    db.close();
    return JSON.stringify(out);
  };
  r = await call("GET", "/export");
  expect(r.status === 200 && r.json?.memories?.some((m) => m.id === memoryId && m.content === content), "GET export carries the saved memory");
  const exported = r.json;
  const rowsBeforeImport = contentRows();
  r = await call("POST", "/import", { exportData: exported, strategy: "skip" });
  expect(r.status === 200 && r.json?.memories === 0 && r.json?.lessons === 0 && r.json?.accessLogs === 0 && r.json?.skipped > 0, "POST import of that file with strategy skip wrote nothing");
  expect(contentRows() === rowsBeforeImport, "the memory, lesson and access rows are as they were after the import");

  // A second save of near-identical text supersedes the first: the old version is
  // demoted and leaves both indexes, the new one is findable at once, under a
  // title derived from its content.
  saved = await tool("memory_save", { content: "smoke supersede source about zebra migration routes across the northern plains every spring", concepts: "smoke" });
  const supersededId = saved.json?.id;
  saved = await tool("memory_save", { content: "smoke supersede source about zebra migration routes across the northern plains every autumn", concepts: "smoke" });
  const supersederId = saved.json?.id;
  expect(saved.json?.success === true && typeof supersederId === "string", "the superseding memory_save returns the new version");
  expect(saved.json.supersedes?.includes(supersededId) && saved.json.version === 2, "the new version records the one it replaced");
  expect(readRow("mem:memories", supersededId)?.isLatest === false, "the supersede demoted the old version on disk");
  expect(readRow("mem:memories", supersederId)?.title.startsWith("smoke supersede source"), "the title is derived from the content");
  r = await tool("memory_smart_search", { query: "zebra migration routes autumn", limit: 10 });
  expect(r.json?.results?.some((x) => x.obsId === supersederId), "search finds the new version");
  expect(!r.json?.results?.some((x) => x.obsId === supersededId), "search no longer returns the replaced version");
  await waitFor(() => vectorIds().includes(supersederId) && !vectorIds().includes(supersededId), "vector rows moved to the new version");
  expect(true, "vector rows moved to the new version");

  // memory_delete: the memory row, its vector rows and its access row go together.
  // A search only notes its hits in memory (written within a minute); an
  // auto-forget pass, a dry run here, writes them out before it reads the log.
  await tool("memory_smart_search", { query: "zebra migration routes autumn", limit: 10 });
  r = await call("POST", "/auto-forget", { dryRun: true });
  expect(r.status === 200 && r.json?.dryRun === true, "auto-forget dry run answers");
  await waitFor(() => readRow("mem:access", supersederId) !== null, "search recorded an access row");
  r = await tool("memory_delete", { ids: supersederId, reason: "smoke" });
  expect(r.status === 200 && r.json?.memories?.deleted === 1, "memory_delete -> deleted 1");
  expect(readRow("mem:memories", supersederId) === null, "memory_delete removed the memory row");
  expect(readRow("mem:access", supersederId) === null, "memory_delete removed the access row");
  expect(!vectorIds().includes(supersederId), "memory_delete removed the vector row");
  expect(
    log.split("\n").some((l) => l.startsWith("[agentmemory] audit delete {") && l.includes(supersederId) && l.includes('"reason":"smoke"')),
    "memory_delete wrote its audit line to the journal",
  );
  r = await call("GET", "/health");
  expect(
    r.json?.functionMetrics?.length > 0 && r.json.functionMetrics.every((m) => /^mcp_tool:memory_/.test(m.functionId)),
    "health counts only tool calls",
  );

  const findsMemoryVia = {
    "memory_smart_search": async () => {
      const res = await tool("memory_smart_search", { query: "sqlite wal checkpoints", limit: 10 });
      return res.status === 200 && res.text.includes(memoryId);
    },
    "/smart-search": async () => {
      const res = await call("POST", "/smart-search", { query: "sqlite wal checkpoints", limit: 10 });
      return res.status === 200 && res.text.includes(memoryId);
    },
  };
  for (const [name, finds] of Object.entries(findsMemoryVia)) expect(await finds(), `${name} finds the memory`);

  const vectorRows = () => {
    const db = new DatabaseSync(sqlitePath, { readOnly: true });
    const out = db.prepare("SELECT id, session_id, dims, length(embedding) AS bytes, input_hash, hash_state FROM vectors ORDER BY seq").all();
    db.close();
    return out;
  };
  {
    const mine = vectorRows().filter((v) => v.id === memoryId);
    expect(mine.length === 1 && mine[0].dims === DIMS && mine[0].bytes === DIMS * 4 && mine[0].hash_state === "verified",
      "memory_save wrote one verified vector row with dims*4 bytes");
  }
  expect(readRow("mem:embedding-meta", "revision")?.revision === "smoke-rev-1", "the first embedding revision was adopted");
  r = await call("POST", "/backup", {});
  const snapshot = join(home, ".agentmemory", "agentmemory-snapshot.sqlite");
  expect(r.status === 200 && r.json?.integrity === "ok", "created a verified backup");
  execFileSync(process.execPath, ["ops/restore-drill.mjs", snapshot], { cwd: REPO, env, stdio: "inherit" });
  const rowsBeforeRestart = vectorRows().length;
  const embedCallsBeforeStop = embedCalls;

  // Its own connection: the daemon destroys the one an oversized body arrives on, and a
  // later POST that fetch sends on that pooled connection fails with ECONNRESET.
  r = await tool("memory_save", { content: "x".repeat(20 * 1024 * 1024) }, true);
  expect(r.status === 413, "20 MiB body -> 413");

  r = await call("GET", "/does-not-exist");
  expect(r.status === 404, "unknown route -> 404");

  // A second daemon on the same port and store must fail its boot with a bind
  // error and leave the first one serving.
  {
    const second = spawnDaemon();
    let secondLog = "";
    second.stdout.on("data", (d) => (secondLog += d));
    second.stderr.on("data", (d) => (secondLog += d));
    const timer = setTimeout(() => second.kill(), 30_000);
    const code = await new Promise((resolve) => second.once("exit", resolve));
    clearTimeout(timer);
    expect(code === 1, `a second daemon on the busy port exits 1 (exit ${code})`);
    expect(/could not bind 127\.0\.0\.1:\d+: .*EADDRINUSE/.test(secondLog), "the second daemon's log names the bind failure");
    expect((await expand(memoryId)) === content, "the first daemon still serves the memory after the failed start");
  }

  // ------------------------------------------------------------------ run 2
  await stop();
  console.log("daemon stopped; restarting on the same sqlite file");
  start();
  await ready();

  expect((await expand(memoryId)) === content, "memory survives a restart");
  expect(log.includes(`Hydrated ${rowsBeforeRestart} vectors from SQLite`), `boot hydrated all ${rowsBeforeRestart} vector rows`);
  await waitFor(() => /BM25 rebuilt from content: \d+ docs/.test(log), "BM25 rebuilt from content at boot");
  expect(/BM25 rebuilt from content: [1-9]\d* docs/.test(log), "BM25 rebuild indexed at least one doc");
  expect(embedCalls === embedCallsBeforeStop, `boot re-embedded nothing (embed calls ${embedCallsBeforeStop} -> ${embedCalls})`);
  expect(vectorRows().length === rowsBeforeRestart, "vector rows untouched by the boot");
  // The boot fill pass runs after the rebuild; with every row current it must
  // find nothing to embed or prune.
  await waitFor(() => /index-fill-missing finished/.test(log), "fill pass ran at boot");
  const fillLine = log.split("\n").find((l) => l.includes("index-fill-missing finished")) ?? "";
  const fill = JSON.parse(fillLine.slice(fillLine.indexOf("{")));
  expect(fill.missing === 0 && fill.pruned === 0 && fill.embedded === 0 && fill.present === rowsBeforeRestart,
    `boot fill pass found everything current (${JSON.stringify(fill)})`);
  expect(embedCalls === embedCallsBeforeStop, `fill pass re-embedded nothing (embed calls ${embedCallsBeforeStop} -> ${embedCalls})`);

  await waitFor(() => findsMemoryVia["/smart-search"](), "smart-search after restart (BM25 rebuilt at boot)");
  expect(true, "smart-search finds the memory after restart");
  expect(await findsMemoryVia["memory_smart_search"](), "memory_smart_search finds the memory after restart");

  await waitFor(() => vectorRows().length >= rowsBeforeRestart, "vector rows present after restart");
  expect(vectorRows().some((v) => v.id === memoryId), "the memory's vector row exists after restart");

  r = await tool("memory_smart_search", { expandIds: lesson.id });
  expect(r.json?.lessons?.[0]?.content === lessonText, "lesson expansion survives restart");
  r = await tool("memory_delete", { ids: lesson.id });
  expect(r.json?.lessons?.[0]?.success && readRow("mem:lessons", lesson.id)?.deleted, "lesson tombstone persisted");
  expect(!readRow("mem:lesson-vectors", lesson.id), "lesson vector removed");

  // A new model revision, seen on the next real embed call (a search query),
  // makes every stored vector stale and the fill pass re-embeds all of them.
  const rowsNow = vectorRows().length;
  const embedCallsBeforeRevision = embedCalls;
  revision = "smoke-rev-2";
  r = await call("POST", "/smart-search", { query: "durable state", limit: 5 });
  await waitFor(() => readRow("mem:embedding-meta", "revision")?.revision === "smoke-rev-2", "the new embedding revision was recorded");
  await waitFor(
    () => vectorRows().length === rowsNow && vectorRows().every((v) => v.hash_state === "verified" && v.input_hash !== ""),
    "every vector re-embedded after the revision change",
  );
  expect(embedCalls > embedCallsBeforeRevision, `the revision change re-embedded (embed calls ${embedCallsBeforeRevision} -> ${embedCalls})`);
}

try {
  await smoke();
} finally {
  await stop();
  embedServer.close();
  rmSync(home, { recursive: true, force: true, maxRetries: 3 });
}
console.log("PASS");
