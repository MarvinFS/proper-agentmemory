#!/usr/bin/env node
// Restore drill: prove a backup snapshot is usable without the
// daemon. Opens it read-only with node:sqlite, runs integrity_check, counts
// rows per scope and vectors, and checks every vector has one dimension.
//
//   node ops/restore-drill.mjs <agentmemory-snapshot.sqlite>
import { DatabaseSync } from "node:sqlite";

const snapshot = process.argv.slice(2).find((a) => !a.startsWith("--"));
if (!snapshot) {
  console.error("usage: restore-drill <snapshot.sqlite>");
  process.exitCode = 2;
} else {
  const problems = [];
  const db = new DatabaseSync(snapshot, { readOnly: true });
  try {
    const integrity = db.prepare("PRAGMA integrity_check").all().map((r) => r.integrity_check).join("; ");
    if (integrity !== "ok") problems.push(`integrity_check: ${integrity}`);
    const scopes = db.prepare("SELECT scope, count(*) AS n FROM kv GROUP BY scope ORDER BY scope").all();
    const total = scopes.reduce((s, r) => s + r.n, 0);
    console.log(`integrity_check ${integrity}; ${total} kv rows in ${scopes.length} scopes`);
    for (const r of scopes) console.log(`  ${r.scope}  ${r.n}`);
    const vec = db.prepare("SELECT count(*) AS n, min(dims) AS lo, max(dims) AS hi FROM vectors").get();
    console.log(`  vectors  ${vec.n} rows, dims ${vec.lo}..${vec.hi}`);
    if (vec.lo !== vec.hi) problems.push(`mixed vector dims ${vec.lo}..${vec.hi}`);
    const memories = scopes.find((r) => r.scope === "mem:memories")?.n ?? 0;
    if (memories === 0) problems.push("no memories in the snapshot");
  } finally {
    db.close();
  }
  if (problems.length > 0) {
    console.error("RESTORE DRILL FAILED:\n  " + problems.join("\n  "));
    process.exitCode = 1;
  } else {
    console.log("RESTORE DRILL OK");
  }
}
