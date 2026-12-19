// The backup route (POST /agentmemory/backup): a `VACUUM INTO` snapshot of the
// live SQLite file written under a unique name, opened read-only and checked
// (integrity_check, row counts against the live DB), then renamed over
// `agentmemory-snapshot.sqlite`. Any failure leaves no partial file and
// answers 500, so the backup job that calls it fails loudly instead of
// tarring yesterday's copy.
// The route runs behind the daemon's bearer auth; a `dir` in the body must
// resolve inside the store's own directory.
import { existsSync, renameSync, statSync, unlinkSync } from "node:fs";
import { dirname, join, resolve, sep } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { ApiRequest, ISdk } from "../runtime/sdk.js";

import type { SqliteState } from "../runtime/state.js";
import { jsonBody, registerRoute } from "../http/api.js";
import { logger } from "../logger.js";

type SnapshotResult = {
  path: string;
  bytes: number;
  ms: number;
  kvRows: number;
  vectorRows: number;
  integrity: string;
};

const SNAPSHOT_NAME = "agentmemory-snapshot.sqlite";

const count = (db: DatabaseSync, table: string): number =>
  (db.prepare(`SELECT count(*) AS n FROM ${table}`).get() as { n: number }).n;

export function snapshotDatabase(db: DatabaseSync, dir: string): SnapshotResult {
  const t0 = performance.now();
  const final = join(dir, SNAPSHOT_NAME);
  // VACUUM INTO refuses an existing non-empty file, hence the unique name.
  const tmp = join(dir, `agentmemory-snapshot.${Date.now()}.${process.pid}.sqlite`);
  const sidecars = [`${tmp}-wal`, `${tmp}-shm`];
  try {
    db.prepare("VACUUM INTO ?").run(tmp);
    // Nothing else runs on this thread between the VACUUM and these counts,
    // so the snapshot must hold exactly what the live DB holds.
    const liveKv = count(db, "kv");
    const liveVectors = count(db, "vectors");
    const ro = new DatabaseSync(tmp, { readOnly: true });
    let integrity: string;
    let kvRows: number;
    let vectorRows: number;
    try {
      const rows = ro.prepare("PRAGMA integrity_check").all() as Array<{ integrity_check: string }>;
      integrity = rows.map((r) => r.integrity_check).join("; ");
      kvRows = count(ro, "kv");
      vectorRows = count(ro, "vectors");
    } finally {
      ro.close();
    }
    for (const f of sidecars) if (existsSync(f)) unlinkSync(f);
    if (integrity !== "ok") throw new Error(`snapshot integrity_check: ${integrity}`);
    if (kvRows !== liveKv || vectorRows !== liveVectors) {
      throw new Error(`snapshot holds ${kvRows} kv / ${vectorRows} vector rows, live DB ${liveKv} / ${liveVectors}`);
    }
    renameSync(tmp, final);
    return { path: final, bytes: statSync(final).size, ms: Math.round(performance.now() - t0), kvRows, vectorRows, integrity };
  } catch (err) {
    for (const f of [tmp, ...sidecars]) {
      try {
        if (existsSync(f)) unlinkSync(f);
      } catch {}
    }
    throw err;
  }
}

const message = (err: unknown): string => (err instanceof Error ? err.message : String(err));

export function registerMaintenanceFunctions(sdk: ISdk, state: SqliteState): void {
  // The snapshot lands next to the store or in a directory below it, never
  // anywhere a caller names.
  const root = resolve(dirname(state.path));
  registerRoute(sdk, "POST", "backup", async (req: ApiRequest<{ dir?: unknown }>) => {
    const parsed = jsonBody(req);
    if (!parsed.ok) return parsed.response;
    const requested = parsed.body.dir;
    if (requested !== undefined && typeof requested !== "string") {
      return { status_code: 400, body: { error: "dir must be a string" } };
    }
    const dir = requested ? resolve(root, requested) : root;
    if (dir !== root && !dir.startsWith(root + sep)) {
      return { status_code: 400, body: { error: `dir must be inside ${root}` } };
    }
    try {
      const r = snapshotDatabase(state.db, dir);
      logger.info("backup snapshot written", r);
      return { status_code: 200, body: r };
    } catch (err) {
      logger.error("backup snapshot FAILED", { dir, error: message(err) });
      return { status_code: 500, body: { error: message(err) } };
    }
  });
}
