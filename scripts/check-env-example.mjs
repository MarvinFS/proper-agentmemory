#!/usr/bin/env node
//
// Sync-check: every env var read by `src/` MUST be documented in
// `.env.example`, and every key documented there MUST still be read. Run it by
// hand (npm run env:check) or through npm test; it keeps the reference list from
// drifting behind real config-surface changes.
//
// Usage:
//   node scripts/check-env-example.mjs
//
// Returns 0 when in sync, 1 with a diff when out of sync.

import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const SRC = join(ROOT, "src");
const ENV_FILE = join(ROOT, ".env.example");

// Walk src/ for .ts / .mts / .mjs / .js files (excluding `.d.ts` declarations
// and dotfile dirs / node_modules). test/ lives outside src/ so it never enters.
// src/ reads no host variable (HOME, PATH, ...) through these forms, so every
// name found is config and has to be documented.
function walk(dir) {
  const out = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    const s = statSync(full);
    if (s.isDirectory()) {
      if (entry === "node_modules" || entry.startsWith(".")) continue;
      out.push(...walk(full));
    } else if (/\.(ts|mts|mjs|js)$/.test(entry) && !entry.endsWith(".d.ts")) {
      out.push(full);
    }
  }
  return out;
}

// Patterns, one per way src/ reads the environment:
//   process.env["KEY"]                    - direct index (any `...["KEY"]`)
//   process.env.KEY                       - dotted access
//   getEnvVar("KEY")                      - accessor from src/config.ts
//   requireEnv("KEY", when)               - required accessor from src/config.ts
//   envNumber("KEY", fallback)            - numeric helper from src/state/memory-utils.ts
// A new way of reading the environment needs a pattern here.
const PATTERNS = [
  /\[\s*"([A-Z][A-Z0-9_]+)"\s*\]/g,
  /getEnvVar\(\s*"([A-Z][A-Z0-9_]+)"\s*\)/g,
  /requireEnv\(\s*"([A-Z][A-Z0-9_]+)"/g,
  /process\.env\.([A-Z][A-Z0-9_]+)/g,
  /envNumber\(\s*"([A-Z][A-Z0-9_]+)"/g,
];
const used = new Set();
for (const file of walk(SRC)) {
  const text = readFileSync(file, "utf8");
  for (const pat of PATTERNS) {
    pat.lastIndex = 0;
    let m;
    while ((m = pat.exec(text)) !== null) {
      used.add(m[1]);
    }
  }
}

const envText = readFileSync(ENV_FILE, "utf8");
const documented = new Set();
for (const line of envText.split("\n")) {
  const m = line.match(/^#?\s*([A-Z][A-Z0-9_]+)=/);
  if (m) documented.add(m[1]);
}

const missing = [...used].filter((k) => !documented.has(k)).sort();
const orphan = [...documented].filter((k) => !used.has(k)).sort();

if (missing.length === 0 && orphan.length === 0) {
  console.log(`env-example: in sync (${used.size} keys documented)`);
  process.exit(0);
}

if (missing.length > 0) {
  console.error(
    `env-example: MISSING from .env.example — add documentation for these keys:`,
  );
  for (const k of missing) console.error(`  - ${k}`);
}
if (orphan.length > 0) {
  console.error(
    `env-example: ORPHAN in .env.example — no longer read by src/, remove them from the file:`,
  );
  for (const k of orphan) console.error(`  - ${k}`);
}
process.exit(1);
