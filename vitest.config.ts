import { defineConfig } from "vitest/config";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { mkdtempSync, rmSync } from "node:fs";

// Tests must never touch the developer's real $HOME: config.ts puts the default
// SQLite store under ~/.agentmemory, so a test that forgets to pass its own
// store path would open the local install's data. Point HOME at a throwaway
// directory for the whole run; tests that need home-dir state create their own
// sandbox and reset HOME themselves. The directory goes away when the vitest
// process exits, pass or fail; a failed removal must not change the run's
// result.
const testHome = mkdtempSync(join(tmpdir(), "agentmemory-test-home-"));
process.once("exit", () => {
  try {
    rmSync(testHome, { recursive: true, force: true });
  } catch {}
});

export default defineConfig({
  test: {
    setupFiles: ["./test/helpers/setup.ts"],
    env: {
      HOME: testHome,
      USERPROFILE: testHome,
    },
  },
});
