// The daemon's logger: one `[agentmemory] <level> <msg> <json-fields>` line
// per call on stderr.

type Fields = Record<string, unknown> | undefined;

// AGENTMEMORY_LOG_LEVEL=info|warn|error|off: the lowest level still written
// (default info, which is everything). Read
// per call so a test can flip it. `logger.audit` bypasses it: at `warn` the
// deletion evidence would otherwise vanish together with the info chatter.
const LEVEL_RANK = new Map([["info", 0], ["warn", 1], ["error", 2], ["off", 3]]);

function enabled(level: "info" | "warn" | "error"): boolean {
  const lowest = LEVEL_RANK.get((process.env.AGENTMEMORY_LOG_LEVEL ?? "info").toLowerCase()) ?? 0;
  return (LEVEL_RANK.get(level) ?? 0) >= lowest;
}

function fmt(level: string, msg: string, fields: Fields): string {
  if (!fields || Object.keys(fields).length === 0) {
    return `[agentmemory] ${level} ${msg}`;
  }
  try {
    return `[agentmemory] ${level} ${msg} ${JSON.stringify(fields)}`;
  } catch {
    // Fields contained a circular reference or a BigInt — fall back
    // to the plain message so a log line never throws.
    return `[agentmemory] ${level} ${msg}`;
  }
}

function emit(level: string, msg: string, fields: Fields): void {
  try {
    process.stderr.write(fmt(level, msg, fields) + "\n");
  } catch {
    // stderr is unavailable in some contexts — swallow
    // so no log line can ever crash a handler.
  }
}

export const logger = {
  info(msg: string, fields?: Fields): void {
    if (enabled("info")) emit("info", msg, fields);
  },
  warn(msg: string, fields?: Fields): void {
    if (enabled("warn")) emit("warn", msg, fields);
  },
  error(msg: string, fields?: Fields): void {
    if (enabled("error")) emit("error", msg, fields);
  },
  // `[agentmemory] audit <operation> <json>`; never filtered by the level.
  audit(operation: string, fields?: Fields): void {
    emit("audit", operation, fields);
  },
};

// ---------- boot log ----------
//
// `bootLog` is for the one-shot status lines the daemon prints at startup.
// They are dropped unless `AGENTMEMORY_VERBOSE` is `1` or `true`, where they go
// to stderr.

const bootVerbose =
  process.env["AGENTMEMORY_VERBOSE"] === "1" ||
  process.env["AGENTMEMORY_VERBOSE"] === "true";

export function bootLog(msg: string): void {
  if (bootVerbose) {
    try {
      process.stderr.write(`[agentmemory] ${msg}\n`);
    } catch {
      // stderr unavailable — drop.
    }
  }
}
