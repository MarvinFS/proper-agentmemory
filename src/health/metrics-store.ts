import type { FunctionMetrics } from "../types.js";
import type { StateKV } from "../state/kv.js";
import { KV } from "../state/schema.js";
import { ALL_TOOL_NAMES, type ToolName } from "../mcp/tools-registry.js";

const FLUSH_MS = 5 * 60_000;

const counterName = (tool: ToolName): string => `mcp_tool:${tool}`;
const COUNTERS: ReadonlySet<string> = new Set(ALL_TOOL_NAMES.map(counterName));

// Per-tool MCP call counts, surfaced on /health as `mcp_tool:<tool>` rows. Only
// the current tools have a counter: a stored row of a retired tool or function
// is ignored when it loads, so it never shows and is never written back.
// Counted in memory and written every 5 minutes and at shutdown, not one
// fsync'd write per call.
export class MetricsStore {
  private counts = new Map<string, FunctionMetrics>();
  private dirty = new Set<string>();
  private loaded: Promise<boolean> | null = null;
  private timer: NodeJS.Timeout | null = null;

  constructor(private kv: StateKV) {}

  private load(): Promise<boolean> {
    this.loaded ??= this.kv
      .list<FunctionMetrics>(KV.metrics)
      .then((rows) => {
        const merged = new Map(this.counts);
        for (const row of rows) {
          if (!COUNTERS.has(row.functionId)) continue;
          const mine = merged.get(row.functionId);
          merged.set(row.functionId, { ...row, totalCalls: (row.totalCalls ?? 0) + (mine?.totalCalls ?? 0) });
        }
        this.counts = merged;
        return true;
      })
      .catch(() => {
        this.loaded = null;
        return false;
      });
    return this.loaded;
  }

  record(tool: ToolName): void {
    const functionId = counterName(tool);
    const m = this.counts.get(functionId) ?? { functionId, totalCalls: 0 };
    m.totalCalls += 1;
    this.counts.set(functionId, m);
    this.dirty.add(functionId);
    this.timer ??= setTimeout(() => {
      this.timer = null;
      void this.flush();
    }, FLUSH_MS);
    this.timer.unref();
  }

  async flush(): Promise<void> {
    if (this.dirty.size === 0) return;
    if (!(await this.load())) return;
    const ids = [...this.dirty];
    this.dirty.clear();
    await this.kv
      .setMany(KV.metrics, ids.map((id) => ({ key: id, value: this.counts.get(id)! })))
      .catch(() => ids.forEach((id) => this.dirty.add(id)));
  }

  async getAll(): Promise<FunctionMetrics[]> {
    await this.load();
    return Array.from(this.counts.values());
  }
}
