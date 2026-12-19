import { getHeapStatistics } from "node:v8";
import type { HealthSnapshot } from "../types.js";
import type { StateKV } from "../state/kv.js";
import { KV } from "../state/schema.js";
import { evaluateHealth } from "./thresholds.js";

// Sampled every 30 s and kept in memory. The store probe is a read: the boot
// probe in index.ts already proved the store writable, and a timed write loop
// cost two fsync'd commits per tick for a snapshot only /health reads.
let latest: HealthSnapshot | null = null;

export function registerHealthMonitor(kv: StateKV): { stop: () => void } {
  let prevCpuUsage = process.cpuUsage();
  let prevCpuTime = Date.now();

  async function collectHealth(): Promise<HealthSnapshot> {
    const mem = process.memoryUsage();
    const currentCpu = process.cpuUsage();
    const now = Date.now();

    const elapsedMs = now - prevCpuTime;
    const userMicros = currentCpu.user - prevCpuUsage.user;
    const systemMicros = currentCpu.system - prevCpuUsage.system;
    const cpuPercent =
      elapsedMs > 0 ? ((userMicros + systemMicros) / 1000 / elapsedMs) * 100 : 0;
    prevCpuUsage = currentCpu;
    prevCpuTime = now;

    const startMark = performance.now();
    await new Promise((resolve) => setImmediate(resolve));
    const eventLoopLagMs = performance.now() - startMark;

    let kvConnectivity: HealthSnapshot["kvConnectivity"];
    const kvStart = performance.now();
    try {
      await kv.get(KV.health, "_probe");
      kvConnectivity = { status: "ok", latencyMs: Math.round((performance.now() - kvStart) * 100) / 100 };
    } catch {
      kvConnectivity = { status: "error", error: "kv_probe_failed", latencyMs: Math.round((performance.now() - kvStart) * 100) / 100 };
    }

    const snapshot: HealthSnapshot = {
      memory: {
        heapUsed: mem.heapUsed,
        heapTotal: mem.heapTotal,
        heapLimit: getHeapStatistics().heap_size_limit,
        rss: mem.rss,
        external: mem.external,
      },
      cpu: {
        userMicros: currentCpu.user,
        systemMicros: currentCpu.system,
        percent: Math.round(cpuPercent * 100) / 100,
      },
      eventLoopLagMs,
      uptimeSeconds: process.uptime(),
      kvConnectivity,
      status: "healthy",
      alerts: [],
    };

    const evaluated = evaluateHealth(snapshot);
    snapshot.status = evaluated.status;
    snapshot.alerts = evaluated.alerts;
    snapshot.notes = evaluated.notes;
    latest = snapshot;
    return snapshot;
  }

  collectHealth().catch(() => {});
  const interval = setInterval(() => {
    collectHealth().catch(() => {});
  }, 30_000);
  interval.unref();

  return {
    stop: () => clearInterval(interval),
  };
}

export function getLatestHealth(): HealthSnapshot | null {
  return latest;
}
