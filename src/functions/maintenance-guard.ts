import type { SqliteState } from "../runtime/state.js";

type Operation = "import" | "auto-forget" | "heal";
const running = new WeakMap<SqliteState, Operation>();

export function exclusiveMaintenance<T, R>(state: SqliteState, operation: Operation, run: (data: T) => Promise<R>) {
  return async (data: T) => {
    const active = running.get(state);
    if (active) return { success: false, busy: true, error: `${active} is already running. Retry after it finishes.` };
    running.set(state, operation);
    try {
      return await run(data);
    } finally {
      running.delete(state);
    }
  };
}
