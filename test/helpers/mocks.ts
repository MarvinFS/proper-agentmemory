import type { Memory } from "../../src/types.js";

type Handler = (data: unknown) => Promise<unknown>;

// The `authorize` of a test server that is open to every request.
export const allowAll = (): boolean => true;

export function mockKV() {
  const store = new Map<string, Map<string, unknown>>();
  return {
    store,
    get: async <T>(scope: string, key: string): Promise<T | null> => {
      return (structuredClone(store.get(scope)?.get(key)) as T) ?? null;
    },
    set: async <T>(scope: string, key: string, data: T): Promise<void> => {
      if (!store.has(scope)) store.set(scope, new Map());
      store.get(scope)!.set(key, structuredClone(data));
    },
    setMany: async <T>(scope: string, entries: Array<{ key: string; value: T }>): Promise<number> => {
      if (!store.has(scope)) store.set(scope, new Map());
      for (const { key, value } of entries) store.get(scope)!.set(key, structuredClone(value));
      return entries.length;
    },
    delete: async (scope: string, key: string): Promise<void> => {
      store.get(scope)?.delete(key);
    },
    deleteMany: async (entries: Array<{ scope: string; key: string }>): Promise<void> => {
      for (const { scope, key } of entries) store.get(scope)?.delete(key);
    },
    list: async <T>(scope: string): Promise<T[]> => {
      const entries = store.get(scope);
      return entries ? (structuredClone(Array.from(entries.values())) as T[]) : [];
    },
    keysWithArrayMember: async (scope: string, field: string, members: string[]): Promise<string[]> => {
      const wanted = new Set(members);
      return [...(store.get(scope) ?? [])]
        .filter(([, row]) => {
          const list = (row as Record<string, unknown> | null)?.[field];
          return Array.isArray(list) && list.some((m) => typeof m === "string" && wanted.has(m));
        })
        .map(([key]) => key);
    },
  };
}

// `fallback` answers a trigger to a function nobody registered, so a test can
// record the calls a module makes to others and give them canned answers.
// Without it such a trigger throws. `routes` holds the HTTP routes a module
// registered, keyed "METHOD /path", so a test can call a route's handler.
export function mockSdk(fallback?: (id: string, payload: any) => unknown) {
  const functions = new Map<string, Handler>();
  const routes = new Map<string, (req: any) => Promise<any>>();
  return {
    routes,
    registerFunction: (id: string, handler: Handler) => {
      functions.set(id, handler);
    },
    route: (method: string, path: string, handler: (req: any) => Promise<any>) => {
      routes.set(`${method} ${path}`, handler);
    },
    trigger: async (
      idOrInput: string | { function_id: string; payload: unknown },
      data?: unknown,
    ) => {
      const id = typeof idOrInput === "string" ? idOrInput : idOrInput.function_id;
      const payload = typeof idOrInput === "string" ? data : idOrInput.payload;
      const fn = functions.get(id);
      if (!fn) {
        if (fallback) return fallback(id, payload);
        throw new Error(`No function: ${id}`);
      }
      return fn(payload);
    },
  };
}

let memorySeq = 0;

// A live, latest-version memory. Without an id each call gets a fresh one, and
// the title and content follow the id, so memories made without overrides never
// look alike to a similarity check.
export function makeMemory(overrides: Partial<Memory> = {}): Memory {
  const id = overrides.id ?? `mem_${++memorySeq}`;
  const now = new Date().toISOString();
  return {
    id,
    createdAt: now,
    updatedAt: now,
    type: "fact",
    title: `Memory ${id}`,
    content: `Content for ${id}`,
    concepts: [],
    files: [],
    version: 1,
    isLatest: true,
    supersedes: [],
    ...overrides,
  };
}

// One macrotask turn: every promise chain that waits on nothing but other
// promises, such as one over the in-memory mocks, has run to its end by then.
export function settle(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}
