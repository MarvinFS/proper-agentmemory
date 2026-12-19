import type { Memory } from "../types.js";
import { memoryIsIndexed } from "./index-corpus.js";

// Visit newer versions first. A row is safe to demote only when its sole
// successor has a verified path to a current head. No recursion on imports.
export function analyzeVersions(memories: Memory[]) {
  const successors = new Map<string, string[]>();
  const parents = new Map<string, Set<string>>();
  const remaining = new Map<string, number>();
  for (const row of memories) {
    const ids = new Set<string>(Array.isArray(row.supersedes) ? row.supersedes : []);
    parents.set(row.id, ids);
    for (const id of ids) {
      const newer = successors.get(id) ?? [];
      newer.push(row.id);
      successors.set(id, newer);
    }
  }
  const queue: string[] = [];
  const valid = new Set<string>();
  const problems = new Map<string, string>();
  const next = new Map<string, string>();
  for (const row of memories) {
    const count = successors.get(row.id)?.length ?? 0;
    remaining.set(row.id, count);
    if (count) continue;
    queue.push(row.id);
    try {
      if (memoryIsIndexed(row)) valid.add(row.id);
    } catch {
      problems.set(row.id, "malformed current head");
    }
  }
  for (const id of queue) {
    const newer = successors.get(id);
    if (newer) {
      if (newer.length === 1 && valid.has(newer[0])) {
        valid.add(id);
        next.set(id, newer[0]);
      } else {
        problems.set(id, "ambiguous or missing current head");
      }
    }
    for (const parent of parents.get(id)!) {
      const left = remaining.get(parent);
      if (left === undefined) continue;
      remaining.set(parent, left - 1);
      if (left === 1) queue.push(parent);
    }
  }
  const cyclic = new Set<string>();
  for (const [id, left] of remaining) {
    if (left > 0) {
      cyclic.add(id);
      problems.set(id, "cycle in version chain");
    }
  }
  return { next, problems, cyclic, newestFirst: queue };
}
