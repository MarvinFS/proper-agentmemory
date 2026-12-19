import { stem } from "./stemmer.js";

const SYNONYM_GROUPS: string[][] = [
  ["auth", "authentication", "authn"],
  ["authz", "authorization"],
  ["db", "database", "datastore"],
  ["perf", "performance", "latency", "throughput", "slow", "bottleneck"],
  ["k8s", "kubernetes", "kube"],
  ["config", "configuration", "setup"],
  ["deps", "dependencies"],
  ["env", "environment"],
  ["fn", "function"],
  ["impl", "implementation"],
  ["msg", "message"],
  ["repo", "repository"],
  ["req", "request"],
  ["res", "response"],
  ["ts", "typescript"],
  ["js", "javascript"],
  ["pg", "postgres", "postgresql"],
  ["err", "error"],
  ["api", "endpoint"],
  ["doc", "documentation"],
  ["infra", "infrastructure"],
  ["deploy", "deployment"],
  ["sec", "security"],
  ["container", "containerization", "docker"],
  ["crash", "crashloop", "crashloopbackoff"],
  ["webhook", "callback"],
  ["middleware", "mw"],
  ["encrypt", "encryption"],
];

const synonymMap = new Map<string, Set<string>>();

for (const group of SYNONYM_GROUPS) {
  const stemmed = group.map(t => stem(t.toLowerCase()));
  for (const s of stemmed) {
    if (!synonymMap.has(s)) synonymMap.set(s, new Set());
    for (const other of stemmed) {
      if (other !== s) synonymMap.get(s)!.add(other);
    }
  }
}

export function getSynonyms(stemmedTerm: string): string[] {
  const syns = synonymMap.get(stemmedTerm);
  return syns ? [...syns] : [];
}
