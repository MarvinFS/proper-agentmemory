import { createHash } from "node:crypto";
import { hasCjk, shingleCjk } from "./cjk.js";

export const KV = {
  memories: "mem:memories",
  metrics: "mem:metrics",
  health: "mem:health",
  lessons: "mem:lessons",
  lessonVectors: "mem:lesson-vectors",
  accessLog: "mem:access",
  embeddingMeta: "mem:embedding-meta",
} as const;

export function generateId(prefix: string): string {
  const ts = Date.now().toString(36);
  const rand = crypto.randomUUID().replace(/-/g, "").slice(0, 12);
  return `${prefix}_${ts}_${rand}`;
}

export function fingerprintId(prefix: string, content: string): string {
  const hash = createHash("sha256").update(content).digest("hex");
  return `${prefix}_${hash.slice(0, 16)}`;
}

// CJK text carries no inter-word whitespace, so a plain split(/\s+/) collapses
// a whole sentence into one token and the two token sets never overlap - dedup
// silently stops working. Each CJK run is therefore replaced by its character
// bigrams (the same shingles the search tokenizer indexes): near-identical
// strings still overlap, while unrelated ones ("北京" vs "上海") share none.
// Plain words keep the word-level rule, and a CJK term is never dropped for
// being short.
function jaccardTokens(text: string): Set<string> {
  return new Set(shingleCjk(text).split(/\s+/).filter((t) => t.length > 2 || hasCjk(t)));
}

// The Jaccard overlap of `text` with each text handed to the returned scorer;
// the token set of `text` is built once.
export function jaccardAgainst(text: string): (other: string) => number {
  const na = text.normalize("NFC");
  const setA = jaccardTokens(na);
  const flatA = na.trim().replace(/\s+/g, " ");
  return (other) => {
    const nb = other.normalize("NFC");
    const setB = jaccardTokens(nb);
    // An empty token set carries no signal for the overlap metric. Very short
    // ASCII text ("AI", "a b", "go") tokenizes to nothing because words <=2
    // chars are dropped. Fall back to exact normalized equality so re-saving
    // the identical short memory still supersedes, while unrelated short
    // strings ("AI" vs "ML") correctly score 0. Returning 1 unconditionally
    // here (as an "both empty" shortcut once did) would let any short memory
    // falsely supersede another, silently marking a real memory not-latest.
    if (setA.size === 0 || setB.size === 0) {
      return flatA === nb.trim().replace(/\s+/g, " ") ? 1 : 0;
    }
    return jaccardOfSets(setA, setB);
  };
}

function jaccardOfSets(setA: Set<string>, setB: Set<string>): number {
  let intersection = 0;
  for (const word of setA) {
    if (setB.has(word)) intersection++;
  }
  return intersection / (setA.size + setB.size - intersection);
}
