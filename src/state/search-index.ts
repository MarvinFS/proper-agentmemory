import type { CompressedObservation } from "../types.js";
import { stem } from "./stemmer.js";
import { getSynonyms } from "./synonyms.js";
import { hasCjk, shingleCjk } from "./cjk.js";

const NON_TERM_RE = /[^\p{L}\p{N}\s/.\\_-]/gu;
const FILE_TERM = /\.[a-zA-Z]\w*$/;

function fileName(term: string): string {
  return term.slice(term.lastIndexOf("/") + 1);
}

function isEdgePunctuation(code: number): boolean {
  return code === 46 || code === 47 || code === 92;
}

function trimTrailingPunctuation(word: string): string {
  let end = word.length;
  while (end > 0 && isEdgePunctuation(word.charCodeAt(end - 1))) end--;
  return end === word.length ? word : word.slice(0, end);
}

function trimEdges(word: string): string {
  let start = 0;
  let end = word.length;
  while (start < end && isEdgePunctuation(word.charCodeAt(start))) start++;
  while (end > start && isEdgePunctuation(word.charCodeAt(end - 1))) end--;
  return start === 0 && end === word.length ? word : word.slice(start, end);
}

function normalizeFileTerm(word: string): string {
  let normalized = word.replaceAll("\\", "/").replace(/^-+/, "");
  while (normalized.startsWith("./") || normalized.startsWith("../")) {
    normalized = normalized.startsWith("./") ? normalized.slice(2) : normalized.slice(3);
  }
  return normalized.replace(/^\/+/, "");
}

function splitTokens(text: string, query: boolean): string[] {
  const cleaned = text.replace(NON_TERM_RE, " ");
  if (!cleaned.includes(".")) return cleaned.split(/[\s-]+/);
  const out: string[] = [];
  for (const raw of cleaned.split(/\s+/)) {
    const word = trimTrailingPunctuation(raw);
    if (FILE_TERM.test(word)) {
      const normalized = normalizeFileTerm(word);
      out.push(normalized);
      // Index hyphenated path/filename keywords ("compose", "tools") without
      // inventing shorter filenames such as "compose.yml".
      if (!query && normalized.includes("-")) {
        for (const segment of normalized.split(/[/.]/)) {
          if (!segment.includes("-")) continue;
          for (const part of segment.split("-")) out.push(part);
        }
      }
    } else if (word.includes("-")) {
      for (const part of word.split("-")) out.push(part);
    } else {
      out.push(word);
    }
  }
  return out;
}

// Tokenizer for documents (`query = false`) and queries (`query = true`).
// Letters, digits, `/`, `.`, `\` and `_` stay inside a term; hyphens split
// prose words while staying intact inside filenames/paths (`search-index.ts`),
// which normalize `\` to `/` and skip stemming. At index time, hyphenated
// filename segments also emit their individual words and mixed-script file
// terms emit their CJK/non-CJK words so keyword searches still match.
export function tokenize(text: string, query = true): string[] {
  const out: string[] = [];
  for (const raw of splitTokens(text.toLowerCase(), query)) {
    if (!raw) continue;
    const isFile = FILE_TERM.test(raw);
    const word = isFile ? normalizeFileTerm(trimTrailingPunctuation(raw)) : trimEdges(raw);
    if (!word) continue;
    const cjk = hasCjk(word);
    if (isFile) {
      if (word.length >= 2 || cjk) out.push(word);
      if (query || !cjk) continue;
      for (const part of shingleCjk(word).split(/\s+/)) {
        if (!part) continue;
        if (hasCjk(part)) {
          out.push(part);
        } else if (!part.startsWith(".")) {
          const sub = FILE_TERM.test(part)
            ? normalizeFileTerm(trimTrailingPunctuation(part))
            : trimEdges(part);
          if (sub.length >= 2) out.push(FILE_TERM.test(sub) ? sub : stem(sub));
        }
      }
      continue;
    }
    if (cjk) {
      for (const part of shingleCjk(word).split(/\s+/)) {
        if (!part) continue;
        if (hasCjk(part)) {
          out.push(part);
        } else {
          const sub = trimEdges(part);
          if (sub.length >= 2) out.push(FILE_TERM.test(sub) ? sub : stem(sub));
        }
      }
    } else if (word.length >= 2) {
      out.push(stem(word));
    }
  }
  return out;
}

interface IndexEntry {
  terms: string[];
  sessionId: string;
  termCount: number;
}

export class SearchIndex {
  private entries: Map<string, IndexEntry> = new Map();
  // term -> (obsId -> term frequency). The tf rides in the posting so the
  // scoring loop needs no per-document lookup; insertion order
  // matches the Set this used to be, so score ties still break the same way.
  private invertedIndex: Map<string, Map<string, number>> = new Map();
  private totalDocLength = 0;
  // Every indexed term in sorted order, for prefix expansion. Maintained
  // incrementally: new terms wait in `pendingTerms` and are merged in on the
  // next search; a removed term stays in place (skipped when it has no
  // postings) until stale entries pass a quarter of the array. A save or a
  // delete therefore no longer forces the next search to re-sort every term.
  private sortedTerms: string[] = [];
  private pendingTerms: Set<string> = new Set();
  private staleTerms = 0;
  private readonly pathsByName = new Map<string, string | Set<string>>();

  private readonly k1 = 1.2;
  private readonly b = 0.75;

  add(obs: CompressedObservation): void {
    // Re-adding an existing id must not double-count its length.
    // `entries.set` below overwrites the entry, but `totalDocLength +=`
    // is unconditional — so a re-add inflates avgDocLen for EVERY
    // document, silently skewing the b=0.75 length normalisation
    // corpus-wide. Remove first; remove() is a no-op for unknown ids.
    if (this.entries.has(obs.id)) this.remove(obs.id);

    const termFreq = new Map<string, number>();
    let termCount = 0;
    const addTokens = (part: unknown, weight: number) => {
      if (part == null) return;
      for (const term of tokenize(String(part), false)) {
        termFreq.set(term, (termFreq.get(term) || 0) + weight);
        termCount += weight;
      }
    };

    addTokens(obs.title, 1);
    // Memories carry their content in both `narrative` and `facts[0]`; count
    // those tokens once with weight 2 so BM25 postings and docLen stay
    // bit-identical without tokenizing and stemming every body twice.
    if (obs.facts.length === 1 && obs.facts[0] === obs.narrative) {
      addTokens(obs.narrative, 2);
    } else {
      addTokens(obs.narrative, 1);
      for (const fact of obs.facts) addTokens(fact, 1);
    }
    for (const concept of obs.concepts) addTokens(concept, 1);
    for (const file of obs.files) addTokens(file, 1);

    this.entries.set(obs.id, {
      terms: Array.from(termFreq.keys()),
      sessionId: obs.sessionId,
      termCount,
    });
    this.totalDocLength += termCount;

    for (const [term, tf] of termFreq) {
      let postings = this.invertedIndex.get(term);
      if (!postings) {
        postings = new Map();
        this.invertedIndex.set(term, postings);
        this.notePendingTerm(term);
        this.addPath(term);
      }
      postings.set(obs.id, tf);
    }
  }

  has(id: string): boolean {
    return this.entries.has(id);
  }

  remove(id: string): void {
    const entry = this.entries.get(id);
    if (!entry) return;

    for (const term of entry.terms) {
      const postings = this.invertedIndex.get(term);
      if (postings?.delete(id) && postings.size === 0) {
        this.invertedIndex.delete(term);
        this.noteDeadTerm(term);
        this.removePath(term);
      }
    }

    this.totalDocLength = Math.max(0, this.totalDocLength - entry.termCount);
    this.entries.delete(id);
  }

  search(
    query: string,
    limit = 20,
  ): Array<{ obsId: string; sessionId: string; score: number }> {
    const rawTerms = tokenize(query);
    if (rawTerms.length === 0) return [];

    const N = this.entries.size;
    if (N === 0) return [];
    const avgDocLen = this.totalDocLength / N;

    const queryTerms: Array<{ term: string; weight: number }> = [];
    const seen = new Set<string>();
    for (const term of rawTerms) {
      if (!seen.has(term)) {
        seen.add(term);
        queryTerms.push({ term, weight: 1.0 });
      }
      for (const syn of getSynonyms(term)) {
        if (!seen.has(syn)) {
          seen.add(syn);
          queryTerms.push({ term: syn, weight: 0.7 });
        }
      }
    }

    const scores = new Map<string, number>();
    const idf = (df: number) => Math.log((N - df + 0.5) / (df + 0.5) + 1);
    const scoreMatch = (obsId: string, tf: number, termWeight: number, literalFile = false): void => {
      const entry = this.entries.get(obsId)!;
      const denominator = tf + this.k1 * (1 - this.b + this.b * (entry.termCount / avgDocLen));
      const normalized = (tf * (this.k1 + 1)) / denominator;
      // BM25's term-frequency factor is bounded by k1 + 1. For a bare filename
      // lookup, one literal/basename hit must beat even a much shorter completion.
      const relevance = literalFile ? this.k1 + 1 + normalized : normalized;
      scores.set(obsId, (scores.get(obsId) || 0) + termWeight * relevance);
    };

    for (const { term, weight } of queryTerms) {
      const bareFile = queryTerms.length === 1 && FILE_TERM.test(term) && !term.includes("/");
      const matchingDocs = this.invertedIndex.get(term);
      if (matchingDocs) {
        const termWeight = idf(matchingDocs.size) * weight;
        for (const [obsId, tf] of matchingDocs) {
          scoreMatch(obsId, tf, termWeight, bareFile);
        }
      }

      // Partial expansion (path suffix and prefix completions) approximates ONE
      // query term, so each doc is counted once with its best matching tf and
      // combined df — keeping scores bounded even for docs with dozens of siblings
      // and ensuring basename hits share the same IDF baseline as completions.
      const partialFrequencies = new Map<string, number>();
      const basenameHits = bareFile ? new Set<string>() : undefined;
      for (const indexTerm of this.relatedTerms(term)) {
        const basename = bareFile && fileName(indexTerm) === term;
        const obsIds = this.invertedIndex.get(indexTerm);
        if (!obsIds) continue;
        for (const [obsId, tf] of obsIds) {
          if (matchingDocs?.has(obsId)) continue;
          if (basename) basenameHits!.add(obsId);
          else if (basenameHits?.has(obsId)) continue;
          partialFrequencies.set(obsId, Math.max(partialFrequencies.get(obsId) ?? 0, tf));
        }
      }
      if (!partialFrequencies.size) continue;
      const partialDf = (matchingDocs?.size ?? 0) + partialFrequencies.size;
      const partialWeight = idf(partialDf) * 0.5 * weight;
      for (const [obsId, tf] of partialFrequencies) {
        scoreMatch(obsId, tf, partialWeight, basenameHits?.has(obsId));
      }
    }

    return Array.from(scores.entries())
      .map(([obsId, score]) => {
        const entry = this.entries.get(obsId)!;
        return { obsId, sessionId: entry.sessionId, score };
      })
      .sort((a, b) => b.score - a.score)
      .slice(0, limit);
  }

  // Minimum stemmed token length for prefix expansion in coveringDocs /
  // rareTokenOverlapDocs. Shorter tokens (2-3 char acronyms like "pr", "vm",
  // "ha", "ad", "db", "ip", "ui", "kb") use exact postings only so they do not
  // sweep in unrelated words ("proximity", "project", "proxy") and blow past maxDf.
  private static readonly TOKEN_HOLDER_PREFIX_MIN_LENGTH = 4;

  private tokenHolders(token: string, sorted: string[]): Set<string> {
    const holders = new Set<string>();
    const exact = this.invertedIndex.get(token);
    if (exact) for (const id of exact.keys()) holders.add(id);
    if (FILE_TERM.test(token)) {
      for (const path of this.matchingPaths(token)) {
        const postings = this.invertedIndex.get(path);
        if (postings) for (const id of postings.keys()) holders.add(id);
      }
      if (token.includes("/")) return holders;
    }
    if (token.length < SearchIndex.TOKEN_HOLDER_PREFIX_MIN_LENGTH) {
      return holders;
    }
    for (let i = this.lowerBound(sorted, token); i < sorted.length && sorted[i].startsWith(token); i++) {
      if (sorted[i] === token) continue;
      const postings = this.invertedIndex.get(sorted[i]);
      if (postings) for (const id of postings.keys()) holders.add(id);
    }
    return holders;
  }

  // Documents holding every query token (exact for tokens < 4 chars, exact or
  // prefix for tokens >= 4 chars), with no synonym expansion: the test for a
  // literal string such as a flag or an error text. Empty when tokenizing
  // leaves nothing to match.
  coveringDocs(query: string): Set<string> {
    const sorted = this.getSortedTerms();
    const [first, ...rest] = [...new Set(tokenize(query))].map((token) =>
      this.tokenHolders(token, sorted),
    );
    if (!first) return new Set();
    return new Set([...first].filter((id) => rest.every((holders) => holders.has(id))));
  }

  // Documents holding at least `minMatches` distinct rare query tokens (each
  // appearing in at most `maxDf` documents; exact for tokens < 4 chars, exact
  // or prefix for tokens >= 4 chars, no synonyms).
  // Pure 1-2 digit tokens (e.g. day/month parts of hyphen-split ISO dates) are
  // ignored so date queries cannot fabricate multi-token overlap.
  rareTokenOverlapDocs(query: string, maxDf: number, minMatches = 2): Set<string> {
    if (maxDf <= 0 || minMatches <= 0) return new Set();
    const tokens = [...new Set(tokenize(query))].filter((t) => !/^\d{1,2}$/.test(t));
    if (tokens.length < minMatches) return new Set();
    const sorted = this.getSortedTerms();
    const counts = new Map<string, number>();
    for (const token of tokens) {
      const holders = this.tokenHolders(token, sorted);
      if (holders.size === 0 || holders.size > maxDf) continue;
      for (const id of holders) {
        counts.set(id, (counts.get(id) ?? 0) + 1);
      }
    }
    const matched = new Set<string>();
    for (const [id, count] of counts) {
      if (count >= minMatches) matched.add(id);
    }
    return matched;
  }

  get size(): number {
    return this.entries.size;
  }

  clear(): void {
    this.entries.clear();
    this.invertedIndex.clear();
    this.totalDocLength = 0;
    this.sortedTerms = [];
    this.pendingTerms.clear();
    this.staleTerms = 0;
    this.pathsByName.clear();
  }

  private addPath(term: string): void {
    const name = fileName(term);
    if (name === term || !FILE_TERM.test(name)) return;
    const paths = this.pathsByName.get(name);
    if (!paths) this.pathsByName.set(name, term);
    else if (typeof paths === "string") this.pathsByName.set(name, new Set([paths, term]));
    else paths.add(term);
  }

  private removePath(term: string): void {
    const name = fileName(term);
    if (name === term) return;
    const paths = this.pathsByName.get(name);
    if (paths === term || (paths instanceof Set && paths.delete(term) && !paths.size)) {
      this.pathsByName.delete(name);
    }
  }

  private *matchingPaths(term: string): Iterable<string> {
    const paths = this.pathsByName.get(fileName(term));
    if (!paths) return;
    const suffix = "/" + term;
    for (const path of typeof paths === "string" ? [paths] : paths) {
      if (path !== term && path.endsWith(suffix)) yield path;
    }
  }

  private *relatedTerms(term: string): Iterable<string> {
    if (FILE_TERM.test(term)) {
      yield* this.matchingPaths(term);
      // Do not prefix-complete extensions on path queries ("src/auth.ts" != "src/auth.tsx").
      if (term.includes("/")) return;
    }
    const sorted = this.getSortedTerms();
    for (let i = this.lowerBound(sorted, term); i < sorted.length; i++) {
      if (!sorted[i].startsWith(term)) break;
      if (sorted[i] !== term) yield sorted[i];
    }
  }

  // A term new to the inverted index. It may still sit in sortedTerms as a
  // stale entry from an earlier removal, in which case it is live again.
  private notePendingTerm(term: string): void {
    const i = this.lowerBound(this.sortedTerms, term);
    if (this.sortedTerms[i] === term) this.staleTerms--;
    else this.pendingTerms.add(term);
  }

  private noteDeadTerm(term: string): void {
    const i = this.lowerBound(this.sortedTerms, term);
    if (this.sortedTerms[i] === term) {
      this.staleTerms++;
    } else {
      this.pendingTerms.delete(term);
    }
  }

  private getSortedTerms(): string[] {
    if (this.staleTerms * 4 > this.sortedTerms.length) {
      this.sortedTerms = Array.from(this.invertedIndex.keys()).sort();
      this.pendingTerms.clear();
      this.staleTerms = 0;
      return this.sortedTerms;
    }
    if (this.pendingTerms.size > 0) {
      const add = Array.from(this.pendingTerms).sort();
      const old = this.sortedTerms;
      const merged: string[] = new Array(old.length + add.length);
      let i = 0;
      let j = 0;
      let k = 0;
      while (i < old.length && j < add.length) merged[k++] = old[i] < add[j] ? old[i++] : add[j++];
      while (i < old.length) merged[k++] = old[i++];
      while (j < add.length) merged[k++] = add[j++];
      this.sortedTerms = merged;
      this.pendingTerms.clear();
    }
    return this.sortedTerms;
  }

  private lowerBound(arr: string[], target: string): number {
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (arr[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
}
