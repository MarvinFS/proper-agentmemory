// The one place that says which memory rows are indexed and what text is
// embedded for them. Every consumer of that rule routes through here so they
// cannot drift apart:
//
//   - the live write path (remember) builds its embed jobs from it;
//   - the inproc vector store re-derives the expected input for an id from the
//     CURRENT memory row before it commits an embedding, so a completion for
//     text that has since been rewritten or deleted is dropped as stale;
//   - the boot BM25 rebuild and the vector fill pass enumerate the corpus with
//     the same eligibility.
import { createHash } from "node:crypto";
import type { DatabaseSync } from "node:sqlite";
import type { CompressedObservation, Memory } from "../types.js";
import { KV } from "./schema.js";
import {
  MEMORY_SESSION,
  chunkHeader,
  isLatestEligible,
  memoryChunkJobs,
  memoryToObservation,
} from "./memory-utils.js";

export type EmbedJob = {
  id: string;
  sessionId: string;
  text: string;
};

// Hard cap on embedding input length. Most providers cap input around
// 8k tokens (~32k chars at ~4 chars/token). Truncate defensively so a
// huge memory.content can't 400 the embed call or blow context budget
// on a single doc. 16k chars ≈ 4k tokens, safely under every provider.
const EMBED_MAX_CHARS = 16_000;

// Texts per embedding request, for every batch caller (fill pass, import,
// lesson vectors).
export const EMBED_BATCH = Math.max(1, parseInt(process.env.REBUILD_EMBED_BATCH_SIZE || "", 10) || 32);

export function clipEmbedInput(text: string): string {
  if (text.length <= EMBED_MAX_CHARS) return text;
  return text.slice(0, EMBED_MAX_CHARS);
}

// Fingerprint of the exact text handed to the provider. Stored on the vector
// row so "a vector exists" means "a vector for THIS content exists".
export function embedInputHash(text: string): string {
  return createHash("sha256").update(clipEmbedInput(text)).digest("hex");
}

// Field checks are `typeof`, not truthiness: a stored row may carry a
// non-string where the type says string, and string concatenation on an object
// throws. Such a row is simply not indexable.
function isEmbeddable(memory: Memory | null | undefined): memory is Memory {
  return (
    !!memory &&
    typeof memory.id === "string" &&
    !!memory.id &&
    isLatestEligible(memory) &&
    typeof memory.title === "string" &&
    !!memory.title &&
    typeof memory.content === "string" &&
    !!memory.content
  );
}

function assertMemoryArrays(memory: Memory): void {
  chunkHeader(memory);
  if (memory.files != null && !Array.isArray(memory.files)) {
    throw new TypeError("memory.files must be an array");
  }
}

// `memoryEmbedJobs(memory).length > 0` without chunking the content: chunkText
// never returns an empty list, and the array checks are the one step of
// memoryEmbedJobs that throws (non-array `concepts` or `files`), so running
// them here gives the same verdict and throws on the same rows.
export function memoryIsIndexed(memory: Memory | null | undefined): boolean {
  if (!isEmbeddable(memory)) return false;
  assertMemoryArrays(memory);
  return true;
}

// The embed jobs a stored memory is entitled to right now. An empty array
// means the row is not indexed (missing, superseded or incomplete), so any
// vector for it is stale.
export function memoryEmbedJobs(memory: Memory | null | undefined): EmbedJob[] {
  if (!isEmbeddable(memory)) return [];
  assertMemoryArrays(memory);
  const first = Array.isArray(memory.sessionIds) ? memory.sessionIds[0] : undefined;
  const sessionId = typeof first === "string" && first ? first : MEMORY_SESSION;
  return memoryChunkJobs(memory).map((job) => ({
    id: job.id,
    sessionId,
    text: job.text,
  }));
}

// ---------------------------------------------------------------- corpus

type CorpusItem = {
  key: string;
  row: Memory;
  // The BM25 document, or null when the row is not indexed. Built on first read.
  readonly doc: CompressedObservation | null;
  // The embedding jobs the row is entitled to (empty when not indexed). Built
  // on first read.
  readonly jobs: EmbedJob[];
  // Set when the row could not be evaluated: it is treated as not indexed and
  // consumers count and log it instead of failing the walk.
  error?: string;
};

const PAGE = 500;

// Walks every memory on disk in `seq` order and applies the eligibility rules
// above once for both legs. The boot BM25 rebuild and the vector fill pass
// consume this same iterator, so the two can never disagree about what
// belongs in the index. Only the verdict is computed per row; the rebuild
// reads `doc` and the fill pass reads `jobs`, so neither pays for the other's
// work. Rows are read a page at a time with `.all()`, so no
// statement stays open while a consumer yields to the event loop: an open
// statement makes `VACUUM INTO` (the backup route) fail with "SQL statements in
// progress".
export function* enumerateIndexCorpus(db: DatabaseSync): IterableIterator<CorpusItem> {
  const page = db.prepare(
    "SELECT seq, key, value FROM kv WHERE scope = ? AND seq > ? ORDER BY seq LIMIT ?",
  );
  let after = 0;
  for (;;) {
    const rows = page.all(KV.memories, after, PAGE) as Array<{ seq: number; key: string; value: string }>;
    if (rows.length === 0) return;
    after = rows[rows.length - 1].seq;
    for (const r of rows) {
      let row: Memory;
      try {
        row = JSON.parse(r.value);
      } catch {
        continue;
      }
      // One malformed row must never end the walk (the boot rebuild awaits it).
      let indexed = false;
      let error: string | undefined;
      try {
        indexed = memoryIsIndexed(row);
      } catch (err) {
        error = err instanceof Error ? err.message : String(err);
      }
      yield {
        key: r.key,
        row,
        get doc() {
          return indexed ? memoryToObservation(row) : null;
        },
        get jobs() {
          return indexed ? memoryEmbedJobs(row) : [];
        },
        ...(error !== undefined && { error }),
      };
    }
  }
}
