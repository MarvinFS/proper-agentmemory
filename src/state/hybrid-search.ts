import { SearchIndex } from "./search-index.js";
import { VectorIndex } from "./vector-index.js";
import type {
  EmbeddingProvider,
  HybridSearchResult,
  CompressedObservation,
} from "../types.js";
import { envNumber, fillPage } from "./memory-utils.js";
import { probeCapture, probeCaptureEnabled } from "./probe-capture.js";
import type { StateKV } from "./kv.js";
import { getFusionMode } from "../config.js";
import { logger } from "../logger.js";
import { currentTraceContext, redactText, withSpan } from "../telemetry/otlp.js";

const RRF_K = 60;
// Anchored convex-combination normalization for the vector leg: below
// `vectorFloor` (`minVecSim - 0.10`, 0.30 at default), scores map monotonically
// into `[0, CC_VECTOR_SUBFLOOR_CAP]` so weak noise stays negligible against
// BM25 hits while still preserving relative order when BM25 has no hits.
// Above the floor, the denominator is floored at `CC_VECTOR_MIN_SPAN` (0.20)
// so a flat noisy vector leg cannot stretch to 1.0.
const CC_VECTOR_FLOOR_OFFSET = 0.10;
const CC_VECTOR_MIN_SPAN = 0.20;
const CC_VECTOR_SUBFLOOR_CAP = 0.05;
// The fixed head the Probe 0 `head` capture sees, independent of `limit`.
const HEAD_WINDOW = 20;
// Vector hits lacking strong BM25 corroboration (absent from BM25 or ranked
// past `BM25_CORROBORATION_RANK`) are attenuated when their cosine falls below
// `minVecSim + MEDIOCRE_VECTOR_MARGIN` (0.50 at default): flat
// `WEAK_VECTOR_SCALE` at or below `minVecSim` (0.40), ramping smoothly up to
// 1.0 at 0.50. Strong semantic hits (>= 0.50) and BM25-corroborated hits
// (bm25Rank <= 20) keep full RRF weight.
// AGENTMEMORY_VECTOR_MIN_SIMILARITY=0 restores pure rank-only RRF.
const DEFAULT_VECTOR_MIN_SIMILARITY = 0.40;
const WEAK_VECTOR_SCALE = 0.25;
const BM25_CORROBORATION_RANK = 20;
const MEDIOCRE_VECTOR_MARGIN = 0.10;
// When no vector hit reaches strong semantic territory (`minVecSim + 0.06`,
// 0.46 at default), or when the BM25 and vector top-10 are completely disjoint
// (`top10Overlap === 0`) and `maxVectorScore < minVecSim + 0.15` (0.55),
// low-df exact covering matches (`df <= 50`) - or, if none cover every token,
// docs sharing >= 2 rare query tokens (`df <= 50`) - are promoted so mediocre
// vector hits cannot bury exact lexical matches.
const LEXICAL_COVERING_CAP = 50;
const COVERING_MAX_VECTOR_MARGIN = 0.06;
const DISJOINT_COVERING_MAX_VECTOR_MARGIN = 0.15;

function vectorMinSimilarity(): number {
  const raw = process.env["AGENTMEMORY_VECTOR_MIN_SIMILARITY"];
  const val = raw === undefined || raw === "" ? DEFAULT_VECTOR_MIN_SIMILARITY : Number(raw);
  return Number.isFinite(val) && val >= 0 ? val : DEFAULT_VECTOR_MIN_SIMILARITY;
}

type VectorLeg = Array<{ obsId: string; sessionId: string; score: number }>;

export class HybridSearch {
  constructor(
    private bm25: SearchIndex,
    private vector: VectorIndex | null,
    private embeddingProvider: EmbeddingProvider | null,
    private kv: StateKV,
    private bm25Weight = 0.4,
    private vectorWeight = 0.6,
    // RRF's rank constant. Larger K flattens the gap between adjacent
    // ranks further; smaller K sharpens it. Exposed so the flattening
    // can be tuned without a rebuild.
    private rrfK = envNumber("AGENTMEMORY_RRF_K", RRF_K),
  ) {}

  private candidateDepth(limit: number): number {
    // Each leg must be fetched to a DEPTH FLOOR, not to a multiple of the
    // caller's page size. With `limit * 2`, a document that is rank ~10 in
    // BM25 but rank ~70 in the vector leg falls outside the vector fetch at
    // small limits and forfeits its vector term entirely. Under RRF that is
    // unrecoverable: the vector term is worth up to 0.6/61 = 0.0098 while the
    // whole BM25 term tops out at 0.4/61 = 0.0066, so ANY doc present in both
    // legs outranks ANY doc present in one. Curated memories are exactly the
    // long, semantically diffuse documents that sit deep in the vector leg, so
    // they were systematically excluded at default limits — and results were
    // non-monotonic in `limit` (absent at limit 15, rank 5 at limit 60).
    //
    // Raising the floor is nearly free: VectorIndex.search scans every vector
    // regardless of `limit` (the argument only sizes the top-K heap), and
    // SearchIndex.search already walks every matching posting. Only the final
    // sort grows.
    //
    // This is a CANDIDATE POOL size, not a page size — the caller still gets
    // exactly `limit` rows. Set AGENTMEMORY_RETRIEVAL_DEPTH=0 to disable the
    // floor and restore the old `limit * 2` fetch. Not envNumber(), which
    // rejects 0 and would silently fall back to the default.
    const rawDepth = process.env.AGENTMEMORY_RETRIEVAL_DEPTH;
    const parsedDepth = rawDepth === undefined ? NaN : Number(rawDepth);
    const depthFloor =
      Number.isFinite(parsedDepth) && parsedDepth >= 0 ? parsedDepth : 100;
    return Math.max(limit * 2, depthFloor);
  }

  // `accept` filters resolved rows (the agent scope), which the indexes cannot
  // see. A filtered search therefore fetches each leg whole and walks the
  // fused pool in rank order until the page fills, so a scope whose rows rank
  // low still gets a full page; the work is bounded by the index size.
  async search(
    query: string,
    limit = 20,
    accept?: (observation: CompressedObservation) => boolean,
  ): Promise<HybridSearchResult[]> {
    const run = async (span?: import("../telemetry/otlp.js").SpanHandle): Promise<HybridSearchResult[]> => {
      const depth = this.candidateDepth(limit);
      const vector = this.vector;
      const provider = this.embeddingProvider;
      // Requested before the synchronous BM25 leg, so the network wait overlaps
      // it. The no-op catch keeps a rejection from going unhandled if the BM25
      // leg throws before the await below.
      let queryEmbedding: Promise<Float32Array> | null = null;
      if (vector && provider && vector.size > 0) {
        queryEmbedding = (async () => provider.embed(query))();
        queryEmbedding.catch(() => {});
      }
      const bm25Results = this.bm25.search(query, accept ? this.bm25.size : depth);

      let vectorResults: VectorLeg = [];
      let bm25OnlyFallback = false;
      if (vector && queryEmbedding) {
        try {
          vectorResults = vector.search(await queryEmbedding, accept ? vector.size : depth);
        } catch (err) {
          bm25OnlyFallback = true;
          logger.warn("hybrid search: query embed failed, BM25 only", {
            error: err instanceof Error ? err.message : String(err),
          });
        }
      }

      const scores = new Map<
        string,
        {
          bm25Rank: number;
          vectorRank: number;
          sessionId: string;
          bm25Score: number;
          vectorScore: number;
        }
      >();

      bm25Results.forEach((r, i) => {
        scores.set(r.obsId, {
          bm25Rank: i + 1,
          vectorRank: Infinity,
          sessionId: r.sessionId,
          bm25Score: r.score,
          vectorScore: 0,
        });
      });

      let overlapCount = 0;
      vectorResults.forEach((r, i) => {
        const existing = scores.get(r.obsId);
        if (existing) {
          overlapCount++;
          existing.vectorRank = i + 1;
          existing.vectorScore = r.score;
        } else {
          scores.set(r.obsId, {
            bm25Rank: Infinity,
            vectorRank: i + 1,
            sessionId: r.sessionId,
            bm25Score: 0,
            vectorScore: r.score,
          });
        }
      });

      let effectiveBm25W = this.bm25Weight;
      let effectiveVectorW = vectorResults.length > 0 ? this.vectorWeight : 0;
      const totalW = effectiveBm25W + effectiveVectorW;
      if (totalW > 0) {
        effectiveBm25W /= totalW;
        effectiveVectorW /= totalW;
      }

      const bm25Top10 = new Set(bm25Results.slice(0, 10).map((r) => r.obsId));
      let top10Overlap = 0;
      for (const r of vectorResults.slice(0, 10)) {
        if (bm25Top10.has(r.obsId)) top10Overlap++;
      }

      const fusionMode = getFusionMode();
      const maxBm25Score = bm25Results.length > 0 ? bm25Results[0].score : 0;
      const maxVectorScore = vectorResults.length > 0 ? vectorResults[0].score : 0;
      const minVecSim = vectorMinSimilarity();
      const mediocreCeiling = minVecSim + MEDIOCRE_VECTOR_MARGIN;
      const disjointCovering =
        top10Overlap === 0 && maxVectorScore < minVecSim + DISJOINT_COVERING_MAX_VECTOR_MARGIN;
      const coveringActive =
        minVecSim > 0 &&
        bm25Results.length > 0 &&
        vectorResults.length > 0 &&
        (maxVectorScore < minVecSim + COVERING_MAX_VECTOR_MARGIN || disjointCovering);

      let lexicalRescueHits: Set<string> | null = null;
      if (coveringActive) {
        const rawCovering = this.bm25.coveringDocs(query);
        if (rawCovering.size > 0 && rawCovering.size <= LEXICAL_COVERING_CAP) {
          lexicalRescueHits = rawCovering;
        } else if (rawCovering.size === 0 && disjointCovering) {
          const rareOverlap = this.bm25.rareTokenOverlapDocs(query, LEXICAL_COVERING_CAP, 2);
          if (rareOverlap.size > 0 && rareOverlap.size <= LEXICAL_COVERING_CAP) {
            lexicalRescueHits = rareOverlap;
          }
        }
      }

      const ccVectorFloor = minVecSim > 0 ? Math.max(0, minVecSim - CC_VECTOR_FLOOR_OFFSET) : 0;
      const ccVectorSpan = Math.max(maxVectorScore - ccVectorFloor, CC_VECTOR_MIN_SPAN);
      const normalizeVectorCc = (score: number): number => {
        if (!(score > 0)) return 0;
        if (ccVectorFloor <= 0) {
          return maxVectorScore > 0 ? Math.min(1, score / maxVectorScore) : 0;
        }
        if (score <= ccVectorFloor) {
          return (score / ccVectorFloor) * CC_VECTOR_SUBFLOOR_CAP;
        }
        return (
          CC_VECTOR_SUBFLOOR_CAP +
          (1 - CC_VECTOR_SUBFLOOR_CAP) * Math.min(1, (score - ccVectorFloor) / ccVectorSpan)
        );
      };

      let weakVectorAttenuated = 0;
      let exactCoveringBoosted = 0;

      // Default `cc` fuses zero-anchored BM25 and noise-floor anchored cosine
      // by weighted convex combination; `rrf` keeps reciprocal-rank fusion as
      // a rollback mode. Both share the weak/mediocre-vector noise guard and
      // rare exact/disjoint lexical rescue.
      const combined = Array.from(scores.entries()).map(([obsId, s]) => {
        let bm25Term: number;
        let vectorTerm: number;
        let coveringFloor: number;
        if (fusionMode === "cc") {
          const bm25Norm = maxBm25Score > 0 ? Math.max(0, s.bm25Score) / maxBm25Score : 0;
          bm25Term = effectiveBm25W * bm25Norm;
          vectorTerm = effectiveVectorW * normalizeVectorCc(s.vectorScore);
          coveringFloor = effectiveVectorW * bm25Norm;
        } else {
          bm25Term = effectiveBm25W * (1 / (this.rrfK + s.bm25Rank));
          vectorTerm = effectiveVectorW * (1 / (this.rrfK + s.vectorRank));
          coveringFloor = effectiveVectorW * (1 / (this.rrfK + s.bm25Rank));
        }
        if (s.bm25Rank < Infinity && lexicalRescueHits?.has(obsId)) {
          if (coveringFloor > vectorTerm) {
            vectorTerm = coveringFloor;
            exactCoveringBoosted++;
          }
        } else if (
          minVecSim > 0 &&
          s.vectorRank < Infinity &&
          s.bm25Rank > BM25_CORROBORATION_RANK &&
          s.vectorScore < mediocreCeiling
        ) {
          const scale =
            s.vectorScore <= minVecSim
              ? WEAK_VECTOR_SCALE
              : WEAK_VECTOR_SCALE +
                (1 - WEAK_VECTOR_SCALE) *
                  Math.pow((s.vectorScore - minVecSim) / MEDIOCRE_VECTOR_MARGIN, 2);
          vectorTerm *= scale;
          weakVectorAttenuated++;
        }
        return {
          obsId,
          sessionId: s.sessionId,
          bm25Score: s.bm25Score,
          vectorScore: s.vectorScore,
          combinedScore: bm25Term + vectorTerm,
        };
      }).filter((hit) => fusionMode !== "cc" || hit.combinedScore > 0);

      combined.sort((a, b) => b.combinedScore - a.combinedScore);

      // The rows resolve in rank order, so the first `limit` are the same at any
      // depth. Unfiltered, a capture in progress resolves the 20-row head it reads.
      const capturing = probeCaptureEnabled();
      const retrievalDepth = accept || !capturing ? limit : Math.max(limit, HEAD_WINDOW);
      const enriched = await this.enrichResults(combined, retrievalDepth, accept);

      // Probe 0 capture: the head. Unfiltered it is a fixed 20 rows, independent
      // of `limit`; filtered it is the page.
      if (capturing) {
        probeCapture(query, enriched.slice(0, HEAD_WINDOW).map((e) => e.observation.id));
      }

      const page = enriched.slice(0, limit);
      if (span) {
        const nowMs = Date.now();
        const agesDays = page
          .map((e) => {
            const ts = Date.parse(e.observation.timestamp ?? "");
            return Number.isFinite(ts) ? Math.max(0, (nowMs - ts) / 86_400_000) : NaN;
          })
          .filter((d) => Number.isFinite(d));

        span.setMeta("fusionMode", fusionMode);
        span.setMeta("candidateDepth", depth);
        span.setMeta("bm25Count", bm25Results.length);
        span.setMeta("vectorCount", vectorResults.length);
        span.setMeta("overlapCount", overlapCount);
        span.setMeta("top10Overlap", top10Overlap);
        span.setMeta("maxVectorScore", Number(maxVectorScore.toFixed(4)));
        span.setMeta("weakVectorAttenuated", weakVectorAttenuated);
        span.setMeta("exactCoveringBoosted", exactCoveringBoosted);
        span.setMeta("zeroResults", page.length === 0);
        span.setMeta("bm25OnlyFallback", bm25OnlyFallback);
        if (agesDays.length > 0) {
          span.setMeta("oldestResultAgeDays", Number(Math.max(...agesDays).toFixed(1)));
          span.setMeta("newestResultAgeDays", Number(Math.min(...agesDays).toFixed(1)));
        }
        if (page.length > 0) {
          span.setMeta("topCombinedScore", page[0].combinedScore);
          span.setMeta("topBm25Score", page[0].bm25Score);
          span.setMeta("topVectorScore", page[0].vectorScore);
        }
        if (bm25OnlyFallback) span.setLevel("WARNING", "query embed failed, BM25 only");
        span.setOutput({
          returnedCount: page.length,
          obsIds: page.map((e) => e.observation.id),
          bm25Top5Ids: bm25Results.slice(0, 5).map((r) => r.obsId),
          vectorTop5Ids: vectorResults.slice(0, 5).map((r) => r.obsId),
        });
      }
      return page;
    };

    if (!currentTraceContext()) return run();
    return withSpan(
      {
        name: "agentmemory.hybrid_search",
        type: "retriever",
        input: { query: redactText(query), limit },
      },
      (span) => run(span),
    );
  }

  private async enrichResults(
    results: Array<{
      obsId: string;
      sessionId: string;
      bm25Score: number;
      vectorScore: number;
      combinedScore: number;
    }>,
    limit: number,
    accept?: (observation: CompressedObservation) => boolean,
  ): Promise<HybridSearchResult[]> {
    // Rows that do not resolve (deleted, or replaced but still indexed after a
    // failed reindex) or that `accept` turns down are skipped and backfilled.
    const page = await fillPage(this.kv, results, limit, accept ? (hit) => accept(hit.observation) : undefined);
    return page.map(({ item, hit }) => ({
      observation: hit.observation,
      bm25Score: item.bm25Score,
      vectorScore: item.vectorScore,
      combinedScore: item.combinedScore,
      sessionId: item.sessionId,
    }));
  }
}
