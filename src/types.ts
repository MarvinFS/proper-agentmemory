export interface CompressedObservation {
  id: string;
  sessionId: string;
  timestamp: string;
  title: string;
  facts: string[];
  narrative: string;
  concepts: string[];
  files: string[];
  agentId?: string;
  memoryType?: Memory["type"];
}

export interface Memory {
  id: string;
  createdAt: string;
  updatedAt: string;
  type: "pattern" | "preference" | "architecture" | "bug" | "workflow" | "fact";
  title: string;
  content: string;
  concepts: string[];
  files: string[];
  strength?: number;
  version: number;
  supersedes?: string[];
  isLatest: boolean;
  agentId?: string;
  project?: string;
  // Older builds wrote this; new memories do not carry it. A row's first
  // session id, when it has one, is the sessionId its index documents carry.
  sessionIds?: string[];
}

export interface FunctionMetrics {
  functionId: string;
  totalCalls: number;
}

export interface HealthSnapshot {
  memory: {
    heapUsed: number;
    heapTotal: number;
    // absent on snapshots stored by builds that predate the field
    heapLimit?: number;
    rss: number;
    external: number;
  };
  cpu: { userMicros: number; systemMicros: number; percent: number };
  eventLoopLagMs: number;
  uptimeSeconds: number;
  kvConnectivity?: { status: string; latencyMs?: number; error?: string };
  status: "healthy" | "degraded" | "critical";
  alerts: string[];
  notes?: string[];
}

export interface EmbeddingProvider {
  name: string;
  dimensions: number;
  // A query embed, on the interactive budget; embedBatch uses the total budget.
  embed(text: string): Promise<Float32Array>;
  embedBatch(texts: string[]): Promise<Float32Array[]>;
}

// The embedding server's model revision the stored vectors were built with
// (KV.embeddingMeta, key "revision").
export interface EmbeddingRevisionRecord {
  revision: string;
  adoptedAt: string;
}

export interface HybridSearchResult {
  observation: CompressedObservation;
  bm25Score: number;
  vectorScore: number;
  combinedScore: number;
  sessionId: string;
}

export interface CompactSearchResult {
  obsId: string;
  title: string;
  memoryType?: Memory["type"];
  score: number;
  timestamp: string;
}

export interface ExpandedMemoryResult {
  obsId: string;
  title: string;
  memoryType: Memory["type"];
  timestamp: string;
  content: string;
  concepts: string[];
  files: string[];
  project?: string;
  agentId?: string;
}

export interface CompactLessonResult {
  lessonId: string;
  content: string;
  confidence: number;
  score: number;
  similarity?: number;
  lexical?: boolean;
  createdAt: string;
  project?: string;
  tags: string[];
}

export interface ExpandedLessonResult {
  lessonId: string;
  content: string;
  context: string;
  confidence: number;
  reinforcements: number;
  createdAt: string;
  updatedAt: string;
  project?: string;
  tags: string[];
}

export interface EmbeddingConfig {
  bm25Weight: number;
  vectorWeight: number;
}

export interface Lesson {
  id: string;
  content: string;
  context: string;
  confidence: number;
  reinforcements: number;
  project?: string;
  tags: string[];
  createdAt: string;
  updatedAt: string;
  lastReinforcedAt?: string;
  deleted?: boolean;
}

export interface DiagnosticCheck {
  name: string;
  category: string;
  status: "pass" | "warn" | "fail";
  message: string;
  fixable: boolean;
}
