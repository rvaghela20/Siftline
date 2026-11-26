export type ProviderKind = 'local' | 'gemini' | 'openai' | 'ollama';

export type QueryTier = 'DIRECT_FACT' | 'MULTI_HOP' | 'TEMPORAL_AUDIT';

export interface QueryPlan {
  tier: QueryTier;
  asOfDate: string | null;
  topK: number;
  usePPR: boolean;
  useDecomposition: boolean;
  maxCorrections: number;
  reasoning: string;
}

export type FactPolarity = 'affirm' | 'negate';

export interface BiTemporalFact {
  id: string;
  subject: string;
  predicate: string;
  objectValue: string;
  numericValue: number | null;
  unit: string | null;
  polarity: FactPolarity;
  validAt: string;
  invalidAt: string | null;
  createdAt: string;
  expiredAt: string | null;
  authority: number;
  docId: string;
  chunkId: string;
  supersededBy: string | null;
  sourceSentence?: string;
  namespace?: string;
}

export type GraphNodeKind = 'entity' | 'chunk';
export type GraphEdgeType = 'mentions' | 'cooccurs' | 'synonym' | 'fact';

export interface GraphNode {
  id: string;
  kind: GraphNodeKind;
  label: string;
  embedding?: number[];
}

export interface GraphEdge {
  src: string;
  dst: string;
  edgeType: GraphEdgeType;
  weight: number;
  chunkId: string | null;
}

export interface RiskCoveragePoint {
  minConfidence: number;
  coverage: number;
  risk: number;
  answeredCount: number;
  errorCount: number;
}

export interface EvalMetrics {
  totalCases: number;
  answerableCases: number;
  unanswerableCases: number;
  recallAt3: number;
  recallAt5: number;
  mrrAt5: number;
  ndcgAt5: number;
  faithfulness: number;
  answerTokenF1: number;
  abstentionF1: number;
  supersessionAccuracy: number;
  p50LatencyMs: number;
  p95LatencyMs: number;
  riskCoverageSweep?: RiskCoveragePoint[];
}

export interface DocumentInput {
  id?: string;
  title: string;
  content: string;
  source: string;
  updatedAt?: string;
  authority?: number; // 0..1, higher overrides stale/low-trust sources
  tags?: string[];
  contextualPrefix?: string;
  validFrom?: string;
  validTo?: string;
  embeddingModel?: string;
  namespace?: string;
  forceReindex?: boolean;
}

export interface StoredDocument {
  id: string;
  title: string;
  source: string;
  updatedAt: string;
  authority: number;
  tags: string[];
  chunkCount: number;
  ingestedAt: string;
  validFrom?: string | null;
  validTo?: string | null;
  namespace?: string;
  contentHash?: string;
  ingestStatus?: 'created' | 'updated' | 'unchanged';
}

export interface Chunk {
  id: string;
  docId: string;
  docTitle: string;
  source: string;
  updatedAt: string;
  authority: number;
  index: number;
  headingPath: string[];
  text: string;
  entities: string[];
  tokens: string[];
  embedding: number[];
  prevChunkId: string | null;
  nextChunkId: string | null;
  contextualPrefix?: string;
  validFrom?: string | null;
  validTo?: string | null;
  embeddingModel?: string;
  embeddingDim?: number;
  namespace?: string;
}

export interface SearchHit {
  chunk: Chunk;
  bm25Score: number;
  vectorScore: number;
  graphBoost: number;
  rrfScore: number;
  finalScore: number;
  matchedTerms: string[];
  maxSimScore?: number;
  pprScore?: number;
}

export type RetrievalVerdict = 'CORRECT' | 'AMBIGUOUS' | 'INCORRECT';

export interface ContradictionNote {
  topic: string;
  chunkAId: string;
  chunkBId: string;
  summary: string;
  resolution: string;
}

export interface RetrievalGrade {
  verdict: RetrievalVerdict;
  confidence: number; // 0..1
  coverageRatio: number; // fraction of query concepts covered
  keptChunkIds: string[];
  droppedChunkIds: string[];
  missingConcepts: string[];
  contradictions: ContradictionNote[];
  reasoning: string;
}

export interface ClaimVerification {
  sentence: string;
  supported: boolean;
  supportScore: number; // 0..1
  supportingChunkIds: string[];
  issue?: string;
}

export interface GroundednessReport {
  overallScore: number; // 0..1
  claims: ClaimVerification[];
  unsupportedCount: number;
  repaired: boolean;
}

export interface CorrectionIteration {
  iteration: number;
  phase: 'initial_retrieval' | 'query_reformulation' | 'graph_expansion' | 'answer_repair';
  queriesRun: string[];
  hitsFound: number;
  verdict: RetrievalVerdict;
  confidence: number;
  actionsTaken: string[];
}

export interface RagQueryOptions {
  topK?: number;
  maxCorrections?: number;
  minConfidence?: number;
  enableGraphExpansion?: boolean;
  strictGrounding?: boolean;
  asOf?: string;
  usePPR?: boolean;
  useMaxSim?: boolean;
  namespace?: string;
}

export interface Citation {
  ref: string; // e.g. "[1]"
  chunkId: string;
  docId: string;
  docTitle: string;
  source: string;
  headingPath: string[];
  updatedAt: string;
  snippet: string;
  score: number;
}

export interface RagResponse {
  query: string;
  answer: string;
  abstained: boolean;
  finalVerdict: RetrievalVerdict;
  confidence: number;
  groundedness: GroundednessReport;
  contradictions: ContradictionNote[];
  citations: Citation[];
  iterations: CorrectionIteration[];
  providerUsed: ProviderKind;
  durationMs: number;
  queryTier?: QueryTier;
  supersededFacts?: BiTemporalFact[];
  namespace?: string;
}

export interface ProviderConfig {
  kind: ProviderKind;
  apiKey?: string;
  model?: string;
  embeddingModel?: string;
  baseUrl?: string;
}

export interface RagProvider {
  readonly kind: ProviderKind;
  readonly label: string;
  embed(text: string): Promise<number[]>;
  embedBatch(texts: string[]): Promise<number[][]>;
  decomposeAndReformulate(
    query: string,
    missingConcepts: string[],
    priorQueries: string[]
  ): Promise<string[]>;
  synthesizeAnswer(params: {
    query: string;
    evidence: SearchHit[];
    contradictions: ContradictionNote[];
    strictGrounding: boolean;
    repairFeedback?: string[];
  }): Promise<string>;
}
