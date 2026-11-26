import type { Chunk, RagProvider, SearchHit } from '../types.ts';
import type { SqliteRagStore } from '../store/sqliteStore.ts';
import {
  cosineSimilarity,
  extractEntities,
  tokenize,
  unpackFloat32,
} from '../utils/text.ts';
import { runPersonalizedPageRank } from './pprGraph.ts';
import { rerankWithMaxSim } from './maxSimReranker.ts';

export interface RetrieveParams {
  query: string;
  topK: number;
  enableGraphExpansion: boolean;
  usePPR?: boolean;
  useMaxSim?: boolean;
  asOf?: string;
  namespace?: string;
}

const CANDIDATE_LIMIT = 80;
const RERANK_POOL_LIMIT = 40;
const RRF_K = 30;

/**
 * Indexed Hybrid Retriever (Siftline):
 * 1. SQLite FTS5 BM25F fielded retrieval (top-80)
 * 2. Float32 BLOB dense vector cosine similarity (top-80)
 * 3. HippoRAG-2 Sparse Personalized PageRank over entity-passage + synonymy graph (top-80)
 * Merged via Reciprocal Rank Fusion (RRF), reranked with Token-Space ColBERT-Lite MaxSim,
 * with gentle temporal penalty when `asOf` precedes chunk validity/update dates.
 */
export class HybridRetriever {
  private readonly store: SqliteRagStore;
  private readonly provider: RagProvider;

  constructor(store: SqliteRagStore, provider: RagProvider) {
    this.store = store;
    this.provider = provider;
  }

  async search(params: RetrieveParams): Promise<SearchHit[]> {
    const queryTokens = tokenize(params.query);
    const querySet = new Set(queryTokens);

    // 1. FTS5 BM25F candidate generation (no full-table chunk scan)
    const ftsResults = this.store.searchFts(params.query, CANDIDATE_LIMIT, params.namespace);
    const bm25Map = new Map<string, number>();
    for (const r of ftsResults) {
      bm25Map.set(r.chunkId, r.bm25Score);
    }

    // 2. Dense vector candidate scan over lightweight Float32 chunk vector rows
    const vectorRows = this.store.getAllChunkVectors(params.namespace);
    if (vectorRows.length === 0 && ftsResults.length === 0) return [];

    const queryVec = await this.provider.embed(params.query);
    const vecRanked: Array<{ id: string; score: number }> = [];

    for (const row of vectorRows) {
      const vec =
        row.embedding.length > 0
          ? row.embedding
          : row.embeddingDim > 0
            ? unpackFloat32(undefined)
            : [];
      const sim = Math.max(0, cosineSimilarity(queryVec, vec));
      if (sim > 0.05) {
        vecRanked.push({ id: row.id, score: sim });
      }
    }
    vecRanked.sort((a, b) => b.score - a.score);
    const topVecCandidates = vecRanked.slice(0, CANDIDATE_LIMIT);
    const vecMap = new Map<string, number>();
    for (const item of topVecCandidates) {
      vecMap.set(item.id, item.score);
    }

    // 3. HippoRAG-2 Sparse Personalized PageRank (gated by enableGraphExpansion && usePPR !== false)
    const runPpr = params.enableGraphExpansion && params.usePPR !== false;
    const pprRawMap = runPpr
      ? runPersonalizedPageRank(this.store.getGraphData(params.namespace), params.query).chunkScores
      : new Map<string, number>();

    const pprRanked = [...pprRawMap.entries()]
      .filter(([, score]) => score > 0)
      .sort((a, b) => b[1] - a[1])
      .slice(0, CANDIDATE_LIMIT);

    const pprMap = new Map<string, number>(pprRanked);
    const maxPpr = pprRanked[0]?.[1] ?? 0;

    // 4. Fetch full chunk payloads ONLY for the union of candidate IDs
    const candidateIdSet = new Set<string>([
      ...bm25Map.keys(),
      ...vecMap.keys(),
      ...pprMap.keys(),
    ]);
    if (candidateIdSet.size === 0) return [];

    const candidateChunks = this.store.getChunksByIds([...candidateIdSet]);
    if (candidateChunks.length === 0) return [];

    // 5. Build independent per-signal ranks for Reciprocal Rank Fusion
    const bm25Order = [...bm25Map.entries()]
      .filter(([, s]) => s > 0)
      .sort((a, b) => b[1] - a[1]);
    const bm25Rank = new Map<string, number>();
    bm25Order.forEach(([id], i) => bm25Rank.set(id, i + 1));

    const vecRank = new Map<string, number>();
    topVecCandidates.forEach((item, i) => vecRank.set(item.id, i + 1));

    const pprRank = new Map<string, number>();
    pprRanked.forEach(([id], i) => pprRank.set(id, i + 1));

    const maxBm25 = Math.max(4.0, bm25Order[0]?.[1] ?? 0);

    let hits: SearchHit[] = candidateChunks.map((chunk) => {
      const bm25Score = bm25Map.get(chunk.id) ?? 0;
      const vectorScore = vecMap.get(chunk.id) ?? 0;
      const pprScore = pprMap.get(chunk.id) ?? 0;
      const graphBoost = maxPpr > 0 ? pprScore / maxPpr : 0;

      const rBm25 = bm25Score > 0 ? 1 / (RRF_K + (bm25Rank.get(chunk.id) ?? 999)) : 0;
      const rVec = vectorScore > 0.05 ? 1 / (RRF_K + (vecRank.get(chunk.id) ?? 999)) : 0;
      const rPpr = pprScore > 0 ? 0.65 / (RRF_K + (pprRank.get(chunk.id) ?? 999)) : 0;
      const rrfScore = rBm25 + rVec + rPpr;

      const chunkTokenSet = new Set(chunk.tokens);
      const matchedTerms: string[] = [];
      for (const qt of querySet) {
        if (chunkTokenSet.has(qt)) {
          matchedTerms.push(qt);
        }
      }

      const normBm25 = Math.min(1, bm25Score / maxBm25);
      const lexicalCoverage = querySet.size > 0 ? matchedTerms.length / querySet.size : 0;

      const preScore =
        Math.min(1, rrfScore * 14) * 0.35 +
        normBm25 * 0.22 +
        vectorScore * 0.20 +
        graphBoost * 0.10 +
        lexicalCoverage * 0.08 +
        chunk.authority * 0.05;

      return {
        chunk,
        bm25Score: Number(bm25Score.toFixed(4)),
        vectorScore: Number(vectorScore.toFixed(4)),
        graphBoost: Number(graphBoost.toFixed(4)),
        rrfScore: Number(rrfScore.toFixed(5)),
        finalScore: Number(preScore.toFixed(4)),
        matchedTerms,
        pprScore: Number(pprScore.toFixed(4)),
      };
    });

    hits.sort((a, b) => b.finalScore - a.finalScore);

    // 6. Token-Space ColBERT-Lite MaxSim late-interaction reranking over top-40
    if (params.useMaxSim !== false) {
      hits = rerankWithMaxSim(params.query, hits, {
        maxCandidates: RERANK_POOL_LIMIT,
      });
    }

    // 7. Gentle temporal penalty when `asOf` is supplied
    if (params.asOf) {
      const asOfDay = params.asOf.slice(0, 10);
      hits = hits.map((hit) => {
        const penalty = computeAsOfPenalty(hit.chunk, asOfDay);
        if (penalty >= 1) return hit;
        return {
          ...hit,
          finalScore: Number((hit.finalScore * penalty).toFixed(4)),
        };
      });
      hits.sort((a, b) => b.finalScore - a.finalScore);
    }

    return hits.slice(0, params.topK);
  }

  /**
   * Expands top hits with immediate sibling (prev/next) chunks plus top
   * PPR/entity-linked neighbor chunks without scanning the full chunks table.
   */
  expandContext(hits: SearchHit[], maxExtra = 3, namespace?: string): SearchHit[] {
    if (hits.length === 0 || maxExtra <= 0) return hits;

    const existingIds = new Set(hits.map((h) => h.chunk.id));
    const siblingCandidates: Array<{ id: string; parent: SearchHit }> = [];
    const seenCandidates = new Set<string>();

    for (const hit of hits) {
      for (const nid of [hit.chunk.prevChunkId, hit.chunk.nextChunkId]) {
        if (nid && !existingIds.has(nid) && !seenCandidates.has(nid)) {
          seenCandidates.add(nid);
          siblingCandidates.push({ id: nid, parent: hit });
        }
      }
    }

    // Collect top PPR / entity-linked neighbor chunks seeded from hit entities
    const seedTextParts: string[] = [];
    for (const hit of hits.slice(0, 4)) {
      for (const ent of hit.chunk.entities) {
        seedTextParts.push(ent);
      }
      for (const ent of extractEntities(hit.chunk.headingPath.join(' '))) {
        seedTextParts.push(ent);
      }
    }

    const pprCandidates: Array<{ id: string; pprScore: number; parent: SearchHit }> = [];
    if (seedTextParts.length > 0) {
      const graphData = this.store.getGraphData(namespace ?? hits[0]?.chunk.namespace);
      const pprRes = runPersonalizedPageRank(graphData, seedTextParts.join(' '));
      const topParent = hits[0];
      const sortedPpr = [...pprRes.chunkScores.entries()]
        .filter(([id, score]) => score > 0 && !existingIds.has(id) && !seenCandidates.has(id))
        .sort((a, b) => b[1] - a[1])
        .slice(0, maxExtra * 2);

      for (const [id, pprScore] of sortedPpr) {
        seenCandidates.add(id);
        pprCandidates.push({ id, pprScore, parent: topParent });
      }
    }

    // Interleave siblings and PPR/entity-linked neighbors up to maxExtra
    const selectedOrder: Array<{
      id: string;
      kind: 'sibling' | 'ppr';
      parent: SearchHit;
      pprScore: number;
    }> = [];

    const sibTarget = Math.ceil(maxExtra / 2);
    for (const sib of siblingCandidates.slice(0, sibTarget)) {
      selectedOrder.push({ id: sib.id, kind: 'sibling', parent: sib.parent, pprScore: 0 });
    }
    for (const ppr of pprCandidates) {
      if (selectedOrder.length >= maxExtra) break;
      selectedOrder.push({ id: ppr.id, kind: 'ppr', parent: ppr.parent, pprScore: ppr.pprScore });
    }
    for (const sib of siblingCandidates.slice(sibTarget)) {
      if (selectedOrder.length >= maxExtra) break;
      selectedOrder.push({ id: sib.id, kind: 'sibling', parent: sib.parent, pprScore: 0 });
    }

    if (selectedOrder.length === 0) return hits;

    const fetchedChunks = this.store.getChunksByIds(selectedOrder.map((c) => c.id));
    const chunkById = new Map<string, Chunk>(fetchedChunks.map((c) => [c.id, c]));
    const maxExtraPpr = Math.max(
      0.0001,
      ...pprCandidates.map((p) => p.pprScore)
    );

    const extras: SearchHit[] = [];
    for (const item of selectedOrder) {
      const neighbor = chunkById.get(item.id);
      if (!neighbor) continue;
      existingIds.add(neighbor.id);

      const isSib = item.kind === 'sibling';
      const boost = isSib ? 0.75 : Number(Math.min(1, item.pprScore / maxExtraPpr).toFixed(4));
      const scoreFactor = isSib ? 0.72 : 0.68;

      extras.push({
        chunk: neighbor,
        bm25Score: Number((item.parent.bm25Score * 0.5).toFixed(4)),
        vectorScore: Number((item.parent.vectorScore * 0.6).toFixed(4)),
        graphBoost: boost,
        rrfScore: Number((item.parent.rrfScore * 0.6).toFixed(5)),
        finalScore: Number((item.parent.finalScore * scoreFactor).toFixed(4)),
        matchedTerms: item.parent.matchedTerms,
        ...(item.pprScore > 0 ? { pprScore: Number(item.pprScore.toFixed(4)) } : {}),
      });
    }

    return [...hits, ...extras];
  }
}

function computeAsOfPenalty(chunk: Chunk, asOfDay: string): number {
  const updatedDay = chunk.updatedAt.slice(0, 10);
  const validFromDay = (chunk.validFrom ?? chunk.updatedAt).slice(0, 10);

  if (updatedDay > asOfDay || validFromDay > asOfDay) {
    return 0.45;
  }
  if (chunk.validTo && chunk.validTo.slice(0, 10) < asOfDay) {
    return 0.65;
  }
  return 1.0;
}
