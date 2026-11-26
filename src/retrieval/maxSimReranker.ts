import type { Chunk, SearchHit } from '../types.ts';
import { fnv1aHash, tokenize } from '../utils/text.ts';

export interface MaxSimOptions {
  maxCandidates?: number;
  proximityWeight?: number;
  windowSize?: number;
  matchThreshold?: number;
}

const TOKEN_VEC_DIM = 64;
const MAX_CACHE_SIZE = 12000;

const GENERIC_QUERY_TOKENS = new Set([
  'current', 'currently', 'latest', 'work', 'works', 'working', 'use', 'used',
  'using', 'setting', 'settings', 'config', 'configuration', 'configure',
  'value', 'values', 'detail', 'details', 'explain', 'describe', 'tell',
  'compare', 'comparison', 'difference', 'between', 'interact', 'interacts',
  'interaction', 'relationship', 'happen', 'happens', 'affect', 'affects',
  'impact', 'impacts', 'mode', 'modes', 'new', 'old', 'still',
]);

const tokenVectorCache = new Map<string, Float32Array>();

function projectTokenFeature(vec: Float32Array, feature: string, weight: number): void {
  const h1 = fnv1aHash(feature, 2166136261);
  const h2 = fnv1aHash(feature, 16777619);
  const idx = h1 % TOKEN_VEC_DIM;
  const sign = (h2 & 1) === 0 ? 1 : -1;
  vec[idx] += sign * weight;
}

/**
 * Computes a normalized 64-dim multi-scale hash vector for a single token
 * using word stem + character 3-gram and 4-gram features.
 * Numeric/version/unit literals use dual exact hashes to avoid unit bleed (e.g. 45s vs 45ms).
 */
export function computeTokenHashVector(token: string): Float32Array {
  const norm = token.toLowerCase().trim();
  const cached = tokenVectorCache.get(norm);
  if (cached) return cached;

  const vec = new Float32Array(TOKEN_VEC_DIM);
  if (!norm) return vec;

  const isNumericOrVersion = /^\d|^v\d+(?:\.\d+)+$/i.test(norm);
  if (isNumericOrVersion) {
    projectTokenFeature(vec, `num1:${norm}`, 1.0);
    projectTokenFeature(vec, `num2:${norm}`, 1.0);
  } else {
    projectTokenFeature(vec, `stem:${norm}`, 1.0);

    if (norm.length >= 3) {
      for (let i = 0; i <= norm.length - 3; i++) {
        projectTokenFeature(vec, `c3:${norm.slice(i, i + 3)}`, 0.35);
        if (i <= norm.length - 4) {
          projectTokenFeature(vec, `c4:${norm.slice(i, i + 4)}`, 0.45);
        }
      }
    }
  }

  let sumSq = 0;
  for (let i = 0; i < TOKEN_VEC_DIM; i++) {
    sumSq += vec[i] * vec[i];
  }
  const invNorm = sumSq > 0 ? 1 / Math.sqrt(sumSq) : 0;
  if (invNorm > 0) {
    for (let i = 0; i < TOKEN_VEC_DIM; i++) {
      vec[i] *= invNorm;
    }
  }

  if (tokenVectorCache.size >= MAX_CACHE_SIZE) {
    tokenVectorCache.clear();
  }
  tokenVectorCache.set(norm, vec);
  return vec;
}

function dot64(a: Float32Array, b: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < TOKEN_VEC_DIM; i++) {
    sum += a[i] * b[i];
  }
  return sum;
}

function buildQueryTokenWeights(
  query: string,
  candidates: Chunk[]
): Array<{ token: string; vec: Float32Array; weight: number }> {
  const rawTokens = tokenize(query);
  const uniqueTokens: string[] = [];
  const seen = new Set<string>();

  for (const tok of rawTokens) {
    if (!seen.has(tok)) {
      seen.add(tok);
      uniqueTokens.push(tok);
    }
  }
  if (uniqueTokens.length === 0) return [];

  const nDocs = Math.max(1, candidates.length);
  const dfMap = new Map<string, number>();
  for (const qt of uniqueTokens) {
    dfMap.set(qt, 0);
  }

  for (const chunk of candidates) {
    const chunkSet = new Set(chunk.tokens);
    for (const qt of uniqueTokens) {
      if (chunkSet.has(qt)) {
        dfMap.set(qt, (dfMap.get(qt) ?? 0) + 1);
      }
    }
  }

  return uniqueTokens.map((tok) => {
    const df = dfMap.get(tok) ?? 0;
    const baseIdf = Math.log(1 + (nDocs - df + 0.5) / (df + 0.5));
    const specificityBoost = /\d/.test(tok) ? 1.35 : tok.length >= 6 ? 1.15 : 1.0;
    const fillerFactor = GENERIC_QUERY_TOKENS.has(tok) ? 0.45 : 1.0;
    const weight = Math.max(0.15, baseIdf * specificityBoost * fillerFactor);
    return {
      token: tok,
      vec: computeTokenHashVector(tok),
      weight,
    };
  });
}

function getOrderedChunkTokens(chunk: Chunk): string[] {
  if (chunk.tokens.length > 0) return chunk.tokens;
  return tokenize(`${chunk.headingPath.join(' ')} ${chunk.text}`);
}

export function scoreChunkMaxSim(
  queryTokens: Array<{ token: string; vec: Float32Array; weight: number }>,
  chunk: Chunk,
  proximityWeight = 0.12,
  windowSize = 6,
  matchThreshold = 0.62
): number {
  if (queryTokens.length === 0) return 0;
  const docTokens = getOrderedChunkTokens(chunk);
  if (docTokens.length === 0) return 0;

  const docVecs = docTokens.map((tok) => computeTokenHashVector(tok));
  const qCount = queryTokens.length;
  const bestPerQuery = new Float64Array(qCount);
  const matchedQueryIndexPerDoc = new Int32Array(docTokens.length).fill(-1);

  for (let j = 0; j < docTokens.length; j++) {
    const dTok = docTokens[j];
    const dVec = docVecs[j];
    let bestQForDocTok = -1;
    let bestSimForDocTok = matchThreshold;

    for (let i = 0; i < qCount; i++) {
      const q = queryTokens[i];
      const sim = dTok === q.token ? 1.0 : Math.max(0, dot64(q.vec, dVec));
      if (sim > bestPerQuery[i]) {
        bestPerQuery[i] = sim;
      }
      if (sim >= bestSimForDocTok) {
        bestSimForDocTok = sim;
        bestQForDocTok = i;
      }
    }

    matchedQueryIndexPerDoc[j] = bestQForDocTok;
  }

  let totalWeight = 0;
  let weightedMaxSim = 0;
  for (let i = 0; i < qCount; i++) {
    const w = queryTokens[i].weight;
    totalWeight += w;
    weightedMaxSim += w * bestPerQuery[i];
  }
  if (totalWeight <= 0) return 0;

  const softMaxSim = weightedMaxSim / totalWeight;

  // 6-token sliding window phrase-proximity bonus when >= 2 distinct query tokens co-occur closely
  let bestWindowProx = 0;
  if (qCount >= 2 && proximityWeight > 0) {
    const winCounts = new Int32Array(qCount);
    let distinctInWindow = 0;
    let windowWeightSum = 0;

    const effectiveWin = Math.min(windowSize, docTokens.length);
    for (let j = 0; j < docTokens.length; j++) {
      const enterQ = matchedQueryIndexPerDoc[j];
      if (enterQ >= 0) {
        if (winCounts[enterQ] === 0) {
          distinctInWindow++;
          windowWeightSum += queryTokens[enterQ].weight;
        }
        winCounts[enterQ]++;
      }

      if (j >= effectiveWin) {
        const leaveQ = matchedQueryIndexPerDoc[j - effectiveWin];
        if (leaveQ >= 0) {
          winCounts[leaveQ]--;
          if (winCounts[leaveQ] === 0) {
            distinctInWindow--;
            windowWeightSum -= queryTokens[leaveQ].weight;
          }
        }
      }

      if (distinctInWindow >= 2) {
        const prox = windowWeightSum / totalWeight;
        if (prox > bestWindowProx) {
          bestWindowProx = prox;
        }
      }
    }
  }

  const combined = (softMaxSim + proximityWeight * bestWindowProx) / (1 + proximityWeight);
  return Math.max(0, Math.min(1, combined));
}

/**
 * Token-Space ColBERT-Lite MaxSim late-interaction reranker over top-N candidates.
 * Populates `maxSimScore` on each reranked hit and returns candidates sorted by updated `finalScore`.
 */
export function rerankWithMaxSim(
  query: string,
  hits: SearchHit[],
  options: MaxSimOptions = {}
): SearchHit[] {
  if (hits.length === 0) return [];

  const maxCandidates = Math.max(1, options.maxCandidates ?? 40);
  const proximityWeight = options.proximityWeight ?? 0.12;
  const windowSize = Math.max(2, options.windowSize ?? 6);
  const matchThreshold = options.matchThreshold ?? 0.62;

  const head = hits.slice(0, maxCandidates);
  const tail = hits.slice(maxCandidates);

  const queryTokens = buildQueryTokenWeights(
    query,
    head.map((h) => h.chunk)
  );
  if (queryTokens.length === 0) return hits;

  const rerankedHead = head.map((hit) => {
    const maxSimScore = scoreChunkMaxSim(
      queryTokens,
      hit.chunk,
      proximityWeight,
      windowSize,
      matchThreshold
    );
    const blended = hit.finalScore * 0.62 + maxSimScore * 0.38;
    return {
      ...hit,
      maxSimScore: Number(maxSimScore.toFixed(4)),
      finalScore: Number(blended.toFixed(4)),
    };
  });

  rerankedHead.sort((a, b) => b.finalScore - a.finalScore);
  return [...rerankedHead, ...tail];
}
