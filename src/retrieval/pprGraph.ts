import type { GraphEdge, GraphNode } from '../types.ts';
import {
  cosineSimilarity,
  extractEntities,
  fnv1aHash,
  normalizeVector,
  splitCamelCase,
  tokenize,
} from '../utils/text.ts';

export interface PprOptions {
  damping?: number;
  iterations?: number;
  degreeAlpha?: number;
  similarityThreshold?: number;
  maxSeeds?: number;
}

export interface PprResult {
  chunkScores: Map<string, number>;
  seedEntities: Map<string, number>;
  entityScores: Map<string, number>;
}

const GENERIC_SEED_TERMS = new Set([
  'current', 'currently', 'latest', 'work', 'works', 'working', 'use', 'used',
  'using', 'setting', 'settings', 'config', 'configuration', 'configure',
  'value', 'values', 'detail', 'details', 'explain', 'describe', 'tell',
  'compare', 'comparison', 'difference', 'between', 'interact', 'interacts',
  'interaction', 'relationship', 'happen', 'happens', 'affect', 'affects',
  'impact', 'impacts', 'mode', 'modes', 'new', 'old', 'still', 'enable',
  'enabled', 'replace', 'replaced', 'change', 'changed', 'policy', 'policies',
]);

const EDGE_TYPE_MULTIPLIER: Record<GraphEdge['edgeType'], number> = {
  fact: 1.2,
  mentions: 1.0,
  synonym: 0.9,
  cooccurs: 0.65,
};

function normalizeEntityKey(raw: string): string {
  return raw.toLowerCase().replace(/\s+/g, ' ').trim();
}

function normalizeSnakeKey(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[`'"]/g, '')
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
}

function projectHashFeature(vec: number[], feature: string, weight: number, dim: number): void {
  const h1 = fnv1aHash(feature, 2166136261);
  const h2 = fnv1aHash(feature, 16777619);
  const idx = h1 % dim;
  const sign = (h2 & 1) === 0 ? 1 : -1;
  vec[idx] += sign * weight;
}

/**
 * Mirrors SqliteRagStore's entity vector projection at an arbitrary embedding dimension
 * so query entities/tokens can be compared against stored entity node embeddings.
 */
function computeEntityQueryVector(label: string, dim: number): number[] {
  const vec = new Array<number>(dim).fill(0);
  const tokens = tokenize(label);
  for (const tok of tokens) {
    projectHashFeature(vec, `w:${tok}`, 1.0, dim);
  }
  const compact = label.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  for (let i = 0; i <= compact.length - 3; i++) {
    const g3 = compact.slice(i, i + 3);
    if (g3.trim().length >= 2) {
      projectHashFeature(vec, `c3:${g3}`, 0.45, dim);
    }
    if (i <= compact.length - 4) {
      const g4 = compact.slice(i, i + 4);
      if (g4.trim().length >= 3) {
        projectHashFeature(vec, `c4:${g4}`, 0.45, dim);
      }
    }
  }
  return normalizeVector(vec);
}

interface QueryCandidateTerm {
  raw: string;
  norm: string;
  snake: string;
  weight: number;
}

function extractQueryCandidateTerms(query: string): QueryCandidateTerm[] {
  const seen = new Map<string, QueryCandidateTerm>();

  const addTerm = (raw: string, weight: number): void => {
    const norm = normalizeEntityKey(raw);
    if (norm.length < 2 || GENERIC_SEED_TERMS.has(norm)) return;
    const snake = normalizeSnakeKey(raw);
    const prev = seen.get(norm);
    if (!prev || weight > prev.weight) {
      seen.set(norm, { raw, norm, snake, weight });
    }
  };

  for (const ent of extractEntities(query)) {
    addTerm(ent, 1.0);
  }

  const tokens = tokenize(query);
  for (const tok of tokens) {
    if (tok.length >= 2 && !GENERIC_SEED_TERMS.has(tok)) {
      addTerm(tok, 0.85);
    }
  }

  const rawWords = splitCamelCase(query)
    .map((w) => w.replace(/[`'"]/g, '').replace(/^[^A-Za-z0-9]+|[^A-Za-z0-9]+$/g, ''))
    .filter((w) => w.length >= 2);

  for (let i = 0; i + 1 < rawWords.length; i++) {
    const a = rawWords[i].toLowerCase();
    const b = rawWords[i + 1].toLowerCase();
    if (!GENERIC_SEED_TERMS.has(a) && !GENERIC_SEED_TERMS.has(b)) {
      addTerm(`${rawWords[i]} ${rawWords[i + 1]}`, 0.95);
    }
  }

  return [...seen.values()];
}

/**
 * HippoRAG-2 Sparse Personalized PageRank over the heterogeneous entity-chunk graph.
 * Matches query entities and salient tokens against entity nodes (exact normalized match
 * and embedding cosine similarity >= 0.72), seeds IDF-weighted restart mass p0, runs
 * sparse power iteration (d = 0.50, T = 18), and normalizes passage scores by deg(chunk)^0.35.
 */
export function runPersonalizedPageRank(
  graph: { nodes: GraphNode[]; edges: GraphEdge[] },
  query: string,
  options: PprOptions = {}
): PprResult {
  const chunkScores = new Map<string, number>();
  const seedEntities = new Map<string, number>();
  const entityScores = new Map<string, number>();

  if (graph.nodes.length === 0 || graph.edges.length === 0 || !query.trim()) {
    return { chunkScores, seedEntities, entityScores };
  }

  const damping = options.damping ?? 0.5;
  const iterations = options.iterations ?? 18;
  const degreeAlpha = options.degreeAlpha ?? 0.35;
  const similarityThreshold = options.similarityThreshold ?? 0.72;
  const maxSeeds = options.maxSeeds ?? 24;

  const nodeCount = graph.nodes.length;
  const nodeIndexById = new Map<string, number>();
  let totalChunkNodes = 0;

  for (let i = 0; i < nodeCount; i++) {
    nodeIndexById.set(graph.nodes[i].id, i);
    if (graph.nodes[i].kind === 'chunk') {
      totalChunkNodes++;
    }
  }

  // Aggregate parallel directed edges and compute chunk degrees for passage normalization
  const outgoingMaps: Array<Map<number, number>> = Array.from(
    { length: nodeCount },
    () => new Map<number, number>()
  );
  const outWeightSum = new Float64Array(nodeCount);
  const chunkIncidentNeighbors: Array<Set<number>> = Array.from(
    { length: nodeCount },
    () => new Set<number>()
  );
  const entityChunkNeighbors: Array<Set<number>> = Array.from(
    { length: nodeCount },
    () => new Set<number>()
  );

  for (const edge of graph.edges) {
    const srcIdx = nodeIndexById.get(edge.src);
    const dstIdx = nodeIndexById.get(edge.dst);
    if (srcIdx === undefined || dstIdx === undefined || srcIdx === dstIdx) continue;

    const mult = EDGE_TYPE_MULTIPLIER[edge.edgeType] ?? 1.0;
    const w = Math.max(0.01, edge.weight) * mult;
    const adj = outgoingMaps[srcIdx];
    adj.set(dstIdx, (adj.get(dstIdx) ?? 0) + w);
    outWeightSum[srcIdx] += w;

    const srcNode = graph.nodes[srcIdx];
    const dstNode = graph.nodes[dstIdx];
    if (srcNode.kind === 'chunk' && dstNode.kind === 'entity') {
      chunkIncidentNeighbors[srcIdx].add(dstIdx);
      entityChunkNeighbors[dstIdx].add(srcIdx);
    } else if (srcNode.kind === 'entity' && dstNode.kind === 'chunk') {
      chunkIncidentNeighbors[dstIdx].add(srcIdx);
      entityChunkNeighbors[srcIdx].add(dstIdx);
    }
  }

  // Flatten into compact CSR-like adjacency arrays for fast power iteration
  const adjTargets: Int32Array[] = new Array(nodeCount);
  const adjProbs: Float64Array[] = new Array(nodeCount);

  for (let u = 0; u < nodeCount; u++) {
    const map = outgoingMaps[u];
    const deg = map.size;
    const targets = new Int32Array(deg);
    const probs = new Float64Array(deg);
    const totalW = outWeightSum[u];
    let k = 0;
    for (const [v, w] of map) {
      targets[k] = v;
      probs[k] = totalW > 0 ? w / totalW : 0;
      k++;
    }
    adjTargets[u] = targets;
    adjProbs[u] = probs;
  }

  // Match query entities and salient tokens against entity nodes
  const candidates = extractQueryCandidateTerms(query);
  if (candidates.length === 0) {
    return { chunkScores, seedEntities, entityScores };
  }

  const candidateVecCache = new Map<string, number[]>();
  const getCandidateVec = (term: string, dim: number): number[] => {
    const key = `${dim}:${term}`;
    let vec = candidateVecCache.get(key);
    if (!vec) {
      vec = computeEntityQueryVector(term, dim);
      candidateVecCache.set(key, vec);
    }
    return vec;
  };

  const matchedSeeds: Array<{ idx: number; id: string; rawMass: number }> = [];

  for (let i = 0; i < nodeCount; i++) {
    const node = graph.nodes[i];
    if (node.kind !== 'entity') continue;

    const nodeNorm = normalizeEntityKey(node.label);
    const nodeSnake = normalizeSnakeKey(node.label);
    let bestMatch = 0;

    for (const cand of candidates) {
      if (nodeNorm === cand.norm || (nodeSnake && nodeSnake === cand.snake)) {
        bestMatch = Math.max(bestMatch, 1.0 * cand.weight);
        continue;
      }

      if (node.embedding && node.embedding.length > 0) {
        const candVec = getCandidateVec(cand.raw, node.embedding.length);
        const sim = cosineSimilarity(candVec, node.embedding);
        if (sim >= similarityThreshold) {
          bestMatch = Math.max(bestMatch, sim * cand.weight);
        }
      }
    }

    if (bestMatch > 0) {
      const df = entityChunkNeighbors[i].size;
      const idf = Math.log(1 + (totalChunkNodes + 1) / (df + 0.5));
      matchedSeeds.push({
        idx: i,
        id: node.id,
        rawMass: bestMatch * idf,
      });
    }
  }

  if (matchedSeeds.length === 0) {
    return { chunkScores, seedEntities, entityScores };
  }

  matchedSeeds.sort((a, b) => b.rawMass - a.rawMass);
  const selectedSeeds = matchedSeeds.slice(0, maxSeeds);

  let totalSeedMass = 0;
  for (const s of selectedSeeds) totalSeedMass += s.rawMass;
  if (totalSeedMass <= 0) {
    return { chunkScores, seedEntities, entityScores };
  }

  const p0 = new Float64Array(nodeCount);
  for (const s of selectedSeeds) {
    const normalized = s.rawMass / totalSeedMass;
    p0[s.idx] = normalized;
    seedEntities.set(s.id, Number(normalized.toFixed(4)));
  }

  // Power iteration: r^{(t+1)} = (1 - d) * p0 + d * W^T * r^{(t)}
  let rank = new Float64Array(p0);
  let nextRank = new Float64Array(nodeCount);

  for (let iter = 0; iter < iterations; iter++) {
    nextRank.fill(0);
    let danglingMass = 0;

    for (let u = 0; u < nodeCount; u++) {
      const rU = rank[u];
      if (rU === 0) continue;
      const targets = adjTargets[u];
      if (targets.length === 0) {
        danglingMass += rU;
        continue;
      }
      const probs = adjProbs[u];
      const scaledU = damping * rU;
      for (let j = 0; j < targets.length; j++) {
        nextRank[targets[j]] += scaledU * probs[j];
      }
    }

    const restartWeight = 1 - damping + damping * danglingMass;
    for (let v = 0; v < nodeCount; v++) {
      if (p0[v] !== 0) {
        nextRank[v] += restartWeight * p0[v];
      }
    }

    const tmp = rank;
    rank = nextRank;
    nextRank = tmp;
  }

  for (let i = 0; i < nodeCount; i++) {
    const score = rank[i];
    if (score <= 0) continue;
    const node = graph.nodes[i];
    if (node.kind === 'chunk') {
      const chunkId = node.id.startsWith('chk:') ? node.id.slice(4) : node.id;
      const deg = Math.max(1, chunkIncidentNeighbors[i].size || adjTargets[i].length);
      const degNormalized = score / Math.pow(deg, degreeAlpha);
      chunkScores.set(chunkId, degNormalized);
    } else if (node.kind === 'entity') {
      entityScores.set(node.label, score);
    }
  }

  return { chunkScores, seedEntities, entityScores };
}
