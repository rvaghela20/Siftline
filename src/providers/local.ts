import type { ContradictionNote, RagProvider, SearchHit } from '../types.ts';
import {
  fnv1aHash,
  normalizeVector,
  splitSentences,
  tokenize,
} from '../utils/text.ts';

export const LOCAL_EMBED_DIM = 512;

const GENERIC_QUERY_WORDS = new Set([
  'current', 'currently', 'latest', 'work', 'works', 'working', 'use', 'used',
  'using', 'setting', 'settings', 'config', 'configuration', 'configure',
  'value', 'values', 'detail', 'details', 'explain', 'describe', 'tell',
  'compare', 'comparison', 'difference', 'between', 'interact', 'interacts',
  'interaction', 'relationship', 'happen', 'happens', 'affect', 'affects',
  'impact', 'impacts', 'mode', 'modes', 'new', 'old',
]);

/**
 * Zero-dependency deterministic provider using 512-dim multi-scale signed feature
 * hashing (word stems, camelCase sub-tokens, bigrams, and char 3/4-grams) for
 * embeddings, multi-hop query decomposition, and evidence-ranked synthesis.
 */
export class LocalRagProvider implements RagProvider {
  readonly kind = 'local' as const;
  readonly label = 'Local Epistemic Engine (Offline)';

  async embed(text: string): Promise<number[]> {
    const vec = new Array<number>(LOCAL_EMBED_DIM).fill(0);
    const baseTokens = tokenize(text);
    const expandedText = splitCamelCase(text);
    const expandedTokens = tokenize(expandedText);

    if (baseTokens.length === 0 && expandedTokens.length === 0) {
      return vec;
    }

    const baseCounts = countFeatures(baseTokens);
    const expandedCounts = countFeatures(expandedTokens);

    // 1. Word stem features with sublinear TF scaling (boost numeric/version tokens)
    for (const [tok, count] of baseCounts) {
      const tf = 1 + Math.log(count);
      const scale = /\d/.test(tok) ? 1.25 : 1.0;
      this.projectFeature(vec, `w:${tok}`, scale * tf);
    }

    // 2. CamelCase / PascalCase sub-token features (bridges identifiers to prose)
    for (const [tok, count] of expandedCounts) {
      const tf = 1 + Math.log(count);
      this.projectFeature(vec, `sc:${tok}`, 0.65 * tf);
      if (!baseCounts.has(tok)) {
        const scale = /\d/.test(tok) ? 1.15 : 0.85;
        this.projectFeature(vec, `w:${tok}`, scale * tf);
      }
    }

    // 3. Word bigrams over both base and camelCase-expanded streams
    const bigramCounts = new Map<string, number>();
    for (let i = 0; i + 1 < baseTokens.length; i++) {
      const key = `${baseTokens[i]}_${baseTokens[i + 1]}`;
      bigramCounts.set(key, (bigramCounts.get(key) ?? 0) + 1);
    }
    for (let i = 0; i + 1 < expandedTokens.length; i++) {
      const key = `${expandedTokens[i]}_${expandedTokens[i + 1]}`;
      if (!bigramCounts.has(key)) {
        bigramCounts.set(key, 1);
      }
    }
    for (const [bigram, count] of bigramCounts) {
      this.projectFeature(vec, `b:${bigram}`, 0.75 * (1 + Math.log(count)));
    }

    // 4. Character 3-grams and 4-grams for acronym & morphological discrimination
    const compact = text.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
    const char3Counts = new Map<string, number>();
    const char4Counts = new Map<string, number>();

    for (let i = 0; i <= compact.length - 3; i++) {
      const gram3 = compact.slice(i, i + 3);
      if (!gram3.includes(' ')) {
        char3Counts.set(gram3, (char3Counts.get(gram3) ?? 0) + 1);
      }
      if (i <= compact.length - 4) {
        const gram4 = compact.slice(i, i + 4);
        if (gram4.trim().length >= 3) {
          char4Counts.set(gram4, (char4Counts.get(gram4) ?? 0) + 1);
        }
      }
    }

    for (const [gram, count] of char3Counts) {
      this.projectFeature(vec, `c3:${gram}`, 0.25 * (1 + Math.log(count)));
    }
    for (const [gram, count] of char4Counts) {
      this.projectFeature(vec, `c4:${gram}`, 0.35 * (1 + Math.log(count)));
    }

    return normalizeVector(vec);
  }

  async embedBatch(texts: string[]): Promise<number[][]> {
    return Promise.all(texts.map((t) => this.embed(t)));
  }

  async decomposeAndReformulate(
    query: string,
    missingConcepts: string[],
    priorQueries: string[]
  ): Promise<string[]> {
    const seenSignatures = new Set<string>();
    const seenRaw = new Set<string>();

    const recordSeen = (q: string): void => {
      const lower = q.toLowerCase().trim();
      if (lower) seenRaw.add(lower);
      const sig = tokenSignature(q);
      if (sig) seenSignatures.add(sig);
    };

    recordSeen(query);
    for (const pq of priorQueries) {
      recordSeen(pq);
    }

    const queryEntities = extractQueryEntities(query);
    const queryTokens = uniquePreserveOrder(tokenize(splitCamelCase(query)));
    const anchorTokens = queryTokens.filter((t) => !GENERIC_QUERY_WORDS.has(t));
    const primaryAnchor =
      queryEntities[0] ?? anchorTokens.slice(0, 2).join(' ') ?? '';

    const candidates: string[] = [];

    // 1. Multi-hop & list clause splitting with anchor completion for short clauses
    const rawClauses = query
      .split(
        /\b(?:and|vs\.?|versus|compared to|as well as|plus|along with|together with)\b|[?;]+|,\s+(?=[A-Za-z0-9`])/i
      )
      .flatMap((part) => splitMultiHopPrepositions(part))
      .map((c) => cleanClause(c))
      .filter((c) => c.length >= 4);

    for (const clause of rawClauses) {
      const cTokens = tokenize(splitCamelCase(clause));
      if (cTokens.length >= 2) {
        candidates.push(clause);
      } else if (cTokens.length === 1 && primaryAnchor) {
        const anchorLower = primaryAnchor.toLowerCase();
        if (!anchorLower.includes(clause.toLowerCase())) {
          candidates.push(`${primaryAnchor} ${clause}`.trim());
        }
      }
    }

    // 2. Entity pairs for multi-hop associative bridging
    if (queryEntities.length >= 2) {
      for (let i = 0; i < queryEntities.length - 1 && i < 3; i++) {
        candidates.push(`${queryEntities[i]} ${queryEntities[i + 1]}`.trim());
      }
      if (queryEntities.length >= 3) {
        candidates.push(`${queryEntities[0]} ${queryEntities[2]}`.trim());
      }
    }

    // 3. Target uncovered concepts paired with salient anchors
    const salientMissing = uniquePreserveOrder(
      missingConcepts
        .map((c) => c.trim())
        .filter((c) => c.length >= 2 && !GENERIC_QUERY_WORDS.has(c.toLowerCase()))
    );

    if (salientMissing.length > 0) {
      const anchors =
        queryEntities.length > 0
          ? queryEntities.slice(0, 2)
          : anchorTokens.slice(0, 2);

      for (const concept of salientMissing.slice(0, 3)) {
        const anchorPart = anchors
          .filter((a) => !a.toLowerCase().includes(concept.toLowerCase()))
          .slice(0, 2)
          .join(' ');
        const combined = `${concept} ${anchorPart}`.trim();
        if (tokenize(splitCamelCase(combined)).length >= 2) {
          candidates.push(combined);
        }
      }

      if (salientMissing.length >= 2) {
        candidates.push(salientMissing.slice(0, 4).join(' '));
      } else if (salientMissing.length === 1 && primaryAnchor) {
        candidates.push(`${primaryAnchor} ${salientMissing[0]}`.trim());
      }
    }

    // 4. Fallback relaxed salient keyword query
    if (anchorTokens.length >= 2) {
      candidates.push(anchorTokens.slice(0, 5).join(' '));
    }

    const unique: string[] = [];
    for (const rawCandidate of candidates) {
      const candidate = rawCandidate.replace(/\s+/g, ' ').trim();
      const lower = candidate.toLowerCase();
      const sig = tokenSignature(candidate);
      const tokCount = tokenize(splitCamelCase(candidate)).length;

      if (!candidate || tokCount < 2) continue;
      if (seenRaw.has(lower) || (sig && seenSignatures.has(sig))) continue;

      seenRaw.add(lower);
      if (sig) seenSignatures.add(sig);
      unique.push(candidate);
      if (unique.length >= 3) break;
    }

    return unique;
  }

  async synthesizeAnswer(params: {
    query: string;
    evidence: SearchHit[];
    contradictions: ContradictionNote[];
    strictGrounding: boolean;
    repairFeedback?: string[];
  }): Promise<string> {
    const { query, evidence, contradictions, strictGrounding, repairFeedback } =
      params;
    if (evidence.length === 0) {
      return 'Insufficient grounded evidence in the knowledge base to answer this query reliably.';
    }

    const queryTokens = new Set(tokenize(splitCamelCase(query)));
    const blockedEntries = buildBlockedEntries(repairFeedback);
    const supersededChunkIds = resolveSupersededChunkIds(evidence, contradictions);

    interface CandidateSentence {
      sentence: string;
      citationNum: number;
      score: number;
      tokens: Set<string>;
      superseded: boolean;
    }

    const candidates: CandidateSentence[] = [];
    evidence.forEach((hit, idx) => {
      const citationNum = idx + 1;
      const superseded = supersededChunkIds.has(hit.chunk.id);
      const sentences = splitSentences(hit.chunk.text);

      for (const sentence of sentences) {
        if (isBlockedByRepair(sentence, blockedEntries)) continue;
        const sTokens = new Set(tokenize(splitCamelCase(sentence)));
        if (sTokens.size < 3) continue;

        let overlap = 0;
        for (const qt of queryTokens) {
          if (sTokens.has(qt)) overlap++;
        }
        const coverage = queryTokens.size > 0 ? overlap / queryTokens.size : 0;

        let score =
          coverage * 0.55 +
          hit.finalScore * 0.33 +
          hit.chunk.authority * 0.12;

        // Demote raw timestamped log lines below policy/spec prose unless needed
        if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}/.test(sentence.trim())) {
          score *= 0.45;
        }

        if (superseded) {
          score *= 0.2;
        }

        candidates.push({
          sentence,
          citationNum,
          score,
          tokens: sTokens,
          superseded,
        });
      }
    });

    candidates.sort((a, b) => {
      if (a.superseded !== b.superseded) {
        return a.superseded ? 1 : -1;
      }
      return b.score - a.score;
    });

    // Prefer non-superseded sentences first; only fall back to superseded if zero non-superseded survive
    const nonSuperseded = candidates.filter((c) => !c.superseded);
    const orderedPool =
      nonSuperseded.length > 0 ? nonSuperseded : candidates;

    const selected: CandidateSentence[] = [];
    for (const cand of orderedPool) {
      if (selected.length >= 5) break;
      const redundant = selected.some((existing) => {
        let shared = 0;
        for (const t of cand.tokens) {
          if (existing.tokens.has(t)) shared++;
        }
        const union = existing.tokens.size + cand.tokens.size - shared;
        return union > 0 && shared / union > 0.72;
      });
      if (!redundant && (cand.score > 0.08 || selected.length === 0)) {
        selected.push(cand);
      }
    }

    if (selected.length === 0) {
      const fallback = findUnblockedFallback(
        evidence,
        supersededChunkIds,
        blockedEntries,
        strictGrounding
      );
      if (!fallback) {
        return 'Insufficient grounded evidence in the knowledge base to answer this query reliably.';
      }
      return formatCitedSentence(fallback.sentence, fallback.citationNum);
    }

    const lines = selected.map((item) =>
      formatCitedSentence(item.sentence, item.citationNum)
    );

    if (contradictions.length > 0) {
      const notes = contradictions
        .slice(0, 2)
        .map((c) => `Note (${c.topic}): ${c.resolution}`)
        .join(' ');
      lines.push(notes);
    }

    return lines.join(' ');
  }

  private projectFeature(vec: number[], feature: string, weight: number): void {
    const h1 = fnv1aHash(feature, 2166136261);
    const h2 = fnv1aHash(feature, 16777619);
    const idx = h1 % LOCAL_EMBED_DIM;
    const sign = (h2 & 1) === 0 ? 1 : -1;
    vec[idx] += sign * weight;
  }
}

function splitCamelCase(text: string): string {
  return text
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2');
}

function countFeatures(tokens: string[]): Map<string, number> {
  const counts = new Map<string, number>();
  for (const tok of tokens) {
    counts.set(tok, (counts.get(tok) ?? 0) + 1);
  }
  return counts;
}

function uniquePreserveOrder(items: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of items) {
    const key = item.toLowerCase();
    if (!seen.has(key)) {
      seen.add(key);
      out.push(item);
    }
  }
  return out;
}

function tokenSignature(text: string): string {
  const toks = [...new Set(tokenize(splitCamelCase(text)))].sort();
  return toks.join('|');
}

function cleanClause(raw: string): string {
  return raw
    .trim()
    .replace(
      /^(?:what\s+(?:is|are|was|were)|how\s+(?:do|does|did|can|to)|why\s+(?:do|does|did|is|are)|when\s+(?:do|does|did|is)|which|where|who|explain|describe|list|show)\s+/i,
      ''
    )
    .replace(/^(?:the|a|an)\s+/i, '')
    .replace(/[?.!,;:\s]+$/, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function splitMultiHopPrepositions(part: string): string[] {
  const match = part.match(
    /^(.{8,}?)\s+\b(?:with|when|during|after|before)\b\s+(.{8,})$/i
  );
  if (!match) return [part];
  const left = match[1].trim();
  const right = match[2].trim();
  if (
    tokenize(splitCamelCase(left)).length >= 2 &&
    tokenize(splitCamelCase(right)).length >= 2
  ) {
    return [left, right];
  }
  return [part];
}

function extractQueryEntities(query: string): string[] {
  const entities: string[] = [];
  const seen = new Set<string>();
  const add = (val: string): void => {
    const clean = val.trim();
    const key = clean.toLowerCase();
    if (clean.length >= 2 && !seen.has(key) && !GENERIC_QUERY_WORDS.has(key)) {
      seen.add(key);
      entities.push(clean);
    }
  };

  for (const m of query.matchAll(/`([A-Za-z0-9_.:/-]{2,40})`/g)) {
    add(m[1]);
  }
  for (const m of query.matchAll(
    /\b([A-Z][A-Za-z0-9-]*(?:\s+[A-Z][A-Za-z0-9-]*){0,2})\b/g
  )) {
    // Skip sentence-initial question words like "How", "What"
    if (/^(?:What|How|Why|When|Where|Which|Who|Explain|Describe|Does|Do|Is|Are)$/i.test(m[1])) {
      continue;
    }
    add(m[1]);
  }
  for (const m of query.matchAll(/\b([a-z]+[A-Z][A-Za-z0-9]*)\b/g)) {
    add(m[1]);
  }
  for (const m of query.matchAll(/\b(v?\d+\.\d+(?:\.\d+)?|p\d{2})\b/gi)) {
    add(m[1]);
  }

  return entities;
}

interface BlockedEntry {
  norm: string;
  tokens: Set<string>;
}

function normalizeClaimText(text: string): string {
  return text
    .replace(/\[\d+(?:,\s*\d+)*\]/g, '')
    .replace(/^[\s\-*•]+/, '')
    .replace(/[.!?;:,]+$/g, '')
    .replace(/\s+/g, ' ')
    .toLowerCase()
    .trim();
}

function buildBlockedEntries(repairFeedback?: string[]): BlockedEntry[] {
  if (!repairFeedback || repairFeedback.length === 0) return [];
  const entries: BlockedEntry[] = [];
  for (const raw of repairFeedback) {
    const norm = normalizeClaimText(raw);
    if (!norm) continue;
    entries.push({
      norm,
      tokens: new Set(tokenize(splitCamelCase(norm))),
    });
  }
  return entries;
}

function isBlockedByRepair(
  sentence: string,
  blockedEntries: BlockedEntry[]
): boolean {
  if (blockedEntries.length === 0) return false;
  const normS = normalizeClaimText(sentence);
  if (!normS) return true;
  const sTokens = new Set(tokenize(splitCamelCase(normS)));

  for (const entry of blockedEntries) {
    if (normS === entry.norm) return true;
    if (
      entry.norm.length >= 15 &&
      (normS.includes(entry.norm) || entry.norm.includes(normS))
    ) {
      return true;
    }
    if (sTokens.size > 0 && entry.tokens.size > 0) {
      let shared = 0;
      for (const tok of sTokens) {
        if (entry.tokens.has(tok)) shared++;
      }
      const union = sTokens.size + entry.tokens.size - shared;
      if (union > 0 && shared / union >= 0.78) {
        return true;
      }
    }
  }
  return false;
}

function resolveSupersededChunkIds(
  evidence: SearchHit[],
  contradictions: ContradictionNote[]
): Set<string> {
  const superseded = new Set<string>();
  if (contradictions.length === 0) return superseded;

  const byId = new Map(evidence.map((hit) => [hit.chunk.id, hit.chunk]));

  for (const note of contradictions) {
    const chunkA = byId.get(note.chunkAId);
    const chunkB = byId.get(note.chunkBId);
    if (chunkA && chunkB) {
      if (chunkA.updatedAt !== chunkB.updatedAt) {
        superseded.add(
          chunkA.updatedAt > chunkB.updatedAt ? chunkB.id : chunkA.id
        );
      } else if (chunkA.authority !== chunkB.authority) {
        superseded.add(
          chunkA.authority > chunkB.authority ? chunkB.id : chunkA.id
        );
      }
    }

    const overMatch = note.resolution.match(/over\s+"([^"]+)"/i);
    if (overMatch) {
      const olderTitle = overMatch[1].toLowerCase();
      for (const hit of evidence) {
        if (hit.chunk.docTitle.toLowerCase() === olderTitle) {
          superseded.add(hit.chunk.id);
        }
      }
    }
  }

  return superseded;
}

function findUnblockedFallback(
  evidence: SearchHit[],
  supersededChunkIds: Set<string>,
  blockedEntries: BlockedEntry[],
  strictGrounding: boolean
): { sentence: string; citationNum: number } | null {
  const ordered = evidence
    .map((hit, idx) => ({ hit, citationNum: idx + 1 }))
    .sort((a, b) => {
      const aSup = supersededChunkIds.has(a.hit.chunk.id);
      const bSup = supersededChunkIds.has(b.hit.chunk.id);
      if (aSup !== bSup) return aSup ? 1 : -1;
      return 0;
    });

  for (const { hit, citationNum } of ordered) {
    const sentences = splitSentences(hit.chunk.text);
    for (const sentence of sentences) {
      if (!isBlockedByRepair(sentence, blockedEntries)) {
        return { sentence, citationNum };
      }
    }
    if (!strictGrounding && blockedEntries.length === 0) {
      const snippet = hit.chunk.text.slice(0, 220).trim();
      if (snippet) return { sentence: snippet, citationNum };
    }
  }

  return null;
}

function formatCitedSentence(sentence: string, citationNum: number): string {
  let body = sentence.trim().replace(/^[-*•]\s+/, '');
  let punct = '.';
  const trailingMatch = body.match(
    /(?:\s*\[(?:\d+(?:,\s*\d+)*)\])*\s*([.!?])(?:\s*\[(?:\d+(?:,\s*\d+)*)\])*\s*$/
  );

  if (trailingMatch && trailingMatch.index !== undefined) {
    punct = trailingMatch[1];
    body = body.slice(0, trailingMatch.index).trim();
  } else {
    body = body
      .replace(/(?:\s*\[(?:\d+(?:,\s*\d+)*)\])+\s*$/, '')
      .replace(/[,;:\s]+$/, '')
      .trim();
  }

  return `${body} [${citationNum}]${punct}`;
}
