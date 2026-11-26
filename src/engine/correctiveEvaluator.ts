import type {
  BiTemporalFact,
  ContradictionNote,
  RetrievalGrade,
  RetrievalVerdict,
  SearchHit,
} from '../types.ts';
import {
  extractEntities,
  extractNumbersWithUnits,
  hasNegationCue,
  splitAtomicClauses,
  tokenize,
} from '../utils/text.ts';

export interface EvaluateRetrievalOptions {
  idfMap?: Map<string, number>;
  facts?: BiTemporalFact[];
  asOf?: string | null;
  isComparativeTemporal?: boolean;
  useMaxSim?: boolean;
}

export interface DetectContradictionsOptions {
  facts?: BiTemporalFact[];
  asOf?: string | null;
  docTitleById?: Map<string, string>;
  query?: string;
}

const POSITIVE_MARKER_REGEXES: RegExp[] = [
  /\benabled\b/i,
  /\bsupports?\b/i,
  /\bactive\b/i,
  /\brecommended\b/i,
  /\brequired\b/i,
  /\brequires?\b/i,
  /\bdefault\b/i,
  /\buses?\b/i,
  /\bmandates?\b/i,
];

const NEGATIVE_MARKER_REGEXES: RegExp[] = [
  /\bdeprecated\b/i,
  /\bdisabled\b/i,
  /\bremoved\b/i,
  /\bunsupported\b/i,
  /\breplaced\b/i,
  /\bnever\b/i,
  /\bforbidden\b/i,
  /\bno\s+longer\b/i,
  /\breject(?:s|ed|ing)?\b/i,
];

const FILLER_QUERY_TOKENS = new Set([
  'current', 'currently', 'latest', 'setting', 'settings', 'config', 'configuration',
  'configure', 'handle', 'work', 'works', 'working', 'use', 'used', 'using',
  'value', 'values', 'detail', 'details', 'explain', 'describe', 'tell', 'show',
  'target', 'targets', 'policy', 'policies', 'mode', 'modes', 'change', 'changed',
  'fit', 'together', 'still', 'between', 'interact', 'interaction', 'relationship',
  'happens', 'happen', 'affect', 'affects', 'impact', 'new', 'old', 'migrat',
]);

const METRIC_STEM_PREFIXES = [
  'ttl',
  'maxretry',
  'maxretri',
  'retry',
  'retri',
  'timeout',
  'statement_timeout',
  'slo',
  'latency',
  'p99',
  'quorum',
  'rpo',
  'rto',
  'rate_limit',
  'expir',
  'grace',
];

function computeLocalIdfMap(hits: SearchHit[], queryTokens: string[]): Map<string, number> {
  const N = Math.max(1, hits.length);
  const df = new Map<string, number>();

  for (const hit of hits) {
    const unique = new Set(hit.chunk.tokens);
    for (const tok of unique) {
      df.set(tok, (df.get(tok) ?? 0) + 1);
    }
  }

  const idf = new Map<string, number>();
  const allTokens = new Set([...df.keys(), ...queryTokens]);
  for (const tok of allTokens) {
    const docFreq = df.get(tok) ?? 0;
    idf.set(tok, Math.log(1 + (N - docFreq + 0.5) / (docFreq + 0.5)));
  }
  return idf;
}

function getQueryTokenWeight(
  token: string,
  idfMap: Map<string, number>,
  dfZeroTokens: Set<string>
): number {
  const baseIdf = idfMap.get(token) ?? 1.0;
  let multiplier = 1.0;
  if (FILLER_QUERY_TOKENS.has(token)) {
    multiplier = 0.25;
  } else if (/^v?\d+(?:\.\d+)+$/i.test(token) || /\d/.test(token)) {
    multiplier = 1.45;
  } else if (dfZeroTokens.has(token) && token.length >= 4) {
    multiplier = 1.3;
  }
  return Math.max(0.1, baseIdf * multiplier);
}

function stripAsOfDateTokens(query: string, asOf?: string | null): string {
  let cleaned = query;
  if (asOf) {
    cleaned = cleaned.replace(new RegExp(`\\b${escapeRegex(asOf)}\\b`, 'g'), ' ');
  }
  cleaned = cleaned.replace(/\b(?:as\s+of|prior\s+to|before|on)\s+\d{4}-\d{2}-\d{2}\b/gi, ' ');
  return cleaned;
}

function escapeRegex(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * CRAG Retrieval Evaluator:
 * Grades retrieved chunks using IDF-weighted concept coverage, MaxSim/RRF/PPR
 * confidence signals, and bi-temporal fact-aware contradiction detection.
 */
export function evaluateRetrieval(
  query: string,
  hits: SearchHit[],
  options: EvaluateRetrievalOptions = {}
): RetrievalGrade {
  const effectiveQuery = stripAsOfDateTokens(query, options.asOf);
  const queryTokens = [...new Set(tokenize(effectiveQuery))];

  if (hits.length === 0 || queryTokens.length === 0) {
    return {
      verdict: 'INCORRECT',
      confidence: 0,
      coverageRatio: 0,
      keptChunkIds: [],
      droppedChunkIds: [],
      missingConcepts: queryTokens,
      contradictions: [],
      reasoning: 'No candidate chunks retrieved for the query.',
    };
  }

  const idfMap = options.idfMap ?? computeLocalIdfMap(hits, queryTokens);

  // Track which query tokens appear anywhere in the candidate pool
  const poolTokenPresence = new Set<string>();
  for (const hit of hits) {
    for (const tok of hit.chunk.tokens) {
      poolTokenPresence.add(tok);
    }
  }
  const dfZeroTokens = new Set(queryTokens.filter((qt) => !poolTokenPresence.has(qt)));

  const tokenWeights = new Map<string, number>();
  let totalQueryWeight = 0;
  for (const qt of queryTokens) {
    const w = getQueryTokenWeight(qt, idfMap, dfZeroTokens);
    tokenWeights.set(qt, w);
    totalQueryWeight += w;
  }

  const kept: SearchHit[] = [];
  const dropped: SearchHit[] = [];

  for (const hit of hits) {
    const chunkTokenSet = new Set(hit.chunk.tokens);
    let matchedWeight = 0;
    for (const qt of queryTokens) {
      if (chunkTokenSet.has(qt)) {
        matchedWeight += tokenWeights.get(qt) ?? 1;
      }
    }
    const idfTokenCoverage = totalQueryWeight > 0 ? matchedWeight / totalQueryWeight : 0;
    const maxSim = hit.maxSimScore ?? 0;
    const ppr = hit.pprScore ?? 0;

    const hasLexicalOrDenseSignal =
      hit.bm25Score >= 0.4 ||
      hit.vectorScore >= 0.3 ||
      maxSim >= 0.32 ||
      ppr >= 0.25 ||
      hit.finalScore >= 0.45;

    const isRelevant =
      (idfTokenCoverage >= 0.22 && hasLexicalOrDenseSignal) ||
      hit.vectorScore >= 0.5 ||
      maxSim >= 0.55 ||
      ppr >= 0.45;

    if (isRelevant) {
      kept.push(hit);
    } else {
      dropped.push(hit);
    }
  }

  // Track IDF-weighted concept coverage across all kept chunks
  const coveredConcepts = new Set<string>();
  for (const hit of kept) {
    const cSet = new Set(hit.chunk.tokens);
    for (const qt of queryTokens) {
      if (cSet.has(qt)) coveredConcepts.add(qt);
    }
  }

  const missingConcepts = queryTokens.filter((qt) => !coveredConcepts.has(qt));
  let coveredWeight = 0;
  for (const qt of coveredConcepts) {
    coveredWeight += tokenWeights.get(qt) ?? 1;
  }
  const coverageRatio = totalQueryWeight > 0 ? coveredWeight / totalQueryWeight : 0;

  // Check if explicit rare/entity/version concepts in the query are missing
  const queryEntityTokens = new Set(
    extractEntities(effectiveQuery)
      .flatMap((e) => tokenize(e))
      .filter((t) => !FILLER_QUERY_TOKENS.has(t))
  );
  const missingSalientEntities = [...queryEntityTokens].filter(
    (t) => !coveredConcepts.has(t) && (dfZeroTokens.has(t) || /^v?\d+\.\d+/i.test(t))
  );

  // Detect contradictions & integrate bi-temporal fact supersession
  const docTitleById = new Map<string, string>();
  for (const h of hits) {
    docTitleById.set(h.chunk.docId, h.chunk.docTitle);
  }
  const { notes: contradictions, unresolvedCount } = analyzeContradictions(kept, {
    facts: options.facts,
    asOf: options.asOf,
    docTitleById,
    query: effectiveQuery,
  });

  const topScore = kept[0]?.finalScore ?? 0;
  const avgTopScore =
    kept.slice(0, 3).reduce((acc, h) => acc + h.finalScore, 0) /
    Math.max(1, Math.min(3, kept.length));
  const topMaxSim = Math.max(0, ...kept.slice(0, 3).map((h) => h.maxSimScore ?? 0));
  const topRrf = Math.max(0, ...kept.slice(0, 3).map((h) => h.rrfScore ?? 0));

  const maxSimBoost = topMaxSim > 0 ? topMaxSim * 0.15 : Math.min(0.15, topRrf * 2.5);
  const rawConfidence =
    coverageRatio * 0.48 +
    avgTopScore * 0.32 +
    maxSimBoost +
    (kept.length > 0 ? 0.08 : 0) -
    unresolvedCount * 0.08 -
    (contradictions.length > unresolvedCount ? 0.01 : 0);

  const confidence = Number(Math.max(0, Math.min(1, rawConfidence)).toFixed(3));

  let verdict: RetrievalVerdict;
  let reasoning: string;

  const hasSalientTrap =
    missingSalientEntities.length >= 2 ||
    (missingSalientEntities.length >= 1 && coverageRatio < 0.58);

  if (
    kept.length === 0 ||
    coverageRatio < 0.35 ||
    (coverageRatio < 0.48 && topMaxSim < 0.48 && topScore < 0.55) ||
    (hasSalientTrap && coverageRatio < 0.52)
  ) {
    verdict = 'INCORRECT';
    reasoning = `Low IDF-weighted evidence alignment (${kept.length} relevant chunks, ${(coverageRatio * 100).toFixed(0)}% weighted coverage).`;
  } else if (
    coverageRatio < 0.65 ||
    unresolvedCount > 0 ||
    hasSalientTrap ||
    (kept.length === 1 && queryTokens.length >= 6 && coverageRatio < 0.85)
  ) {
    verdict = 'AMBIGUOUS';
    const parts: string[] = [];
    if (missingConcepts.length > 0) {
      parts.push(`missing concepts: ${missingConcepts.slice(0, 6).join(', ')}`);
    }
    if (unresolvedCount > 0) {
      parts.push(`${unresolvedCount} unresolved conflict(s) detected`);
    }
    if (parts.length === 0) {
      parts.push('partial concept coverage requires expansion');
    }
    reasoning = `Partial or ambiguous evidence (${parts.join('; ')}).`;
  } else {
    verdict = 'CORRECT';
    const resolvedNote =
      contradictions.length > 0
        ? `; ${contradictions.length} superseded conflict(s) decisively resolved`
        : '';
    reasoning = `Strong multi-signal match across ${kept.length} chunk(s) with ${(coverageRatio * 100).toFixed(0)}% IDF-weighted coverage${resolvedNote}.`;
  }

  return {
    verdict,
    confidence,
    coverageRatio: Number(coverageRatio.toFixed(3)),
    keptChunkIds: kept.map((h) => h.chunk.id),
    droppedChunkIds: dropped.map((h) => h.chunk.id),
    missingConcepts,
    contradictions,
    reasoning,
  };
}

/**
 * Detects conflicting numeric values, versions, or polarity shifts across
 * documents using word-boundary regexes, entity/subject scoping, and
 * bi-temporal fact supersession.
 */
export function detectContradictions(
  hits: SearchHit[],
  options: DetectContradictionsOptions = {}
): ContradictionNote[] {
  return analyzeContradictions(hits, options).notes;
}

export function analyzeContradictions(
  hits: SearchHit[],
  options: DetectContradictionsOptions = {}
): { notes: ContradictionNote[]; unresolvedCount: number } {
  const notes: ContradictionNote[] = [];
  const seenTopics = new Set<string>();
  let unresolvedCount = 0;

  const hitChunkIds = new Set(hits.map((h) => h.chunk.id));
  const hitDocIds = new Set(hits.map((h) => h.chunk.docId));
  const queryTokenSet = new Set(options.query ? tokenize(options.query) : []);
  const docTitleById = options.docTitleById ?? new Map<string, string>();
  for (const h of hits) {
    docTitleById.set(h.chunk.docId, h.chunk.docTitle);
  }

  // 1. Bi-temporal fact supersession integration
  if (options.facts && options.facts.length > 0) {
    const factsById = new Map(options.facts.map((f) => [f.id, f]));
    const bySubjPred = new Map<string, BiTemporalFact[]>();

    for (const f of options.facts) {
      if (options.asOf && f.validAt > options.asOf) continue;
      const key = `${f.subject}|${f.predicate}`;
      const list = bySubjPred.get(key) ?? [];
      list.push(f);
      bySubjPred.set(key, list);
    }

    for (const [key, group] of bySubjPred) {
      if (group.length < 2) continue;

      // Sort by validAt DESC, authority DESC
      const sorted = [...group].sort((a, b) => compareFactPriority(b, a));
      const winner = sorted[0];

      for (let i = 1; i < sorted.length; i++) {
        const loser = sorted[i];
        if (loser.docId === winner.docId) continue;

        const conflicts =
          loser.objectValue !== winner.objectValue || loser.polarity !== winner.polarity;
        if (!conflicts) continue;

        const bothInHits = hitDocIds.has(winner.docId) && hitDocIds.has(loser.docId);
        const touchesHits =
          hitChunkIds.has(winner.chunkId) ||
          hitChunkIds.has(loser.chunkId) ||
          hitDocIds.has(winner.docId) ||
          hitDocIds.has(loser.docId);
        if (!touchesHits) continue;

        if (!bothInHits && queryTokenSet.size > 0) {
          const factTokens = tokenize(`${winner.subject} ${winner.predicate}`.replace(/_/g, ' '));
          const relevantToQuery = factTokens.some((t) => queryTokenSet.has(t));
          if (!relevantToQuery) continue;
        }

        const dedupTopic = `${loser.docId}|${winner.docId}|${key}`;
        const reverseTopic = `${winner.docId}|${loser.docId}|${key}`;
        if (seenTopics.has(dedupTopic) || seenTopics.has(reverseTopic)) continue;
        seenTopics.add(dedupTopic);

        const winnerTitle = docTitleById.get(winner.docId) ?? winner.docId;
        const loserTitle = docTitleById.get(loser.docId) ?? loser.docId;
        const explicitlySuperseded =
          loser.supersededBy === winner.id ||
          (loser.supersededBy !== null && factsById.has(loser.supersededBy)) ||
          loser.expiredAt !== null;
        const cmp = compareFactPriority(winner, loser);
        const decisive = explicitlySuperseded || cmp !== 0;

        if (!decisive) {
          unresolvedCount++;
        }

        const topicLabel = key.replace(/\|/g, ' ').replace(/_/g, ' ');
        notes.push({
          topic: topicLabel,
          chunkAId: loser.chunkId,
          chunkBId: winner.chunkId,
          summary: `Superseded fact on ${topicLabel}: "${loser.objectValue}" (${loser.validAt}) replaced by "${winner.objectValue}" (${winner.validAt}).`,
          resolution: `Prioritizing "${winnerTitle}" (updated ${winner.validAt}, authority ${winner.authority}) over "${loserTitle}" (updated ${loser.validAt}, authority ${loser.authority}).`,
        });
      }
    }
  }

  // 2. Entity-scoped, word-boundary clause-level contradiction check across kept chunks
  const seenPairs = new Set<string>();
  for (let i = 0; i < hits.length; i++) {
    for (let j = i + 1; j < hits.length; j++) {
      const a = hits[i].chunk;
      const b = hits[j].chunk;
      if (a.docId === b.docId) continue;
      // Skip raw log, YAML, and JSON snapshots from policy contradiction checks
      if (/\.(?:txt|ya?ml|json)$/i.test(a.source) || /\.(?:txt|ya?ml|json)$/i.test(b.source)) {
        continue;
      }

      const pairKey = a.id < b.id ? `${a.id}|${b.id}` : `${b.id}|${a.id}`;
      if (seenPairs.has(pairKey)) continue;

      const clausesA = splitAtomicClauses(a.text);
      const clausesB = splitAtomicClauses(b.text);
      const aEntities = new Set(a.entities.flatMap((e) => tokenize(e)));
      const bEntities = new Set(b.entities.flatMap((e) => tokenize(e)));

      let matchedConflict: {
        shared: string[];
        polarityConflict: boolean;
      } | null = null;

      for (const ca of clausesA) {
        const toksA = new Set(tokenize(ca).filter((t) => t.length >= 3 && !FILLER_QUERY_TOKENS.has(t)));
        if (toksA.size < 2) continue;
        const numsA = extractMetricNumbers(ca);

        for (const cb of clausesB) {
          const toksB = new Set(tokenize(cb).filter((t) => t.length >= 3 && !FILLER_QUERY_TOKENS.has(t)));
          const shared = [...toksA].filter((t) => toksB.has(t));
          if (shared.length < 2) continue;

          // Require entity or metric overlap for subject scoping
          const hasSubjectScope =
            shared.some((t) => aEntities.has(t) || bEntities.has(t)) ||
            shared.some((t) => METRIC_STEM_PREFIXES.some((p) => t.startsWith(p)));
          if (!hasSubjectScope) continue;

          const aNeg = hasNegationCue(ca) || NEGATIVE_MARKER_REGEXES.some((r) => r.test(ca));
          const bNeg = hasNegationCue(cb) || NEGATIVE_MARKER_REGEXES.some((r) => r.test(cb));
          const aPos = !aNeg && POSITIVE_MARKER_REGEXES.some((r) => r.test(ca));
          const bPos = !bNeg && POSITIVE_MARKER_REGEXES.some((r) => r.test(cb));
          const polarityConflict = (aPos && bNeg) || (bPos && aNeg);

          const metricOverlap = shared.filter((t) =>
            METRIC_STEM_PREFIXES.some((m) => t.startsWith(m))
          );
          const numsB = extractMetricNumbers(cb);
          const numericConflict =
            metricOverlap.length > 0 &&
            numsA.size > 0 &&
            numsB.size > 0 &&
            hasMetricDiscrepancy(numsA, numsB);

          if (polarityConflict || numericConflict) {
            matchedConflict = { shared, polarityConflict };
            break;
          }
        }
        if (matchedConflict) break;
      }

      if (!matchedConflict) continue;

      // Skip if already documented via fact supersession for the same document pair
      const docPairPrefixA = `${a.docId}|${b.docId}|`;
      const docPairPrefixB = `${b.docId}|${a.docId}|`;
      const alreadyDocumented = [...seenTopics].some(
        (t) => t.startsWith(docPairPrefixA) || t.startsWith(docPairPrefixB)
      );
      if (alreadyDocumented) continue;

      seenPairs.add(pairKey);
      const cmp = compareAuthorityAndRecency(a, b);
      if (cmp === 0) {
        unresolvedCount++;
      }
      const preferA = cmp >= 0;
      const preferred = preferA ? a : b;
      const older = preferA ? b : a;
      const topic = matchedConflict.shared.slice(0, 3).join(', ');

      notes.push({
        topic,
        chunkAId: a.id,
        chunkBId: b.id,
        summary: matchedConflict.polarityConflict
          ? `Status/polarity conflict between "${a.docTitle}" (${a.updatedAt}) and "${b.docTitle}" (${b.updatedAt}).`
          : `Numeric/metric divergence between "${a.docTitle}" (${a.updatedAt}) and "${b.docTitle}" (${b.updatedAt}).`,
        resolution: `Prioritizing "${preferred.docTitle}" (updated ${preferred.updatedAt}, authority ${preferred.authority}) over "${older.docTitle}" (updated ${older.updatedAt}, authority ${older.authority}).`,
      });
    }
  }

  return { notes, unresolvedCount };
}

function extractMetricNumbers(clause: string): Set<string> {
  const nums = extractNumbersWithUnits(clause).filter(
    (n) => !/^v\d+(?:\.\d+)+$/i.test(n) && !/^\d{4}-\d{2}-\d{2}$/.test(n)
  );
  return new Set(nums);
}

function splitValueAndUnit(literal: string): { value: string; unit: string } {
  const m = literal.trim().toLowerCase().match(/^(\d+(?:\.\d+)?)\s*(.*)$/);
  return { value: m?.[1] ?? literal, unit: (m?.[2] ?? '').trim() };
}

function hasMetricDiscrepancy(numsA: Set<string>, numsB: Set<string>): boolean {
  const onlyInA = [...numsA].filter((n) => !numsB.has(n)).map(splitValueAndUnit);
  const onlyInB = [...numsB].filter((n) => !numsA.has(n)).map(splitValueAndUnit);
  if (onlyInA.length === 0 || onlyInB.length === 0) return false;

  // Require at least one differing pair to share the exact same unit (e.g. 's' vs 's', '%' vs '%', or both unitless)
  return onlyInA.some((a) =>
    onlyInB.some((b) => a.unit === b.unit && a.value !== b.value)
  );
}

function compareFactPriority(
  a: { validAt: string; authority: number },
  b: { validAt: string; authority: number }
): number {
  if (a.validAt !== b.validAt) {
    return a.validAt > b.validAt ? 1 : -1;
  }
  return a.authority - b.authority;
}

export function compareAuthorityAndRecency(
  a: { updatedAt: string; authority: number },
  b: { updatedAt: string; authority: number }
): number {
  if (a.updatedAt !== b.updatedAt) {
    return a.updatedAt > b.updatedAt ? 1 : -1;
  }
  return a.authority - b.authority;
}
