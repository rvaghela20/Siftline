import type { QueryPlan, QueryTier, RagQueryOptions } from '../types.ts';
import { extractEntities, tokenize } from '../utils/text.ts';

export interface RoutedQueryPlan extends QueryPlan {
  useMaxSim: boolean;
  isComparativeTemporal: boolean;
  isHistoricalAsOf: boolean;
}

const TEMPORAL_AUDIT_PATTERN =
  /\b(?:current|currently|latest|still\s+(?:enabled|active|supported|used|in\s+use)|replaced|supersed(?:e|ed|es|ing)|deprecated|legacy|historical|previous|former|as\s+of)\b/i;

const MULTI_VERSION_COMPARE_PATTERN =
  /\bv1(?:\.\d+)*\b.*\bv2(?:\.\d+)*\b|\bv2(?:\.\d+)*\b.*\bv1(?:\.\d+)*\b/i;

const COMPARATIVE_TEMPORAL_PATTERN =
  /\b(?:between|from|compare|comparison|change|changed|differ|difference|migrat(?:e|ed|ion)|evolve|evolution|vs\.?|versus)\b.*\b(?:v\d+(?:\.\d+)*|legacy|latest|current|previous|former)\b|\b(?:v\d+(?:\.\d+)*|legacy)\b.*\b(?:to|vs\.?|versus|and)\b.*\b(?:v\d+(?:\.\d+)*|latest|current)\b/i;

const MULTI_HOP_SYNTAX_PATTERN =
  /\b(?:and\s+(?:how|what|when|where|which)|fit\s+together|interact(?:s|ing)?\s+with|work(?:s|ing)?\s+with|leads?\s+to|triggers?|persisted\s+to\b.*\breplayed)\b|,\s*[^,]{4,},\s*and\b|;\s*/i;

const QUESTION_STARTERS = new Set([
  'what', 'how', 'why', 'when', 'where', 'which', 'who', 'explain',
  'describe', 'list', 'show', 'does', 'do', 'is', 'are', 'was', 'were',
]);

/**
 * Extracts an explicit point-in-time ISO date (YYYY-MM-DD or YYYY) from the query
 * or options.asOf.
 */
export function extractAsOfDate(query: string, options?: RagQueryOptions): string | null {
  if (options?.asOf && options.asOf.trim().length > 0) {
    return options.asOf.trim();
  }

  const explicitPhrase = query.match(
    /\b(?:as\s+of|prior\s+to|before|on|effective)\s+(\d{4}-\d{2}-\d{2})\b/i
  );
  if (explicitPhrase) {
    return explicitPhrase[1];
  }

  const standaloneIso = query.match(/\b(\d{4}-\d{2}-\d{2})\b/);
  if (standaloneIso) {
    return standaloneIso[1];
  }

  const yearOnly = query.match(/\b(?:as\s+of|in|during)\s+(20\d{2})\b/i);
  if (yearOnly) {
    return `${yearOnly[1]}-12-31`;
  }

  return null;
}

/**
 * Adaptive-RAG Query Complexity Router:
 * Classifies queries into DIRECT_FACT, MULTI_HOP, or TEMPORAL_AUDIT and sets
 * retrieval depth, PPR graph activation, MaxSim reranking, decomposition, and
 * correction budget accordingly.
 */
export function routeQuery(query: string, options: RagQueryOptions = {}): RoutedQueryPlan {
  const asOfDate = extractAsOfDate(query, options);
  const isComparativeTemporal =
    MULTI_VERSION_COMPARE_PATTERN.test(query) || COMPARATIVE_TEMPORAL_PATTERN.test(query);

  const hasLegacyVersionOnly =
    /\b(?:v1(?:\.\d+)*|legacy)\b/i.test(query) &&
    !/\b(?:v2(?:\.\d+)*|current|currently|latest|now|replaced|deprecated)\b/i.test(query) &&
    !isComparativeTemporal;

  const isHistoricalAsOf =
    !isComparativeTemporal && (Boolean(asOfDate) || hasLegacyVersionOnly);

  const hasTemporalCues =
    Boolean(asOfDate) ||
    isComparativeTemporal ||
    hasLegacyVersionOnly ||
    TEMPORAL_AUDIT_PATTERN.test(query) ||
    /\b\d{4}-\d{2}-\d{2}\b/.test(query);

  const entities = extractEntities(query).filter(
    (ent) =>
      !QUESTION_STARTERS.has(ent.toLowerCase()) &&
      !/^v?\d+(?:\.\d+)*$/i.test(ent) &&
      !/^\d{4}-\d{2}-\d{2}$/.test(ent)
  );

  const tokens = tokenize(query);
  const hasMultiHopCues =
    MULTI_HOP_SYNTAX_PATTERN.test(query) ||
    (entities.length >= 3 && /\b(?:and|with|via|between)\b/i.test(query) && tokens.length >= 8);

  let tier: QueryTier;
  let reasoning: string;

  if (hasTemporalCues) {
    tier = 'TEMPORAL_AUDIT';
    reasoning = isComparativeTemporal
      ? 'Detected comparative temporal/version migration query across versions.'
      : asOfDate
        ? `Detected point-in-time temporal audit query (asOf=${asOfDate}).`
        : 'Detected temporal state / supersession audit query.';
  } else if (hasMultiHopCues) {
    tier = 'MULTI_HOP';
    reasoning = `Detected multi-hop associative query (${entities.length} entities, multi-clause structure).`;
  } else {
    tier = 'DIRECT_FACT';
    reasoning = 'Detected single-hop direct fact lookup.';
  }

  const defaultTopK = tier === 'DIRECT_FACT' ? 5 : 6;
  const defaultUsePPR = tier !== 'DIRECT_FACT';
  const defaultMaxCorrections = tier === 'DIRECT_FACT' ? 1 : 2;
  const useDecomposition = tier === 'MULTI_HOP' || (tier === 'TEMPORAL_AUDIT' && isComparativeTemporal);

  return {
    tier,
    asOfDate,
    topK: options.topK ?? defaultTopK,
    usePPR: options.usePPR ?? defaultUsePPR,
    useMaxSim: options.useMaxSim ?? true,
    useDecomposition,
    maxCorrections: options.maxCorrections ?? defaultMaxCorrections,
    isComparativeTemporal,
    isHistoricalAsOf,
    reasoning,
  };
}
