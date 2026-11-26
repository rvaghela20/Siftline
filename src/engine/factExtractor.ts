import type { BiTemporalFact, Chunk, FactPolarity } from '../types.ts';
import {
  extractNumbersWithUnits,
  hasNegationCue,
  splitAtomicClauses,
} from '../utils/text.ts';

const FNV64_OFFSET = 0xcbf29ce484222325n;
const FNV64_PRIME = 0x100000001b3n;
const FNV64_MASK = 0xffffffffffffffffn;

function hashFactId(input: string): string {
  let hash = FNV64_OFFSET;
  for (let i = 0; i < input.length; i++) {
    hash ^= BigInt(input.charCodeAt(i));
    hash = (hash * FNV64_PRIME) & FNV64_MASK;
  }
  return `fact_${hash.toString(16).padStart(16, '0')}`;
}

function toSnakeKey(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[`'"]/g, '')
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
}

/**
 * Strips version tags and staleness qualifiers so cross-version facts
 * (e.g. "Legacy Gateway v1.2" vs "Production Gateway v2.4") normalize to the same subject.
 */
function canonicalizeSubject(raw: string): string {
  const cleaned = raw
    .replace(/\b(?:in|on|at|by|for|to|from|the|a|an|all|legacy|current|production|prod|new|old|updated)\b/gi, ' ')
    .replace(/\bv?\d+(?:\.\d+)+\b/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  return toSnakeKey(cleaned);
}

const KNOWN_PREDICATE_PATTERNS: Array<{ pattern: RegExp; predicate: string }> = [
  { pattern: /\b(?:response\s+)?cache\s+ttl\b/i, predicate: 'cache_ttl' },
  { pattern: /\bmax\s*retries\b|\bmaxretries\b/i, predicate: 'max_retries' },
  { pattern: /\bp(\d+)\s+latency\s+slo\b/i, predicate: 'p99_latency_slo' },
  { pattern: /\blatency\s+slo\b/i, predicate: 'latency_slo' },
  { pattern: /\bfailover\b|\bpromotes\s+a\s+read\s+replica\b/i, predicate: 'failover_time' },
  { pattern: /\berror\s+rate(?:s)?\b/i, predicate: 'error_rate_threshold' },
  { pattern: /\bcircuit\s+breaker\b/i, predicate: 'circuit_breaker_window' },
  { pattern: /\bbasic\s+token\s+auth\b/i, predicate: 'basic_token_auth' },
  { pattern: /\b(?:short-lived\s+)?jwt(?:\s+token(?:s)?)?\s+ttl\b|\bjwt\s+(?:expiry|expiration|ttl)\b/i, predicate: 'jwt_ttl' },
  { pattern: /\bmtls\b/i, predicate: 'mtls_auth' },
  { pattern: /\bbatch(?:\s+size)?\b/i, predicate: 'replay_batch_size' },
  { pattern: /\btimeout\b/i, predicate: 'timeout' },
  { pattern: /\bport\b/i, predicate: 'port' },
];

const FEATURE_CAPABILITY_PATTERNS: Array<{ pattern: RegExp; predicate: string }> = [
  { pattern: /\bbasic\s+token\s+auth\b/i, predicate: 'basic_token_auth' },
  { pattern: /\bmtls\b/i, predicate: 'mtls_auth' },
  { pattern: /\bshort-lived\s+jwt(?:\s+tokens?)?\b/i, predicate: 'jwt_auth' },
  { pattern: /\bexponential\s+backoff\b/i, predicate: 'exponential_backoff' },
  { pattern: /\bfixed\s+linear\s+backoff\b/i, predicate: 'linear_backoff' },
  { pattern: /\bopentelemetry\b/i, predicate: 'opentelemetry_export' },
];

const NON_SUBJECT_TOKENS = new Set([
  'ttl',
  'slo',
  'maxretries',
  'max_retries',
  'jwt',
  'mtls',
  'otlp',
  'grpc',
  'dlq_events',
  'basic',
  'production',
  'legacy',
  'current',
]);

function inferSubject(clause: string, chunk: Omit<Chunk, 'embedding'>): string {
  const isCandidateSubject = (ent: string): string | null => {
    if (/^v?\d+(?:\.\d+)+$/i.test(ent) || /^\d{4}-\d{2}-\d{2}$/.test(ent)) return null;
    const canon = canonicalizeSubject(ent);
    if (!canon || NON_SUBJECT_TOKENS.has(canon)) return null;
    return canon;
  };

  // Prefer specific system/component entities mentioned directly in the clause,
  // prioritizing entities that also appear in the immediate section heading.
  const clauseLower = clause.toLowerCase();
  const sectionLeaf = (chunk.headingPath[chunk.headingPath.length - 1] ?? '').toLowerCase();
  const clauseMatches: string[] = [];
  const sectionClauseMatches: string[] = [];
  for (const ent of chunk.entities) {
    const canon = isCandidateSubject(ent);
    if (canon && clauseLower.includes(ent.toLowerCase())) {
      clauseMatches.push(canon);
      if (sectionLeaf.includes(ent.toLowerCase())) {
        sectionClauseMatches.push(canon);
      }
    }
  }
  if (sectionClauseMatches.length > 0) {
    sectionClauseMatches.sort((a, b) => a.length - b.length);
    return sectionClauseMatches[0];
  }
  if (clauseMatches.length > 0) {
    clauseMatches.sort((a, b) => a.length - b.length);
    return clauseMatches[0];
  }

  // Fallback to primary document/heading subject (anchors "The upstream client" -> "gateway")
  const headerContext = `${chunk.docTitle} ${chunk.headingPath.join(' ')}`.toLowerCase();
  const headerMatches: string[] = [];
  for (const ent of chunk.entities) {
    const canon = isCandidateSubject(ent);
    if (canon && headerContext.includes(ent.toLowerCase())) {
      headerMatches.push(canon);
    }
  }
  if (headerMatches.length > 0) {
    headerMatches.sort((a, b) => a.length - b.length);
    return headerMatches[0];
  }

  const titleCanon = canonicalizeSubject(chunk.docTitle);
  if (titleCanon) return titleCanon.split('_').slice(0, 2).join('_');
  return 'system';
}

function parseNumericAndUnit(token: string): { numericValue: number | null; unit: string | null } {
  const m = token.match(/^(\d+(?:\.\d+)?)([a-z%]+)?$/i);
  if (!m) return { numericValue: null, unit: null };
  const num = Number(m[1]);
  return {
    numericValue: Number.isNaN(num) ? null : num,
    unit: m[2] ? m[2].toLowerCase() : null,
  };
}

function extractPredicateFromClause(clause: string): string | null {
  for (const entry of KNOWN_PREDICATE_PATTERNS) {
    if (entry.pattern.test(clause)) {
      if (entry.predicate === 'p99_latency_slo') {
        if (/\bread\b/i.test(clause) && !/\bwrite\b/i.test(clause)) return 'p99_latency_slo_read';
        if (/\bwrite\b/i.test(clause) && !/\bread\b/i.test(clause)) return 'p99_latency_slo_write';
      }
      return entry.predicate;
    }
  }

  // Generic declarative "<noun> (is set to|sets|to|of|=|:) <number>"
  const generic = clause.match(
    /(?:`([A-Za-z0-9_.-]+)`|\b([a-z][a-z0-9_-]{2,}(?:\s+[a-z0-9_-]{2,}){0,2}))\s+(?:is\s+set\s+to|sets?|reduces?|increases?|enforces?|requires?|limit\s+of|of|to|=|:)\s+\d/i
  );
  const rawPred = generic?.[1] ?? generic?.[2];
  if (rawPred) {
    const key = toSnakeKey(rawPred);
    if (key && key.length >= 3) return key;
  }
  return null;
}

/**
 * Deterministic bi-temporal fact extractor producing structured (subject, predicate,
 * objectValue, numericValue, unit, polarity, validAt, invalidAt) records from a chunk.
 */
export function extractFactsFromChunk(
  chunk: Omit<Chunk, 'embedding'>,
  createdAtIso = new Date().toISOString()
): BiTemporalFact[] {
  const validAt = chunk.validFrom ?? chunk.updatedAt;
  const invalidAt = chunk.validTo ?? null;
  const clauses = splitAtomicClauses(chunk.text);
  const facts: BiTemporalFact[] = [];
  const seen = new Set<string>();

  const pushFact = (params: {
    subject: string;
    predicate: string;
    objectValue: string;
    numericValue: number | null;
    unit: string | null;
    polarity: FactPolarity;
    sourceSentence: string;
  }) => {
    const dedupKey = `${params.subject}|${params.predicate}|${params.objectValue}|${params.polarity}`;
    if (seen.has(dedupKey)) return;
    seen.add(dedupKey);

    const id = hashFactId(`${chunk.id}|${dedupKey}`);
    facts.push({
      id,
      subject: params.subject,
      predicate: params.predicate,
      objectValue: params.objectValue,
      numericValue: params.numericValue,
      unit: params.unit,
      polarity: params.polarity,
      validAt,
      invalidAt,
      createdAt: createdAtIso,
      expiredAt: null,
      authority: chunk.authority,
      docId: chunk.docId,
      chunkId: chunk.id,
      supersededBy: null,
      sourceSentence: params.sourceSentence,
    });
  };

  for (const clause of clauses) {
    const cleanClause = clause.replace(/\[\d+(?:,\s*\d+)*\]/g, '').trim();
    if (cleanClause.length < 10) continue;

    const subject = inferSubject(cleanClause, chunk);
    const polarity: FactPolarity = hasNegationCue(cleanClause) ? 'negate' : 'affirm';

    // 1. Extract numeric / threshold / metric facts
    const allNums = extractNumbersWithUnits(cleanClause).filter(
      (n) => !/^v\d+(?:\.\d+)+$/i.test(n) && !/^\d{4}-\d{2}-\d{2}$/.test(n)
    );

    const predicate = extractPredicateFromClause(cleanClause);
    if (predicate && allNums.length > 0) {
      // Handle multi-target SLO clauses like "120 ms for authenticated read endpoints and 280 ms for write mutations"
      const readWriteMatches = [
        ...cleanClause.matchAll(
          /(\d+(?:\.\d+)?(?:\s*(?:ms|s|m|h|%|x))?)\s+(?:for|on)\s+(?:authenticated\s+)?(read|write)\b/gi
        ),
      ];
      if (readWriteMatches.length > 0 && predicate.includes('slo')) {
        for (const rwm of readWriteMatches) {
          const valToken = rwm[1].toLowerCase().replace(/\s+/g, '');
          const rwKind = rwm[2].toLowerCase();
          const { numericValue, unit } = parseNumericAndUnit(valToken);
          pushFact({
            subject,
            predicate: `p99_latency_slo_${rwKind}`,
            objectValue: valToken,
            numericValue,
            unit,
            polarity,
            sourceSentence: cleanClause,
          });
        }
      } else {
        // Pick primary value token after assignment/action verb if possible, else first numeric token
        const afterVerb = cleanClause.split(/\b(?:to|of|within|after|exceed|=|:)\b/i).slice(1).join(' ');
        const afterNums = afterVerb
          ? extractNumbersWithUnits(afterVerb).filter(
              (n) => !/^v\d+(?:\.\d+)+$/i.test(n) && !/^\d{4}-\d{2}-\d{2}$/.test(n)
            )
          : [];
        const chosen = afterNums[0] ?? allNums[0];
        const { numericValue, unit } = parseNumericAndUnit(chosen);
        pushFact({
          subject,
          predicate,
          objectValue: chosen,
          numericValue,
          unit,
          polarity,
          sourceSentence: cleanClause,
        });
      }
    }

    // 2. Extract feature/capability status polarity facts
    for (const feat of FEATURE_CAPABILITY_PATTERNS) {
      if (!feat.pattern.test(cleanClause)) continue;
      let statusVal = polarity === 'negate' ? 'disabled' : 'enabled';
      if (/\bdeprecated\b/i.test(cleanClause)) statusVal = 'deprecated';
      else if (/\bremoved\b/i.test(cleanClause)) statusVal = 'removed';
      else if (/\brequires?\b/i.test(cleanClause) && polarity === 'affirm') statusVal = 'required';
      else if (/\bsupports?\b/i.test(cleanClause) && polarity === 'affirm') statusVal = 'supported';

      pushFact({
        subject,
        predicate: feat.predicate,
        objectValue: statusVal,
        numericValue: null,
        unit: null,
        polarity,
        sourceSentence: cleanClause,
      });
    }
  }

  return facts;
}
