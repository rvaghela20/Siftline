import type {
  ClaimVerification,
  GroundednessReport,
  SearchHit,
} from '../types.ts';
import {
  extractNumbersWithUnits,
  hasNegationCue,
  splitAtomicClauses,
  splitSentences,
  tokenize,
} from '../utils/text.ts';

function computeEvidenceIdf(evidence: SearchHit[]): Map<string, number> {
  const N = Math.max(1, evidence.length);
  const df = new Map<string, number>();

  for (const hit of evidence) {
    const unique = new Set(hit.chunk.tokens);
    for (const tok of unique) {
      df.set(tok, (df.get(tok) ?? 0) + 1);
    }
  }

  const idf = new Map<string, number>();
  for (const [tok, docFreq] of df) {
    idf.set(tok, Math.log(1 + (N - docFreq + 0.5) / (docFreq + 0.5)));
  }
  return idf;
}

function findBestMatchingEvidenceClause(
  claimTokens: Set<string>,
  chunkText: string
): string {
  const clauses = splitAtomicClauses(chunkText);
  if (clauses.length === 0) return chunkText;

  let bestClause = clauses[0];
  let bestOverlap = -1;

  for (const clause of clauses) {
    const cTokens = tokenize(clause);
    let overlap = 0;
    for (const ct of cTokens) {
      if (claimTokens.has(ct)) overlap++;
    }
    const normOverlap = cTokens.length > 0 ? overlap / Math.sqrt(cTokens.length) : 0;
    if (normOverlap > bestOverlap) {
      bestOverlap = normOverlap;
      bestClause = clause;
    }
  }

  return bestClause;
}

/**
 * Post-Generation Self-RAG Critic:
 * Splits synthesized answers into atomic clauses and verifies three invariants
 * against cited evidence:
 * 1. IDF-weighted lexical overlap (no free no-number bonus)
 * 2. Exact number+unit/version/date fidelity (`45s` != `45ms`, `5` != `45s`)
 * 3. Negation/deprecation polarity alignment against the matched evidence clause
 */
export function verifyGroundedness(
  answer: string,
  evidence: SearchHit[]
): GroundednessReport {
  const nonNoteText = splitSentences(answer)
    .filter((s) => !s.startsWith('Note ('))
    .join(' ');

  const atomicClauses = splitAtomicClauses(nonNoteText).filter(
    (c) => !c.startsWith('Note (')
  );

  if (atomicClauses.length === 0 || evidence.length === 0) {
    return {
      overallScore: evidence.length > 0 ? 0.5 : 0,
      claims: [],
      unsupportedCount: 0,
      repaired: false,
    };
  }

  const N = Math.max(1, evidence.length);
  const maxIdf = Math.log(1 + (N + 0.5) / 0.5);
  const idfMap = computeEvidenceIdf(evidence);

  const claims: ClaimVerification[] = atomicClauses.map((clause) => {
    const cleanClause = clause.replace(/\[\d+(?:,\s*\d+)*\]/g, '').trim();
    const sTokens = [...new Set(tokenize(cleanClause))];
    const sTokenSet = new Set(sTokens);
    const claimNums = extractNumbersWithUnits(cleanClause);
    const claimNegated = hasNegationCue(cleanClause);

    // Check explicit citations if present
    const citedIndices = [...clause.matchAll(/\[(\d+)\]/g)]
      .map((m) => Number(m[1]) - 1)
      .filter((idx) => idx >= 0 && idx < evidence.length);

    const candidateHits =
      citedIndices.length > 0
        ? citedIndices.map((idx) => evidence[idx])
        : evidence;

    let totalIdf = 0;
    for (const tok of sTokens) {
      totalIdf += idfMap.get(tok) ?? maxIdf;
    }

    let bestScore = 0;
    const supportingChunkIds: string[] = [];
    let numericMismatch = false;
    let polarityMismatch = false;

    for (const hit of candidateHits) {
      const eTokens = new Set(hit.chunk.tokens);
      let matchedIdf = 0;
      for (const tok of sTokens) {
        if (eTokens.has(tok)) {
          matchedIdf += idfMap.get(tok) ?? maxIdf;
        }
      }
      const idfOverlap = totalIdf > 0 ? matchedIdf / totalIdf : 0;

      // Exact number+unit / version / date verification
      let numMatchRatio = 1;
      if (claimNums.length > 0) {
        const chunkNums = new Set(extractNumbersWithUnits(hit.chunk.text));
        const foundNums = claimNums.filter((n) => chunkNums.has(n));
        numMatchRatio = foundNums.length / claimNums.length;
        if (numMatchRatio < 1 && idfOverlap > 0.3) {
          numericMismatch = true;
        }
      }

      // Polarity / negation alignment against the best-matching evidence clause
      const bestEvClause = findBestMatchingEvidenceClause(sTokenSet, hit.chunk.text);
      const evNegated = hasNegationCue(bestEvClause);
      const hasPolarityInversion = claimNegated !== evNegated && idfOverlap >= 0.3;
      if (hasPolarityInversion) {
        polarityMismatch = true;
      }

      // No free +0.25 bonus when a sentence has no numbers
      let score =
        claimNums.length > 0
          ? idfOverlap * 0.7 + numMatchRatio * 0.3
          : idfOverlap;

      if (hasPolarityInversion) {
        score *= 0.25;
      }

      if (score > bestScore) bestScore = score;

      const numericOk = claimNums.length === 0 || (numMatchRatio >= 0.85 && (claimNums.length > 2 || numMatchRatio === 1));
      if (score >= 0.52 && numericOk && !hasPolarityInversion) {
        supportingChunkIds.push(hit.chunk.id);
      }
    }

    const supported = supportingChunkIds.length > 0 && bestScore >= 0.52;
    let issue: string | undefined;
    if (!supported) {
      if (polarityMismatch) {
        issue = 'Polarity/negation inversion against cited evidence.';
      } else if (numericMismatch) {
        issue = 'Numeric or unit literal not verified in cited evidence.';
      } else {
        issue = 'Insufficient IDF-weighted lexical/factual overlap with cited evidence.';
      }
    }

    return {
      sentence: clause,
      supported,
      supportScore: Number(bestScore.toFixed(3)),
      supportingChunkIds,
      issue,
    };
  });

  const unsupportedCount = claims.filter((c) => !c.supported).length;
  const overallScore = Number(
    (
      claims.reduce((sum, c) => sum + c.supportScore, 0) /
      Math.max(1, claims.length)
    ).toFixed(3)
  );

  return {
    overallScore,
    claims,
    unsupportedCount,
    repaired: false,
  };
}
