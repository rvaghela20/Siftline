import type { RagResponse } from '../types.ts';
import type { EvalCase, EvalSlice } from './datasets.ts';

export interface CaseEvalResult {
  testCase: EvalCase;
  response: RagResponse;
  recallAt3: number;
  recallAt5: number;
  mrrAt5: number;
  ndcgAt5: number;
  faithfulness: number;
  answerTokenF1: number;
  keyFactRecall: number;
  forbiddenFactHit: boolean;
  preferredSourceCited: boolean;
  supersessionPass: boolean | null;
  abstentionCorrect: boolean;
  isErrorWhenAnswered: boolean;
  latencyMs: number;
}

export interface AbstentionMetrics {
  precision: number;
  recall: number;
  f1: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
}

export interface RiskCoveragePoint {
  threshold: number;
  coverage: number;
  risk: number;
  answeredCount: number;
  errorCount: number;
}

export interface SliceSummary {
  slice: EvalSlice;
  count: number;
  recallAt3: number;
  recallAt5: number;
  mrrAt5: number;
  ndcgAt5: number;
  faithfulness: number;
  answerTokenF1: number;
  keyFactRecall: number;
  abstentionRate: number;
  p50LatencyMs: number;
  p95LatencyMs: number;
}

export interface BenchmarkSummary {
  totalCases: number;
  answerableCases: number;
  unanswerableCases: number;
  recallAt3: number;
  recallAt5: number;
  mrrAt5: number;
  ndcgAt5: number;
  faithfulness: number;
  answerTokenF1: number;
  keyFactRecall: number;
  abstention: AbstentionMetrics;
  supersessionAccuracy: number;
  p50LatencyMs: number;
  p95LatencyMs: number;
  riskCoverageAuc: number;
  riskCoverageSweep: RiskCoveragePoint[];
  bySlice: SliceSummary[];
}

const EVAL_STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'by', 'for', 'from',
  'has', 'have', 'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that', 'the',
  'their', 'this', 'to', 'was', 'were', 'which', 'with',
]);

function normalizeEvalTokens(text: string): string[] {
  const cleaned = text
    .replace(/\[\d+(?:,\s*\d+)*\]/g, ' ')
    .replace(/`([^`]+)`/g, ' $1 ')
    .toLowerCase();
  const raw = cleaned.match(/[a-z0-9]+(?:[._-][a-z0-9]+)*/g) ?? [];
  return raw.filter((tok) => tok.length > 0 && !EVAL_STOPWORDS.has(tok));
}

function uniqueSourcesInOrder(sources: string[], limit: number): string[] {
  const seen = new Set<string>();
  const ordered: string[] = [];
  for (const src of sources.slice(0, limit)) {
    if (!seen.has(src)) {
      seen.add(src);
      ordered.push(src);
    }
  }
  return ordered;
}

/**
 * Fraction of gold expectedDocSources present in the top-k cited sources.
 */
export function computeRecallAtK(
  retrievedSources: string[],
  expectedSources: string[],
  k: number
): number {
  if (expectedSources.length === 0) return 1;
  const topSet = new Set(retrievedSources.slice(0, k));
  let matched = 0;
  for (const exp of expectedSources) {
    if (topSet.has(exp)) matched++;
  }
  return matched / expectedSources.length;
}

/**
 * Reciprocal rank (1 / 1-based rank) of the first expected source within top-k.
 */
export function computeMrrAtK(
  retrievedSources: string[],
  expectedSources: string[],
  k: number
): number {
  if (expectedSources.length === 0) return 1;
  const expectedSet = new Set(expectedSources);
  const top = retrievedSources.slice(0, k);
  for (let i = 0; i < top.length; i++) {
    if (expectedSet.has(top[i])) {
      return 1 / (i + 1);
    }
  }
  return 0;
}

/**
 * Document-level NDCG@k with graded relevance (defaults to binary 2/0 if no grades map).
 */
export function computeNdcgAtK(
  retrievedSources: string[],
  gradedRelevance: Record<string, number>,
  k: number
): number {
  const idealGrades = Object.values(gradedRelevance)
    .filter((g) => g > 0)
    .sort((a, b) => b - a);
  if (idealGrades.length === 0) return 1;

  const uniqueRetrieved = uniqueSourcesInOrder(retrievedSources, k);
  let dcg = 0;
  for (let i = 0; i < uniqueRetrieved.length; i++) {
    const rel = gradedRelevance[uniqueRetrieved[i]] ?? 0;
    if (rel > 0) {
      dcg += (Math.pow(2, rel) - 1) / Math.log2(i + 2);
    }
  }

  let idcg = 0;
  const idealLen = Math.min(k, idealGrades.length);
  for (let i = 0; i < idealLen; i++) {
    idcg += (Math.pow(2, idealGrades[i]) - 1) / Math.log2(i + 2);
  }

  return idcg > 0 ? dcg / idcg : 0;
}

/**
 * Multiset token F1 between normalized non-stopword answer tokens and reference answer.
 */
export function computeAnswerTokenF1(prediction: string, reference: string): number {
  const predTokens = normalizeEvalTokens(prediction);
  const refTokens = normalizeEvalTokens(reference);
  if (predTokens.length === 0 || refTokens.length === 0) return 0;

  const refCounts = new Map<string, number>();
  for (const t of refTokens) {
    refCounts.set(t, (refCounts.get(t) ?? 0) + 1);
  }

  let overlap = 0;
  for (const t of predTokens) {
    const rem = refCounts.get(t) ?? 0;
    if (rem > 0) {
      overlap++;
      refCounts.set(t, rem - 1);
    }
  }

  if (overlap === 0) return 0;
  const precision = overlap / predTokens.length;
  const recall = overlap / refTokens.length;
  return (2 * precision * recall) / (precision + recall);
}

/**
 * Claim-level faithfulness from the response's GroundednessReport.
 */
export function computeFaithfulness(response: RagResponse): number {
  if (response.abstained) return 1;
  const claims = response.groundedness.claims;
  if (claims.length === 0) {
    return response.groundedness.overallScore;
  }
  const supported = claims.filter((c) => c.supported).length;
  return supported / claims.length;
}

/**
 * Binary Abstention F1 where Positive = abstained === true, Ground Truth = shouldAbstain === true.
 */
export function computeAbstentionMetrics(
  results: Array<{ shouldAbstain: boolean; abstained: boolean }>
): AbstentionMetrics {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;

  for (const r of results) {
    if (r.shouldAbstain && r.abstained) tp++;
    else if (!r.shouldAbstain && r.abstained) fp++;
    else if (r.shouldAbstain && !r.abstained) fn++;
    else tn++;
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : fn === 0 ? 1 : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : fp === 0 ? 1 : 0;
  const f1 =
    tp === 0 && fp === 0 && fn === 0
      ? 1
      : 2 * tp + fp + fn > 0
        ? (2 * tp) / (2 * tp + fp + fn)
        : 0;

  return {
    precision: round4(precision),
    recall: round4(recall),
    f1: round4(f1),
    tp,
    fp,
    fn,
    tn,
  };
}

/**
 * Fraction of temporal/supersession cases that do not abstain, cite the preferred
 * valid-at-asOf source, capture key facts, and avoid forbidden stale facts.
 */
export function computeSupersessionAccuracy(caseResults: CaseEvalResult[]): number {
  const temporal = caseResults.filter((r) => r.supersessionPass !== null);
  if (temporal.length === 0) return 1;
  const passed = temporal.filter((r) => r.supersessionPass === true).length;
  return passed / temporal.length;
}

/**
 * Linear-interpolated percentile (p in [0, 100]) over numeric values.
 */
export function computePercentile(values: number[], percentile: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  if (sorted.length === 1) return sorted[0];
  const rank = (Math.max(0, Math.min(100, percentile)) / 100) * (sorted.length - 1);
  const lo = Math.floor(rank);
  const hi = Math.ceil(rank);
  const frac = rank - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

/**
 * Sweeps confidence thresholds to produce Risk-Coverage points.
 * At threshold tau, a query is answered iff !response.abstained && response.confidence >= tau.
 */
export function computeRiskCoverageSweep(
  caseResults: CaseEvalResult[],
  thresholds: number[] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
): RiskCoveragePoint[] {
  const total = caseResults.length;
  if (total === 0) return [];

  return thresholds.map((threshold) => {
    const answered = caseResults.filter(
      (r) => !r.response.abstained && r.response.confidence >= threshold
    );
    const errorCount = answered.filter((r) => r.isErrorWhenAnswered).length;
    const coverage = answered.length / total;
    const risk = answered.length > 0 ? errorCount / answered.length : 0;
    return {
      threshold: round4(threshold),
      coverage: round4(coverage),
      risk: round4(risk),
      answeredCount: answered.length,
      errorCount,
    };
  });
}

/**
 * Trapezoidal area under the Risk-Coverage curve (lower is better).
 */
export function computeRiskCoverageAuc(points: RiskCoveragePoint[]): number {
  if (points.length === 0) return 0;
  const sorted = [...points].sort((a, b) => a.coverage - b.coverage);
  if (sorted.length === 1) return round4(sorted[0].coverage * sorted[0].risk);

  let auc = 0;
  // Anchor from (0, first.risk) if coverage starts above 0
  if (sorted[0].coverage > 0) {
    auc += sorted[0].coverage * sorted[0].risk;
  }
  for (let i = 1; i < sorted.length; i++) {
    const dx = sorted[i].coverage - sorted[i - 1].coverage;
    const avgRisk = (sorted[i].risk + sorted[i - 1].risk) / 2;
    auc += dx * avgRisk;
  }
  return round4(auc);
}

/**
 * Evaluates a single (EvalCase, RagResponse) pair across all metrics.
 */
export function evaluateCase(testCase: EvalCase, response: RagResponse): CaseEvalResult {
  const citedSources = response.citations.map((c) => c.source);
  const relevanceMap: Record<string, number> =
    testCase.gradedRelevance ??
    Object.fromEntries(testCase.expectedDocSources.map((s) => [s, 2]));

  const recallAt3 = testCase.shouldAbstain
    ? 1
    : computeRecallAtK(citedSources, testCase.expectedDocSources, 3);
  const recallAt5 = testCase.shouldAbstain
    ? 1
    : computeRecallAtK(citedSources, testCase.expectedDocSources, 5);
  const mrrAt5 = testCase.shouldAbstain
    ? 1
    : computeMrrAtK(citedSources, testCase.expectedDocSources, 5);
  const ndcgAt5 = testCase.shouldAbstain
    ? 1
    : computeNdcgAtK(citedSources, relevanceMap, 5);

  const faithfulness = computeFaithfulness(response);
  const answerTokenF1 =
    testCase.shouldAbstain || response.abstained
      ? 0
      : computeAnswerTokenF1(response.answer, testCase.referenceAnswer);

  const answerLower = response.answer.toLowerCase();
  const keyFactRecall =
    testCase.keyFacts.length === 0
      ? 1
      : response.abstained
        ? 0
        : testCase.keyFacts.filter((kf) => answerLower.includes(kf.toLowerCase())).length /
          testCase.keyFacts.length;

  const bodyWithoutNotes = response.answer.split(/\bNote \(/)[0].toLowerCase();
  const forbiddenFactHit =
    !response.abstained &&
    (testCase.forbiddenFacts ?? []).some((ff) =>
      bodyWithoutNotes.includes(ff.toLowerCase())
    );

  const preferredSourceCited =
    !testCase.preferredSource || citedSources.includes(testCase.preferredSource);

  let supersessionPass: boolean | null = null;
  if (testCase.slice === 'TEMPORAL_AUDIT') {
    supersessionPass =
      !response.abstained &&
      preferredSourceCited &&
      keyFactRecall >= 0.5 &&
      !forbiddenFactHit;
  }

  const abstentionCorrect = response.abstained === testCase.shouldAbstain;
  const isErrorWhenAnswered =
    testCase.shouldAbstain || keyFactRecall < 0.5 || forbiddenFactHit;

  return {
    testCase,
    response,
    recallAt3: round4(recallAt3),
    recallAt5: round4(recallAt5),
    mrrAt5: round4(mrrAt5),
    ndcgAt5: round4(ndcgAt5),
    faithfulness: round4(faithfulness),
    answerTokenF1: round4(answerTokenF1),
    keyFactRecall: round4(keyFactRecall),
    forbiddenFactHit,
    preferredSourceCited,
    supersessionPass,
    abstentionCorrect,
    isErrorWhenAnswered,
    latencyMs: response.durationMs,
  };
}

/**
 * Aggregates all case-level evaluations into a full BenchmarkSummary.
 */
export function aggregateBenchmarkMetrics(caseResults: CaseEvalResult[]): BenchmarkSummary {
  const answerable = caseResults.filter((r) => !r.testCase.shouldAbstain);
  const unanswerable = caseResults.filter((r) => r.testCase.shouldAbstain);
  const answered = answerable.filter((r) => !r.response.abstained);

  const abstention = computeAbstentionMetrics(
    caseResults.map((r) => ({
      shouldAbstain: r.testCase.shouldAbstain,
      abstained: r.response.abstained,
    }))
  );

  const riskCoverageSweep = computeRiskCoverageSweep(caseResults);
  const riskCoverageAuc = computeRiskCoverageAuc(riskCoverageSweep);

  const slices: EvalSlice[] = [
    'DIRECT_FACT',
    'MULTI_HOP',
    'TEMPORAL_AUDIT',
    'UNANSWERABLE',
  ];

  const bySlice: SliceSummary[] = slices
    .map((slice) => {
      const subset = caseResults.filter((r) => r.testCase.slice === slice);
      if (subset.length === 0) return null;
      const subsetLatencies = subset.map((r) => r.latencyMs);
      const subsetAnswered = subset.filter((r) => !r.response.abstained);
      return {
        slice,
        count: subset.length,
        recallAt3: round4(mean(subset.map((r) => r.recallAt3))),
        recallAt5: round4(mean(subset.map((r) => r.recallAt5))),
        mrrAt5: round4(mean(subset.map((r) => r.mrrAt5))),
        ndcgAt5: round4(mean(subset.map((r) => r.ndcgAt5))),
        faithfulness: round4(
          subsetAnswered.length > 0
            ? mean(subsetAnswered.map((r) => r.faithfulness))
            : 1
        ),
        answerTokenF1: round4(mean(subset.map((r) => r.answerTokenF1))),
        keyFactRecall: round4(mean(subset.map((r) => r.keyFactRecall))),
        abstentionRate: round4(
          subset.filter((r) => r.response.abstained).length / subset.length
        ),
        p50LatencyMs: round4(computePercentile(subsetLatencies, 50)),
        p95LatencyMs: round4(computePercentile(subsetLatencies, 95)),
      };
    })
    .filter((s): s is SliceSummary => s !== null);

  const allLatencies = caseResults.map((r) => r.latencyMs);

  return {
    totalCases: caseResults.length,
    answerableCases: answerable.length,
    unanswerableCases: unanswerable.length,
    recallAt3: round4(mean(answerable.map((r) => r.recallAt3))),
    recallAt5: round4(mean(answerable.map((r) => r.recallAt5))),
    mrrAt5: round4(mean(answerable.map((r) => r.mrrAt5))),
    ndcgAt5: round4(mean(answerable.map((r) => r.ndcgAt5))),
    faithfulness: round4(
      answered.length > 0 ? mean(answered.map((r) => r.faithfulness)) : 1
    ),
    answerTokenF1: round4(mean(answerable.map((r) => r.answerTokenF1))),
    keyFactRecall: round4(mean(answerable.map((r) => r.keyFactRecall))),
    abstention,
    supersessionAccuracy: round4(computeSupersessionAccuracy(caseResults)),
    p50LatencyMs: round4(computePercentile(allLatencies, 50)),
    p95LatencyMs: round4(computePercentile(allLatencies, 95)),
    riskCoverageAuc,
    riskCoverageSweep,
    bySlice,
  };
}

function mean(nums: number[]): number {
  if (nums.length === 0) return 0;
  return nums.reduce((acc, n) => acc + n, 0) / nums.length;
}

function round4(n: number): number {
  return Number(n.toFixed(4));
}
