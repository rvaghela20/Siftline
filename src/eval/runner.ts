import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { RagProvider, RagQueryOptions } from '../types.ts';
import { SiftlineEngine } from '../engine/ragEngine.ts';
import { ENTERPRISE_DATASET, GOLDEN_DATASET, type EvalCase } from './datasets.ts';
import {
  aggregateBenchmarkMetrics,
  evaluateCase,
  type BenchmarkSummary,
  type CaseEvalResult,
} from './metrics.ts';

export type BenchmarkSuiteName = 'golden' | 'enterprise';

export interface BenchmarkRunOptions {
  suite?: BenchmarkSuiteName;
  corpusDir?: string;
  cases?: EvalCase[];
  provider?: RagProvider;
  topK?: number;
  maxCorrections?: number;
  minConfidence?: number;
  enableGraphExpansion?: boolean;
  usePPR?: boolean;
  useMaxSim?: boolean;
  strictGrounding?: boolean;
  silent?: boolean;
  verbose?: boolean;
  json?: boolean;
}

export interface BenchmarkReport {
  suite: BenchmarkSuiteName;
  corpusDir: string;
  docsIngested: number;
  summary: BenchmarkSummary;
  results: CaseEvalResult[];
}

export interface AblationVariantResult {
  name: string;
  summary: BenchmarkSummary;
}

export interface AblationReport {
  suite: BenchmarkSuiteName;
  docsIngested: number;
  variants: AblationVariantResult[];
}

/**
 * Ingests the selected benchmark corpus into an in-memory SiftlineEngine, executes
 * all benchmark cases across 4 slices, and computes IR + generation + safety metrics.
 */
export async function runBenchmark(
  options: BenchmarkRunOptions = {}
): Promise<BenchmarkReport> {
  const suite: BenchmarkSuiteName = options.suite ?? 'golden';
  const corpusDir =
    options.corpusDir ??
    resolve(
      import.meta.dirname,
      suite === 'enterprise' ? '../../eval-corpus' : '../../demo-corpus'
    );
  const cases =
    options.cases ?? (suite === 'enterprise' ? ENTERPRISE_DATASET : GOLDEN_DATASET);
  const topK = options.topK ?? 5;
  const maxCorrections = options.maxCorrections ?? 2;
  const minConfidence = options.minConfidence ?? 0.25;
  const enableGraphExpansion = options.enableGraphExpansion ?? true;
  const strictGrounding = options.strictGrounding ?? true;

  const engine = new SiftlineEngine(':memory:', options.provider);
  const results: CaseEvalResult[] = [];

  try {
    const ingestedDocs = await engine.ingestDirectory(corpusDir);

    for (const testCase of cases) {
      const queryOpts: RagQueryOptions = {
        topK,
        maxCorrections,
        minConfidence,
        enableGraphExpansion,
        strictGrounding,
        ...(options.usePPR !== undefined ? { usePPR: options.usePPR } : {}),
        ...(options.useMaxSim !== undefined ? { useMaxSim: options.useMaxSim } : {}),
        ...(testCase.asOf ? { asOf: testCase.asOf } : {}),
      };
      const response = await engine.query(testCase.query, queryOpts);
      results.push(evaluateCase(testCase, response));
    }

    const summary = aggregateBenchmarkMetrics(results);
    const report: BenchmarkReport = {
      suite,
      corpusDir,
      docsIngested: ingestedDocs.length,
      summary,
      results,
    };

    if (!options.silent) {
      if (options.json) {
        console.log(JSON.stringify(summary, null, 2));
      } else {
        printScorecard(report, options.verbose ?? false);
      }
    }

    return report;
  } finally {
    engine.close();
  }
}

/**
 * Runs a 4-way ablation comparison on the same corpus and dataset:
 * 1) Single-Pass Baseline (no PPR, no MaxSim, no self-correction loop)
 * 2) + Self-Correction Loop (CRAG + decomposition + Self-RAG repair)
 * 3) + ColBERT-Lite MaxSim Reranking
 * 4) Full Siftline Engine (PPR + MaxSim + Bi-Temporal + Self-Correction)
 */
export async function runAblationStudy(
  options: Omit<BenchmarkRunOptions, 'usePPR' | 'useMaxSim' | 'maxCorrections' | 'enableGraphExpansion'> = {}
): Promise<AblationReport> {
  const suite: BenchmarkSuiteName = options.suite ?? 'enterprise';
  const configs: Array<{
    name: string;
    overrides: Partial<BenchmarkRunOptions>;
  }> = [
    {
      name: 'Single-Pass Baseline',
      overrides: {
        usePPR: false,
        useMaxSim: false,
        maxCorrections: 0,
        enableGraphExpansion: false,
      },
    },
    {
      name: '+ Self-Correction Loop',
      overrides: {
        usePPR: false,
        useMaxSim: false,
        maxCorrections: 2,
        enableGraphExpansion: true,
      },
    },
    {
      name: '+ ColBERT-Lite MaxSim',
      overrides: {
        usePPR: false,
        useMaxSim: true,
        maxCorrections: 2,
        enableGraphExpansion: true,
      },
    },
    {
      name: 'Full Siftline Engine',
      overrides: {
        usePPR: true,
        useMaxSim: true,
        maxCorrections: 2,
        enableGraphExpansion: true,
      },
    },
  ];

  const variants: AblationVariantResult[] = [];
  let docsIngested = 0;

  for (const cfg of configs) {
    const report = await runBenchmark({
      ...options,
      ...cfg.overrides,
      suite,
      silent: true,
    });
    docsIngested = report.docsIngested;
    variants.push({ name: cfg.name, summary: report.summary });
  }

  const ablation: AblationReport = { suite, docsIngested, variants };
  if (!options.silent) {
    if (options.json) {
      console.log(JSON.stringify(ablation, null, 2));
    } else {
      printAblationTable(ablation);
    }
  }
  return ablation;
}

export function printAblationTable(report: AblationReport): void {
  const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;
  console.log('\n=========================================================================================');
  console.log(` Siftline Ablation Study (suite: ${report.suite}, ${report.docsIngested} docs)`);
  console.log('=========================================================================================');
  console.log(
    ' Configuration                | R@3    | R@5    | MRR@5 | NDCG  | KeyFact | Super | AbstF1 | p50/p95 ms'
  );
  console.log('-----------------------------------------------------------------------------------------');
  for (const v of report.variants) {
    const s = v.summary;
    console.log(
      ` ${v.name.padEnd(28)} | ${pct(s.recallAt3).padStart(6)} | ${pct(s.recallAt5).padStart(6)} | ${s.mrrAt5.toFixed(3)} | ${s.ndcgAt5.toFixed(3)} | ${pct(s.keyFactRecall).padStart(7)} | ${pct(s.supersessionAccuracy).padStart(5)} | ${s.abstention.f1.toFixed(3)}  | ${s.p50LatencyMs.toFixed(1)}/${s.p95LatencyMs.toFixed(1)}`
    );
  }
  console.log('=========================================================================================\n');
}

export function printScorecard(report: BenchmarkReport, verbose = false): void {
  const { summary } = report;
  const pct = (v: number): string => `${(v * 100).toFixed(1)}%`;

  console.log('\n============================================================');
  console.log(` Siftline Evaluation Scorecard (suite: ${report.suite})`);
  console.log('============================================================');
  console.log(
    ` Corpus: ${report.docsIngested} docs | Cases: ${summary.totalCases} (${summary.answerableCases} answerable, ${summary.unanswerableCases} unanswerable)`
  );
  console.log('------------------------------------------------------------');
  console.log(` Recall@3            : ${pct(summary.recallAt3)}`);
  console.log(` Recall@5            : ${pct(summary.recallAt5)}`);
  console.log(` MRR@5               : ${summary.mrrAt5.toFixed(3)}`);
  console.log(` NDCG@5              : ${summary.ndcgAt5.toFixed(3)}`);
  console.log(` Faithfulness        : ${pct(summary.faithfulness)}`);
  console.log(` Answer Token F1     : ${summary.answerTokenF1.toFixed(3)}`);
  console.log(` Key Fact Recall     : ${pct(summary.keyFactRecall)}`);
  console.log(
    ` Abstention F1       : ${summary.abstention.f1.toFixed(3)} (P=${summary.abstention.precision.toFixed(2)}, R=${summary.abstention.recall.toFixed(2)}, TP=${summary.abstention.tp} FP=${summary.abstention.fp} FN=${summary.abstention.fn} TN=${summary.abstention.tn})`
  );
  console.log(` Supersession Acc    : ${pct(summary.supersessionAccuracy)}`);
  console.log(
    ` Latency (p50 / p95) : ${summary.p50LatencyMs.toFixed(1)} ms / ${summary.p95LatencyMs.toFixed(1)} ms`
  );
  console.log(` Risk-Coverage AUC   : ${summary.riskCoverageAuc.toFixed(4)}`);

  console.log('\n--- Per-Slice Breakdown ------------------------------------');
  for (const s of summary.bySlice) {
    console.log(
      ` ${s.slice.padEnd(15)} n=${String(s.count).padEnd(2)} | R@3=${pct(s.recallAt3).padStart(5)} | R@5=${pct(s.recallAt5).padStart(5)} | MRR=${s.mrrAt5.toFixed(3)} | NDCG=${s.ndcgAt5.toFixed(3)} | TokF1=${s.answerTokenF1.toFixed(3)} | KeyFact=${pct(s.keyFactRecall).padStart(5)} | Abst=${pct(s.abstentionRate).padStart(5)}`
    );
  }

  console.log('\n--- Risk-Coverage Sweep ------------------------------------');
  for (const pt of summary.riskCoverageSweep) {
    console.log(
      ` minConf>=${pt.threshold.toFixed(1)} | Coverage=${pct(pt.coverage).padStart(5)} (${pt.answeredCount}/${summary.totalCases}) | Risk=${pct(pt.risk).padStart(5)} (${pt.errorCount} errs)`
    );
  }

  if (verbose) {
    console.log('\n--- Case Details -------------------------------------------');
    for (const r of report.results) {
      const status = r.testCase.shouldAbstain
        ? r.abstentionCorrect
          ? 'PASS(ABSTAIN)'
          : 'FAIL(NO_ABSTAIN)'
        : r.response.abstained
          ? 'FAIL(OVER_REFUSAL)'
          : r.keyFactRecall >= 0.5 && !r.forbiddenFactHit
            ? 'PASS'
            : 'WARN';
      const sources = r.response.citations.map((c) => c.source).join(', ') || 'none';
      console.log(
        ` [${status}] ${r.testCase.id} (${r.testCase.slice}) | R@5=${r.recallAt5.toFixed(2)} F1=${r.answerTokenF1.toFixed(2)} KF=${r.keyFactRecall.toFixed(2)} Conf=${r.response.confidence.toFixed(2)} | cited=[${sources}]`
      );
      if (status !== 'PASS' && status !== 'PASS(ABSTAIN)') {
        console.log(`    answer: ${r.response.answer}`);
      }
    }
  }
  console.log('============================================================\n');
}

function isDirectCliExecution(): boolean {
  if (!process.argv[1]) return false;
  const argvPath = resolve(process.argv[1]);
  const selfPath = fileURLToPath(import.meta.url);
  if (process.platform === 'win32') {
    return argvPath.toLowerCase() === selfPath.toLowerCase();
  }
  return argvPath === selfPath;
}

if (isDirectCliExecution()) {
  const argv = process.argv.slice(2);
  const args = new Set(argv);
  const suiteArg = argv.find((a) => a.startsWith('--suite='))?.slice('--suite='.length);
  const suiteIdx = argv.indexOf('--suite');
  const suiteVal = suiteArg ?? (suiteIdx >= 0 ? argv[suiteIdx + 1] : undefined);
  const suite: BenchmarkSuiteName = suiteVal === 'enterprise' ? 'enterprise' : 'golden';
  const verbose = args.has('--verbose') || args.has('-v');
  const json = args.has('--json');

  if (args.has('--ablate')) {
    await runAblationStudy({
      suite: suiteVal ? suite : 'enterprise',
      verbose,
      json,
    });
  } else {
    await runBenchmark({
      suite,
      verbose,
      json,
    });
  }
}
