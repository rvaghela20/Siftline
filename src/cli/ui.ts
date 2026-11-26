import type {
  Citation,
  QueryTier,
  RagResponse,
  RetrievalVerdict,
} from '../types.ts';
import type { StoreStats } from '../store/sqliteStore.ts';

const isTty = Boolean(process.stdout.isTTY);

const c = {
  reset: isTty ? '\x1b[0m' : '',
  bold: isTty ? '\x1b[1m' : '',
  dim: isTty ? '\x1b[2m' : '',
  cyan: isTty ? '\x1b[36m' : '',
  green: isTty ? '\x1b[32m' : '',
  yellow: isTty ? '\x1b[33m' : '',
  red: isTty ? '\x1b[31m' : '',
  magenta: isTty ? '\x1b[35m' : '',
  blue: isTty ? '\x1b[34m' : '',
};

type CitationWithSignals = Citation & {
  pprScore?: number;
  maxSimScore?: number;
  bm25Score?: number;
  vectorScore?: number;
};

export function colorize(text: string, color: keyof typeof c): string {
  return `${c[color]}${text}${c.reset}`;
}

export function renderBanner(providerLabel: string, dbPath: string, stats: StoreStats): void {
  const indexParts = [
    `${stats.documents} docs`,
    `${stats.chunks} chunks`,
    ...(stats.graphNodes !== undefined ? [`${stats.graphNodes} graph nodes`] : []),
    `${stats.graphEdges} graph edges`,
    ...(stats.facts !== undefined ? [`${stats.facts} facts`] : []),
  ];

  console.log('');
  console.log(colorize('====================================================================', 'cyan'));
  console.log(
    `${colorize('  SIFTLINE', 'bold')} ${colorize(':: Self-Corrective Bi-Temporal Graph RAG', 'cyan')}`
  );
  console.log(colorize('====================================================================', 'cyan'));
  console.log(`  Provider : ${colorize(providerLabel, 'green')}`);
  console.log(`  Store    : ${colorize(dbPath, 'dim')}`);
  console.log(`  Index    : ${indexParts.join(' | ')}`);
  console.log('');
}

function verdictBadge(verdict: RetrievalVerdict): string {
  if (verdict === 'CORRECT') return colorize('[CORRECT]', 'green');
  if (verdict === 'AMBIGUOUS') return colorize('[AMBIGUOUS]', 'yellow');
  return colorize('[INCORRECT]', 'red');
}

function tierBadge(tier: QueryTier): string {
  if (tier === 'DIRECT_FACT') return colorize('[DIRECT_FACT]', 'cyan');
  if (tier === 'MULTI_HOP') return colorize('[MULTI_HOP]', 'magenta');
  return colorize('[TEMPORAL_AUDIT]', 'yellow');
}

function meter(score: number): string {
  const clamped = Math.max(0, Math.min(1, score));
  const filled = Math.round(clamped * 12);
  const bar = '#'.repeat(filled) + '-'.repeat(12 - filled);
  const pct = `${Math.round(clamped * 100)}%`;
  const color: keyof typeof c = clamped >= 0.7 ? 'green' : clamped >= 0.4 ? 'yellow' : 'red';
  return `${colorize(`[${bar}]`, color)} ${pct}`;
}

function formatCitationSignals(cit: CitationWithSignals): string {
  const parts: string[] = [`score ${cit.score.toFixed(3)}`];
  if (typeof cit.pprScore === 'number') {
    parts.push(`PPR ${cit.pprScore.toFixed(3)}`);
  }
  if (typeof cit.maxSimScore === 'number') {
    parts.push(`MaxSim ${cit.maxSimScore.toFixed(3)}`);
  }
  if (typeof cit.bm25Score === 'number') {
    parts.push(`BM25 ${cit.bm25Score.toFixed(2)}`);
  }
  if (typeof cit.vectorScore === 'number') {
    parts.push(`Vec ${cit.vectorScore.toFixed(2)}`);
  }
  return parts.join(' | ');
}

export function renderRagResponse(res: RagResponse): void {
  console.log(colorize('--------------------------------------------------------------------', 'dim'));
  console.log(`${colorize('Query:', 'bold')} ${res.query}`);
  const tierPart = res.queryTier ? `   ${colorize('Tier:', 'bold')} ${tierBadge(res.queryTier)}` : '';
  console.log(
    `${colorize('Verdict:', 'bold')} ${verdictBadge(res.finalVerdict)}${tierPart}   ` +
      `${colorize('Confidence:', 'bold')} ${meter(res.confidence)}   ` +
      `${colorize('Groundedness:', 'bold')} ${meter(res.groundedness.overallScore)}   ` +
      `${colorize(`${res.durationMs}ms`, 'dim')}`
  );

  // Epistemic Self-Correction Trace
  console.log('');
  console.log(colorize('Self-Correction Trace:', 'cyan'));
  for (const step of res.iterations) {
    const phaseLabel = step.phase.replace(/_/g, ' ').toUpperCase();
    console.log(
      `  ${colorize(`#${step.iteration}`, 'bold')} ${colorize(phaseLabel, 'magenta')} ${verdictBadge(step.verdict)} (hits: ${step.hitsFound}, conf: ${(step.confidence * 100).toFixed(0)}%)`
    );
    if (step.queriesRun.length > 0) {
      console.log(`     queries: ${colorize(step.queriesRun.join(' | '), 'dim')}`);
    }
    for (const action of step.actionsTaken) {
      console.log(`     -> ${action}`);
    }
  }

  // Contradictions
  if (res.contradictions.length > 0) {
    console.log('');
    console.log(colorize('Contradictions & Staleness Resolved:', 'yellow'));
    for (const conflict of res.contradictions) {
      console.log(`  ! [${conflict.topic}] ${conflict.summary}`);
      console.log(`    Resolution: ${colorize(conflict.resolution, 'green')}`);
    }
  }

  // Bi-Temporal Superseded Facts
  if (res.supersededFacts && res.supersededFacts.length > 0) {
    console.log('');
    console.log(
      colorize(`Superseded Bi-Temporal Facts (${res.supersededFacts.length}):`, 'yellow')
    );
    const visible = res.supersededFacts.slice(0, 5);
    for (const fact of visible) {
      const window = fact.invalidAt
        ? `${fact.validAt} .. ${fact.invalidAt}`
        : `valid ${fact.validAt}`;
      const status = fact.supersededBy ? `superseded by ${fact.supersededBy}` : 'superseded';
      console.log(
        `  ~ ${colorize(`${fact.subject}.${fact.predicate}`, 'bold')} = ${fact.objectValue} (${fact.polarity}, ${window}; ${colorize(status, 'dim')})`
      );
    }
    if (res.supersededFacts.length > visible.length) {
      console.log(
        colorize(`  ... and ${res.supersededFacts.length - visible.length} more superseded fact(s)`, 'dim')
      );
    }
  }

  // Answer
  console.log('');
  console.log(
    res.abstained
      ? colorize('Abstained Response (Anti-Hallucination Gate):', 'red')
      : colorize('Grounded Answer:', 'green')
  );
  console.log(`  ${res.answer}`);

  // Claim Verification
  if (res.groundedness.claims.length > 0) {
    console.log('');
    console.log(
      colorize(
        `Claim Verification (${res.groundedness.claims.length - res.groundedness.unsupportedCount}/${res.groundedness.claims.length} verified${res.groundedness.repaired ? ', repaired' : ''}):`,
        'blue'
      )
    );
    for (const claim of res.groundedness.claims) {
      const icon = claim.supported ? colorize('PASS', 'green') : colorize('WARN', 'red');
      console.log(`  [${icon} ${(claim.supportScore * 100).toFixed(0)}%] ${claim.sentence}`);
    }
  }

  // Citations
  if (res.citations.length > 0) {
    console.log('');
    console.log(colorize('Citations:', 'cyan'));
    for (const cit of res.citations as CitationWithSignals[]) {
      const trail = cit.headingPath.join(' > ');
      const signals = formatCitationSignals(cit);
      console.log(
        `  ${colorize(cit.ref, 'bold')} ${cit.docTitle} (${cit.source}, updated ${cit.updatedAt}) ${colorize(`[${signals}]`, 'dim')}`
      );
      console.log(`      ${colorize(trail, 'dim')}`);
      console.log(`      "${cit.snippet.replace(/\s+/g, ' ')}"`);
    }
  }
  console.log(colorize('--------------------------------------------------------------------', 'dim'));
}

export function renderHelp(): void {
  console.log(`
${colorize('Commands (CLI):', 'bold')}
  node src/cli/main.ts demo                 Run self-corrective RAG demo on built-in corpus
  node src/cli/main.ts ingest <path>        Ingest a file or directory into the SQLite store
  node src/cli/main.ts ask "<query>"        Ask a question with self-correction trace
  node src/cli/main.ts eval                 Run golden benchmark suite and print scorecard
  node src/cli/main.ts serve                Start zero-dep HTTP REST API server
  node src/cli/main.ts delete <docId>       Delete a document and its facts/graph nodes
  node src/cli/main.ts repl                 Start interactive REPL
  node src/cli/main.ts stats                Show index & graph statistics
  node src/cli/main.ts docs                 List ingested documents
  node src/cli/main.ts clear                Clear the index database

${colorize('Flags:', 'bold')}
  --db <path>           Path to SQLite database (default: .siftline/index.db; demo: .siftline/demo.db)
  --provider <kind>     local | gemini | openai | ollama
  --top-k <n>           Number of evidence chunks to keep (default: 6)
  --as-of <YYYY-MM-DD>  Evaluate query against bi-temporal state as of date
  --namespace, --ns <n> Isolate ingestion, graph, facts, and retrieval to a namespace
  --force               Force re-embedding even if document content hash is unchanged
  --host <addr>         HTTP server bind host (default: 127.0.0.1)
  --port <n>            HTTP server port (default: 8787)
  --suite <name>        Benchmark suite: golden (5 docs) | enterprise (20 docs)
  --ablate              Run 4-way ablation comparison table during "eval"
  --no-ppr              Disable HippoRAG-2 Personalized PageRank graph traversal
  --no-maxsim           Disable ColBERT-Lite MaxSim late-interaction reranking
  --verbose, -v         Print per-case details for "eval"
  --json                Output raw JSON for "ask" or "eval"

${colorize('REPL Slash Commands:', 'bold')}
  /ingest <path>        Ingest file or directory
  /ns [name]            Switch active namespace (or clear with /ns)
  /delete <docId>       Delete document by ID
  /eval [-v] [--json]   Run golden benchmark evaluation
  /stats                Show store stats
  /docs                 List documents
  /logs                 Show recent query audit logs
  /clear                Clear database
  /help                 Show this help
  /quit                 Exit
`);
}
