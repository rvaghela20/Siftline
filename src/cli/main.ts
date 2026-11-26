import { existsSync, readFileSync, statSync } from 'node:fs';
import { basename, join, relative, resolve } from 'node:path';
import { createInterface } from 'node:readline/promises';
import type { ProviderKind, RagQueryOptions } from '../types.ts';
import { parseFrontmatter } from '../chunking/semanticChunker.ts';
import { SiftlineEngine } from '../engine/ragEngine.ts';
import {
  printAblationTable,
  printScorecard,
  runAblationStudy,
  runBenchmark,
  type BenchmarkSuiteName,
} from '../eval/runner.ts';
import { createProvider } from '../providers/llm.ts';
import { createSiftlineServer } from '../server/httpServer.ts';
import { colorize, renderBanner, renderHelp, renderRagResponse } from './ui.ts';

interface ParsedArgs {
  command: string;
  positionals: string[];
  dbPath: string;
  dbExplicit: boolean;
  provider?: ProviderKind;
  topK: number;
  asOf?: string;
  usePPR?: boolean;
  useMaxSim?: boolean;
  namespace?: string;
  forceReindex: boolean;
  host: string;
  port: number;
  suite?: BenchmarkSuiteName;
  ablate: boolean;
  verbose: boolean;
  json: boolean;
}

function parseCliArgs(argv: string[]): ParsedArgs {
  const positionals: string[] = [];
  let dbPath = '.siftline/index.db';
  let dbExplicit = false;
  let provider: ProviderKind | undefined;
  let topK = 6;
  let asOf: string | undefined;
  let usePPR: boolean | undefined;
  let useMaxSim: boolean | undefined;
  let namespace: string | undefined;
  let forceReindex = false;
  let host = '127.0.0.1';
  let port = 8787;
  let suite: BenchmarkSuiteName | undefined;
  let ablate = false;
  let verbose = false;
  let json = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--db' && argv[i + 1]) {
      dbPath = argv[++i];
      dbExplicit = true;
    } else if (arg.startsWith('--db=')) {
      dbPath = arg.slice('--db='.length);
      dbExplicit = true;
    } else if (arg === '--provider' && argv[i + 1]) {
      provider = argv[++i] as ProviderKind;
    } else if (arg.startsWith('--provider=')) {
      provider = arg.slice('--provider='.length) as ProviderKind;
    } else if (arg === '--top-k' && argv[i + 1]) {
      topK = Math.max(1, Number(argv[++i]) || 6);
    } else if (arg.startsWith('--top-k=')) {
      topK = Math.max(1, Number(arg.slice('--top-k='.length)) || 6);
    } else if (arg === '--as-of' && argv[i + 1]) {
      asOf = argv[++i];
    } else if (arg.startsWith('--as-of=')) {
      asOf = arg.slice('--as-of='.length);
    } else if ((arg === '--namespace' || arg === '--ns') && argv[i + 1]) {
      namespace = argv[++i];
    } else if (arg.startsWith('--namespace=')) {
      namespace = arg.slice('--namespace='.length);
    } else if (arg.startsWith('--ns=')) {
      namespace = arg.slice('--ns='.length);
    } else if (arg === '--force') {
      forceReindex = true;
    } else if (arg === '--host' && argv[i + 1]) {
      host = argv[++i];
    } else if (arg === '--port' && argv[i + 1]) {
      port = Math.max(0, Number(argv[++i]) || 8787);
    } else if (arg === '--suite' && argv[i + 1]) {
      suite = argv[++i] === 'enterprise' ? 'enterprise' : 'golden';
    } else if (arg.startsWith('--suite=')) {
      suite = arg.slice('--suite='.length) === 'enterprise' ? 'enterprise' : 'golden';
    } else if (arg === '--ablate') {
      ablate = true;
    } else if (arg === '--no-ppr') {
      usePPR = false;
    } else if (arg === '--no-maxsim') {
      useMaxSim = false;
    } else if (arg === '--verbose' || arg === '-v') {
      verbose = true;
    } else if (arg === '--json') {
      json = true;
    } else {
      positionals.push(arg);
    }
  }

  const command = positionals[0] ?? 'repl';
  return {
    command,
    positionals: positionals.slice(1),
    dbPath,
    dbExplicit,
    provider,
    topK,
    asOf,
    usePPR,
    useMaxSim,
    namespace,
    forceReindex,
    host,
    port,
    suite,
    ablate,
    verbose,
    json,
  };
}

function buildQueryOptions(args: ParsedArgs): RagQueryOptions {
  return {
    topK: args.topK,
    ...(args.asOf ? { asOf: args.asOf } : {}),
    ...(args.usePPR === false ? { usePPR: false } : {}),
    ...(args.useMaxSim === false ? { useMaxSim: false } : {}),
    ...(args.namespace ? { namespace: args.namespace } : {}),
  };
}

async function ingestPath(
  engine: SiftlineEngine,
  targetPath: string,
  options: { namespace?: string; forceReindex?: boolean } = {}
): Promise<{ total: number; unchanged: number }> {
  const full = resolve(targetPath);
  if (!existsSync(full)) {
    throw new Error(`Path not found: ${full}`);
  }
  const st = statSync(full);
  if (st.isDirectory()) {
    const docs = await engine.ingestDirectory(full, options);
    const unchanged = docs.filter((d) => d.ingestStatus === 'unchanged').length;
    return { total: docs.length, unchanged };
  }
  const relSource = relative(process.cwd(), full).replace(/\\/g, '/');
  const content = readFileSync(full, 'utf8');
  const { meta } = parseFrontmatter(content);
  const doc = await engine.ingestDocument({
    title: meta.title ?? basename(full),
    content,
    source: relSource,
    updatedAt: meta.updatedat ?? meta.date,
    authority: meta.authority ? Number(meta.authority) : 0.7,
    tags: meta.tags ? meta.tags.split(',').map((t) => t.trim()).filter(Boolean) : [],
    ...(meta.validfrom || meta.valid_from ? { validFrom: meta.validfrom ?? meta.valid_from } : {}),
    ...(meta.validto || meta.valid_to ? { validTo: meta.validto ?? meta.valid_to } : {}),
    namespace: options.namespace,
    forceReindex: options.forceReindex,
  });
  return { total: 1, unchanged: doc.ingestStatus === 'unchanged' ? 1 : 0 };
}

async function runDemo(
  providerKind?: ProviderKind,
  dbPath = '.siftline/demo.db',
  queryOverrides: RagQueryOptions = {}
): Promise<void> {
  const provider = createProvider(providerKind ? { kind: providerKind } : undefined);
  const engine = new SiftlineEngine(dbPath, provider);

  try {
    engine.store.clear();
    const corpusDir = resolve(import.meta.dirname, '../../demo-corpus');
    const docs = await engine.ingestDirectory(corpusDir);
    renderBanner(engine.provider.label, dbPath, engine.store.getStats());
    console.log(colorize(`Ingested ${docs.length} demo documents from demo-corpus/.`, 'green'));

    const demoQueries = [
      // 1. Contradiction & staleness resolution (2024 v1 vs 2026 v2.4)
      'What are the current Gateway cache TTL, maxRetries, and basic token auth settings?',
      // 2. Multi-concept / AMBIGUOUS -> Query Decomposition + Graph Expansion
      'How does Gateway handle circuit breaker failures with Redis Sentinel and DeadLetterQueue, and what is the p99 latency SLO?',
      // 3. Out-of-corpus query -> INCORRECT -> Honest Abstention
      'What is the Kubernetes Helm chart configuration for billing-invoice-pdf worker?',
    ];

    for (const q of demoQueries) {
      const res = await engine.query(q, {
        ...queryOverrides,
        topK: 5,
        maxCorrections: 2,
      });
      renderRagResponse(res);
    }
  } finally {
    engine.close();
  }
}

async function runRepl(
  engine: SiftlineEngine,
  dbPath: string,
  queryOptions: RagQueryOptions
): Promise<void> {
  renderBanner(engine.provider.label, dbPath, engine.store.getStats());
  console.log('Type a question, or /help for commands.\n');

  const rl = createInterface({
    input: process.stdin,
    output: process.stdout,
  });

  try {
    while (true) {
      const raw = await rl.question(colorize('siftline> ', 'cyan'));
      const line = raw.trim();
      if (!line) continue;

      if (line === '/quit' || line === '/exit') break;
      if (line === '/help') {
        renderHelp();
        continue;
      }
      if (line === '/stats') {
        console.log(engine.store.getStats(queryOptions.namespace));
        continue;
      }
      if (line === '/docs') {
        console.table(engine.store.listDocuments(queryOptions.namespace));
        continue;
      }
      if (line === '/logs') {
        console.table(engine.store.getRecentLogs(10));
        continue;
      }
      if (line === '/clear') {
        engine.store.clear(queryOptions.namespace);
        console.log(colorize('Store cleared.', 'yellow'));
        continue;
      }
      if (line === '/ns' || line.startsWith('/ns ')) {
        const nextNs = line.slice('/ns'.length).trim();
        queryOptions.namespace = nextNs || undefined;
        console.log(
          colorize(`Active namespace: ${queryOptions.namespace ?? 'all'}`, 'cyan')
        );
        continue;
      }
      if (line === '/eval' || line.startsWith('/eval ')) {
        const flags = line.split(/\s+/).slice(1);
        const evalVerbose = flags.includes('--verbose') || flags.includes('-v');
        const evalJson = flags.includes('--json');
        const report = await runBenchmark({
          provider: engine.provider,
          silent: true,
        });
        if (evalJson) {
          console.log(JSON.stringify(report.summary, null, 2));
        } else {
          printScorecard(report, evalVerbose);
        }
        continue;
      }
      if (line === '/delete' || line.startsWith('/delete ')) {
        const docId = line.slice('/delete'.length).trim();
        if (!docId) {
          console.log(colorize('Usage: /delete <docId>', 'yellow'));
          continue;
        }
        const deleted = engine.store.deleteDocument(docId);
        if (deleted) {
          console.log(colorize(`Deleted document ${docId}.`, 'green'));
        } else {
          console.log(colorize(`Document not found: ${docId}`, 'yellow'));
        }
        continue;
      }
      if (line.startsWith('/ingest ')) {
        const target = line.slice('/ingest '.length).trim();
        try {
          const { total, unchanged } = await ingestPath(engine, target, {
            namespace: queryOptions.namespace,
          });
          console.log(
            colorize(`Processed ${total} document(s) (${unchanged} unchanged, skipped re-embedding).`, 'green')
          );
        } catch (err) {
          console.error(colorize((err as Error).message, 'red'));
        }
        continue;
      }

      const res = await engine.query(line, queryOptions);
      renderRagResponse(res);
    }
  } finally {
    rl.close();
  }
}

async function main(): Promise<void> {
  const args = parseCliArgs(process.argv.slice(2));
  const queryOptions = buildQueryOptions(args);

  if (args.command === 'help' || args.command === '--help' || args.command === '-h') {
    renderHelp();
    return;
  }

  if (args.command === 'demo') {
    const demoDb = args.dbExplicit ? args.dbPath : '.siftline/demo.db';
    await runDemo(args.provider, demoDb, queryOptions);
    return;
  }

  if (args.command === 'eval') {
    const provider = args.provider ? createProvider({ kind: args.provider }) : undefined;
    if (args.ablate) {
      const ablation = await runAblationStudy({
        suite: args.suite ?? 'enterprise',
        provider,
        verbose: args.verbose,
        json: args.json,
        silent: true,
      });
      if (args.json) {
        console.log(JSON.stringify(ablation, null, 2));
      } else {
        printAblationTable(ablation);
      }
      return;
    }
    const report = await runBenchmark({
      suite: args.suite ?? 'golden',
      provider,
      verbose: args.verbose,
      json: args.json,
      silent: true,
    });
    if (args.json) {
      console.log(JSON.stringify(report.summary, null, 2));
    } else {
      printScorecard(report, args.verbose);
    }
    return;
  }

  if (args.command === 'serve') {
    const srv = createSiftlineServer({
      dbPath: args.dbPath,
      provider: args.provider,
      host: args.host,
      port: args.port,
    });
    const addr = await srv.listen();
    console.log(
      colorize(
        `Siftline HTTP server listening on http://${addr.host}:${addr.port} (db: ${args.dbPath})`,
        'green'
      )
    );
    const shutdown = async () => {
      await srv.close();
      process.exit(0);
    };
    process.on('SIGINT', shutdown);
    process.on('SIGTERM', shutdown);
    return;
  }

  const provider = createProvider(args.provider ? { kind: args.provider } : undefined);
  const engine = new SiftlineEngine(args.dbPath, provider);

  try {
    switch (args.command) {
      case 'ingest': {
        const target = args.positionals[0];
        if (!target) {
          console.error('Usage: siftline ingest <file-or-dir>');
          process.exitCode = 1;
          return;
        }
        const { total, unchanged } = await ingestPath(engine, target, {
          namespace: args.namespace,
          forceReindex: args.forceReindex,
        });
        console.log(
          colorize(
            `Processed ${total} document(s) into ${args.dbPath} (${unchanged} unchanged, ${total - unchanged} indexed).`,
            'green'
          )
        );
        break;
      }
      case 'ask': {
        const q = args.positionals.join(' ').trim();
        if (!q) {
          console.error('Usage: siftline ask "<question>"');
          process.exitCode = 1;
          return;
        }
        const res = await engine.query(q, queryOptions);
        if (args.json) {
          console.log(JSON.stringify(res, null, 2));
        } else {
          renderBanner(engine.provider.label, args.dbPath, engine.store.getStats());
          renderRagResponse(res);
        }
        break;
      }
      case 'delete': {
        const docId = args.positionals[0];
        if (!docId) {
          console.error('Usage: siftline delete <docId>');
          process.exitCode = 1;
          return;
        }
        const deleted = engine.store.deleteDocument(docId);
        if (deleted) {
          console.log(colorize(`Deleted document ${docId}.`, 'green'));
        } else {
          console.log(colorize(`Document not found: ${docId}`, 'yellow'));
          process.exitCode = 1;
        }
        break;
      }
      case 'stats': {
        console.log(engine.store.getStats(args.namespace));
        break;
      }
      case 'docs': {
        console.table(engine.store.listDocuments(args.namespace));
        break;
      }
      case 'clear': {
        engine.store.clear(args.namespace);
        console.log(
          colorize(
            `Cleared ${args.namespace ? `namespace "${args.namespace}" in ` : ''}${join(process.cwd(), args.dbPath)}.`,
            'yellow'
          )
        );
        break;
      }
      case 'repl': {
        await runRepl(engine, args.dbPath, queryOptions);
        break;
      }
      default: {
        console.error(`Unknown command: ${args.command}`);
        renderHelp();
        process.exitCode = 1;
      }
    }
  } finally {
    engine.close();
  }
}

await main();
