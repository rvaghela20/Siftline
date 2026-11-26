import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { extname, join, relative } from 'node:path';
import type {
  BiTemporalFact,
  Citation,
  CorrectionIteration,
  DocumentInput,
  RagProvider,
  RagQueryOptions,
  RagResponse,
  SearchHit,
  StoredDocument,
} from '../types.ts';
import {
  buildDocId,
  chunkDocument,
  normalizeNamespace,
  parseFrontmatter,
} from '../chunking/semanticChunker.ts';
import { createProvider } from '../providers/llm.ts';
import { HybridRetriever } from '../retrieval/hybridRetriever.ts';
import { SqliteRagStore } from '../store/sqliteStore.ts';
import {
  compareAuthorityAndRecency,
  evaluateRetrieval,
} from './correctiveEvaluator.ts';
import { extractFactsFromChunk } from './factExtractor.ts';
import { verifyGroundedness } from './groundednessCritic.ts';
import { routeQuery } from './queryRouter.ts';
import { splitSentences } from '../utils/text.ts';

const INGESTABLE_EXTENSIONS = new Set([
  '.md',
  '.txt',
  '.ts',
  '.js',
  '.json',
  '.py',
  '.yaml',
  '.yml',
]);

const SKIPPED_DIRECTORIES = new Set(['node_modules', '.git', '.siftline', '.veritas', 'dist']);

export class SiftlineEngine {
  readonly store: SqliteRagStore;
  readonly provider: RagProvider;
  private readonly retriever: HybridRetriever;

  constructor(dbPath: string, provider?: RagProvider) {
    this.store = new SqliteRagStore(dbPath);
    this.provider = provider ?? createProvider();
    this.retriever = new HybridRetriever(this.store, this.provider);
  }

  async ingestDocument(input: DocumentInput): Promise<StoredDocument> {
    const namespace = normalizeNamespace(input.namespace);
    const docId = input.id ?? buildDocId(input.source, namespace);
    const contentHash = this.computeDocumentHash(input, namespace);
    const existing = this.store.getDocumentById(docId);

    if (existing && !input.forceReindex && existing.contentHash === contentHash) {
      return {
        ...existing,
        ingestStatus: 'unchanged',
      };
    }

    const { chunks: rawChunks } = chunkDocument({ ...input, id: docId, namespace });
    const textsToEmbed = rawChunks.map((c) =>
      c.contextualPrefix ? `${c.contextualPrefix}\n${c.text}` : c.text
    );
    const embeddings = await this.provider.embedBatch(textsToEmbed);
    const nowIso = new Date().toISOString();

    const fullChunks = rawChunks.map((c, i) => {
      const vec = embeddings[i] ?? [];
      return {
        ...c,
        namespace,
        embedding: vec,
        embeddingModel: c.embeddingModel ?? this.provider.kind,
        embeddingDim: vec.length,
      };
    });

    const facts = fullChunks.flatMap((chunk) =>
      extractFactsFromChunk(chunk, nowIso).map((f) => ({ ...f, namespace }))
    );

    const first = fullChunks[0];
    const storedDoc: StoredDocument = {
      id: docId,
      title: first?.docTitle ?? input.title,
      source: input.source,
      updatedAt: first?.updatedAt ?? input.updatedAt ?? nowIso.slice(0, 10),
      authority: first?.authority ?? input.authority ?? 0.7,
      tags: input.tags ?? [],
      chunkCount: fullChunks.length,
      ingestedAt: nowIso,
      validFrom: first?.validFrom ?? input.validFrom ?? null,
      validTo: first?.validTo ?? input.validTo ?? null,
      namespace,
      contentHash,
      ingestStatus: existing ? 'updated' : 'created',
    };

    this.store.upsertDocument(storedDoc, fullChunks, { facts });
    return storedDoc;
  }

  async ingestDirectory(
    dirPath: string,
    options: { namespace?: string; forceReindex?: boolean } = {}
  ): Promise<StoredDocument[]> {
    const files = this.collectFiles(dirPath);
    const ingested: StoredDocument[] = [];
    for (const filePath of files) {
      const content = readFileSync(filePath, 'utf8');
      const { meta } = parseFrontmatter(content);
      const rel = relative(dirPath, filePath).replace(/\\/g, '/');
      const doc = await this.ingestDocument({
        title: meta.title ?? rel,
        content,
        source: rel,
        updatedAt: meta.updatedat ?? meta.updated_at ?? meta.date,
        authority: meta.authority ? Number(meta.authority) : 0.7,
        tags: meta.tags
          ? meta.tags
              .split(',')
              .map((t) => t.trim())
              .filter(Boolean)
          : [],
        validFrom: meta.validfrom ?? meta.valid_from,
        validTo: meta.validto ?? meta.valid_to,
        namespace: options.namespace,
        forceReindex: options.forceReindex,
      });
      ingested.push(doc);
    }
    return ingested;
  }

  async query(queryText: string, options: RagQueryOptions = {}): Promise<RagResponse> {
    const started = performance.now();
    const plan = routeQuery(queryText, options);
    const namespace = options.namespace ? normalizeNamespace(options.namespace) : undefined;
    const topK = options.topK ?? plan.topK;
    const maxCorrections = options.maxCorrections ?? plan.maxCorrections;
    const minConfidence = options.minConfidence ?? 0.25;
    const enableGraphExpansion = options.enableGraphExpansion ?? true;
    const strictGrounding = options.strictGrounding ?? true;
    const usePPR = options.usePPR ?? plan.usePPR;
    const useMaxSim = options.useMaxSim ?? plan.useMaxSim;
    const effectiveAsOf = plan.asOfDate ?? undefined;

    const allFacts = this.store.queryFacts({ limit: 250, namespace });
    const iterations: CorrectionIteration[] = [];
    const priorQueries: string[] = [queryText];

    // Iteration 1: Adaptive Hybrid Retrieval + Bi-Temporal Conditioning + CRAG Grading
    let pool = await this.retriever.search({
      query: queryText,
      topK: Math.max(topK * 2, 8),
      enableGraphExpansion,
      usePPR,
      useMaxSim,
      asOf: effectiveAsOf,
      namespace,
    });

    if (effectiveAsOf) {
      pool = this.applyAsOfPoolFilter(pool, effectiveAsOf, allFacts);
    }

    let grade = evaluateRetrieval(queryText, pool, {
      facts: allFacts,
      asOf: effectiveAsOf ?? null,
      isComparativeTemporal: plan.isComparativeTemporal,
      useMaxSim,
    });

    iterations.push({
      iteration: 1,
      phase: 'initial_retrieval',
      queriesRun: [queryText],
      hitsFound: pool.length,
      verdict: grade.verdict,
      confidence: grade.confidence,
      actionsTaken: [
        `Router tier: ${plan.tier} (${plan.reasoning})`,
        `Kept ${grade.keptChunkIds.length}, dropped ${grade.droppedChunkIds.length} noisy chunks`,
        grade.reasoning,
      ],
    });

    // Corrective Retrieval Loop (Query Reformulation + Graph/Sibling Expansion)
    let correctionStep = 0;
    while (grade.verdict !== 'CORRECT' && correctionStep < maxCorrections) {
      correctionStep++;
      let madeProgress = false;

      if (
        correctionStep === 1 ||
        grade.verdict === 'INCORRECT' ||
        grade.missingConcepts.length > 0
      ) {
        const subQueries = await this.provider.decomposeAndReformulate(
          queryText,
          grade.missingConcepts,
          priorQueries
        );

        if (subQueries.length > 0) {
          madeProgress = true;
          priorQueries.push(...subQueries);
          for (const sq of subQueries) {
            const subHits = await this.retriever.search({
              query: sq,
              topK: Math.max(4, Math.ceil(topK / 2)),
              enableGraphExpansion,
              usePPR: enableGraphExpansion,
              useMaxSim,
              asOf: effectiveAsOf,
              namespace,
            });
            pool = this.mergeSearchPools(pool, subHits);
          }

          if (effectiveAsOf) {
            pool = this.applyAsOfPoolFilter(pool, effectiveAsOf, allFacts);
          }

          grade = evaluateRetrieval(queryText, pool, {
            facts: allFacts,
            asOf: effectiveAsOf ?? null,
            isComparativeTemporal: plan.isComparativeTemporal,
            useMaxSim,
          });

          iterations.push({
            iteration: iterations.length + 1,
            phase: 'query_reformulation',
            queriesRun: subQueries,
            hitsFound: pool.length,
            verdict: grade.verdict,
            confidence: grade.confidence,
            actionsTaken: [
              `Reformulated into ${subQueries.length} sub-query(ies)`,
              `Updated pool to ${pool.length} unique chunks; coverage ${(grade.coverageRatio * 100).toFixed(0)}%`,
            ],
          });
        }
      }

      // Allow graph/context expansion whenever AMBIGUOUS (not blocked on step 1)
      if (
        enableGraphExpansion &&
        pool.length > 0 &&
        (grade.verdict === 'AMBIGUOUS' || (!madeProgress && grade.verdict === 'INCORRECT'))
      ) {
        const beforeCount = pool.length;
        pool = this.retriever.expandContext(pool, 4, namespace);
        if (effectiveAsOf) {
          pool = this.applyAsOfPoolFilter(pool, effectiveAsOf, allFacts);
        }

        if (pool.length > beforeCount || !madeProgress) {
          madeProgress = true;
          grade = evaluateRetrieval(queryText, pool, {
            facts: allFacts,
            asOf: effectiveAsOf ?? null,
            isComparativeTemporal: plan.isComparativeTemporal,
            useMaxSim,
          });

          iterations.push({
            iteration: iterations.length + 1,
            phase: 'graph_expansion',
            queriesRun: [],
            hitsFound: pool.length,
            verdict: grade.verdict,
            confidence: grade.confidence,
            actionsTaken: [
              `Expanded sibling/graph neighbor chunks (+${pool.length - beforeCount} chunks)`,
              grade.reasoning,
            ],
          });
        }
      }

      if (!madeProgress) {
        break;
      }
    }

    // Filter to kept chunks + apply bi-temporal supersession filtering/demotion
    const keptSet = new Set(grade.keptChunkIds);
    let keptHits = pool
      .filter((h) => keptSet.has(h.chunk.id))
      .sort((a, b) => {
        const scoreDiff = b.finalScore - a.finalScore;
        if (Math.abs(scoreDiff) > 0.08) return scoreDiff;
        return compareAuthorityAndRecency(b.chunk, a.chunk);
      });

    const { filteredHits, supersededFacts } = this.applyTemporalSupersession(
      keptHits,
      allFacts,
      plan.tier,
      effectiveAsOf,
      plan.isComparativeTemporal,
      plan.isHistoricalAsOf
    );

    keptHits = filteredHits.slice(0, topK);

    // Abstention Gate: refuse to fabricate when evidence remains INCORRECT or below threshold
    if (keptHits.length === 0 || grade.verdict === 'INCORRECT' || grade.confidence < minConfidence) {
      const missingText =
        grade.missingConcepts.length > 0
          ? ` Uncovered concepts: ${grade.missingConcepts.join(', ')}.`
          : '';
      const abstentionResponse: RagResponse = {
        query: queryText,
        answer: `I cannot answer this reliably from the current knowledge base (CRAG verdict: ${grade.verdict}, confidence: ${grade.confidence}).${missingText}`,
        abstained: true,
        finalVerdict: grade.verdict,
        confidence: grade.confidence,
        groundedness: {
          overallScore: 1,
          claims: [],
          unsupportedCount: 0,
          repaired: false,
        },
        contradictions: grade.contradictions,
        citations: [],
        iterations,
        providerUsed: this.provider.kind,
        durationMs: Math.round(performance.now() - started),
        queryTier: plan.tier,
        supersededFacts,
        namespace: namespace ?? 'default',
      };
      this.store.logQuery(abstentionResponse);
      return abstentionResponse;
    }

    // Draft synthesis + Post-Generation Self-Correction Critic Loop
    let answer = await this.provider.synthesizeAnswer({
      query: queryText,
      evidence: keptHits,
      contradictions: grade.contradictions,
      strictGrounding,
    });

    let groundedness = verifyGroundedness(answer, keptHits);

    if (strictGrounding && (groundedness.unsupportedCount > 0 || groundedness.overallScore < 0.65)) {
      const unsupportedSentences = groundedness.claims
        .filter((c) => !c.supported)
        .map((c) => c.sentence);

      const repairedAnswer = await this.provider.synthesizeAnswer({
        query: queryText,
        evidence: keptHits,
        contradictions: grade.contradictions,
        strictGrounding: true,
        repairFeedback: unsupportedSentences,
      });

      const rechecked = verifyGroundedness(repairedAnswer, keptHits);
      let finalAnswer = repairedAnswer;
      let finalReport = rechecked;
      let supportedCountAfterRepair = rechecked.claims.filter((c) => c.supported).length;

      if (rechecked.unsupportedCount > 0) {
        const supportedOnly = rechecked.claims
          .filter((c) => c.supported)
          .map((c) => (/[.!?]$/.test(c.sentence.trim()) ? c.sentence.trim() : `${c.sentence.trim()}.`));
        supportedCountAfterRepair = supportedOnly.length;

        if (supportedOnly.length > 0) {
          finalAnswer = supportedOnly.join(' ');
          finalReport = verifyGroundedness(finalAnswer, keptHits);
        }
      }

      groundedness = { ...finalReport, repaired: true };

      iterations.push({
        iteration: iterations.length + 1,
        phase: 'answer_repair',
        queriesRun: [],
        hitsFound: keptHits.length,
        verdict: grade.verdict,
        confidence: grade.confidence,
        actionsTaken: [
          `Detected ${unsupportedSentences.length} weakly grounded claim(s); repaired synthesis`,
          `Post-repair groundedness score: ${(groundedness.overallScore * 100).toFixed(0)}%`,
        ],
      });

      // Abstain honestly if post-repair groundedness still leaves zero supported claims
      if (supportedCountAfterRepair === 0 || groundedness.overallScore < 0.45) {
        const failedRepairResponse: RagResponse = {
          query: queryText,
          answer: `I cannot answer this reliably from the current knowledge base: synthesized claims could not be verified against the retrieved evidence after repair (groundedness: ${groundedness.overallScore}).`,
          abstained: true,
          finalVerdict: grade.verdict,
          confidence: grade.confidence,
          groundedness,
          contradictions: grade.contradictions,
          citations: [],
          iterations,
          providerUsed: this.provider.kind,
          durationMs: Math.round(performance.now() - started),
          queryTier: plan.tier,
          supersededFacts,
          namespace: namespace ?? 'default',
        };
        this.store.logQuery(failedRepairResponse);
        return failedRepairResponse;
      }

      answer = finalAnswer;
    }

    // For current-state queries (not historical/comparative), prune legacy v1.x background sentences
    // when non-legacy grounded sentences already answer the query.
    if (
      (plan.tier === 'TEMPORAL_AUDIT' || supersededFacts.length > 0) &&
      !plan.isComparativeTemporal &&
      !/\b(?:v1(?:\.\d+)*|legacy)\b/i.test(queryText) &&
      (!effectiveAsOf || supersededFacts.length > 0)
    ) {
      const sentences = splitSentences(answer);
      const nonLegacy = sentences.filter(
        (s) => s.trim().startsWith('Note (') || !/\b(?:v1\.\d+|legacy\s+gateway)\b/i.test(s)
      );
      const nonNoteNonLegacy = nonLegacy.filter((s) => !s.trim().startsWith('Note ('));
      if (nonNoteNonLegacy.length > 0 && nonLegacy.length < sentences.length) {
        answer = nonLegacy.map((s) => s.trim()).join(' ');
        groundedness = verifyGroundedness(answer, keptHits);
      }
    }

    const citations: Citation[] = keptHits.map((hit, idx) => ({
      ref: `[${idx + 1}]`,
      chunkId: hit.chunk.id,
      docId: hit.chunk.docId,
      docTitle: hit.chunk.docTitle,
      source: hit.chunk.source,
      headingPath: hit.chunk.headingPath,
      updatedAt: hit.chunk.updatedAt,
      snippet: hit.chunk.text.length > 180 ? `${hit.chunk.text.slice(0, 177)}...` : hit.chunk.text,
      score: hit.finalScore,
    }));

    const response: RagResponse = {
      query: queryText,
      answer,
      abstained: false,
      finalVerdict: grade.verdict,
      confidence: grade.confidence,
      groundedness,
      contradictions: grade.contradictions,
      citations,
      iterations,
      providerUsed: this.provider.kind,
      durationMs: Math.round(performance.now() - started),
      queryTier: plan.tier,
      supersededFacts,
      namespace: namespace ?? 'default',
    };

    this.store.logQuery(response);
    return response;
  }

  close(): void {
    this.store.close();
  }

  private computeDocumentHash(input: DocumentInput, namespace: string): string {
    const payload = JSON.stringify({
      namespace,
      title: input.title,
      source: input.source,
      content: input.content,
      updatedAt: input.updatedAt ?? '',
      authority: input.authority ?? null,
      tags: input.tags ?? [],
      validFrom: input.validFrom ?? '',
      validTo: input.validTo ?? '',
      provider: this.provider.kind,
    });
    return createHash('sha256').update(payload).digest('hex');
  }

  /**
   * Excludes future documents (`updatedAt > asOf` or `validFrom > asOf`) when
   * historical evidence valid at `asOf` exists, and pulls in historical chunks
   * backed by valid-at-`asOf` facts if needed.
   */
  private applyAsOfPoolFilter(
    pool: SearchHit[],
    asOf: string,
    allFacts: BiTemporalFact[]
  ): SearchHit[] {
    const isValidAtAsOf = (h: SearchHit): boolean => {
      if (h.chunk.updatedAt > asOf) return false;
      if (h.chunk.validFrom && h.chunk.validFrom > asOf) return false;
      if (h.chunk.validTo && h.chunk.validTo <= asOf) return false;
      return true;
    };

    let validPool = pool.filter(isValidAtAsOf);
    if (validPool.length === 0) {
      // Recover chunks for facts valid at asOf if newer docs crowded out topK
      const validFactChunkIds = [
        ...new Set(
          allFacts
            .filter(
              (f) => f.validAt <= asOf && (f.invalidAt === null || f.invalidAt > asOf)
            )
            .map((f) => f.chunkId)
        ),
      ];
      if (validFactChunkIds.length > 0) {
        const chunks = this.store.getChunksByIds(validFactChunkIds);
        const recovered: SearchHit[] = chunks
          .filter((c) => c.updatedAt <= asOf && (!c.validFrom || c.validFrom <= asOf))
          .map((c) => ({
            chunk: c,
            bm25Score: 0.5,
            vectorScore: 0.4,
            graphBoost: 0.3,
            rrfScore: 0.03,
            finalScore: 0.55,
            matchedTerms: [],
          }));
        if (recovered.length > 0) {
          validPool = recovered;
        }
      }
    }

    return validPool.length > 0 ? validPool : pool;
  }

  /**
   * Filters or demotes chunks whose extracted facts were superseded by active
   * newer/higher-authority facts (for current-state queries), while preserving
   * historical chunks for historical `asOf` or comparative migration queries.
   */
  private applyTemporalSupersession(
    hits: SearchHit[],
    allFacts: BiTemporalFact[],
    tier: 'DIRECT_FACT' | 'MULTI_HOP' | 'TEMPORAL_AUDIT',
    asOf: string | undefined,
    isComparativeTemporal: boolean,
    isHistoricalAsOf: boolean
  ): { filteredHits: SearchHit[]; supersededFacts: BiTemporalFact[] } {
    const factsById = new Map(allFacts.map((f) => [f.id, f]));
    const hitDocIds = new Set(hits.map((h) => h.chunk.docId));

    const isFactSupersededAtTime = (fact: BiTemporalFact): boolean => {
      if (!fact.supersededBy && !fact.expiredAt) return false;
      if (!asOf) return true;
      if (fact.supersededBy) {
        const winner = factsById.get(fact.supersededBy);
        if (winner) {
          return winner.validAt <= asOf;
        }
      }
      if (fact.invalidAt) {
        return fact.invalidAt <= asOf;
      }
      return false;
    };

    // Collect superseded facts relevant to the hit pool
    const supersededFacts = allFacts.filter(
      (f) =>
        isFactSupersededAtTime(f) &&
        (hitDocIds.has(f.docId) ||
          (f.supersededBy !== null &&
            hitDocIds.has(factsById.get(f.supersededBy)?.docId ?? '')))
    );

    if (isComparativeTemporal || (isHistoricalAsOf && !asOf)) {
      return { filteredHits: hits, supersededFacts };
    }

    // Identify chunks whose extracted facts are superseded at the target time
    const factsByChunk = new Map<string, BiTemporalFact[]>();
    for (const f of allFacts) {
      const arr = factsByChunk.get(f.chunkId) ?? [];
      arr.push(f);
      factsByChunk.set(f.chunkId, arr);
    }

    const supersededChunkIds = new Set<string>();
    for (const hit of hits) {
      const cFacts = factsByChunk.get(hit.chunk.id) ?? [];
      if (cFacts.length === 0) continue;
      const supersededCount = cFacts.filter(isFactSupersededAtTime).length;
      if (supersededCount > 0 && (supersededCount * 2 >= cFacts.length || tier === 'TEMPORAL_AUDIT')) {
        supersededChunkIds.add(hit.chunk.id);
      }
    }

    if (supersededChunkIds.size === 0) {
      return { filteredHits: hits, supersededFacts };
    }

    const activeOnly = hits.filter((h) => !supersededChunkIds.has(h.chunk.id));
    if (activeOnly.length > 0) {
      return { filteredHits: activeOnly, supersededFacts };
    }

    // Fallback: if every hit was marked superseded, demote rather than emptying
    const demoted = [...hits].sort((a, b) => {
      const aSup = supersededChunkIds.has(a.chunk.id) ? 1 : 0;
      const bSup = supersededChunkIds.has(b.chunk.id) ? 1 : 0;
      if (aSup !== bSup) return aSup - bSup;
      return b.finalScore - a.finalScore;
    });

    return { filteredHits: demoted, supersededFacts };
  }

  private mergeSearchPools(existing: SearchHit[], incoming: SearchHit[]): SearchHit[] {
    const map = new Map<string, SearchHit>();
    for (const h of existing) {
      map.set(h.chunk.id, h);
    }
    for (const h of incoming) {
      const prev = map.get(h.chunk.id);
      if (!prev) {
        map.set(h.chunk.id, h);
      } else {
        const mergedTerms = [...new Set([...prev.matchedTerms, ...h.matchedTerms])];
        map.set(h.chunk.id, {
          ...prev,
          bm25Score: Math.max(prev.bm25Score, h.bm25Score),
          vectorScore: Math.max(prev.vectorScore, h.vectorScore),
          graphBoost: Math.max(prev.graphBoost, h.graphBoost),
          finalScore: Math.max(prev.finalScore, h.finalScore),
          maxSimScore:
            prev.maxSimScore !== undefined || h.maxSimScore !== undefined
              ? Math.max(prev.maxSimScore ?? 0, h.maxSimScore ?? 0)
              : undefined,
          pprScore:
            prev.pprScore !== undefined || h.pprScore !== undefined
              ? Math.max(prev.pprScore ?? 0, h.pprScore ?? 0)
              : undefined,
          matchedTerms: mergedTerms,
        });
      }
    }
    return [...map.values()].sort((a, b) => b.finalScore - a.finalScore);
  }

  private collectFiles(dirPath: string): string[] {
    const results: string[] = [];
    for (const entry of readdirSync(dirPath)) {
      const full = join(dirPath, entry);
      const st = statSync(full);
      if (st.isDirectory()) {
        if (SKIPPED_DIRECTORIES.has(entry)) continue;
        results.push(...this.collectFiles(full));
      } else if (INGESTABLE_EXTENSIONS.has(extname(entry).toLowerCase())) {
        results.push(full);
      }
    }
    return results;
  }
}
