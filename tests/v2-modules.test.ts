import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import type { BiTemporalFact, Chunk, GraphEdge, GraphNode, SearchHit, StoredDocument } from '../src/types.ts';
import {
  cosineSimilarity,
  extractNumbersWithUnits,
  hasNegationCue,
  packFloat32,
  splitAtomicClauses,
  tokenize,
  unpackFloat32,
} from '../src/utils/text.ts';
import { chunkDocument } from '../src/chunking/semanticChunker.ts';
import { SqliteRagStore } from '../src/store/sqliteStore.ts';
import { runPersonalizedPageRank } from '../src/retrieval/pprGraph.ts';
import { computeTokenHashVector, rerankWithMaxSim, scoreChunkMaxSim } from '../src/retrieval/maxSimReranker.ts';
import { extractAsOfDate, routeQuery } from '../src/engine/queryRouter.ts';
import { extractFactsFromChunk } from '../src/engine/factExtractor.ts';
import { verifyGroundedness } from '../src/engine/groundednessCritic.ts';
import { runAblationStudy, runBenchmark } from '../src/eval/runner.ts';

function makeChunk(overrides: Partial<Chunk> & Pick<Chunk, 'id' | 'docId' | 'text'>): Chunk {
  const docTitle = overrides.docTitle ?? 'Test Doc';
  const headingPath = overrides.headingPath ?? ['Section'];
  const tokens = overrides.tokens ?? tokenize(`${docTitle} ${headingPath.join(' ')} ${overrides.text}`);
  return {
    id: overrides.id,
    docId: overrides.docId,
    docTitle,
    source: overrides.source ?? 'test.md',
    updatedAt: overrides.updatedAt ?? '2026-08-15',
    authority: overrides.authority ?? 0.9,
    index: overrides.index ?? 0,
    headingPath,
    text: overrides.text,
    entities: overrides.entities ?? [],
    tokens,
    embedding: overrides.embedding ?? [1, 0, 0, 0],
    prevChunkId: overrides.prevChunkId ?? null,
    nextChunkId: overrides.nextChunkId ?? null,
    contextualPrefix: overrides.contextualPrefix ?? '',
    validFrom: overrides.validFrom ?? null,
    validTo: overrides.validTo ?? null,
    embeddingModel: overrides.embeddingModel ?? 'local',
    embeddingDim: overrides.embeddingDim ?? (overrides.embedding?.length ?? 4),
  };
}

function makeHit(chunk: Chunk, finalScore = 0.5): SearchHit {
  return {
    chunk,
    bm25Score: 1.0,
    vectorScore: 0.7,
    graphBoost: 0,
    rrfScore: 0.03,
    finalScore,
    matchedTerms: [],
  };
}

describe('Text Utilities (v2)', () => {
  it('tokenize splits camelCase, PascalCase, and snake/kebab identifiers while preserving unit literals', () => {
    const tokens = tokenize('Gateway maxRetries deadLetterQueue HTTPServer retry_delay-ms 45s 45ms v2.4');
    assert.ok(tokens.includes('max'));
    assert.ok(tokens.includes('retry'));
    assert.ok(tokens.includes('dead'));
    assert.ok(tokens.includes('letter'));
    assert.ok(tokens.includes('queue'));
    assert.ok(tokens.includes('http'));
    assert.ok(tokens.includes('server'));
    assert.ok(tokens.includes('delay'));
    assert.ok(tokens.includes('45s'));
    assert.ok(tokens.includes('45ms'));
    assert.ok(tokens.includes('v2.4'));
  });

  it('splitAtomicClauses splits compound clauses and preserves parent citation markers', () => {
    const clauses = splitAtomicClauses(
      'Gateway v2.4 sets cache TTL to 45s, and basic token auth is disabled; mTLS is required [1].'
    );
    assert.equal(clauses.length, 3);
    assert.ok(clauses[0].includes('45s') && clauses[0].includes('[1]'));
    assert.ok(clauses[1].includes('basic token auth') && clauses[1].includes('[1]'));
    assert.ok(clauses[2].includes('mTLS') && clauses[2].includes('[1]'));
  });

  it('hasNegationCue detects negation, deprecation, and removal cues with word boundaries', () => {
    assert.equal(hasNegationCue('Basic token auth is disabled in Gateway v2.4.'), true);
    assert.equal(hasNegationCue('Legacy endpoints were deprecated and removed.'), true);
    assert.equal(hasNegationCue('The service no longer supports unauthenticated requests.'), true);
    assert.equal(hasNegationCue('Gateway v2.4 cannot use static shared secrets.'), true);
    assert.equal(hasNegationCue('Gateway v2.4 supports mTLS and short-lived JWT tokens.'), false);
    assert.equal(hasNegationCue('Annotated configuration notes are enabled.'), false);
  });

  it('extractNumbersWithUnits normalizes units and distinguishes 45s from 45ms', () => {
    const numsA = extractNumbersWithUnits('Cache TTL is 45s with 120 ms p99 latency, 5 retries, 12% jitter, v2.4 on 2026-08-15.');
    assert.ok(numsA.includes('45s'));
    assert.ok(numsA.includes('120ms'));
    assert.ok(numsA.includes('5'));
    assert.ok(numsA.includes('12%'));
    assert.ok(numsA.includes('v2.4'));
    assert.ok(numsA.includes('2026-08-15'));
    assert.ok(!numsA.includes('45ms'));
  });

  it('packFloat32 and unpackFloat32 roundtrip vectors including unaligned views and empty inputs', () => {
    const original = [0.25, -0.5, 0.75, 0.125];
    const packed = packFloat32(original);
    assert.equal(packed.byteLength, 16);

    const unpacked = unpackFloat32(packed);
    assert.equal(unpacked.length, 4);
    for (let i = 0; i < original.length; i++) {
      assert.ok(Math.abs(unpacked[i] - original[i]) < 1e-6);
    }

    // Unaligned byteOffset test
    const padded = new Uint8Array(packed.byteLength + 3);
    padded.set(packed, 3);
    const slice = padded.subarray(3, 3 + packed.byteLength);
    const unalignedUnpacked = unpackFloat32(slice);
    assert.deepEqual(unalignedUnpacked, unpacked);

    assert.deepEqual(unpackFloat32(null), []);
    assert.deepEqual(unpackFloat32(new Uint8Array(3)), []);
  });

  it('cosineSimilarity is dimension-safe and handles mismatches and zero vectors', () => {
    assert.ok(Math.abs(cosineSimilarity([1, 2, 3], [1, 2, 3]) - 1) < 1e-6);
    assert.equal(cosineSimilarity([1, 0], [0, 1]), 0);
    assert.equal(cosineSimilarity([1, 0, 0], [1, 0]), 0);
    assert.equal(cosineSimilarity([], []), 0);
    assert.equal(cosineSimilarity([0, 0], [1, 1]), 0);
  });
});

describe('SqliteRagStore (v2)', () => {
  it('supports FTS5 BM25F searchFts, Float32 BLOB vector storage, and getChunksByIds', () => {
    const store = new SqliteRagStore(':memory:');
    try {
      const { docId: docAId, chunks: rawA } = chunkDocument({
        title: 'Gateway Policy',
        source: 'gateway.md',
        updatedAt: '2026-08-15',
        authority: 0.95,
        content: '# Cache Policy\nGateway v2.4 sets response cache TTL to 45s with maxRetries set to 5.',
      });
      const { docId: docBId, chunks: rawB } = chunkDocument({
        title: 'Queue Spec',
        source: 'queue.md',
        updatedAt: '2026-08-10',
        authority: 0.85,
        content: '# DLQ Replay\nDeadLetterQueue replays failed events in batches of 50 after Redis failover.',
      });

      const vecA = [0.6, 0.8, 0, 0];
      const vecB = [0, 0, 0.8, 0.6];

      const docA: StoredDocument = {
        id: docAId,
        title: 'Gateway Policy',
        source: 'gateway.md',
        updatedAt: '2026-08-15',
        authority: 0.95,
        tags: ['gateway'],
        chunkCount: rawA.length,
        ingestedAt: new Date().toISOString(),
      };
      const docB: StoredDocument = {
        id: docBId,
        title: 'Queue Spec',
        source: 'queue.md',
        updatedAt: '2026-08-10',
        authority: 0.85,
        tags: ['queue'],
        chunkCount: rawB.length,
        ingestedAt: new Date().toISOString(),
      };

      store.upsertDocument(docA, [{ ...rawA[0], embedding: vecA, embeddingDim: 4, embeddingModel: 'test-v2' }]);
      store.upsertDocument(docB, [{ ...rawB[0], embedding: vecB, embeddingDim: 4, embeddingModel: 'test-v2' }]);

      const ftsHits = store.searchFts('Gateway maxRetries 45s', 10);
      assert.ok(ftsHits.length >= 1);
      assert.equal(ftsHits[0].chunkId, rawA[0].id);
      assert.ok(ftsHits[0].bm25Score > 0);

      const vectors = store.getAllChunkVectors();
      assert.equal(vectors.length, 2);
      const rowA = vectors.find((v) => v.id === rawA[0].id);
      assert.ok(rowA);
      assert.equal(rowA.embeddingDim, 4);
      assert.equal(rowA.embeddingModel, 'test-v2');
      assert.ok(Math.abs(rowA.embedding[0] - 0.6) < 1e-6);
      assert.ok(Math.abs(rowA.embedding[1] - 0.8) < 1e-6);

      const fetched = store.getChunksByIds([rawB[0].id, rawA[0].id]);
      assert.equal(fetched.length, 2);
      assert.equal(fetched[0].id, rawB[0].id);
      assert.equal(fetched[1].id, rawA[0].id);
    } finally {
      store.close();
    }
  });

  it('creates synonym graph edges when entity embeddings have cosine >= 0.80', () => {
    const store = new SqliteRagStore(':memory:');
    try {
      const chunk1 = makeChunk({
        id: 'd1#c0',
        docId: 'd1',
        text: 'AuthGateway validates JWT tokens.',
        entities: ['AuthGateway'],
      });
      const chunk2 = makeChunk({
        id: 'd2#c0',
        docId: 'd2',
        text: 'EdgeProxy validates mTLS certificates.',
        entities: ['EdgeProxy'],
      });

      const embMap = new Map<string, number[]>([
        ['AuthGateway', [0.95, 0.3122, 0, 0]],
        ['EdgeProxy', [0.96, 0.28, 0, 0]],
      ]);

      store.upsertDocument(
        {
          id: 'd1',
          title: 'D1',
          source: 'd1.md',
          updatedAt: '2026-08-01',
          authority: 0.9,
          tags: [],
          chunkCount: 1,
          ingestedAt: new Date().toISOString(),
        },
        [chunk1],
        { entityEmbeddings: embMap }
      );
      store.upsertDocument(
        {
          id: 'd2',
          title: 'D2',
          source: 'd2.md',
          updatedAt: '2026-08-02',
          authority: 0.9,
          tags: [],
          chunkCount: 1,
          ingestedAt: new Date().toISOString(),
        },
        [chunk2],
        { entityEmbeddings: embMap }
      );

      const graph = store.getGraphData();
      const synonymEdges = graph.edges.filter((e) => e.edgeType === 'synonym');
      assert.ok(synonymEdges.length >= 2, 'Expected bidirectional synonym edges');
      assert.ok(synonymEdges.some((e) => e.src === 'ent:authgateway' && e.dst === 'ent:edgeproxy' && e.weight >= 0.8));
    } finally {
      store.close();
    }
  });

  it('handles order-independent bi-temporal fact supersession, asOf queries, and deleteDocument cleanup/restoration', () => {
    const runTemporalOrderTest = (ingestNewFirst: boolean) => {
      const store = new SqliteRagStore(':memory:');
      try {
        const legacyChunk = makeChunk({
          id: 'legacy#c0',
          docId: 'legacy',
          docTitle: 'Legacy Gateway v1.2',
          source: 'legacy.md',
          updatedAt: '2024-05-10',
          authority: 0.55,
          entities: ['Gateway'],
          text: 'Legacy Gateway v1.2 sets response cache TTL to 300s.',
        });
        const currentChunk = makeChunk({
          id: 'current#c0',
          docId: 'current',
          docTitle: 'Gateway v2.4',
          source: 'current.md',
          updatedAt: '2026-08-15',
          authority: 0.95,
          entities: ['Gateway'],
          text: 'Production Gateway v2.4 reduces response cache TTL to 45s.',
        });

        const legacyDoc: StoredDocument = {
          id: 'legacy',
          title: 'Legacy Gateway v1.2',
          source: 'legacy.md',
          updatedAt: '2024-05-10',
          authority: 0.55,
          tags: [],
          chunkCount: 1,
          ingestedAt: new Date().toISOString(),
        };
        const currentDoc: StoredDocument = {
          id: 'current',
          title: 'Gateway v2.4',
          source: 'current.md',
          updatedAt: '2026-08-15',
          authority: 0.95,
          tags: [],
          chunkCount: 1,
          ingestedAt: new Date().toISOString(),
        };

        if (ingestNewFirst) {
          store.upsertDocument(currentDoc, [currentChunk]);
          store.upsertDocument(legacyDoc, [legacyChunk]);
        } else {
          store.upsertDocument(legacyDoc, [legacyChunk]);
          store.upsertDocument(currentDoc, [currentChunk]);
        }

        const activeFacts = store.queryFacts({
          subjects: ['gateway'],
          predicates: ['cache_ttl'],
          activeOnly: true,
        });
        assert.equal(activeFacts.length, 1);
        assert.equal(activeFacts[0].objectValue, '45s');

        const allFacts = store.queryFacts({ subjects: ['gateway'], predicates: ['cache_ttl'] });
        const superseded = allFacts.find((f) => f.objectValue === '300s');
        assert.ok(superseded);
        assert.ok(superseded.expiredAt !== null);
        assert.equal(superseded.supersededBy, activeFacts[0].id);
        assert.equal(superseded.invalidAt, '2026-08-15');

        const asOf2025 = store.queryFacts({
          subjects: ['gateway'],
          predicates: ['cache_ttl'],
          asOf: '2025-01-01',
        });
        assert.equal(asOf2025.length, 1);
        assert.equal(asOf2025[0].objectValue, '300s');

        // Deleting the superseding doc must clean up chunks/FTS/graph and restore the legacy fact
        const deleted = store.deleteDocument('current');
        assert.equal(deleted, true);

        assert.equal(store.getChunkById('current#c0'), null);
        const ftsAfterDelete = store.searchFts('45s', 10);
        assert.equal(ftsAfterDelete.some((h) => h.chunkId === 'current#c0'), false);

        const restoredActive = store.queryFacts({
          subjects: ['gateway'],
          predicates: ['cache_ttl'],
          activeOnly: true,
        });
        assert.equal(restoredActive.length, 1);
        assert.equal(restoredActive[0].objectValue, '300s');
        assert.equal(restoredActive[0].supersededBy, null);
      } finally {
        store.close();
      }
    };

    runTemporalOrderTest(false);
    runTemporalOrderTest(true);
  });
});

describe('PPR Graph & MaxSim Reranker (v2)', () => {
  it('runPersonalizedPageRank activates multi-hop chunks across entity bridges', () => {
    const nodes: GraphNode[] = [
      { id: 'ent:sentinel', kind: 'entity', label: 'Sentinel' },
      { id: 'ent:dlq', kind: 'entity', label: 'DeadLetterQueue' },
      { id: 'ent:replay', kind: 'entity', label: 'ReplayWorker' },
      { id: 'chk:c1', kind: 'chunk', label: 'Chunk 1' },
      { id: 'chk:c2', kind: 'chunk', label: 'Chunk 2' },
      { id: 'chk:c3', kind: 'chunk', label: 'Chunk 3' },
    ];

    const addBiEdge = (edges: GraphEdge[], a: string, b: string, edgeType: GraphEdge['edgeType'], weight = 1) => {
      edges.push({ src: a, dst: b, edgeType, weight, chunkId: null });
      edges.push({ src: b, dst: a, edgeType, weight, chunkId: null });
    };

    const edges: GraphEdge[] = [];
    // Hop 1: Sentinel <-> c1 <-> DeadLetterQueue
    addBiEdge(edges, 'ent:sentinel', 'chk:c1', 'mentions');
    addBiEdge(edges, 'chk:c1', 'ent:dlq', 'mentions');
    // Hop 2: DeadLetterQueue <-> c2 <-> ReplayWorker
    addBiEdge(edges, 'ent:dlq', 'chk:c2', 'mentions');
    addBiEdge(edges, 'chk:c2', 'ent:replay', 'mentions');
    // Hop 3: ReplayWorker <-> c3
    addBiEdge(edges, 'ent:replay', 'chk:c3', 'mentions');

    const result = runPersonalizedPageRank({ nodes, edges }, 'How does Sentinel work?');
    assert.ok(result.seedEntities.has('ent:sentinel'));
    assert.ok((result.chunkScores.get('c1') ?? 0) > 0);
    assert.ok((result.chunkScores.get('c2') ?? 0) > 0, 'Expected 2-hop chunk c2 activation');
    assert.ok((result.chunkScores.get('c3') ?? 0) > 0, 'Expected 3-hop chunk c3 activation');
    assert.ok((result.chunkScores.get('c1') ?? 0) > (result.chunkScores.get('c2') ?? 0));
    assert.ok((result.chunkScores.get('c2') ?? 0) > (result.chunkScores.get('c3') ?? 0));
  });

  it('MaxSim reranker discriminates 45s vs 45ms and rewards 6-token phrase proximity', () => {
    const v45s = computeTokenHashVector('45s');
    const v45ms = computeTokenHashVector('45ms');
    let dot = 0;
    for (let i = 0; i < v45s.length; i++) dot += v45s[i] * v45ms[i];
    assert.ok(Math.abs(dot) < 0.25, `Expected 45s and 45ms hash vectors to be well-separated, got dot=${dot}`);

    const chunk45ms = makeChunk({
      id: 'c_ms',
      docId: 'd1',
      text: 'Gateway sets cache TTL to 45ms for edge diagnostics.',
    });
    const chunk45s = makeChunk({
      id: 'c_s',
      docId: 'd2',
      text: 'Gateway sets cache TTL to 45s for policy reads.',
    });

    const reranked = rerankWithMaxSim('Gateway cache TTL 45s', [
      makeHit(chunk45ms, 0.55),
      makeHit(chunk45s, 0.54),
    ]);
    assert.equal(reranked[0].chunk.id, 'c_s');
    assert.ok((reranked[0].maxSimScore ?? 0) > (reranked[1].maxSimScore ?? 0));

    // Proximity bonus: adjacent query tokens within 6-token window vs scattered > 6 tokens apart
    const closeChunk = makeChunk({
      id: 'c_close',
      docId: 'd3',
      text: 'Redis Sentinel failover promotes a replica automatically.',
    });
    const farChunk = makeChunk({
      id: 'c_far',
      docId: 'd4',
      text: 'Sentinel architecture notes cover networking, storage, telemetry, security, compliance, and failover configuration.',
    });

    const rankedProx = rerankWithMaxSim('Sentinel failover', [
      makeHit(farChunk, 0.5),
      makeHit(closeChunk, 0.5),
    ]);
    assert.equal(rankedProx[0].chunk.id, 'c_close');
    assert.ok((rankedProx[0].maxSimScore ?? 0) > (rankedProx[1].maxSimScore ?? 0));

    // Direct scoreChunkMaxSim check with zero proximityWeight vs default proximityWeight
    const qWeights = [
      { token: 'sentinel', vec: computeTokenHashVector('sentinel'), weight: 1 },
      { token: 'failover', vec: computeTokenHashVector('failover'), weight: 1 },
    ];
    const closeScore = scoreChunkMaxSim(qWeights, closeChunk, 0.12, 6);
    const farScore = scoreChunkMaxSim(qWeights, farChunk, 0.12, 6);
    assert.ok(closeScore > farScore);
  });
});

describe('Query Router & Fact Extractor (v2)', () => {
  it('routeQuery classifies DIRECT_FACT, MULTI_HOP, and TEMPORAL_AUDIT and extracts asOfDate', () => {
    const direct = routeQuery('What is the Gateway p99 latency SLO?');
    assert.equal(direct.tier, 'DIRECT_FACT');
    assert.equal(direct.asOfDate, null);
    assert.equal(direct.usePPR, false);
    assert.equal(direct.useDecomposition, false);
    assert.equal(direct.maxCorrections, 1);

    const multiHop = routeQuery(
      'How does Redis Sentinel failover work with DeadLetterQueue replay and what is the p99 latency SLO?'
    );
    assert.equal(multiHop.tier, 'MULTI_HOP');
    assert.equal(multiHop.usePPR, true);
    assert.equal(multiHop.useDecomposition, true);
    assert.equal(multiHop.maxCorrections, 2);

    const asOfAudit = routeQuery('What was the Gateway cache TTL as of 2025-01-01?');
    assert.equal(asOfAudit.tier, 'TEMPORAL_AUDIT');
    assert.equal(asOfAudit.asOfDate, '2025-01-01');
    assert.equal(asOfAudit.isHistoricalAsOf, true);
    assert.equal(asOfAudit.isComparativeTemporal, false);
    assert.equal(asOfAudit.usePPR, true);

    const comparative = routeQuery('How did basic token auth change from Gateway v1.2 to v2.4?');
    assert.equal(comparative.tier, 'TEMPORAL_AUDIT');
    assert.equal(comparative.isComparativeTemporal, true);
    assert.equal(comparative.useDecomposition, true);

    assert.equal(extractAsOfDate('What happened in 2024?'), '2024-12-31');
    assert.equal(extractAsOfDate('What was the cache TTL?', { asOf: '2025-06-15' }), '2025-06-15');
  });

  it('extractFactsFromChunk extracts numeric/unit values, multi-target SLOs, polarity, and validity dates', () => {
    const { chunks } = chunkDocument({
      title: 'Gateway v2.4 Spec',
      source: 'gw.md',
      content: [
        '---',
        'title: Gateway v2.4 Spec',
        'updatedAt: 2026-08-15',
        'validFrom: 2026-08-01',
        'validTo: 2027-08-01',
        'authority: 0.95',
        '---',
        '# Policy',
        'Production Gateway v2.4 reduces the response cache TTL to 45s, and sets maxRetries to 5.',
        'Production Gateway enforces a p99 latency SLO of 120 ms for authenticated read endpoints and 280 ms for write mutations.',
        'Basic token auth is deprecated and disabled in Gateway v2.4; Gateway v2.4 requires mTLS.',
      ].join('\n'),
    });

    const facts: BiTemporalFact[] = chunks.flatMap((c) => extractFactsFromChunk(c, '2026-08-15T00:00:00Z'));

    const ttl = facts.find((f) => f.predicate === 'cache_ttl');
    assert.ok(ttl);
    assert.equal(ttl.objectValue, '45s');
    assert.equal(ttl.numericValue, 45);
    assert.equal(ttl.unit, 's');
    assert.equal(ttl.polarity, 'affirm');
    assert.equal(ttl.validAt, '2026-08-01');
    assert.equal(ttl.invalidAt, '2027-08-01');

    const retries = facts.find((f) => f.predicate === 'max_retries');
    assert.ok(retries);
    assert.equal(retries.objectValue, '5');
    assert.equal(retries.numericValue, 5);
    assert.equal(retries.unit, null);

    const readSlo = facts.find((f) => f.predicate === 'p99_latency_slo_read');
    const writeSlo = facts.find((f) => f.predicate === 'p99_latency_slo_write');
    assert.ok(readSlo && readSlo.objectValue === '120ms');
    assert.ok(writeSlo && writeSlo.objectValue === '280ms');

    const basicAuth = facts.find((f) => f.predicate === 'basic_token_auth');
    assert.ok(basicAuth);
    assert.equal(basicAuth.polarity, 'negate');
    assert.equal(basicAuth.objectValue, 'deprecated');

    const mtls = facts.find((f) => f.predicate === 'mtls_auth');
    assert.ok(mtls);
    assert.equal(mtls.polarity, 'affirm');
    assert.equal(mtls.objectValue, 'required');
  });
});

describe('Groundedness Critic (v2)', () => {
  it('detects polarity inversions such as supports vs disabled/deprecated', () => {
    const evChunk = makeChunk({
      id: 'ev1',
      docId: 'd1',
      text: 'Gateway v2.4 deprecated and disabled basic token auth on all external routes.',
    });
    const report = verifyGroundedness('Gateway v2.4 supports basic token auth on external routes [1].', [
      makeHit(evChunk, 0.9),
    ]);

    assert.equal(report.claims.length, 1);
    assert.equal(report.claims[0].supported, false);
    assert.equal(report.unsupportedCount, 1);
    assert.match(report.claims[0].issue ?? '', /Polarity\/negation inversion/i);
  });

  it('rejects unit mismatches (45ms vs 45s) and gives no free +0.25 bonus for numberless hallucinations', () => {
    const evChunk = makeChunk({
      id: 'ev2',
      docId: 'd2',
      text: 'Gateway v2.4 enforces a response cache TTL of 45s for policy reads.',
    });

    const unitMismatch = verifyGroundedness('Gateway v2.4 enforces a response cache TTL of 45ms for policy reads [1].', [
      makeHit(evChunk, 0.9),
    ]);
    assert.equal(unitMismatch.claims[0].supported, false);
    assert.match(unitMismatch.claims[0].issue ?? '', /Numeric or unit literal/i);

    const numberlessHallucination = verifyGroundedness(
      'Quantum telemetry satellites orbit Mars indefinitely [1].',
      [makeHit(evChunk, 0.9)]
    );
    assert.equal(numberlessHallucination.claims[0].supported, false);
    assert.ok(
      numberlessHallucination.claims[0].supportScore < 0.25,
      `Expected score < 0.25 without free no-number bonus, got ${numberlessHallucination.claims[0].supportScore}`
    );
  });
});

describe('Golden Benchmark Integration (v2)', () => {
  it('runBenchmark() meets v2 quality gates across all slices', async () => {
    const report = await runBenchmark({ silent: true });
    assert.equal(report.docsIngested, 5);
    assert.ok(report.summary.recallAt5 >= 0.9, `Recall@5=${report.summary.recallAt5} < 0.90`);
    assert.ok(report.summary.faithfulness >= 0.95, `Faithfulness=${report.summary.faithfulness} < 0.95`);
    assert.ok(report.summary.abstention.f1 >= 0.9, `Abstention F1=${report.summary.abstention.f1} < 0.90`);
    assert.ok(
      report.summary.supersessionAccuracy >= 0.95,
      `Supersession Accuracy=${report.summary.supersessionAccuracy} < 0.95`
    );
  });

  it('enterprise 20-doc suite and 4-way ablation demonstrate v2 gains over baseline', async () => {
    const ablation = await runAblationStudy({ suite: 'enterprise', silent: true });
    assert.equal(ablation.docsIngested, 20);
    assert.equal(ablation.variants.length, 4);

    const baseline = ablation.variants[0].summary;
    const full = ablation.variants[3].summary;

    assert.ok(full.recallAt5 >= 0.9, `Enterprise Recall@5=${full.recallAt5} < 0.90`);
    assert.ok(full.mrrAt5 >= 0.9, `Enterprise MRR@5=${full.mrrAt5} < 0.90`);
    assert.ok(full.faithfulness >= 0.95, `Enterprise Faithfulness=${full.faithfulness} < 0.95`);
    assert.ok(full.abstention.f1 >= 0.95, `Enterprise Abstention F1=${full.abstention.f1} < 0.95`);
    assert.ok(
      full.supersessionAccuracy >= 0.95,
      `Enterprise Supersession=${full.supersessionAccuracy} < 0.95`
    );
    assert.ok(
      full.recallAt5 > baseline.recallAt5,
      `Expected Full v2 Recall@5 (${full.recallAt5}) > Baseline (${baseline.recallAt5})`
    );
    assert.ok(
      full.ndcgAt5 > baseline.ndcgAt5,
      `Expected Full v2 NDCG@5 (${full.ndcgAt5}) > Baseline (${baseline.ndcgAt5})`
    );
  });
});
