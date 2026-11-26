import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { resolve } from 'node:path';
import type { ContradictionNote, RagProvider, SearchHit } from '../src/types.ts';
import { chunkDocument } from '../src/chunking/semanticChunker.ts';
import { evaluateRetrieval } from '../src/engine/correctiveEvaluator.ts';
import { verifyGroundedness } from '../src/engine/groundednessCritic.ts';
import { SiftlineEngine } from '../src/engine/ragEngine.ts';
import { LocalRagProvider } from '../src/providers/local.ts';

describe('Semantic Chunker', () => {
  it('preserves heading hierarchy, frontmatter metadata, and sibling links', () => {
    const { chunks } = chunkDocument({
      title: 'Ignored Title',
      source: 'spec.md',
      content: [
        '---',
        'title: Auth Spec',
        'updatedAt: 2026-10-01',
        'authority: 0.92',
        '---',
        '# Authentication',
        '## Token Policy',
        'All `Gateway` endpoints require short-lived JWT tokens with 15 minute expiry.',
        '## Refresh Flow',
        'Refresh tokens rotate on every use and revoke compromised chains.',
      ].join('\n'),
    });

    assert.equal(chunks.length, 2);
    assert.equal(chunks[0].docTitle, 'Auth Spec');
    assert.equal(chunks[0].updatedAt, '2026-10-01');
    assert.equal(chunks[0].authority, 0.92);
    assert.deepEqual(chunks[0].headingPath, ['Authentication', 'Token Policy']);
    assert.ok(chunks[0].entities.includes('Gateway'));
    assert.equal(chunks[0].prevChunkId, null);
    assert.equal(chunks[0].nextChunkId, chunks[1].id);
    assert.equal(chunks[1].prevChunkId, chunks[0].id);
  });
});

describe('Groundedness Critic', () => {
  it('flags hallucinated numbers and unsupported claims while passing supported claims', async () => {
    const provider = new LocalRagProvider();
    const { chunks } = chunkDocument({
      title: 'Latency SLO',
      source: 'slo.md',
      content: 'Production Gateway enforces a p99 latency SLO of 120 ms for authenticated read endpoints.',
    });
    const vec = await provider.embed(chunks[0].text);
    const hit: SearchHit = {
      chunk: { ...chunks[0], embedding: vec },
      bm25Score: 2.5,
      vectorScore: 0.85,
      graphBoost: 0,
      rrfScore: 0.05,
      finalScore: 0.8,
      matchedTerms: ['gateway', 'latency', 'slo'],
    };

    const report = verifyGroundedness(
      'Production Gateway enforces a p99 latency SLO of 120 ms for authenticated read endpoints [1]. The database cluster also runs on Mars at 9999 ms [1].',
      [hit]
    );

    assert.equal(report.claims.length, 2);
    assert.equal(report.claims[0].supported, true);
    assert.equal(report.claims[1].supported, false);
    assert.equal(report.unsupportedCount, 1);
  });
});

describe('SiftlineEngine End-to-End Self-Correction', () => {
  it('detects contradictions between legacy and current docs and prefers newer/higher-authority evidence', async () => {
    const engine = new SiftlineEngine(':memory:', new LocalRagProvider());
    try {
      const corpusDir = resolve(import.meta.dirname, '../demo-corpus');
      const docs = await engine.ingestDirectory(corpusDir);
      assert.equal(docs.length, 5);

      const res = await engine.query(
        'What are the current Gateway cache TTL, maxRetries, and basic token auth settings?',
        { topK: 5, maxCorrections: 2 }
      );

      assert.equal(res.abstained, false);
      assert.equal(res.queryTier, 'TEMPORAL_AUDIT');
      assert.ok(res.contradictions.length >= 1, 'Expected contradiction between v1.2 and v2.4 docs');
      assert.ok(res.answer.includes('45s') || res.answer.includes('mTLS'), 'Expected v2.4 values in grounded answer');
      assert.ok(res.groundedness.overallScore >= 0.65);
    } finally {
      engine.close();
    }
  });

  it('triggers corrective query reformulation for multi-hop queries', async () => {
    const engine = new SiftlineEngine(':memory:', new LocalRagProvider());
    try {
      const corpusDir = resolve(import.meta.dirname, '../demo-corpus');
      await engine.ingestDirectory(corpusDir);

      const res = await engine.query(
        'How does Redis Sentinel failover work with DeadLetterQueue replay and what is the p99 latency SLO?',
        { topK: 5, maxCorrections: 2 }
      );

      assert.equal(res.abstained, false);
      assert.ok(res.citations.length >= 2);
      assert.ok(res.iterations.length >= 1);
    } finally {
      engine.close();
    }
  });

  it('honestly abstains when the query is outside the corpus', async () => {
    const engine = new SiftlineEngine(':memory:', new LocalRagProvider());
    try {
      const corpusDir = resolve(import.meta.dirname, '../demo-corpus');
      await engine.ingestDirectory(corpusDir);

      const res = await engine.query(
        'What is the Kubernetes Helm chart configuration for billing-invoice-pdf worker?',
        { topK: 5, maxCorrections: 2 }
      );

      assert.equal(res.abstained, true);
      assert.equal(res.finalVerdict, 'INCORRECT');
      assert.equal(res.citations.length, 0);
    } finally {
      engine.close();
    }
  });

  it('repairs hallucinated draft answers during the post-generation critic loop', async () => {
    const local = new LocalRagProvider();
    let synthCalls = 0;

    const hallucinatingProvider: RagProvider = {
      kind: 'local',
      label: 'Mock Hallucinating Provider',
      embed: (t) => local.embed(t),
      embedBatch: (ts) => local.embedBatch(ts),
      decomposeAndReformulate: (q, m, p) => local.decomposeAndReformulate(q, m, p),
      async synthesizeAnswer(params: {
        query: string;
        evidence: SearchHit[];
        contradictions: ContradictionNote[];
        strictGrounding: boolean;
        repairFeedback?: string[];
      }): Promise<string> {
        synthCalls++;
        if (synthCalls === 1 && !params.repairFeedback) {
          return 'Gateway v2.4 reduces the response cache TTL to 45s [1]. It also ships a quantum flux capacitor rated at 8800 gigawatts [1].';
        }
        return 'Gateway v2.4 reduces the response cache TTL to 45s [1].';
      },
    };

    const engine = new SiftlineEngine(':memory:', hallucinatingProvider);
    try {
      await engine.ingestDocument({
        title: 'Gateway v2.4',
        source: 'gw.md',
        updatedAt: '2026-08-15',
        authority: 0.95,
        content: 'Gateway v2.4 reduces the response cache TTL to 45s to prevent stale policy reads.',
      });

      const res = await engine.query('What is the Gateway v2.4 response cache TTL?', {
        strictGrounding: true,
      });

      assert.equal(synthCalls, 2);
      assert.equal(res.groundedness.repaired, true);
      assert.ok(!res.answer.includes('flux capacitor'));
      assert.ok(res.iterations.some((i) => i.phase === 'answer_repair'));
      assert.equal(res.groundedness.unsupportedCount, 0);
    } finally {
      engine.close();
    }
  });
});

describe('CRAG Evaluator', () => {
  it('grades empty or zero-signal hits as INCORRECT', () => {
    const grade = evaluateRetrieval('quantum billing helm', []);
    assert.equal(grade.verdict, 'INCORRECT');
    assert.equal(grade.confidence, 0);
  });
});
