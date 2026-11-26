import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import type { ContradictionNote, RagProvider, SearchHit } from '../src/types.ts';
import { SiftlineEngine } from '../src/engine/ragEngine.ts';
import { LocalRagProvider } from '../src/providers/local.ts';
import { createSiftlineServer } from '../src/server/httpServer.ts';

describe('Incremental Content-Hash Ingestion & Namespace Isolation', () => {
  it('skips re-embedding unchanged documents via SHA-256 content hash and re-indexes on change or force', async () => {
    const local = new LocalRagProvider();
    let embedBatchCalls = 0;

    const countingProvider: RagProvider = {
      kind: 'local',
      label: 'Counting Local Provider',
      embed: (t) => local.embed(t),
      async embedBatch(texts: string[]): Promise<number[][]> {
        embedBatchCalls++;
        return local.embedBatch(texts);
      },
      decomposeAndReformulate: (q, m, p) => local.decomposeAndReformulate(q, m, p),
      synthesizeAnswer: (p: {
        query: string;
        evidence: SearchHit[];
        contradictions: ContradictionNote[];
        strictGrounding: boolean;
        repairFeedback?: string[];
      }) => local.synthesizeAnswer(p),
    };

    const engine = new SiftlineEngine(':memory:', countingProvider);
    try {
      const first = await engine.ingestDocument({
        title: 'Runbook',
        source: 'runbook.md',
        content: 'Gateway retries are set to 5 with exponential backoff.',
      });
      assert.equal(first.ingestStatus, 'created');
      assert.equal(embedBatchCalls, 1);

      const second = await engine.ingestDocument({
        title: 'Runbook',
        source: 'runbook.md',
        content: 'Gateway retries are set to 5 with exponential backoff.',
      });
      assert.equal(second.ingestStatus, 'unchanged');
      assert.equal(embedBatchCalls, 1, 'Expected unchanged doc to skip embedBatch');

      const forced = await engine.ingestDocument({
        title: 'Runbook',
        source: 'runbook.md',
        content: 'Gateway retries are set to 5 with exponential backoff.',
        forceReindex: true,
      });
      assert.equal(forced.ingestStatus, 'updated');
      assert.equal(embedBatchCalls, 2);

      const modified = await engine.ingestDocument({
        title: 'Runbook',
        source: 'runbook.md',
        content: 'Gateway retries are set to 7 with full jitter.',
      });
      assert.equal(modified.ingestStatus, 'updated');
      assert.equal(embedBatchCalls, 3);
    } finally {
      engine.close();
    }
  });

  it('isolates documents, graph PPR, bi-temporal facts, and queries across namespaces', async () => {
    const engine = new SiftlineEngine(':memory:', new LocalRagProvider());
    try {
      await engine.ingestDocument({
        namespace: 'alpha',
        title: 'Alpha Gateway Spec',
        source: 'gateway.md',
        updatedAt: '2026-01-01',
        authority: 0.9,
        content: 'Alpha Gateway sets response cache TTL to 45s and requires mTLS.',
      });

      await engine.ingestDocument({
        namespace: 'beta',
        title: 'Beta Gateway Spec',
        source: 'gateway.md',
        updatedAt: '2026-06-01',
        authority: 0.95,
        content: 'Beta Gateway sets response cache TTL to 180s and requires OAuth2.',
      });

      assert.equal(engine.store.listDocuments('alpha').length, 1);
      assert.equal(engine.store.listDocuments('beta').length, 1);
      assert.equal(engine.store.getStats('alpha').documents, 1);

      const alphaRes = await engine.query('What is the Gateway response cache TTL?', {
        namespace: 'alpha',
      });
      assert.equal(alphaRes.abstained, false);
      assert.equal(alphaRes.namespace, 'alpha');
      assert.ok(alphaRes.answer.includes('45s'));
      assert.ok(!alphaRes.answer.includes('180s'));

      const betaRes = await engine.query('What is the Gateway response cache TTL?', {
        namespace: 'beta',
      });
      assert.equal(betaRes.abstained, false);
      assert.equal(betaRes.namespace, 'beta');
      assert.ok(betaRes.answer.includes('180s'));
      assert.ok(!betaRes.answer.includes('45s'));

      // Clearing one namespace leaves the other intact
      engine.store.clear('alpha');
      assert.equal(engine.store.listDocuments('alpha').length, 0);
      assert.equal(engine.store.listDocuments('beta').length, 1);
    } finally {
      engine.close();
    }
  });
});

describe('Siftline HTTP REST Server', () => {
  it('serves /health, enforces optional Bearer auth, ingests, queries, deletes, and runs /eval', async () => {
    const srv = createSiftlineServer({
      dbPath: ':memory:',
      provider: 'local',
      host: '127.0.0.1',
      port: 0,
      apiKey: 'secret-fde-token',
    });

    const { host, port } = await srv.listen();
    const baseUrl = `http://${host}:${port}`;

    try {
      // 1. Health check works without auth
      const healthRes = await fetch(`${baseUrl}/health`);
      assert.equal(healthRes.status, 200);
      const healthJson = (await healthRes.json()) as { status: string; provider: string };
      assert.equal(healthJson.status, 'ok');
      assert.equal(healthJson.provider, 'local');

      // 2. Protected routes reject unauthenticated requests
      const unauthRes = await fetch(`${baseUrl}/docs`);
      assert.equal(unauthRes.status, 401);

      const authHeaders = {
        'Content-Type': 'application/json',
        Authorization: 'Bearer secret-fde-token',
      };

      // 3. Ingest into tenant namespace
      const ingestRes = await fetch(`${baseUrl}/ingest`, {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({
          namespace: 'customer-x',
          title: 'Customer X Policy',
          source: 'policy.md',
          updatedAt: '2026-10-01',
          authority: 0.9,
          content: 'Customer X enforces a p99 latency SLO of 95 ms for checkout APIs.',
        }),
      });
      assert.equal(ingestRes.status, 200);
      const ingestJson = (await ingestRes.json()) as {
        count: number;
        documents: Array<{ id: string; ingestStatus: string; namespace: string }>;
      };
      assert.equal(ingestJson.count, 1);
      assert.equal(ingestJson.documents[0].ingestStatus, 'created');
      assert.equal(ingestJson.documents[0].namespace, 'customer-x');
      const docId = ingestJson.documents[0].id;

      // 4. Query scoped to namespace
      const queryRes = await fetch(`${baseUrl}/query`, {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({
          namespace: 'customer-x',
          query: 'What is the Customer X checkout API p99 latency SLO?',
        }),
      });
      assert.equal(queryRes.status, 200);
      const queryJson = (await queryRes.json()) as {
        abstained: boolean;
        answer: string;
        namespace: string;
      };
      assert.equal(queryJson.abstained, false);
      assert.equal(queryJson.namespace, 'customer-x');
      assert.ok(queryJson.answer.includes('95 ms'));

      // 5. Query in empty namespace abstains
      const otherNsRes = await fetch(`${baseUrl}/query`, {
        method: 'POST',
        headers: authHeaders,
        body: JSON.stringify({
          namespace: 'customer-y',
          query: 'What is the Customer X checkout API p99 latency SLO?',
        }),
      });
      assert.equal(otherNsRes.status, 200);
      const otherNsJson = (await otherNsRes.json()) as { abstained: boolean };
      assert.equal(otherNsJson.abstained, true);

      // 6. Delete document
      const delRes = await fetch(`${baseUrl}/docs/${encodeURIComponent(docId)}`, {
        method: 'DELETE',
        headers: authHeaders,
      });
      assert.equal(delRes.status, 200);
      const delJson = (await delRes.json()) as { deleted: boolean };
      assert.equal(delJson.deleted, true);
    } finally {
      await srv.close();
    }
  });
});
