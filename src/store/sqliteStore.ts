import { DatabaseSync } from 'node:sqlite';
import { mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import type {
  BiTemporalFact,
  Chunk,
  FactPolarity,
  GraphEdge,
  GraphEdgeType,
  GraphNode,
  GraphNodeKind,
  RagResponse,
  StoredDocument,
} from '../types.ts';
import { extractFactsFromChunk } from '../engine/factExtractor.ts';
import {
  cosineSimilarity,
  fnv1aHash,
  normalizeVector,
  packFloat32,
  splitCamelCase,
  tokenize,
  unpackFloat32,
} from '../utils/text.ts';

export interface StoreStats {
  documents: number;
  chunks: number;
  graphEdges: number;
  loggedQueries: number;
  graphNodes?: number;
  facts?: number;
}

export interface FtsSearchResult {
  chunkId: string;
  bm25Score: number;
}

export interface FactQueryOptions {
  subjects?: string[];
  predicates?: string[];
  asOf?: string;
  activeOnly?: boolean;
  limit?: number;
  namespace?: string;
}

export interface UpsertDocumentOptions {
  facts?: BiTemporalFact[];
  entityEmbeddings?: Map<string, number[]>;
}

export interface ChunkVectorRow {
  id: string;
  docId: string;
  embedding: number[];
  embeddingDim: number;
  embeddingModel: string;
}

const ENTITY_VEC_DIM = 256;
const SYNONYM_COSINE_THRESHOLD = 0.8;

function normalizeEntityKey(raw: string): string {
  return raw.toLowerCase().replace(/\s+/g, ' ').trim();
}

function normalizeSubjectVariants(raw: string): string[] {
  const lower = raw.toLowerCase().trim();
  const snake = lower.replace(/[`'"]/g, '').replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
  const camelSnake = splitCamelCase(raw)
    .map((p) => p.toLowerCase().replace(/[^a-z0-9]+/g, ''))
    .filter(Boolean)
    .join('_');
  return [...new Set([lower, snake, camelSnake].filter(Boolean))];
}

function computeEntityVector(label: string, dim = ENTITY_VEC_DIM): number[] {
  const vec = new Array<number>(dim).fill(0);
  const tokens = tokenize(label);
  for (const tok of tokens) {
    projectFeature(vec, `w:${tok}`, 1.0, dim);
  }
  const compact = label.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
  for (let i = 0; i <= compact.length - 3; i++) {
    const g3 = compact.slice(i, i + 3);
    if (g3.trim().length >= 2) {
      projectFeature(vec, `c3:${g3}`, 0.45, dim);
    }
    if (i <= compact.length - 4) {
      const g4 = compact.slice(i, i + 4);
      if (g4.trim().length >= 3) {
        projectFeature(vec, `c4:${g4}`, 0.45, dim);
      }
    }
  }
  return normalizeVector(vec);
}

function projectFeature(vec: number[], feature: string, weight: number, dim: number): void {
  const h1 = fnv1aHash(feature, 2166136261);
  const h2 = fnv1aHash(feature, 16777619);
  const idx = h1 % dim;
  const sign = (h2 & 1) === 0 ? 1 : -1;
  vec[idx] += sign * weight;
}

function buildFtsMatchQuery(query: string): string {
  const rawTerms = query.match(/[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*/g) ?? [];
  const terms = new Set<string>();

  for (const raw of rawTerms) {
    const clean = raw.replace(/^[._-]+|[._-]+$/g, '');
    if (!clean) continue;
    terms.add(clean);
    for (const seg of clean.split(/[-_.]+/)) {
      if (seg.length >= 2) terms.add(seg);
      const camelParts = splitCamelCase(seg);
      if (camelParts.length > 1) {
        for (const cp of camelParts) {
          if (cp.length >= 2) terms.add(cp);
        }
      }
    }
  }

  for (const tok of tokenize(query)) {
    if (tok.length >= 2) terms.add(tok);
  }

  if (terms.size === 0) return '';
  return [...terms]
    .slice(0, 24)
    .map((t) => `"${t.replace(/"/g, '')}"`)
    .join(' OR ');
}

function compareFactPriority(
  a: { validAt: string; authority: number },
  b: { validAt: string; authority: number }
): number {
  if (a.validAt !== b.validAt) {
    return a.validAt > b.validAt ? 1 : -1;
  }
  return a.authority - b.authority;
}

/**
 * Persistent SQLite store using Node's built-in node:sqlite module.
 * Holds documents, structure-aware chunks + Float32 BLOB embeddings, FTS5 index,
 * heterogeneous entity-chunk + synonymy graph, bi-temporal fact ledger, and
 * self-correction query traces.
 */
export class SqliteRagStore {
  private readonly db: DatabaseSync;

  constructor(dbPath: string) {
    if (dbPath !== ':memory:') {
      mkdirSync(dirname(dbPath), { recursive: true });
    }
    this.db = new DatabaseSync(dbPath);
    this.initSchema();
  }

  private initSchema(): void {
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA foreign_keys = ON;

      CREATE TABLE IF NOT EXISTS documents (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        source TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        authority REAL NOT NULL,
        tags_json TEXT NOT NULL,
        chunk_count INTEGER NOT NULL,
        ingested_at TEXT NOT NULL,
        valid_from TEXT,
        valid_to TEXT,
        namespace TEXT NOT NULL DEFAULT 'default',
        content_hash TEXT NOT NULL DEFAULT ''
      );

      CREATE INDEX IF NOT EXISTS idx_docs_namespace ON documents(namespace);

      CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY,
        doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        doc_title TEXT NOT NULL,
        source TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        authority REAL NOT NULL,
        chunk_index INTEGER NOT NULL,
        heading_path_json TEXT NOT NULL,
        text TEXT NOT NULL,
        entities_json TEXT NOT NULL,
        tokens_json TEXT NOT NULL,
        embedding_json TEXT NOT NULL DEFAULT '[]',
        embedding_blob BLOB,
        embedding_dim INTEGER NOT NULL DEFAULT 0,
        embedding_model TEXT NOT NULL DEFAULT 'local',
        contextual_prefix TEXT NOT NULL DEFAULT '',
        valid_from TEXT,
        valid_to TEXT,
        namespace TEXT NOT NULL DEFAULT 'default',
        prev_chunk_id TEXT,
        next_chunk_id TEXT
      );

      CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
      CREATE INDEX IF NOT EXISTS idx_chunks_namespace ON chunks(namespace);

      CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
        chunk_id UNINDEXED,
        namespace UNINDEXED,
        contextual_prefix,
        heading_path,
        entities,
        body,
        tokenize = 'porter unicode61'
      );

      CREATE TABLE IF NOT EXISTS entity_edges (
        entity_a TEXT NOT NULL,
        entity_b TEXT NOT NULL,
        chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
        weight REAL NOT NULL,
        PRIMARY KEY (entity_a, entity_b, chunk_id)
      );

      CREATE INDEX IF NOT EXISTS idx_edges_a ON entity_edges(entity_a);
      CREATE INDEX IF NOT EXISTS idx_edges_b ON entity_edges(entity_b);

      CREATE TABLE IF NOT EXISTS graph_nodes (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        label TEXT NOT NULL,
        embedding_blob BLOB
      );

      CREATE TABLE IF NOT EXISTS graph_edges (
        src TEXT NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
        dst TEXT NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
        edge_type TEXT NOT NULL,
        weight REAL NOT NULL,
        chunk_id TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (src, dst, edge_type, chunk_id)
      );

      CREATE INDEX IF NOT EXISTS idx_graph_src ON graph_edges(src);
      CREATE INDEX IF NOT EXISTS idx_graph_dst ON graph_edges(dst);

      CREATE TABLE IF NOT EXISTS facts (
        id TEXT PRIMARY KEY,
        subject TEXT NOT NULL,
        predicate TEXT NOT NULL,
        object_value TEXT NOT NULL,
        numeric_value REAL,
        unit TEXT,
        polarity TEXT NOT NULL,
        valid_at TEXT NOT NULL,
        invalid_at TEXT,
        created_at TEXT NOT NULL,
        expired_at TEXT,
        authority REAL NOT NULL,
        doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
        chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
        superseded_by TEXT,
        source_sentence TEXT,
        namespace TEXT NOT NULL DEFAULT 'default'
      );

      CREATE INDEX IF NOT EXISTS idx_facts_subj_pred ON facts(subject, predicate);
      CREATE INDEX IF NOT EXISTS idx_facts_active ON facts(expired_at, invalid_at);
      CREATE INDEX IF NOT EXISTS idx_facts_doc ON facts(doc_id);
      CREATE INDEX IF NOT EXISTS idx_facts_namespace ON facts(namespace);

      CREATE TABLE IF NOT EXISTS query_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        query TEXT NOT NULL,
        verdict TEXT NOT NULL,
        confidence REAL NOT NULL,
        groundedness REAL NOT NULL,
        abstained INTEGER NOT NULL,
        iterations_json TEXT NOT NULL,
        created_at TEXT NOT NULL
      );
    `);

    this.migrateLegacyColumns();
  }

  private migrateLegacyColumns(): void {
    const docCols = new Set(
      (this.db.prepare('PRAGMA table_info(documents)').all() as Array<{ name: string }>).map(
        (c) => c.name
      )
    );
    if (!docCols.has('valid_from')) {
      this.db.exec('ALTER TABLE documents ADD COLUMN valid_from TEXT;');
    }
    if (!docCols.has('valid_to')) {
      this.db.exec('ALTER TABLE documents ADD COLUMN valid_to TEXT;');
    }
    if (!docCols.has('namespace')) {
      this.db.exec("ALTER TABLE documents ADD COLUMN namespace TEXT NOT NULL DEFAULT 'default';");
    }
    if (!docCols.has('content_hash')) {
      this.db.exec("ALTER TABLE documents ADD COLUMN content_hash TEXT NOT NULL DEFAULT '';");
    }

    const chunkCols = new Set(
      (this.db.prepare('PRAGMA table_info(chunks)').all() as Array<{ name: string }>).map(
        (c) => c.name
      )
    );
    if (!chunkCols.has('embedding_blob')) {
      this.db.exec('ALTER TABLE chunks ADD COLUMN embedding_blob BLOB;');
    }
    if (!chunkCols.has('embedding_dim')) {
      this.db.exec('ALTER TABLE chunks ADD COLUMN embedding_dim INTEGER NOT NULL DEFAULT 0;');
    }
    if (!chunkCols.has('embedding_model')) {
      this.db.exec("ALTER TABLE chunks ADD COLUMN embedding_model TEXT NOT NULL DEFAULT 'local';");
    }
    if (!chunkCols.has('contextual_prefix')) {
      this.db.exec("ALTER TABLE chunks ADD COLUMN contextual_prefix TEXT NOT NULL DEFAULT '';");
    }
    if (!chunkCols.has('valid_from')) {
      this.db.exec('ALTER TABLE chunks ADD COLUMN valid_from TEXT;');
    }
    if (!chunkCols.has('valid_to')) {
      this.db.exec('ALTER TABLE chunks ADD COLUMN valid_to TEXT;');
    }
    if (!chunkCols.has('namespace')) {
      this.db.exec("ALTER TABLE chunks ADD COLUMN namespace TEXT NOT NULL DEFAULT 'default';");
    }

    const factCols = new Set(
      (this.db.prepare('PRAGMA table_info(facts)').all() as Array<{ name: string }>).map(
        (c) => c.name
      )
    );
    if (!factCols.has('namespace')) {
      this.db.exec("ALTER TABLE facts ADD COLUMN namespace TEXT NOT NULL DEFAULT 'default';");
    }

    const ftsCols = new Set(
      (this.db.prepare('PRAGMA table_info(chunks_fts)').all() as Array<{ name: string }>).map(
        (c) => c.name
      )
    );
    if (!ftsCols.has('namespace')) {
      this.db.exec(`
        DROP TABLE IF EXISTS chunks_fts;
        CREATE VIRTUAL TABLE chunks_fts USING fts5(
          chunk_id UNINDEXED,
          namespace UNINDEXED,
          contextual_prefix,
          heading_path,
          entities,
          body,
          tokenize = 'porter unicode61'
        );
      `);
    }

    // Backfill FTS5 index & Float32 blobs if migrating an existing database
    const chunkCount = (this.db.prepare('SELECT COUNT(*) AS c FROM chunks').get() as { c: number }).c;
    const ftsCount = (this.db.prepare('SELECT COUNT(*) AS c FROM chunks_fts').get() as { c: number }).c;
    if (chunkCount > 0 && ftsCount === 0) {
      const legacyRows = this.db
        .prepare('SELECT id, namespace, contextual_prefix, heading_path_json, entities_json, text, embedding_json, embedding_blob FROM chunks')
        .all() as Array<Record<string, unknown>>;

      const insertFts = this.db.prepare(
        'INSERT INTO chunks_fts (chunk_id, namespace, contextual_prefix, heading_path, entities, body) VALUES (?, ?, ?, ?, ?, ?)'
      );
      const updateBlob = this.db.prepare(
        'UPDATE chunks SET embedding_blob = ?, embedding_dim = ? WHERE id = ?'
      );

      for (const r of legacyRows) {
        const headingPath = JSON.parse(String(r.heading_path_json)) as string[];
        const entities = JSON.parse(String(r.entities_json)) as string[];
        insertFts.run(
          String(r.id),
          String(r.namespace ?? 'default'),
          String(r.contextual_prefix ?? ''),
          headingPath.join(' > '),
          entities.join(' '),
          String(r.text)
        );

        if (!r.embedding_blob && r.embedding_json) {
          const parsed = JSON.parse(String(r.embedding_json)) as number[];
          if (parsed.length > 0) {
            updateBlob.run(packFloat32(parsed), parsed.length, String(r.id));
          }
        }
      }
    }
  }

  upsertDocument(
    doc: StoredDocument,
    chunks: Chunk[],
    options: UpsertDocumentOptions = {}
  ): void {
    const nowIso = new Date().toISOString();
    const facts =
      options.facts ?? chunks.flatMap((chunk) => extractFactsFromChunk(chunk, nowIso));

    this.db.exec('BEGIN');
    try {
      this.deleteDocumentInternal(doc.id);

      const namespace = doc.namespace ?? 'default';
      this.db
        .prepare(
          `INSERT INTO documents (id, title, source, updated_at, authority, tags_json, chunk_count, ingested_at, valid_from, valid_to, namespace, content_hash)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .run(
          doc.id,
          doc.title,
          doc.source,
          doc.updatedAt,
          doc.authority,
          JSON.stringify(doc.tags),
          chunks.length,
          doc.ingestedAt,
          doc.validFrom ?? null,
          doc.validTo ?? null,
          namespace,
          doc.contentHash ?? ''
        );

      const insertChunk = this.db.prepare(
        `INSERT INTO chunks (
          id, doc_id, doc_title, source, updated_at, authority, chunk_index,
          heading_path_json, text, entities_json, tokens_json, embedding_json,
          embedding_blob, embedding_dim, embedding_model,
          contextual_prefix, valid_from, valid_to, namespace,
          prev_chunk_id, next_chunk_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      );

      const insertFts = this.db.prepare(
        `INSERT INTO chunks_fts (chunk_id, namespace, contextual_prefix, heading_path, entities, body)
         VALUES (?, ?, ?, ?, ?, ?)`
      );

      const insertLegacyEdge = this.db.prepare(
        `INSERT OR IGNORE INTO entity_edges (entity_a, entity_b, chunk_id, weight)
         VALUES (?, ?, ?, ?)`
      );

      const upsertNode = this.db.prepare(
        `INSERT INTO graph_nodes (id, kind, label, embedding_blob)
         VALUES (?, ?, ?, ?)
         ON CONFLICT(id) DO UPDATE SET
           label = excluded.label,
           embedding_blob = COALESCE(excluded.embedding_blob, graph_nodes.embedding_blob)`
      );

      const insertGraphEdge = this.db.prepare(
        `INSERT OR IGNORE INTO graph_edges (src, dst, edge_type, weight, chunk_id)
         VALUES (?, ?, ?, ?, ?)`
      );

      // Load existing entity node embeddings for synonym edge discovery
      const existingEntityVecs = new Map<string, number[]>();
      const entityRows = this.db
        .prepare("SELECT id, embedding_blob FROM graph_nodes WHERE kind = 'entity' AND embedding_blob IS NOT NULL")
        .all() as Array<{ id: string; embedding_blob: Uint8Array }>;
      for (const row of entityRows) {
        const vec = unpackFloat32(row.embedding_blob);
        if (vec.length > 0) {
          existingEntityVecs.set(row.id, vec);
        }
      }

      const ensureEntityNode = (rawLabel: string): string => {
        const normKey = normalizeEntityKey(rawLabel);
        const nodeId = `ent:${normKey}`;
        if (!existingEntityVecs.has(nodeId)) {
          const customVec = options.entityEmbeddings?.get(rawLabel) ?? options.entityEmbeddings?.get(normKey);
          const vec = customVec && customVec.length > 0 ? customVec : computeEntityVector(rawLabel);
          upsertNode.run(nodeId, 'entity', rawLabel, packFloat32(vec));

          for (const [otherId, otherVec] of existingEntityVecs) {
            if (otherId === nodeId) continue;
            const sim = cosineSimilarity(vec, otherVec);
            if (sim >= SYNONYM_COSINE_THRESHOLD) {
              const weight = Number(sim.toFixed(4));
              insertGraphEdge.run(nodeId, otherId, 'synonym', weight, '');
              insertGraphEdge.run(otherId, nodeId, 'synonym', weight, '');
            }
          }
          existingEntityVecs.set(nodeId, vec);
        } else {
          upsertNode.run(nodeId, 'entity', rawLabel, null);
        }
        return nodeId;
      };

      for (const chunk of chunks) {
        const embDim = chunk.embeddingDim ?? chunk.embedding.length;
        const embBlob = chunk.embedding.length > 0 ? packFloat32(chunk.embedding) : null;
        const embModel = chunk.embeddingModel ?? 'local';
        const contextualPrefix = chunk.contextualPrefix ?? '';

        insertChunk.run(
          chunk.id,
          chunk.docId,
          chunk.docTitle,
          chunk.source,
          chunk.updatedAt,
          chunk.authority,
          chunk.index,
          JSON.stringify(chunk.headingPath),
          chunk.text,
          JSON.stringify(chunk.entities),
          JSON.stringify(chunk.tokens),
          '[]',
          embBlob,
          embDim,
          embModel,
          contextualPrefix,
          chunk.validFrom ?? null,
          chunk.validTo ?? null,
          chunk.namespace ?? namespace,
          chunk.prevChunkId,
          chunk.nextChunkId
        );

        insertFts.run(
          chunk.id,
          chunk.namespace ?? namespace,
          contextualPrefix,
          chunk.headingPath.join(' > '),
          chunk.entities.join(' '),
          chunk.text
        );

        const chunkNodeId = `chk:${chunk.id}`;
        upsertNode.run(
          chunkNodeId,
          'chunk',
          chunk.headingPath.join(' > ') || chunk.docTitle,
          embBlob
        );

        const entityNodeIds: string[] = [];
        const normalizedEntities: string[] = [];
        for (const rawEnt of chunk.entities) {
          const norm = normalizeEntityKey(rawEnt);
          if (!norm) continue;
          normalizedEntities.push(norm);
          const entNodeId = ensureEntityNode(rawEnt);
          entityNodeIds.push(entNodeId);

          insertGraphEdge.run(chunkNodeId, entNodeId, 'mentions', 1.0, chunk.id);
          insertGraphEdge.run(entNodeId, chunkNodeId, 'mentions', 1.0, chunk.id);
        }

        for (let i = 0; i < normalizedEntities.length; i++) {
          for (let j = i + 1; j < normalizedEntities.length; j++) {
            const [a, b] =
              normalizedEntities[i] < normalizedEntities[j]
                ? [normalizedEntities[i], normalizedEntities[j]]
                : [normalizedEntities[j], normalizedEntities[i]];
            insertLegacyEdge.run(a, b, chunk.id, 1.0);

            const nodeA = entityNodeIds[i];
            const nodeB = entityNodeIds[j];
            if (nodeA !== nodeB) {
              insertGraphEdge.run(nodeA, nodeB, 'cooccurs', 1.0, chunk.id);
              insertGraphEdge.run(nodeB, nodeA, 'cooccurs', 1.0, chunk.id);
            }
          }
        }
      }

      // Insert bi-temporal facts with non-destructive supersession + fact graph edges
      const findActiveFacts = this.db.prepare(
        `SELECT id, object_value, polarity, valid_at, authority
         FROM facts
         WHERE subject = ? AND predicate = ? AND doc_id != ? AND namespace = ? AND expired_at IS NULL`
      );
      const supersedeFact = this.db.prepare(
        `UPDATE facts
         SET expired_at = ?, invalid_at = COALESCE(invalid_at, ?), superseded_by = ?
         WHERE id = ?`
      );
      const insertFact = this.db.prepare(
        `INSERT OR REPLACE INTO facts (
          id, subject, predicate, object_value, numeric_value, unit, polarity,
          valid_at, invalid_at, created_at, expired_at, authority, doc_id, chunk_id,
          superseded_by, source_sentence, namespace
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      );

      for (const fact of facts) {
        const factNamespace = fact.namespace ?? namespace;
        let expiredAt = fact.expiredAt;
        let invalidAt = fact.invalidAt;
        let supersededBy = fact.supersededBy;

        const existingActive = findActiveFacts.all(
          fact.subject,
          fact.predicate,
          fact.docId,
          factNamespace
        ) as Array<{
          id: string;
          object_value: string;
          polarity: string;
          valid_at: string;
          authority: number;
        }>;

        for (const oldFact of existingActive) {
          const conflicts =
            oldFact.object_value !== fact.objectValue || oldFact.polarity !== fact.polarity;
          if (!conflicts) continue;

          const cmp = compareFactPriority(
            { validAt: fact.validAt, authority: fact.authority },
            { validAt: oldFact.valid_at, authority: oldFact.authority }
          );

          if (cmp >= 0) {
            supersedeFact.run(nowIso, fact.validAt, fact.id, oldFact.id);
          } else {
            expiredAt = nowIso;
            invalidAt = invalidAt ?? oldFact.valid_at;
            supersededBy = oldFact.id;
          }
        }

        insertFact.run(
          fact.id,
          fact.subject,
          fact.predicate,
          fact.objectValue,
          fact.numericValue,
          fact.unit,
          fact.polarity,
          fact.validAt,
          invalidAt,
          fact.createdAt || nowIso,
          expiredAt,
          fact.authority,
          fact.docId,
          fact.chunkId,
          supersededBy,
          fact.sourceSentence ?? null,
          factNamespace
        );

        const subjNodeId = ensureEntityNode(fact.subject.replace(/_/g, ' '));
        const chkNodeId = `chk:${fact.chunkId}`;
        const factWeight = Number(Math.max(0.5, fact.authority).toFixed(4));
        insertGraphEdge.run(subjNodeId, chkNodeId, 'fact', factWeight, fact.chunkId);
        insertGraphEdge.run(chkNodeId, subjNodeId, 'fact', factWeight, fact.chunkId);
      }

      this.db.exec('COMMIT');
    } catch (err) {
      this.db.exec('ROLLBACK');
      throw err;
    }
  }

  deleteDocument(docId: string): boolean {
    this.db.exec('BEGIN');
    try {
      const deleted = this.deleteDocumentInternal(docId);
      this.db.exec('COMMIT');
      return deleted;
    } catch (err) {
      this.db.exec('ROLLBACK');
      throw err;
    }
  }

  private deleteDocumentInternal(docId: string): boolean {
    const chunkRows = this.db
      .prepare('SELECT id FROM chunks WHERE doc_id = ?')
      .all(docId) as Array<{ id: string }>;

    if (chunkRows.length > 0) {
      const delFts = this.db.prepare('DELETE FROM chunks_fts WHERE chunk_id = ?');
      const delChunkNode = this.db.prepare('DELETE FROM graph_nodes WHERE id = ?');
      for (const row of chunkRows) {
        delFts.run(row.id);
        delChunkNode.run(`chk:${row.id}`);
      }
    }

    // Restore older facts if the superseding document is removed
    this.db
      .prepare(
        `UPDATE facts
         SET superseded_by = NULL, expired_at = NULL, invalid_at = NULL
         WHERE superseded_by IN (SELECT id FROM facts WHERE doc_id = ?)`
      )
      .run(docId);

    const res = this.db.prepare('DELETE FROM documents WHERE id = ?').run(docId);

    // Prune orphaned entity nodes left without edges
    this.db.exec(`
      DELETE FROM graph_nodes
      WHERE kind = 'entity'
        AND id NOT IN (
          SELECT src FROM graph_edges
          UNION
          SELECT dst FROM graph_edges
        )
    `);

    return Number(res.changes) > 0;
  }

  searchFts(query: string, limit = 40, namespace?: string): FtsSearchResult[] {
    const ftsQuery = buildFtsMatchQuery(query);
    if (!ftsQuery) return [];

    const sql = namespace
      ? `SELECT chunk_id, bm25(chunks_fts, 0.0, 0.0, 1.5, 2.0, 2.5, 1.0) AS score
         FROM chunks_fts
         WHERE chunks_fts MATCH ? AND namespace = ?
         ORDER BY score ASC
         LIMIT ?`
      : `SELECT chunk_id, bm25(chunks_fts, 0.0, 0.0, 1.5, 2.0, 2.5, 1.0) AS score
         FROM chunks_fts
         WHERE chunks_fts MATCH ?
         ORDER BY score ASC
         LIMIT ?`;

    const rows = (
      namespace
        ? this.db.prepare(sql).all(ftsQuery, namespace, Math.max(1, limit))
        : this.db.prepare(sql).all(ftsQuery, Math.max(1, limit))
    ) as Array<{ chunk_id: string; score: number }>;

    return rows.map((r) => ({
      chunkId: String(r.chunk_id),
      bm25Score: Math.max(0, -Number(r.score)),
    }));
  }

  getDocumentById(id: string): StoredDocument | null {
    const row = this.db
      .prepare('SELECT * FROM documents WHERE id = ?')
      .get(id) as Record<string, unknown> | undefined;
    return row ? this.mapRowToDocument(row) : null;
  }

  getAllChunks(): Chunk[] {
    const rows = this.db
      .prepare('SELECT * FROM chunks ORDER BY doc_id, chunk_index')
      .all() as Array<Record<string, unknown>>;
    return rows.map((row) => this.mapRowToChunk(row));
  }

  getChunkById(id: string): Chunk | null {
    const row = this.db
      .prepare('SELECT * FROM chunks WHERE id = ?')
      .get(id) as Record<string, unknown> | undefined;
    return row ? this.mapRowToChunk(row) : null;
  }

  getChunksByIds(ids: string[]): Chunk[] {
    if (ids.length === 0) return [];
    const placeholders = ids.map(() => '?').join(', ');
    const rows = this.db
      .prepare(`SELECT * FROM chunks WHERE id IN (${placeholders})`)
      .all(...ids) as Array<Record<string, unknown>>;
    const byId = new Map<string, Chunk>();
    for (const row of rows) {
      const chunk = this.mapRowToChunk(row);
      byId.set(chunk.id, chunk);
    }
    return ids.map((id) => byId.get(id)).filter((c): c is Chunk => c !== undefined);
  }

  getAllChunkVectors(namespace?: string): ChunkVectorRow[] {
    const rows = (
      namespace
        ? this.db
            .prepare(
              'SELECT id, doc_id, embedding_blob, embedding_json, embedding_dim, embedding_model FROM chunks WHERE namespace = ? ORDER BY doc_id, chunk_index'
            )
            .all(namespace)
        : this.db
            .prepare(
              'SELECT id, doc_id, embedding_blob, embedding_json, embedding_dim, embedding_model FROM chunks ORDER BY doc_id, chunk_index'
            )
            .all()
    ) as Array<Record<string, unknown>>;

    return rows.map((row) => {
      const embedding = this.decodeEmbedding(row);
      return {
        id: String(row.id),
        docId: String(row.doc_id),
        embedding,
        embeddingDim: Number(row.embedding_dim) || embedding.length,
        embeddingModel: String(row.embedding_model ?? 'local'),
      };
    });
  }

  getGraphData(namespace?: string): { nodes: GraphNode[]; edges: GraphEdge[] } {
    if (!namespace) {
      const nodeRows = this.db
        .prepare('SELECT id, kind, label, embedding_blob FROM graph_nodes')
        .all() as Array<Record<string, unknown>>;

      const edgeRows = this.db
        .prepare('SELECT src, dst, edge_type, weight, chunk_id FROM graph_edges')
        .all() as Array<Record<string, unknown>>;

      const nodes: GraphNode[] = nodeRows.map((r) => {
        const emb = r.embedding_blob ? unpackFloat32(r.embedding_blob as Uint8Array) : undefined;
        return {
          id: String(r.id),
          kind: String(r.kind) as GraphNodeKind,
          label: String(r.label),
          ...(emb && emb.length > 0 ? { embedding: emb } : {}),
        };
      });

      const edges: GraphEdge[] = edgeRows.map((r) => ({
        src: String(r.src),
        dst: String(r.dst),
        edgeType: String(r.edge_type) as GraphEdgeType,
        weight: Number(r.weight),
        chunkId: r.chunk_id ? String(r.chunk_id) : null,
      }));

      return { nodes, edges };
    }

    // Namespace-isolated subgraph: only chunk edges in `namespace` + synonym edges linking those entities
    const edgeRows = this.db
      .prepare(
        `SELECT src, dst, edge_type, weight, chunk_id
         FROM graph_edges
         WHERE chunk_id IN (SELECT id FROM chunks WHERE namespace = ?)`
      )
      .all(namespace) as Array<Record<string, unknown>>;

    const activeNodeIds = new Set<string>();
    for (const r of edgeRows) {
      activeNodeIds.add(String(r.src));
      activeNodeIds.add(String(r.dst));
    }

    if (activeNodeIds.size === 0) {
      return { nodes: [], edges: [] };
    }

    const synRows = this.db
      .prepare("SELECT src, dst, edge_type, weight, chunk_id FROM graph_edges WHERE edge_type = 'synonym'")
      .all() as Array<Record<string, unknown>>;
    const scopedEdgeRows = [
      ...edgeRows,
      ...synRows.filter((r) => activeNodeIds.has(String(r.src)) && activeNodeIds.has(String(r.dst))),
    ];

    const placeholders = [...activeNodeIds].map(() => '?').join(', ');
    const nodeRows = this.db
      .prepare(`SELECT id, kind, label, embedding_blob FROM graph_nodes WHERE id IN (${placeholders})`)
      .all(...activeNodeIds) as Array<Record<string, unknown>>;

    const nodes: GraphNode[] = nodeRows.map((r) => {
      const emb = r.embedding_blob ? unpackFloat32(r.embedding_blob as Uint8Array) : undefined;
      return {
        id: String(r.id),
        kind: String(r.kind) as GraphNodeKind,
        label: String(r.label),
        ...(emb && emb.length > 0 ? { embedding: emb } : {}),
      };
    });

    const edges: GraphEdge[] = scopedEdgeRows.map((r) => ({
      src: String(r.src),
      dst: String(r.dst),
      edgeType: String(r.edge_type) as GraphEdgeType,
      weight: Number(r.weight),
      chunkId: r.chunk_id ? String(r.chunk_id) : null,
    }));

    return { nodes, edges };
  }

  queryFacts(options: FactQueryOptions = {}): BiTemporalFact[] {
    const clauses: string[] = [];
    const params: Array<string | number> = [];

    if (options.namespace) {
      clauses.push('namespace = ?');
      params.push(options.namespace);
    }

    if (options.subjects && options.subjects.length > 0) {
      const variants = [...new Set(options.subjects.flatMap((s) => normalizeSubjectVariants(s)))];
      const placeholders = variants.map(() => '?').join(', ');
      clauses.push(`subject IN (${placeholders})`);
      params.push(...variants);
    }

    if (options.predicates && options.predicates.length > 0) {
      const preds = options.predicates.map((p) => p.toLowerCase().trim());
      const placeholders = preds.map(() => '?').join(', ');
      clauses.push(`predicate IN (${placeholders})`);
      params.push(...preds);
    }

    if (options.asOf) {
      clauses.push('valid_at <= ? AND (invalid_at IS NULL OR invalid_at > ?)');
      params.push(options.asOf, options.asOf);
      if (options.activeOnly === true) {
        // When both asOf and activeOnly are explicitly passed, only filter invalid_at/valid_at
        // unless caller asked for un-expired facts; keep valid_at <= asOf < invalid_at semantics.
      }
    } else if (options.activeOnly) {
      clauses.push('expired_at IS NULL AND invalid_at IS NULL');
    }

    const where = clauses.length > 0 ? `WHERE ${clauses.join(' AND ')}` : '';
    const limit = Math.max(1, options.limit ?? 100);
    params.push(limit);

    const rows = this.db
      .prepare(
        `SELECT * FROM facts ${where} ORDER BY valid_at DESC, authority DESC LIMIT ?`
      )
      .all(...params) as Array<Record<string, unknown>>;

    return rows.map((r) => this.mapRowToFact(r));
  }

  getRelatedEntityChunkScores(seedEntities: string[]): Map<string, number> {
    const scores = new Map<string, number>();
    if (seedEntities.length === 0) return scores;

    const stmt = this.db.prepare(
      `SELECT chunk_id, weight FROM entity_edges WHERE entity_a = ? OR entity_b = ?`
    );

    for (const raw of seedEntities) {
      const norm = normalizeEntityKey(raw);
      const rows = stmt.all(norm, norm) as Array<{ chunk_id: string; weight: number }>;
      for (const row of rows) {
        scores.set(row.chunk_id, (scores.get(row.chunk_id) ?? 0) + row.weight);
      }
    }
    return scores;
  }

  listDocuments(namespace?: string): StoredDocument[] {
    const rows = (
      namespace
        ? this.db
            .prepare('SELECT * FROM documents WHERE namespace = ? ORDER BY ingested_at DESC')
            .all(namespace)
        : this.db.prepare('SELECT * FROM documents ORDER BY ingested_at DESC').all()
    ) as Array<Record<string, unknown>>;
    return rows.map((row) => this.mapRowToDocument(row));
  }

  logQuery(response: RagResponse): void {
    this.db
      .prepare(
        `INSERT INTO query_logs (query, verdict, confidence, groundedness, abstained, iterations_json, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        response.query,
        response.finalVerdict,
        response.confidence,
        response.groundedness.overallScore,
        response.abstained ? 1 : 0,
        JSON.stringify(response.iterations),
        new Date().toISOString()
      );
  }

  getRecentLogs(limit = 10): Array<{
    id: number;
    query: string;
    verdict: string;
    confidence: number;
    groundedness: number;
    abstained: boolean;
    createdAt: string;
  }> {
    const rows = this.db
      .prepare('SELECT * FROM query_logs ORDER BY id DESC LIMIT ?')
      .all(limit) as Array<Record<string, unknown>>;
    return rows.map((r) => ({
      id: Number(r.id),
      query: String(r.query),
      verdict: String(r.verdict),
      confidence: Number(r.confidence),
      groundedness: Number(r.groundedness),
      abstained: Number(r.abstained) === 1,
      createdAt: String(r.created_at),
    }));
  }

  getStats(namespace?: string): StoreStats {
    if (!namespace) {
      const docs = this.db.prepare('SELECT COUNT(*) AS c FROM documents').get() as { c: number };
      const chunks = this.db.prepare('SELECT COUNT(*) AS c FROM chunks').get() as { c: number };
      const edges = this.db.prepare('SELECT COUNT(*) AS c FROM graph_edges').get() as { c: number };
      const nodes = this.db.prepare('SELECT COUNT(*) AS c FROM graph_nodes').get() as { c: number };
      const facts = this.db.prepare('SELECT COUNT(*) AS c FROM facts').get() as { c: number };
      const logs = this.db.prepare('SELECT COUNT(*) AS c FROM query_logs').get() as { c: number };
      return {
        documents: docs.c,
        chunks: chunks.c,
        graphEdges: edges.c,
        loggedQueries: logs.c,
        graphNodes: nodes.c,
        facts: facts.c,
      };
    }

    const docs = this.db
      .prepare('SELECT COUNT(*) AS c FROM documents WHERE namespace = ?')
      .get(namespace) as { c: number };
    const chunks = this.db
      .prepare('SELECT COUNT(*) AS c FROM chunks WHERE namespace = ?')
      .get(namespace) as { c: number };
    const edges = this.db
      .prepare(
        'SELECT COUNT(*) AS c FROM graph_edges WHERE chunk_id IN (SELECT id FROM chunks WHERE namespace = ?)'
      )
      .get(namespace) as { c: number };
    const facts = this.db
      .prepare('SELECT COUNT(*) AS c FROM facts WHERE namespace = ?')
      .get(namespace) as { c: number };
    const logs = this.db.prepare('SELECT COUNT(*) AS c FROM query_logs').get() as { c: number };
    return {
      documents: docs.c,
      chunks: chunks.c,
      graphEdges: edges.c,
      loggedQueries: logs.c,
      facts: facts.c,
    };
  }

  clear(namespace?: string): void {
    if (!namespace) {
      this.db.exec(`
        DELETE FROM facts;
        DELETE FROM graph_edges;
        DELETE FROM graph_nodes;
        DELETE FROM chunks_fts;
        DELETE FROM entity_edges;
        DELETE FROM chunks;
        DELETE FROM documents;
        DELETE FROM query_logs;
      `);
      return;
    }

    const docRows = this.db
      .prepare('SELECT id FROM documents WHERE namespace = ?')
      .all(namespace) as Array<{ id: string }>;
    this.db.exec('BEGIN');
    try {
      for (const row of docRows) {
        this.deleteDocumentInternal(row.id);
      }
      this.db.exec('COMMIT');
    } catch (err) {
      this.db.exec('ROLLBACK');
      throw err;
    }
  }

  close(): void {
    this.db.close();
  }

  private decodeEmbedding(row: Record<string, unknown>): number[] {
    if (row.embedding_blob instanceof Uint8Array && row.embedding_blob.byteLength > 0) {
      return unpackFloat32(row.embedding_blob);
    }
    if (row.embedding_json) {
      return JSON.parse(String(row.embedding_json)) as number[];
    }
    return [];
  }

  private mapRowToDocument(row: Record<string, unknown>): StoredDocument {
    return {
      id: String(row.id),
      title: String(row.title),
      source: String(row.source),
      updatedAt: String(row.updated_at),
      authority: Number(row.authority),
      tags: JSON.parse(String(row.tags_json)) as string[],
      chunkCount: Number(row.chunk_count),
      ingestedAt: String(row.ingested_at),
      validFrom: row.valid_from ? String(row.valid_from) : null,
      validTo: row.valid_to ? String(row.valid_to) : null,
      namespace: row.namespace ? String(row.namespace) : 'default',
      contentHash: row.content_hash ? String(row.content_hash) : '',
    };
  }

  private mapRowToChunk(row: Record<string, unknown>): Chunk {
    const embedding = this.decodeEmbedding(row);
    return {
      id: String(row.id),
      docId: String(row.doc_id),
      docTitle: String(row.doc_title),
      source: String(row.source),
      updatedAt: String(row.updated_at),
      authority: Number(row.authority),
      index: Number(row.chunk_index),
      headingPath: JSON.parse(String(row.heading_path_json)) as string[],
      text: String(row.text),
      entities: JSON.parse(String(row.entities_json)) as string[],
      tokens: JSON.parse(String(row.tokens_json)) as string[],
      embedding,
      prevChunkId: row.prev_chunk_id ? String(row.prev_chunk_id) : null,
      nextChunkId: row.next_chunk_id ? String(row.next_chunk_id) : null,
      contextualPrefix: row.contextual_prefix ? String(row.contextual_prefix) : '',
      validFrom: row.valid_from ? String(row.valid_from) : null,
      validTo: row.valid_to ? String(row.valid_to) : null,
      embeddingModel: row.embedding_model ? String(row.embedding_model) : 'local',
      embeddingDim: Number(row.embedding_dim) || embedding.length,
      namespace: row.namespace ? String(row.namespace) : 'default',
    };
  }

  private mapRowToFact(row: Record<string, unknown>): BiTemporalFact {
    return {
      id: String(row.id),
      subject: String(row.subject),
      predicate: String(row.predicate),
      objectValue: String(row.object_value),
      numericValue: row.numeric_value !== null && row.numeric_value !== undefined ? Number(row.numeric_value) : null,
      unit: row.unit ? String(row.unit) : null,
      polarity: String(row.polarity) as FactPolarity,
      validAt: String(row.valid_at),
      invalidAt: row.invalid_at ? String(row.invalid_at) : null,
      createdAt: String(row.created_at),
      expiredAt: row.expired_at ? String(row.expired_at) : null,
      authority: Number(row.authority),
      docId: String(row.doc_id),
      chunkId: String(row.chunk_id),
      supersededBy: row.superseded_by ? String(row.superseded_by) : null,
      sourceSentence: row.source_sentence ? String(row.source_sentence) : undefined,
      namespace: row.namespace ? String(row.namespace) : 'default',
    };
  }
}
