import { randomUUID } from 'node:crypto';
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';
import { resolve } from 'node:path';
import type { DocumentInput, ProviderKind, RagQueryOptions } from '../types.ts';
import { SiftlineEngine } from '../engine/ragEngine.ts';
import { runBenchmark } from '../eval/runner.ts';
import { createProvider } from '../providers/llm.ts';

export interface SiftlineServerOptions {
  dbPath?: string;
  provider?: ProviderKind;
  host?: string;
  port?: number;
  apiKey?: string;
  maxBodyBytes?: number;
}

export interface SiftlineHttpServer {
  server: Server;
  engine: SiftlineEngine;
  listen(): Promise<{ host: string; port: number }>;
  close(): Promise<void>;
}

const MAX_DEFAULT_BODY_BYTES = 2 * 1024 * 1024; // 2 MB

function sendJson(
  res: ServerResponse,
  statusCode: number,
  body: unknown,
  requestId: string
): void {
  const payload = JSON.stringify(body);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(payload),
    'X-Request-Id': requestId,
    'Access-Control-Allow-Origin': '*',
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
    'Access-Control-Allow-Methods': 'GET, POST, DELETE, OPTIONS',
  });
  res.end(payload);
}

async function readJsonBody<T>(req: IncomingMessage, maxBytes: number): Promise<T> {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of req) {
    const buf = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    total += buf.length;
    if (total > maxBytes) {
      const err = new Error(`Payload exceeds maximum of ${maxBytes} bytes`);
      (err as Error & { statusCode?: number }).statusCode = 413;
      throw err;
    }
    chunks.push(buf);
  }
  const raw = Buffer.concat(chunks).toString('utf8').trim();
  if (!raw) return {} as T;
  try {
    return JSON.parse(raw) as T;
  } catch {
    const err = new Error('Invalid JSON request body');
    (err as Error & { statusCode?: number }).statusCode = 400;
    throw err;
  }
}

export function createSiftlineServer(options: SiftlineServerOptions = {}): SiftlineHttpServer {
  const dbPath = options.dbPath ?? process.env.SIFTLINE_DB_PATH ?? '.siftline/server.db';
  const host = options.host ?? process.env.SIFTLINE_HOST ?? '127.0.0.1';
  const port = options.port ?? Number(process.env.SIFTLINE_PORT ?? 8787);
  const apiKey = options.apiKey ?? process.env.SIFTLINE_API_KEY;
  const maxBodyBytes = options.maxBodyBytes ?? MAX_DEFAULT_BODY_BYTES;

  const provider = createProvider(options.provider ? { kind: options.provider } : undefined);
  const engine = new SiftlineEngine(dbPath, provider);

  const server = createServer(async (req, res) => {
    const requestId = (req.headers['x-request-id'] as string | undefined) || randomUUID();
    const method = req.method ?? 'GET';
    const url = new URL(req.url ?? '/', `http://${req.headers.host ?? 'localhost'}`);
    const pathname = url.pathname;

    if (method === 'OPTIONS') {
      sendJson(res, 204, {}, requestId);
      return;
    }

    if (apiKey && pathname !== '/health') {
      const auth = req.headers.authorization;
      if (auth !== `Bearer ${apiKey}`) {
        sendJson(res, 401, { error: 'Unauthorized: invalid or missing Bearer token', requestId }, requestId);
        return;
      }
    }

    try {
      if (method === 'GET' && pathname === '/health') {
        sendJson(
          res,
          200,
          {
            status: 'ok',
            provider: engine.provider.kind,
            providerLabel: engine.provider.label,
            stats: engine.store.getStats(),
            requestId,
          },
          requestId
        );
        return;
      }

      if (method === 'GET' && pathname === '/stats') {
        const namespace = url.searchParams.get('namespace') ?? undefined;
        sendJson(
          res,
          200,
          {
            namespace: namespace ?? 'all',
            stats: engine.store.getStats(namespace),
            requestId,
          },
          requestId
        );
        return;
      }

      if (method === 'GET' && pathname === '/docs') {
        const namespace = url.searchParams.get('namespace') ?? undefined;
        const documents = engine.store.listDocuments(namespace);
        sendJson(
          res,
          200,
          {
            namespace: namespace ?? 'all',
            count: documents.length,
            documents,
            requestId,
          },
          requestId
        );
        return;
      }

      if (method === 'DELETE' && pathname.startsWith('/docs/')) {
        const docId = decodeURIComponent(pathname.slice('/docs/'.length)).trim();
        if (!docId) {
          sendJson(res, 400, { error: 'Missing document id', requestId }, requestId);
          return;
        }
        const deleted = engine.store.deleteDocument(docId);
        sendJson(
          res,
          deleted ? 200 : 404,
          { deleted, docId, requestId },
          requestId
        );
        return;
      }

      if (method === 'POST' && pathname === '/ingest') {
        const body = await readJsonBody<{
          directory?: string;
          namespace?: string;
          forceReindex?: boolean;
          document?: DocumentInput;
          documents?: DocumentInput[];
          title?: string;
          content?: string;
          source?: string;
          updatedAt?: string;
          authority?: number;
          tags?: string[];
          validFrom?: string;
          validTo?: string;
        }>(req, maxBodyBytes);

        if (body.directory) {
          const docs = await engine.ingestDirectory(resolve(body.directory), {
            namespace: body.namespace,
            forceReindex: body.forceReindex,
          });
          sendJson(res, 200, { count: docs.length, documents: docs, requestId }, requestId);
          return;
        }

        const items: DocumentInput[] = body.documents
          ? body.documents
          : body.document
            ? [body.document]
            : body.content && body.source
              ? [
                  {
                    title: body.title ?? body.source,
                    content: body.content,
                    source: body.source,
                    updatedAt: body.updatedAt,
                    authority: body.authority,
                    tags: body.tags,
                    validFrom: body.validFrom,
                    validTo: body.validTo,
                    namespace: body.namespace,
                    forceReindex: body.forceReindex,
                  },
                ]
              : [];

        if (items.length === 0) {
          sendJson(
            res,
            400,
            { error: 'Provide { content, source }, { document }, { documents }, or { directory }', requestId },
            requestId
          );
          return;
        }

        const results = [];
        for (const item of items) {
          results.push(
            await engine.ingestDocument({
              ...item,
              namespace: item.namespace ?? body.namespace,
              forceReindex: item.forceReindex ?? body.forceReindex,
            })
          );
        }

        sendJson(res, 200, { count: results.length, documents: results, requestId }, requestId);
        return;
      }

      if (method === 'POST' && pathname === '/query') {
        const body = await readJsonBody<{ query?: string } & RagQueryOptions>(
          req,
          maxBodyBytes
        );
        const query = body.query?.trim();
        if (!query) {
          sendJson(res, 400, { error: 'Missing required "query" string', requestId }, requestId);
          return;
        }

        const response = await engine.query(query, {
          topK: body.topK,
          maxCorrections: body.maxCorrections,
          minConfidence: body.minConfidence,
          enableGraphExpansion: body.enableGraphExpansion,
          strictGrounding: body.strictGrounding,
          asOf: body.asOf,
          usePPR: body.usePPR,
          useMaxSim: body.useMaxSim,
          namespace: body.namespace,
        });

        sendJson(res, 200, { ...response, requestId }, requestId);
        return;
      }

      if (method === 'POST' && pathname === '/eval') {
        const report = await runBenchmark({
          provider: engine.provider,
          silent: true,
        });
        sendJson(res, 200, { ...report.summary, requestId }, requestId);
        return;
      }

      sendJson(res, 404, { error: `Route not found: ${method} ${pathname}`, requestId }, requestId);
    } catch (err) {
      const typed = err as Error & { statusCode?: number };
      const status = typed.statusCode ?? 500;
      sendJson(res, status, { error: typed.message || 'Internal server error', requestId }, requestId);
    }
  });

  return {
    server,
    engine,
    listen() {
      return new Promise((resolveListen, rejectListen) => {
        server.once('error', rejectListen);
        server.listen(port, host, () => {
          server.off('error', rejectListen);
          const addr = server.address();
          const boundPort = typeof addr === 'object' && addr ? addr.port : port;
          resolveListen({ host, port: boundPort });
        });
      });
    },
    close() {
      return new Promise((resolveClose) => {
        server.close(() => {
          engine.close();
          resolveClose();
        });
      });
    },
  };
}

const isDirectEntry =
  process.argv[1] &&
  resolve(process.argv[1]).toLowerCase() === resolve(import.meta.filename).toLowerCase();

if (isDirectEntry) {
  const srv = createSiftlineServer();
  const { host, port } = await srv.listen();
  console.log(`Siftline HTTP server listening on http://${host}:${port}`);
}
