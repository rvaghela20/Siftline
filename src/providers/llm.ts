import type {
  ContradictionNote,
  ProviderConfig,
  ProviderKind,
  RagProvider,
  SearchHit,
} from '../types.ts';
import { LOCAL_EMBED_DIM, LocalRagProvider } from './local.ts';

const FETCH_TIMEOUT_MS = 15_000;
const MAX_TRANSIENT_RETRIES = 3;
const BASE_RETRY_DELAY_MS = 300;
const GEMINI_BATCH_EMBED_LIMIT = 100;
const TRANSIENT_HTTP_STATUSES = new Set([429, 502, 503, 504]);

interface ChatOptions {
  system: string;
  user: string;
  temperature?: number;
}

/**
 * Zero-dependency remote provider supporting Gemini, OpenAI, and Ollama
 * over native fetch() with timeouts, exponential jittered retries, batch
 * embeddings, and strict session-level embedding dimension consistency.
 */
export class RemoteLlmProvider implements RagProvider {
  readonly kind: ProviderKind;
  readonly label: string;
  private readonly config: ProviderConfig;
  private readonly localFallback = new LocalRagProvider();
  private activeEmbeddingDim: number | null = null;
  private embeddingMode: 'remote' | 'local-fallback' | null = null;
  private fallbackLogged = false;

  constructor(config: ProviderConfig) {
    this.config = config;
    this.kind = config.kind;
    this.label = `${config.kind.toUpperCase()} (${config.model ?? 'default'})`;
  }

  getActiveEmbeddingDimension(): number | null {
    return this.activeEmbeddingDim;
  }

  async embed(text: string): Promise<number[]> {
    const [vec] = await this.embedBatch([text]);
    return vec;
  }

  async embedBatch(texts: string[]): Promise<number[][]> {
    if (texts.length === 0) return [];

    // Once a session falls back to local 512-dim embeddings, keep it consistent
    if (this.embeddingMode === 'local-fallback') {
      return this.localFallback.embedBatch(texts);
    }

    try {
      const remoteVectors = await this.fetchRemoteEmbeddings(texts);
      if (remoteVectors.length !== texts.length) {
        throw new Error(
          `${this.kind} embedding count mismatch: expected ${texts.length}, got ${remoteVectors.length}`
        );
      }

      const dim = validateEmbeddingDimensions(remoteVectors, this.kind);
      if (this.activeEmbeddingDim === null) {
        this.activeEmbeddingDim = dim;
        this.embeddingMode = 'remote';
      } else if (this.activeEmbeddingDim !== dim) {
        throw new Error(
          `Embedding dimension mismatch: session locked to ${this.activeEmbeddingDim}-dim, but ${this.kind} returned ${dim}-dim.`
        );
      }

      return remoteVectors;
    } catch (err) {
      const reason = err instanceof Error ? err.message : String(err);

      // Never mix remote embeddings with 512-dim local fallback in the same session
      if (this.embeddingMode === 'remote' && this.activeEmbeddingDim !== null) {
        throw new Error(
          `Remote embedding failed after session locked to ${this.activeEmbeddingDim}-dim (${this.kind}); refusing inconsistent ${LOCAL_EMBED_DIM}-dim fallback: ${reason}`
        );
      }

      if (!this.fallbackLogged) {
        this.fallbackLogged = true;
        console.warn(
          `[siftline] Remote embeddings unavailable for ${this.kind} (${reason}); locking session to ${LOCAL_EMBED_DIM}-dim local fallback.`
        );
      }
      this.embeddingMode = 'local-fallback';
      this.activeEmbeddingDim = LOCAL_EMBED_DIM;
      return this.localFallback.embedBatch(texts);
    }
  }

  async decomposeAndReformulate(
    query: string,
    missingConcepts: string[],
    priorQueries: string[]
  ): Promise<string[]> {
    try {
      const raw = await this.complete({
        system:
          'You are a search query reformulator for a self-corrective RAG system. Output ONLY a JSON array of 2-3 short, focused search queries.',
        user: `Original query: ${query}\nMissing concepts: ${missingConcepts.join(', ') || 'none'}\nAlready tried: ${priorQueries.join(' | ')}\nGenerate 2-3 new queries targeting the missing concepts.`,
        temperature: 0.2,
      });
      const match = raw.match(/\[[\s\S]*\]/);
      if (match) {
        const parsed = JSON.parse(match[0]) as unknown;
        if (Array.isArray(parsed)) {
          return parsed
            .filter((x): x is string => typeof x === 'string' && x.trim().length > 0)
            .slice(0, 3);
        }
      }
    } catch {
      // Fallback to deterministic query decomposition
    }
    return this.localFallback.decomposeAndReformulate(
      query,
      missingConcepts,
      priorQueries
    );
  }

  async synthesizeAnswer(params: {
    query: string;
    evidence: SearchHit[];
    contradictions: ContradictionNote[];
    strictGrounding: boolean;
    repairFeedback?: string[];
  }): Promise<string> {
    const { query, evidence, contradictions, strictGrounding, repairFeedback } =
      params;
    if (evidence.length === 0) {
      return 'Insufficient grounded evidence in the knowledge base to answer this query reliably.';
    }

    const formattedEvidence = evidence
      .map(
        (hit, i) =>
          `[${i + 1}] (${hit.chunk.docTitle} | updated: ${hit.chunk.updatedAt} | authority: ${hit.chunk.authority})\n${hit.chunk.text}`
      )
      .join('\n\n');

    const contradictionBlock =
      contradictions.length > 0
        ? `\nDetected contradictions/updates:\n${contradictions.map((c) => `- ${c.topic}: ${c.resolution}`).join('\n')}`
        : '';

    const repairBlock =
      repairFeedback && repairFeedback.length > 0
        ? `\nPrevious draft had unsupported claims that MUST be removed or fixed:\n${repairFeedback.map((r) => `- ${r}`).join('\n')}`
        : '';

    try {
      return await this.complete({
        system: [
          'You are Siftline, a strictly grounded self-corrective synthesis engine.',
          strictGrounding
            ? 'Every factual claim MUST be directly supported by the numbered evidence and cite [n] inline. Never invent facts.'
            : 'Synthesize a concise answer citing [n] inline for factual claims.',
          'If evidence conflicts across dates or sources, prefer higher-authority/newer evidence and explicitly note the conflict.',
        ].join(' '),
        user: `Question: ${query}\n\nEvidence:\n${formattedEvidence}${contradictionBlock}${repairBlock}`,
        temperature: 0.1,
      });
    } catch {
      return this.localFallback.synthesizeAnswer(params);
    }
  }

  private async fetchRemoteEmbeddings(texts: string[]): Promise<number[][]> {
    if (this.kind === 'openai' && this.config.apiKey) {
      const baseUrl = this.config.baseUrl ?? 'https://api.openai.com/v1';
      const res = await fetchWithRetry(`${baseUrl}/embeddings`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${this.config.apiKey}`,
        },
        body: JSON.stringify({
          model: this.config.embeddingModel ?? 'text-embedding-3-small',
          input: texts,
        }),
      });
      if (!res.ok) throw new Error(`OpenAI embed failed: ${res.status}`);
      const data = (await res.json()) as {
        data: Array<{ embedding: number[] }>;
      };
      if (!Array.isArray(data.data)) {
        throw new Error('OpenAI embed response missing data array');
      }
      return data.data.map((d) => d.embedding);
    }

    if (this.kind === 'gemini' && this.config.apiKey) {
      const baseUrl =
        this.config.baseUrl ?? 'https://generativelanguage.googleapis.com/v1beta';
      const rawModel = this.config.embeddingModel ?? 'text-embedding-004';
      const modelId = rawModel.replace(/^models\//, '');
      const modelPath = `models/${modelId}`;
      const results: number[][] = [];

      for (let i = 0; i < texts.length; i += GEMINI_BATCH_EMBED_LIMIT) {
        const batch = texts.slice(i, i + GEMINI_BATCH_EMBED_LIMIT);
        const res = await fetchWithRetry(
          `${baseUrl}/models/${modelId}:batchEmbedContents?key=${this.config.apiKey}`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              requests: batch.map((text) => ({
                model: modelPath,
                content: { parts: [{ text }] },
              })),
            }),
          }
        );
        if (!res.ok) throw new Error(`Gemini batchEmbedContents failed: ${res.status}`);
        const data = (await res.json()) as {
          embeddings?: Array<{ values?: number[] }>;
        };
        if (!Array.isArray(data.embeddings) || data.embeddings.length !== batch.length) {
          throw new Error('Gemini batchEmbedContents returned unexpected embeddings length');
        }
        for (const item of data.embeddings) {
          if (!Array.isArray(item.values)) {
            throw new Error('Gemini batchEmbedContents entry missing values');
          }
          results.push(item.values);
        }
      }

      return results;
    }

    if (this.kind === 'ollama') {
      const host = this.config.baseUrl ?? 'http://localhost:11434';
      const model = this.config.embeddingModel ?? 'nomic-embed-text';
      const res = await fetchWithRetry(`${host}/api/embed`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model, input: texts }),
      });
      if (!res.ok) throw new Error(`Ollama embed failed: ${res.status}`);
      const data = (await res.json()) as { embeddings?: number[][] };
      if (!Array.isArray(data.embeddings)) {
        throw new Error('Ollama embed response missing embeddings array');
      }
      return data.embeddings;
    }

    throw new Error(`Embedding provider not configured: ${this.kind}`);
  }

  private async complete(opts: ChatOptions): Promise<string> {
    if (this.kind === 'openai' && this.config.apiKey) {
      const baseUrl = this.config.baseUrl ?? 'https://api.openai.com/v1';
      const res = await fetchWithRetry(`${baseUrl}/chat/completions`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${this.config.apiKey}`,
        },
        body: JSON.stringify({
          model: this.config.model ?? 'gpt-4o-mini',
          temperature: opts.temperature ?? 0.1,
          messages: [
            { role: 'system', content: opts.system },
            { role: 'user', content: opts.user },
          ],
        }),
      });
      if (!res.ok) throw new Error(`OpenAI error: ${res.status}`);
      const data = (await res.json()) as {
        choices: Array<{ message: { content: string } }>;
      };
      return data.choices[0]?.message?.content?.trim() ?? '';
    }

    if (this.kind === 'gemini' && this.config.apiKey) {
      const baseUrl =
        this.config.baseUrl ?? 'https://generativelanguage.googleapis.com/v1beta';
      const model = (this.config.model ?? 'gemini-2.5-flash').replace(
        /^models\//,
        ''
      );
      const res = await fetchWithRetry(
        `${baseUrl}/models/${model}:generateContent?key=${this.config.apiKey}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            systemInstruction: { parts: [{ text: opts.system }] },
            contents: [{ role: 'user', parts: [{ text: opts.user }] }],
            generationConfig: { temperature: opts.temperature ?? 0.1 },
          }),
        }
      );
      if (!res.ok) throw new Error(`Gemini error: ${res.status}`);
      const data = (await res.json()) as {
        candidates: Array<{ content: { parts: Array<{ text: string }> } }>;
      };
      return data.candidates[0]?.content?.parts?.[0]?.text?.trim() ?? '';
    }

    if (this.kind === 'ollama') {
      const host = this.config.baseUrl ?? 'http://localhost:11434';
      const res = await fetchWithRetry(`${host}/api/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: this.config.model ?? 'llama3.2',
          stream: false,
          options: { temperature: opts.temperature ?? 0.1 },
          messages: [
            { role: 'system', content: opts.system },
            { role: 'user', content: opts.user },
          ],
        }),
      });
      if (!res.ok) throw new Error(`Ollama error: ${res.status}`);
      const data = (await res.json()) as { message: { content: string } };
      return data.message?.content?.trim() ?? '';
    }

    throw new Error(`Unsupported or unconfigured provider: ${this.kind}`);
  }
}

export function createProvider(explicit?: Partial<ProviderConfig>): RagProvider {
  const envKind = (
    explicit?.kind ??
    process.env.SIFTLINE_PROVIDER ??
    ''
  ).toLowerCase();

  if (envKind === 'local') {
    return new LocalRagProvider();
  }

  if (envKind === 'gemini' || (!envKind && process.env.GEMINI_API_KEY)) {
    const apiKey = explicit?.apiKey ?? process.env.GEMINI_API_KEY;
    if (apiKey) {
      return new RemoteLlmProvider({
        kind: 'gemini',
        apiKey,
        model: explicit?.model ?? process.env.SIFTLINE_MODEL ?? 'gemini-2.5-flash',
        embeddingModel: explicit?.embeddingModel ?? 'text-embedding-004',
        baseUrl: explicit?.baseUrl ?? process.env.GEMINI_BASE_URL,
      });
    }
  }

  if (envKind === 'openai' || (!envKind && process.env.OPENAI_API_KEY)) {
    const apiKey = explicit?.apiKey ?? process.env.OPENAI_API_KEY;
    if (apiKey) {
      return new RemoteLlmProvider({
        kind: 'openai',
        apiKey,
        model: explicit?.model ?? process.env.SIFTLINE_MODEL ?? 'gpt-4o-mini',
        embeddingModel: explicit?.embeddingModel ?? 'text-embedding-3-small',
        baseUrl: explicit?.baseUrl ?? process.env.OPENAI_BASE_URL,
      });
    }
  }

  if (envKind === 'ollama') {
    return new RemoteLlmProvider({
      kind: 'ollama',
      model: explicit?.model ?? process.env.OLLAMA_MODEL ?? 'llama3.2',
      embeddingModel: explicit?.embeddingModel ?? 'nomic-embed-text',
      baseUrl: explicit?.baseUrl ?? process.env.OLLAMA_HOST ?? 'http://localhost:11434',
    });
  }

  return new LocalRagProvider();
}

async function fetchWithRetry(
  url: string,
  init: RequestInit
): Promise<Response> {
  let lastError: unknown;

  for (let attempt = 0; attempt <= MAX_TRANSIENT_RETRIES; attempt++) {
    try {
      const res = await fetch(url, {
        ...init,
        signal: AbortSignal.timeout(FETCH_TIMEOUT_MS),
      });

      if (!TRANSIENT_HTTP_STATUSES.has(res.status) || attempt === MAX_TRANSIENT_RETRIES) {
        return res;
      }

      const retryAfterMs = parseRetryAfterMs(res.headers.get('retry-after'));
      const backoffMs = computeJitteredBackoffMs(attempt, retryAfterMs);
      await sleep(backoffMs);
    } catch (err) {
      lastError = err;
      if (attempt === MAX_TRANSIENT_RETRIES) {
        throw err;
      }
      await sleep(computeJitteredBackoffMs(attempt));
    }
  }

  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}

function parseRetryAfterMs(headerVal: string | null): number | null {
  if (!headerVal) return null;
  const seconds = Number(headerVal);
  if (Number.isFinite(seconds) && seconds >= 0) {
    return Math.min(10_000, Math.round(seconds * 1000));
  }
  return null;
}

function computeJitteredBackoffMs(
  attempt: number,
  retryAfterMs: number | null = null
): number {
  const expMs = BASE_RETRY_DELAY_MS * 2 ** attempt;
  const jitter = expMs * (0.5 + Math.random() * 0.5);
  return Math.max(Math.round(jitter), retryAfterMs ?? 0);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function validateEmbeddingDimensions(
  vectors: number[][],
  kind: ProviderKind
): number {
  const firstDim = vectors[0]?.length ?? 0;
  if (firstDim <= 0) {
    throw new Error(`${kind} returned empty embedding vector`);
  }
  for (let i = 1; i < vectors.length; i++) {
    if (vectors[i].length !== firstDim) {
      throw new Error(
        `${kind} returned inconsistent embedding dimensions within batch (${firstDim} vs ${vectors[i].length})`
      );
    }
  }
  return firstDim;
}
