import { basename } from 'node:path';
import type { Chunk, DocumentInput } from '../types.ts';
import { extractEntities, tokenize } from '../utils/text.ts';

export interface ChunkerOptions {
  maxChars?: number;
  overlapChars?: number;
}

interface SectionBlock {
  headingPath: string[];
  body: string;
}

interface AtomicBlock {
  kind: 'code' | 'table' | 'list' | 'prose';
  text: string;
}

const FNV64_OFFSET = 0xcbf29ce484222325n;
const FNV64_PRIME = 0x100000001b3n;
const FNV64_MASK = 0xffffffffffffffffn;

/**
 * 64-bit FNV-1a hash returned as 16-char lowercase hex string.
 */
export function fnv1a64Hex(input: string): string {
  let hash = FNV64_OFFSET;
  for (let i = 0; i < input.length; i++) {
    hash ^= BigInt(input.charCodeAt(i));
    hash = (hash * FNV64_PRIME) & FNV64_MASK;
  }
  return hash.toString(16).padStart(16, '0');
}

/**
 * Parses optional lightweight YAML-like frontmatter at the top of Markdown/text docs.
 */
export function parseFrontmatter(raw: string): {
  meta: Record<string, string>;
  body: string;
} {
  const match = raw.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n([\s\S]*)$/);
  if (!match) return { meta: {}, body: raw };

  const meta: Record<string, string> = {};
  for (const line of match[1].split(/\r?\n/)) {
    const kv = line.match(/^([A-Za-z0-9_-]+)\s*:\s*(.+)$/);
    if (kv) {
      meta[kv[1].trim().toLowerCase()] = kv[2].trim().replace(/^["']|["']$/g, '');
    }
  }
  return { meta, body: match[2] };
}

export function normalizeNamespace(namespace?: string): string {
  const clean = (namespace ?? 'default')
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, '-');
  return clean || 'default';
}

export function buildDocId(source: string, namespace = 'default'): string {
  const normalized = source.replace(/\\/g, '/').trim();
  const ns = normalizeNamespace(namespace);
  const key = ns === 'default' ? normalized : `${ns}::${normalized}`;
  return `doc_${fnv1a64Hex(key)}`;
}

/**
 * Builds a situated contextual header per chunk for contextualized embeddings and FTS5 indexing.
 */
export function buildContextualPrefix(params: {
  docTitle: string;
  source: string;
  updatedAt: string;
  authority: number;
  headingPath: string[];
  prevHeadingPath: string[] | null;
  nextHeadingPath: string[] | null;
}): string {
  const section = params.headingPath.join(' > ');
  const prevTopic = params.prevHeadingPath ? params.prevHeadingPath[params.prevHeadingPath.length - 1] : 'start';
  const nextTopic = params.nextHeadingPath ? params.nextHeadingPath[params.nextHeadingPath.length - 1] : 'end';
  return `[Doc: ${params.docTitle} | Source: ${params.source} | Date: ${params.updatedAt} | Auth: ${params.authority.toFixed(2)} | Section: ${section} | Siblings: ${prevTopic} / ${nextTopic}]`;
}

/**
 * Splits a document into structure-aware chunks that preserve heading breadcrumbs,
 * code fences, markdown tables, lists, situated contextual prefixes, validity windows,
 * sibling prev/next links, extracted entities, and normalized tokens.
 */
export function chunkDocument(
  input: DocumentInput,
  options: ChunkerOptions = {}
): { docId: string; chunks: Omit<Chunk, 'embedding'>[] } {
  const maxChars = options.maxChars ?? 520;
  const overlapChars = options.overlapChars ?? 90;

  const { meta, body } = parseFrontmatter(input.content);
  const namespace = normalizeNamespace(input.namespace);
  const docId = input.id ?? buildDocId(input.source, namespace);
  const docTitle = meta.title || input.title || basename(input.source);
  const updatedAt =
    meta.updatedat ||
    meta.updated_at ||
    meta.date ||
    input.updatedAt ||
    new Date().toISOString().slice(0, 10);
  const validFrom = meta.validfrom || meta.valid_from || input.validFrom || null;
  const validTo = meta.validto || meta.valid_to || input.validTo || null;
  const parsedAuth = meta.authority ? Number(meta.authority) : undefined;
  const authority =
    parsedAuth !== undefined && !Number.isNaN(parsedAuth)
      ? Math.max(0, Math.min(1, parsedAuth))
      : (input.authority ?? 0.7);

  const sections = splitIntoSections(body, docTitle);
  const rawChunks: Array<{ headingPath: string[]; text: string }> = [];

  for (const section of sections) {
    const pieces = splitSectionText(section.body, maxChars, overlapChars);
    for (const piece of pieces) {
      if (piece.trim().length >= 20) {
        rawChunks.push({
          headingPath: section.headingPath,
          text: piece.trim(),
        });
      }
    }
  }

  // Fallback if document was very short
  if (rawChunks.length === 0 && body.trim().length > 0) {
    rawChunks.push({
      headingPath: [docTitle],
      text: body.trim(),
    });
  }

  const tagText = (meta.tags ?? input.tags?.join(' ') ?? '').trim();

  const chunks: Omit<Chunk, 'embedding'>[] = rawChunks.map((rc, index) => {
    const id = `${docId}#c${index}`;
    const headingPrefix = rc.headingPath.join(' > ');
    const contextualPrefix =
      input.contextualPrefix ??
      buildContextualPrefix({
        docTitle,
        source: input.source,
        updatedAt,
        authority,
        headingPath: rc.headingPath,
        prevHeadingPath: index > 0 ? rawChunks[index - 1].headingPath : null,
        nextHeadingPath: index < rawChunks.length - 1 ? rawChunks[index + 1].headingPath : null,
      });

    const entityInput = `${headingPrefix}\n${rc.text}`;
    const tokenInput = [docTitle, headingPrefix, tagText, rc.text].filter(Boolean).join('\n');

    return {
      id,
      docId,
      docTitle,
      source: input.source,
      updatedAt,
      authority,
      index,
      headingPath: rc.headingPath,
      text: rc.text,
      contextualPrefix,
      validFrom,
      validTo,
      embeddingModel: input.embeddingModel,
      namespace,
      entities: extractEntities(entityInput),
      tokens: tokenize(tokenInput),
      prevChunkId: index > 0 ? `${docId}#c${index - 1}` : null,
      nextChunkId: index < rawChunks.length - 1 ? `${docId}#c${index + 1}` : null,
    };
  });

  return { docId, chunks };
}

function splitIntoSections(markdown: string, docTitle: string): SectionBlock[] {
  const lines = markdown.replace(/\r\n/g, '\n').split('\n');
  const stack: Array<{ level: number; text: string }> = [];
  const sections: SectionBlock[] = [];
  let buffer: string[] = [];
  let activeFence: string | null = null;

  const flush = () => {
    const body = buffer.join('\n').trim();
    if (body) {
      const path = stack.length > 0 ? stack.map((s) => s.text) : [docTitle];
      sections.push({ headingPath: path, body });
    }
    buffer = [];
  };

  for (const line of lines) {
    const fenceMatch = line.trim().match(/^(`{3,}|~{3,})/);
    if (fenceMatch) {
      const markerChar = fenceMatch[1][0];
      if (!activeFence) {
        activeFence = markerChar;
      } else if (activeFence === markerChar) {
        activeFence = null;
      }
      buffer.push(line);
      continue;
    }

    const headingMatch = !activeFence ? line.match(/^(#{1,4})\s+(.+?)\s*$/) : null;
    if (headingMatch) {
      flush();
      const level = headingMatch[1].length;
      const text = headingMatch[2].replace(/#+\s*$/, '').trim();
      while (stack.length > 0 && stack[stack.length - 1].level >= level) {
        stack.pop();
      }
      stack.push({ level, text });
    } else {
      buffer.push(line);
    }
  }
  flush();
  return sections;
}

function parseAtomicBlocks(text: string): AtomicBlock[] {
  const lines = text.split('\n');
  const blocks: AtomicBlock[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }

    // 1. Fenced code block
    const fenceMatch = line.trim().match(/^(`{3,}|~{3,})/);
    if (fenceMatch) {
      const marker = fenceMatch[1][0];
      const collected = [line];
      i++;
      while (i < lines.length) {
        collected.push(lines[i]);
        if (lines[i].trim().startsWith(marker.repeat(3))) {
          i++;
          break;
        }
        i++;
      }
      blocks.push({ kind: 'code', text: collected.join('\n') });
      continue;
    }

    // 2. Markdown table block
    if (line.trim().startsWith('|') && i + 1 < lines.length && lines[i + 1].trim().startsWith('|')) {
      const collected = [line];
      i++;
      while (i < lines.length && lines[i].trim().startsWith('|')) {
        collected.push(lines[i]);
        i++;
      }
      blocks.push({ kind: 'table', text: collected.join('\n') });
      continue;
    }

    // 3. List block (bulleted or numbered, with indented continuations)
    if (/^\s*(?:[-*+]|\d+\.)\s+/.test(line)) {
      const collected = [line];
      i++;
      while (i < lines.length) {
        const next = lines[i];
        if (!next.trim()) break;
        if (/^\s*(?:[-*+]|\d+\.)\s+/.test(next) || /^\s{2,}\S/.test(next)) {
          collected.push(next);
          i++;
        } else {
          break;
        }
      }
      blocks.push({ kind: 'list', text: collected.join('\n') });
      continue;
    }

    // 4. Prose paragraph
    const collected: string[] = [];
    while (i < lines.length) {
      const cur = lines[i];
      if (!cur.trim()) break;
      if (/^\s*(`{3,}|~{3,})/.test(cur)) break;
      if (cur.trim().startsWith('|') && i + 1 < lines.length && lines[i + 1].trim().startsWith('|')) break;
      if (/^\s*(?:[-*+]|\d+\.)\s+/.test(cur)) break;
      collected.push(cur);
      i++;
    }
    if (collected.length > 0) {
      blocks.push({ kind: 'prose', text: collected.join('\n') });
    }
  }

  return blocks;
}

function splitOversizedBlock(block: AtomicBlock, maxChars: number): string[] {
  if (block.text.length <= maxChars) return [block.text];

  if (block.kind === 'code') {
    const lines = block.text.split('\n');
    const openFence = lines[0];
    const lastLine = lines[lines.length - 1];
    const hasClosingFence = /^\s*(`{3,}|~{3,})\s*$/.test(lastLine);
    const closeFence = hasClosingFence ? lastLine : openFence.replace(/[^`~].*$/, '');
    const innerLines = hasClosingFence ? lines.slice(1, -1) : lines.slice(1);

    const parts: string[] = [];
    let buf: string[] = [];
    let bufLen = openFence.length + closeFence.length + 2;

    for (const l of innerLines) {
      if (buf.length > 0 && bufLen + l.length + 1 > maxChars) {
        parts.push([openFence, ...buf, closeFence].join('\n'));
        buf = [];
        bufLen = openFence.length + closeFence.length + 2;
      }
      buf.push(l);
      bufLen += l.length + 1;
    }
    if (buf.length > 0) {
      parts.push([openFence, ...buf, closeFence].join('\n'));
    }
    return parts.length > 0 ? parts : [block.text];
  }

  if (block.kind === 'table') {
    const rows = block.text.split('\n');
    if (rows.length <= 3) return [block.text];
    const header = rows.slice(0, 2);
    const headerLen = header.join('\n').length + 1;
    const parts: string[] = [];
    let buf: string[] = [...header];
    let bufLen = headerLen;

    for (const row of rows.slice(2)) {
      if (buf.length > 2 && bufLen + row.length + 1 > maxChars) {
        parts.push(buf.join('\n'));
        buf = [...header];
        bufLen = headerLen;
      }
      buf.push(row);
      bufLen += row.length + 1;
    }
    if (buf.length > 2) {
      parts.push(buf.join('\n'));
    }
    return parts.length > 0 ? parts : [block.text];
  }

  if (block.kind === 'list') {
    const lines = block.text.split('\n');
    const items: string[] = [];
    for (const l of lines) {
      if (/^\s*(?:[-*+]|\d+\.)\s+/.test(l) || items.length === 0) {
        items.push(l);
      } else {
        items[items.length - 1] += `\n${l}`;
      }
    }
    const parts: string[] = [];
    let buf = '';
    for (const item of items) {
      if (buf && (buf + '\n' + item).length > maxChars) {
        parts.push(buf);
        buf = item;
      } else {
        buf = buf ? `${buf}\n${item}` : item;
      }
    }
    if (buf) parts.push(buf);
    return parts;
  }

  // Prose: split on sentence boundaries, then word boundaries if a single sentence > maxChars
  const sentences = block.text.split(/(?<=[.!?])\s+/);
  const parts: string[] = [];
  let buf = '';
  for (const sent of sentences) {
    if (sent.length > maxChars) {
      if (buf) {
        parts.push(buf);
        buf = '';
      }
      const words = sent.split(/\s+/);
      for (const w of words) {
        if (buf && (buf + ' ' + w).length > maxChars) {
          parts.push(buf);
          buf = w;
        } else {
          buf = buf ? `${buf} ${w}` : w;
        }
      }
      continue;
    }
    if (buf && (buf + ' ' + sent).length > maxChars) {
      parts.push(buf);
      buf = sent;
    } else {
      buf = buf ? `${buf} ${sent}` : sent;
    }
  }
  if (buf) parts.push(buf);
  return parts;
}

function splitSectionText(text: string, maxChars: number, overlapChars: number): string[] {
  if (text.length <= maxChars) return [text];

  const blocks = parseAtomicBlocks(text);
  const chunks: string[] = [];
  let current = '';
  let lastBlockKind: AtomicBlock['kind'] = 'prose';

  const pushWithOverlap = (chunk: string, carryOverlap: boolean): string => {
    chunks.push(chunk.trim());
    if (!carryOverlap || overlapChars <= 0) return '';
    const tail = chunk.slice(Math.max(0, chunk.length - overlapChars));
    const boundary = tail.indexOf(' ');
    const snippet = boundary > 0 ? tail.slice(boundary + 1) : tail;
    return snippet.includes('```') ? '' : snippet;
  };

  for (const block of blocks) {
    if (block.text.length > maxChars) {
      if (current.trim()) {
        current = pushWithOverlap(current, lastBlockKind === 'prose' && block.kind === 'prose');
      }
      const subPieces = splitOversizedBlock(block, maxChars);
      for (let idx = 0; idx < subPieces.length; idx++) {
        const piece = subPieces[idx];
        const canMerge =
          current.trim().length > 0 &&
          block.kind === 'prose' &&
          (current + '\n\n' + piece).trim().length <= maxChars;
        if (canMerge) {
          current = `${current}\n\n${piece}`;
        } else {
          if (current.trim()) {
            current = pushWithOverlap(current, block.kind === 'prose');
          }
          current = piece;
        }
        lastBlockKind = block.kind;
      }
      continue;
    }

    if ((current + '\n\n' + block.text).trim().length > maxChars && current.trim().length > 0) {
      const carry = lastBlockKind === 'prose' && block.kind === 'prose';
      current = pushWithOverlap(current, carry);
    }

    current = current ? `${current}\n\n${block.text}` : block.text;
    lastBlockKind = block.kind;
  }

  if (current.trim()) {
    chunks.push(current.trim());
  }
  return chunks;
}
