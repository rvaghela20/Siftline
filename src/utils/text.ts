const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'being', 'by', 'can',
  'could', 'did', 'do', 'does', 'doing', 'done', 'for', 'from', 'had', 'has',
  'have', 'having', 'he', 'her', 'here', 'hers', 'him', 'his', 'how', 'i',
  'if', 'in', 'into', 'is', 'it', 'its', 'itself', 'just', 'may', 'me',
  'might', 'more', 'most', 'must', 'my', 'no', 'nor', 'not', 'now', 'of',
  'on', 'only', 'or', 'other', 'our', 'ours', 'out', 'over', 'own', 'same',
  'she', 'should', 'so', 'some', 'such', 'than', 'that', 'the', 'their',
  'theirs', 'them', 'then', 'there', 'these', 'they', 'this', 'those',
  'through', 'to', 'too', 'under', 'until', 'up', 'very', 'was', 'we',
  'were', 'what', 'when', 'where', 'which', 'while', 'who', 'whom', 'why',
  'will', 'with', 'would', 'you', 'your', 'yours',
]);

const NEGATION_PATTERN =
  /\b(?:not|never|no\s+longer|no\s+(?:support|auth|token|retry|retries|longer|more|effect|cache|fallback)|none|neither|nor|without|deprecat(?:e|ed|es|ing)|disabl(?:e|ed|es|ing)|remov(?:e|ed|es|ing)|unsupported|replaced|forbidden|prohibit(?:ed|s|ing)?|disallow(?:ed|s|ing)?|cannot|(?:can|wo|is|are|does|do|did|was|were|should|could|would)n't)\b/i;

const NUMBER_UNIT_PATTERN =
  /\b(v\d+(?:\.\d+)+|\d{4}-\d{2}-\d{2}|\d+(?:\.\d+)?(?:\s*(?:ms|s|sec|secs|second|seconds|min|mins|minute|minutes|hr|hrs|hour|hours|day|days|kb|mb|gb|tb|pb|hz|khz|mhz|ghz|kw|mw|gw|req\/s|%|x)(?![A-Za-z0-9_]))?)(?![A-Za-z0-9_])/gi;

/**
 * Light deterministic stemmer to normalize common English inflections
 * without external NLP dependencies. Preserves numeric/unit literals.
 */
export function lightStem(word: string): string {
  if (/^\d/.test(word) || /^v\d+(?:\.\d+)+$/i.test(word)) return word;
  if (word.length <= 3) return word;
  if (word.endsWith('ies') && word.length > 4) return `${word.slice(0, -3)}y`;
  if (word.endsWith('ied') && word.length > 4) return `${word.slice(0, -3)}y`;
  if (word.endsWith('ing') && word.length > 5) {
    const base = word.slice(0, -3);
    if (base.length >= 3 && base[base.length - 1] === base[base.length - 2]) {
      return base.slice(0, -1);
    }
    return base;
  }
  if (word.endsWith('ed') && word.length > 4) {
    const base = word.slice(0, -2);
    if (base.length >= 3 && base[base.length - 1] === base[base.length - 2]) {
      return base.slice(0, -1);
    }
    return base;
  }
  if (word.endsWith('es') && word.length > 4 && !word.endsWith('ses')) {
    return word.slice(0, -2);
  }
  if (word.endsWith('s') && word.length > 3 && !word.endsWith('ss')) {
    return word.slice(0, -1);
  }
  return word;
}

/**
 * Splits a camelCase or PascalCase identifier into component sub-words.
 */
export function splitCamelCase(identifier: string): string[] {
  const spaced = identifier
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/([A-Z]+)([A-Z][a-z])/g, '$1 $2');
  return spaced.split(/\s+/).filter(Boolean);
}

/**
 * Tokenizes text into normalized, stemmed content tokens while preserving
 * numeric/unit literals, semantic versions, and splitting camelCase/PascalCase
 * and snake_case/kebab-case identifiers into sub-tokens alongside the compound form.
 */
export function tokenize(text: string): string[] {
  const matches = text.match(/[A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*/g) ?? [];
  const tokens: string[] = [];

  for (const raw of matches) {
    const cleanRaw = raw.replace(/^[._-]+|[._-]+$/g, '');
    if (!cleanRaw) continue;
    const cleanLower = cleanRaw.toLowerCase();
    if (STOPWORDS.has(cleanLower)) continue;

    // Preserve versions and plain numbers directly
    if (/^v?\d+(?:\.\d+)*$/i.test(cleanLower)) {
      tokens.push(cleanLower);
      continue;
    }

    const wholeStem = lightStem(cleanLower);
    tokens.push(wholeStem);

    // Split on separators (- _ .) when not a pure version literal
    const segments = cleanRaw.split(/[-_.]+/).filter(Boolean);
    for (const seg of segments) {
      const segLower = seg.toLowerCase();
      if (segments.length > 1 && segLower.length > 1 && !STOPWORDS.has(segLower)) {
        const segStem = lightStem(segLower);
        if (segStem !== wholeStem) {
          tokens.push(segStem);
        }
      }

      const camelParts = splitCamelCase(seg);
      if (camelParts.length > 1) {
        for (const cp of camelParts) {
          const cpLower = cp.toLowerCase();
          if (cpLower.length > 1 && !STOPWORDS.has(cpLower)) {
            const cpStem = lightStem(cpLower);
            if (cpStem !== wholeStem) {
              tokens.push(cpStem);
            }
          }
        }
      }
    }
  }

  return tokens;
}

/**
 * Extracts salient entities (capitalized phrases, acronyms, code identifiers,
 * camelCase symbols, version numbers, and ISO dates) for graph linking and contradiction checks.
 */
export function extractEntities(text: string): string[] {
  const found = new Set<string>();

  // Backticked symbols or identifiers
  for (const m of text.matchAll(/`([A-Za-z0-9_.:/-]{2,40})`/g)) {
    found.add(m[1]);
  }

  // Capitalized multi-word phrases & acronyms (same-line spaces only, never across newlines)
  for (const m of text.matchAll(/\b([A-Z][A-Za-z0-9-]{1,}(?: +[A-Z][A-Za-z0-9-]{1,}){0,2})\b/g)) {
    const words = m[1].trim().split(/\s+/);
    while (words.length > 1 && STOPWORDS.has(words[0].toLowerCase())) {
      words.shift();
    }
    const candidate = words.join(' ');
    if (!STOPWORDS.has(candidate.toLowerCase()) && candidate.length >= 2) {
      found.add(candidate);
    }
  }

  // Non-backticked camelCase identifiers (e.g., maxRetries, deadLetterQueue)
  for (const m of text.matchAll(/\b([a-z][a-z0-9]*[A-Z][A-Za-z0-9]{1,})\b/g)) {
    found.add(m[1]);
  }

  // Versions & ISO dates
  for (const m of text.matchAll(/\b(v?\d+\.\d+(?:\.\d+)?|\d{4}-\d{2}-\d{2})\b/g)) {
    found.add(m[1]);
  }

  return [...found].slice(0, 24);
}

/**
 * Splits prose and structured blocks (logs, markdown tables, YAML lines) into
 * clean sentences while respecting decimal numbers and inline citations.
 */
export function splitSentences(text: string): string[] {
  const lines = text.replace(/\r\n/g, '\n').split('\n');
  const blocks: string[] = [];
  let proseBuf: string[] = [];

  const flushProse = () => {
    if (proseBuf.length > 0) {
      blocks.push(proseBuf.join(' '));
      proseBuf = [];
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      flushProse();
      continue;
    }
    // Skip markdown table divider rows
    if (/^\|[\s:|-]+\|$/.test(line)) {
      flushProse();
      continue;
    }
    const isStructuredLine =
      /^\d{4}-\d{2}-\d{2}T/.test(line) ||
      /^\|.*\|$/.test(line) ||
      /^[A-Za-z0-9_.-]+:\s+\S/.test(line) ||
      /^[-*+]\s+/.test(line);

    if (isStructuredLine) {
      flushProse();
      blocks.push(line);
    } else {
      proseBuf.push(line);
    }
  }
  flushProse();

  const out: string[] = [];
  for (const block of blocks) {
    const normalized = block
      .replace(/\s+/g, ' ')
      // Keep trailing inline citations [1] attached to the sentence they follow
      .replace(/([.!?])\s+(\[(?:\d+(?:,\s*\d+)*)\])/g, ' $2$1')
      .trim();
    if (!normalized) continue;
    const rawParts = normalized.split(/(?<=[.!?])\s+(?=[A-Z0-9`\[(])/);
    for (const part of rawParts) {
      const clean = part.trim();
      if (clean.length >= 8) {
        out.push(clean);
      }
    }
  }
  return out;
}

/**
 * Splits sentences into atomic clauses so compound claims can be verified
 * independently while preserving parent citation markers.
 */
export function splitAtomicClauses(text: string): string[] {
  const sentences = splitSentences(text);
  const clauses: string[] = [];

  for (const sentence of sentences) {
    const trailingCitationMatch = sentence.match(/\s*(\[(?:\d+(?:,\s*\d+)*)\])[.!?]?$/);
    const parentCitation = trailingCitationMatch ? trailingCitationMatch[1] : '';
    const body = sentence.replace(/[.!?]+$/, '').trim();

    const rawParts = body
      .split(/\s*;\s*|\s*,\s+(?:and|but|while|whereas|which)\s+|\s+(?:whereas|while)\s+/i)
      .map((p) => p.trim())
      .filter((p) => p.length >= 6);

    if (rawParts.length <= 1) {
      clauses.push(sentence);
      continue;
    }

    for (const part of rawParts) {
      const hasOwnCitation = /\[\d+(?:,\s*\d+)*\]/.test(part);
      const decorated = !hasOwnCitation && parentCitation ? `${part} ${parentCitation}` : part;
      clauses.push(decorated.trim());
    }
  }

  return clauses;
}

/**
 * Detects negation, deprecation, removal, or prohibition cues using word boundaries.
 */
export function hasNegationCue(text: string): boolean {
  return NEGATION_PATTERN.test(text);
}

/**
 * Extracts normalized numeric + unit / version / date literals (e.g. "45s", "45ms",
 * "120ms", "v2.4", "12%", "5") so unit-mismatched numbers do not collide.
 */
export function extractNumbersWithUnits(text: string): string[] {
  const results = new Set<string>();
  for (const m of text.matchAll(NUMBER_UNIT_PATTERN)) {
    const raw = m[1];
    if (!raw) continue;
    const compact = raw.toLowerCase().replace(/\s+/g, '');
    results.add(compact);
  }
  return [...results];
}

/**
 * Packs a numeric vector into a compact little-endian Float32 byte array for SQLite BLOB storage.
 */
export function packFloat32(vec: readonly number[]): Uint8Array {
  const f32 = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    f32[i] = vec[i];
  }
  return new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
}

/**
 * Unpacks a SQLite BLOB Uint8Array/Buffer back into a number[] safely regardless of byteOffset alignment.
 */
export function unpackFloat32(blob: Uint8Array | ArrayBuffer | null | undefined): number[] {
  if (!blob) return [];
  const bytes = blob instanceof Uint8Array ? blob : new Uint8Array(blob);
  if (bytes.byteLength === 0 || bytes.byteLength % 4 !== 0) return [];
  const count = bytes.byteLength / 4;
  const f32 = new Float32Array(count);
  new Uint8Array(f32.buffer).set(bytes);
  const out = new Array<number>(count);
  for (let i = 0; i < count; i++) {
    out[i] = f32[i];
  }
  return out;
}

/**
 * Dimension-safe cosine similarity. Returns 0 if either vector is empty or dimensions mismatch.
 */
export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  if (a.length === 0 || b.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const va = a[i];
    const vb = b[i];
    dot += va * vb;
    normA += va * va;
    normB += vb * vb;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

export function fnv1aHash(input: string, seed = 2166136261): number {
  let hash = seed >>> 0;
  for (let i = 0; i < input.length; i++) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

export function normalizeVector(vec: number[]): number[] {
  let sumSq = 0;
  for (const v of vec) sumSq += v * v;
  const norm = Math.sqrt(sumSq);
  if (norm === 0) return vec;
  return vec.map((v) => v / norm);
}
