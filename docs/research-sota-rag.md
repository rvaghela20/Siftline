# SOTA RAG Research & Architectural Blueprint for Veritas-CRAG v2

> **Target Runtime:** Node.js `v26.10.0` (`>=24`), native TypeScript (`erasableSyntaxOnly: true`, `allowImportingTsExtensions: true`), `node:sqlite` (`DatabaseSync`), **zero runtime dependencies**, 100% offline baseline (`LocalRagProvider`) with optional LLM upgrade (`RemoteLlmProvider`).

---

## 1. Executive Summary & Current Baseline Gaps

Veritas-CRAG v0.1 (`src/engine/ragEngine.ts`) already implements a solid corrective loop (tri-signal BM25/vector/1-hop entity RRF, CRAG `CORRECT | AMBIGUOUS | INCORRECT` grading, query decomposition, authority/recency tie-breaking, and sentence-level groundedness repair). However, inspecting the current implementation reveals five structural bottlenecks compared to 2024–2026 SOTA RAG systems:

1. **Uncontextualized Chunks & JSON Full-Table Scans (`semanticChunker.ts`, `sqliteStore.ts`, `hybridRetriever.ts`)**: `chunkDocument` extracts `headingPath` for tokens/entities, but `embedBatch(rawChunks.map(c => c.text))` embeds bare chunk bodies without document/section context. `HybridRetriever.search()` calls `store.getAllChunks()`, deserializing every `embedding_json` and recomputing corpus DF in memory on every query.
2. **Shallow 1-Hop Co-occurrence Graph (`sqliteStore.ts`)**: `entity_edges` stores flat `(entity_a, entity_b, chunk_id)` pairs. There is no multi-hop associative traversal, no entity-to-passage bipartite weighting, and no synonymy/alias bridging.
3. **One-Size-Fits-All Execution (`ragEngine.ts`)**: Simple single-fact lookups pay the same retrieval/grading overhead as complex multi-hop or temporal conflict queries.
4. **Heuristic Conflict & Polarity Checks (`correctiveEvaluator.ts`, `groundednessCritic.ts`)**: Contradictions rely on hardcoded `POSITIVE_MARKERS`/`NEGATIVE_MARKERS` and a narrow `metricOverlap` prefix list (`ttl`, `maxretri`, `slo`, etc.). Temporal validity is a single `updatedAt` string rather than bi-temporal validity intervals, and `verifyGroundedness` uses bag-of-tokens overlap (`0.75 * tokenRatio + 0.25 * numMatchRatio`), which can pass negated hallucinations (*"supports mTLS"* vs *"does not support mTLS"*).
5. **No Quantitative Evaluation Harness (`tests/veritas-crag.test.ts`)**: Only 6 functional unit/integration tests exist; there are no IR (`Recall@k`, `MRR`, `NDCG@k`) or generation/safety (`Faithfulness`, `Abstention F1`, Risk-Coverage) benchmarks.

---

## 2. SOTA RAG Landscape (2024–2026) & Pure-TS Feasibility

| Technique (2024–2026) | Core Mechanism & Empirical Gain | Pure-TS / Node 26 Adaptation |
| :--- | :--- | :--- |
| **Contextual Retrieval** (Anthropic, 2024) | Prepend chunk-specific document/section context before generating both embeddings and BM25 index; combine via RRF + rerank (cuts retrieval failures by **49%**, or **67%** with reranking). | Deterministic **Contextual Header** (`docTitle`, `tags`, `headingPath`, `updatedAt`, `validWindow`, sibling topic) in `local` mode; optional 1-call LLM contextual summary per chunk in `RemoteLlmProvider`. |
| **HippoRAG & HippoRAG 2** (2024–2025) | Heterogeneous **Entity/Phrase–Passage Graph** + cosine-thresholded **synonymy edges** ($\tau \ge 0.80$) + **Personalized PageRank (PPR)** ($d \approx 0.5$) with query-to-triple matching and passage-node degree scaling for multi-hop associative memory. | Sparse adjacency-list PPR power iteration (`15–20` steps, `<2 ms` for 10k nodes in pure TS) over `graph_nodes` / `graph_edges` with entity-entity synonymy + entity-passage links. |
| **Adaptive-RAG** (Jeong et al., NAACL 2024) | Query-complexity classifier routes queries to **Zero-Retrieval**, **Single-Step**, or **Multi-Step Iterative** pipelines, matching multi-hop accuracy at `<50%` latency/compute. | Zero-dep rule+feature **Query Complexity Router** (`DIRECT_FACT`, `MULTI_HOP`, `TEMPORAL_AUDIT`, `LOW_SALIENT`) gating PPR depth, decomposition, and early abstention. |
| **ColBERT / MaxSim Late Interaction** | Independent query/doc token vector matrices scored by $\sum_{i \in Q} \max_{j \in D} (\vec{q}_i \cdot \vec{d}_j)$; retains cross-encoder precision with precomputed document representations. | **Token-Space ColBERT-Lite MaxSim**: precompute IDF-weighted salient token/bigram multi-scale hash vectors (or quantized `Int8Array` token projections) per chunk and rerank top-$N$ RRF candidates via soft MaxSim + proximity bonus. |
| **Bi-Temporal KG** (Zep / Graphiti, 2025) | Track **Valid Time** (`valid_at`, `invalid_at`) and **Transaction Time** (`created_at`, `expired_at`) on every fact edge; conflicting updates invalidate old edges non-destructively instead of deleting history. | Structured `facts` table (`subject, predicate, object, unit, valid_at, invalid_at, created_at, expired_at, authority`) enabling **non-destructive supersession** and `asOf` point-in-time queries. |
| **Self-RAG & CRAG** | Retrieval grading (`CORRECT` / `AMBIGUOUS` / `INCORRECT`), selective reflection/critique, claim-level entailment verification, and calibrated **Abstention** on missing/misleading context. | Upgrade CRAG grader with MaxSim score margin + PPR coverage; upgrade Self-RAG critic to **Atomic Claim + Polarity/Negation + Unit-Exactness** verification with calibrated abstention threshold. |
| **RAG Eval & Selective QA** | Jointly evaluate retrieval (`Recall@k`, `MRR`, `NDCG@k`) and generation (`Faithfulness`, `Answer F1`, `Abstention F1`, Risk-Coverage curves). | Built-in `src/eval/` benchmark runner with graded relevance judgments, unanswerable/stale/multi-hop test suites, and Risk-Coverage Pareto sweeps. |

---

## 3. Proposed Architecture: Veritas-CRAG v2 (Epistemic Bi-Temporal Graph-MaxSim Engine)

```text
Ingestion:
  Doc -> Contextualizer (Header + Sibling Scope) -> Markdown/Code Chunker
      -> Dual Fact Extractor (Subject-Predicate-Object + Valid Interval)
      -> Bi-Temporal Supersession Check (invalidate conflicting active facts)
      -> Multi-Index Write: FTS5 (BM25F) + Float32 Embedding BLOB + Token Sketch + Bipartite Graph

Query:
  Query -> Adaptive Router [DIRECT_FACT | MULTI_HOP | TEMPORAL_AUDIT]
        -> Stage 1 Candidate Gen: FTS5 BM25F + Float32 Vector Scan + Bi-Temporal Fact Lookup
        -> Stage 2 Graph Diffusion (if MULTI_HOP/AMBIGUOUS): HippoRAG-2 Sparse PPR (d=0.5)
        -> Stage 3 Late Interaction Rerank: IDF-Weighted Token-Space MaxSim (top-40 -> top-K)
        -> Stage 4 CRAG Grader + Corrective Loop (Decompose / Expand / AsOf Filter)
        -> Stage 5 Abstention Gate -> Grounded Synthesis -> Atomic Polarity/Unit Self-RAG Repair
```

### 3.1 Contextual Retrieval & Structure-Aware Chunking (`src/chunking/`)
- **Contextual Chunk Prefix (`contextualPrefix`)**: For every chunk, construct a compact header stored alongside `text`:
  - `local` deterministic mode: `[Doc: <docTitle> | Source: <source> | Date: <updatedAt> | Auth: <authority> | Section: <headingPath.join(' > ')> | Prev/Next Topics: <neighborHeadings>]`
  - `RemoteLlmProvider` optional enrichment: batch-generate a 1–2 sentence situated context summary per chunk during `ingestDocument` (cached by content hash to avoid re-billing unchanged chunks).
- **Index Both Views**: Feed `contextualPrefix + "\n" + text` to both `embedBatch()` and FTS5 indexing, while keeping raw `text` clean for citation snippets and exact numeric verification.
- **Typed `Chunk` Extension (`src/types.ts`)**: Add `contextualPrefix: string`, `validFrom: string | null`, `validTo: string | null`, and `tokenSketch?: Uint8Array` (compact salient token signatures for MaxSim).

### 3.2 SQLite Schema Extensions (`src/store/sqliteStore.ts`)
Upgrade `node:sqlite` from JSON linear scans to indexed hybrid storage without external dependencies:

1. **FTS5 Virtual Table (`chunks_fts`)**:
   ```sql
   CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
     chunk_id UNINDEXED,
     contextual_prefix,
     heading_path,
     entities,
     body,
     tokenize = 'porter unicode61'
   );
   ```
   Use SQLite's built-in `bm25(chunks_fts, 0.0, 1.5, 2.0, 2.5, 1.0)` for **BM25F fielded scoring** (`entities` 2.5x, `heading_path` 2.0x, `contextual_prefix` 1.5x, `body` 1.0x) and sub-millisecond candidate pre-filtering (`LIMIT 100`).
2. **Binary Vector Storage (`chunks.embedding_blob`)**:
   - Store `Float32Array` directly in `BLOB` (`Buffer.from(vec.buffer)`) instead of `embedding_json` text, reducing disk/memory footprint by ~4x and eliminating `JSON.parse` overhead during cosine scans.
3. **Bipartite Entity-Passage & Synonymy Graph (`graph_nodes`, `graph_edges`)**:
   ```sql
   CREATE TABLE IF NOT EXISTS graph_nodes (
     id TEXT PRIMARY KEY,          -- 'ent:<norm>' or 'chk:<chunk_id>'
     kind TEXT NOT NULL,           -- 'entity' | 'chunk'
     label TEXT NOT NULL,
     embedding_blob BLOB           -- optional entity vector for synonymy & query-to-node matching
   );

   CREATE TABLE IF NOT EXISTS graph_edges (
     src TEXT NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
     dst TEXT NOT NULL REFERENCES graph_nodes(id) ON DELETE CASCADE,
     edge_type TEXT NOT NULL,      -- 'mentions' | 'cooccurs' | 'synonym' | 'fact'
     weight REAL NOT NULL,
     chunk_id TEXT,
     PRIMARY KEY (src, dst, edge_type, chunk_id)
   );
   CREATE INDEX IF NOT EXISTS idx_graph_src ON graph_edges(src);
   CREATE INDEX IF NOT EXISTS idx_graph_dst ON graph_edges(dst);
   ```
4. **Bi-Temporal Fact Ledger (`facts`)**:
   ```sql
   CREATE TABLE IF NOT EXISTS facts (
     id TEXT PRIMARY KEY,
     subject TEXT NOT NULL,
     predicate TEXT NOT NULL,
     object_value TEXT NOT NULL,
     numeric_value REAL,
     unit TEXT,
     polarity TEXT NOT NULL,       -- 'affirm' | 'negate'
     valid_at TEXT NOT NULL,       -- real-world start (ISO date from frontmatter/text)
     invalid_at TEXT,              -- real-world end (NULL if still valid)
     created_at TEXT NOT NULL,     -- system ingestion timestamp
     expired_at TEXT,              -- system supersession timestamp (NULL if active)
     authority REAL NOT NULL,
     doc_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
     chunk_id TEXT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
     superseded_by TEXT            -- pointing to newer fact.id
   );
   CREATE INDEX IF NOT EXISTS idx_facts_subj_pred ON facts(subject, predicate);
   CREATE INDEX IF NOT EXISTS idx_facts_active ON facts(expired_at, invalid_at);
   ```

### 3.3 Retrieval, Graph Traversal & Late-Interaction Upgrades

#### A. Adaptive-RAG Query Complexity Router (`src/engine/queryRouter.ts`)
Before executing retrieval, classify the query into a `QueryPlan` (`tier`, `asOfDate`, `topK`, `usePPR`, `maxCorrections`):
- **`DIRECT_FACT`**: Single entity/metric question without multi-clause conjunctions or temporal shift cues (e.g., *"What is the Gateway v2.4 cache TTL?"*). Runs fast FTS5 + Vector + MaxSim rerank (`maxCorrections = 1`, skips PPR unless CRAG returns `AMBIGUOUS`/`INCORRECT`).
- **`MULTI_HOP`**: Compound questions (`and`, `vs`, `how does X interact with Y`, `>= 2` distinct entities or causal prepositions). Activates **HippoRAG-2 PPR** + query decomposition on pass 1.
- **`TEMPORAL_AUDIT`**: Contains temporal anchors (*"current"*, *"latest"*, *"replaced"*, *"as of 2025"*, *"v1 vs v2"*, ISO dates). Extracts `asOfDate` (default `now`), prioritizes active `facts` (`expired_at IS NULL` and `valid_at <= asOf <= invalid_at`), and surfaces supersession chains directly to synthesis.
- *(Optional `RemoteLlmProvider` hook)*: Can invoke a single fast structured classification prompt when remote mode is enabled, falling back to deterministic feature scoring offline.

#### B. HippoRAG-2 Sparse Personalized PageRank (`src/retrieval/pprGraph.ts`)
Replace 1-hop `getRelatedEntityChunkScores` with bipartite **Personalized PageRank**:
1. **Seed Initialization ($\mathbf{p}_0$)**:
   - Extract query entities + key noun/code tokens.
   - Match against `graph_nodes` (`kind = 'entity'`) via exact normalized match + cosine similarity (`>= 0.72`) over entity embeddings; optionally filter noisy seeds using LLM recognition memory when remote provider is active.
   - Distribute restart probability mass $\mathbf{p}_0(u)$ proportional to entity IDF * match score, normalized to $\sum_u \mathbf{p}_0(u) = 1$.
2. **Synonymy Edges (Offline at Ingest)**:
   - When new entity nodes are inserted, compute pairwise cosine against existing entity embeddings; add bidirectional `'synonym'` edges (`weight = sim`) whenever $\text{sim}(e_i, e_j) \ge 0.80$ (bridging e.g. `DeadLetterQueue` $\leftrightarrow$ `DLQ`, `cache_ttl` $\leftrightarrow$ `cache TTL`).
3. **Power Iteration**:
   - Run $\mathbf{r}^{(t+1)} = (1 - d)\mathbf{p}_0 + d \mathbf{W}^\top \mathbf{r}^{(t)}$ for $T = 18$ iterations with damping $d = 0.50$ (HippoRAG optimal to keep activation within 2–3 hops and prevent hub bleed).
   - Extract `chunk` node stationary scores, normalize by $\text{deg}(\text{chunk})^\alpha$ ($\alpha \approx 0.35$) so long/entity-dense chunks do not unfairly dominate concise, high-precision chunks.

#### C. Token-Space Late-Interaction MaxSim Reranker (`src/retrieval/maxSimReranker.ts`)
Take top-40 candidates from RRF (`FTS5 BM25F + Float32 Vector + PPR`) and rerank via **ColBERT-Lite MaxSim** without transformer dependencies:
- Represent each query token $q_i$ and chunk token $d_j$ as a lightweight normalized 64-dim multi-scale feature vector (word stem + char 3/4-grams, deterministically computed or cached in `tokenSketch`), weighted by corpus IDF $w_i = \text{idf}(q_i)$:
  $$\text{MaxSim}(Q, D) = \frac{1}{\sum_{i \in Q} w_i} \sum_{i \in Q} w_i \max_{j \in D} \left( \hat{\mathbf{v}}(q_i) \cdot \hat{\mathbf{v}}(d_j) \right) + \lambda_{\text{prox}} \cdot \text{PhraseProximity}(Q, D)$$
- Add a **windowed proximity bonus** ($\lambda_{\text{prox}} \approx 0.12$) when matched query tokens appear within a 6-token sliding window in $D$, capturing exact compound terms (`"Redis Sentinel failover"`, `"p99 latency SLO"`).
- **Why this works in pure TS**: `40` chunks $\times$ `~80` tokens $\times$ `~8` query tokens is `<25,000` tiny comparisons (`<3 ms`), preserving exact technical literals and soft morphological matching simultaneously.

### 3.4 Bi-Temporal Fact Supersession, CRAG & Self-RAG Upgrades

1. **Deterministic + Optional-LLM Fact Extractor (`src/engine/factExtractor.ts`)**:
   - Extract `(subject, predicate, object_value, numeric_value, unit, polarity)` from sentences using declarative patterns (e.g., `<Entity> (sets|enforces|reduces|requires|supports|deprecates|removes) <Predicate> (to|of|=) <Value+Unit>`), inheriting `valid_at` from frontmatter `updatedAt` or inline ISO/version cues.
   - **Non-Destructive Supersession at Ingest**: When a new chunk asserts `(S, P, V_new)` and an active fact `(S, P, V_old)` exists with `V_new != V_old` or opposite `polarity`:
     - If new `(updatedAt, authority)` supersedes old, set old `expired_at = now()`, `invalid_at = new.valid_at`, `superseded_by = new.id`.
     - Retain the old fact for `asOf` historical queries while surfacing the supersession chain cleanly in `ContradictionNote` without false-alarming CRAG as unresolved ambiguity when supersession is decisive.
2. **Calibrated CRAG Grader (`src/engine/correctiveEvaluator.ts`)**:
   - Replace static thresholds (`0.22`, `0.35`, `0.52`) with **IDF-weighted concept coverage** (weighted so rare domain terms like `Helm`, `mTLS`, `45s` matter far more than generic words like `settings` or `current`), **MaxSim score gap**, and **unresolved vs. superseded conflict distinction**.
3. **Atomic Polarity-Aware Self-RAG Critic (`src/engine/groundednessCritic.ts`)**:
   - Split synthesized sentences into **atomic clauses** (splitting on `, and`, `;`, `while`, `which`).
   - Verify three independent invariants per clause against cited chunks:
     1. **Lexical/IDF Entailment** (weighted token coverage $\ge 0.55$).
     2. **Exact Numeric + Unit Fidelity** (`45s` must not match `45ms`; `v2.4` must not match `v1.2`).
     3. **Polarity / Negation Alignment**: detect negation/deprecation cues (`not`, `never`, `no longer`, `deprecated`, `disabled`, `removed`) in the claim vs. the cited sentence—flagging polarity inversion even when token overlap is 90%.
   - **Calibrated Selective Abstention Gate**: abstain cleanly if `max(MaxSim) < tau_sim` OR `idfCoverage < tau_cov` OR post-repair `groundedness.overallScore < 0.65` with zero surviving supported claims.

---

## 4. Automated Evaluation & Benchmark Harness (`src/eval/`)

Build a zero-dependency evaluation suite (`npm run eval` via `src/eval/runner.ts` + `src/eval/datasets/*.json`) to measure every upgrade objectively:

### 4.1 Dataset Schema & Test Slices
- **Single-Hop Factual** (exact config/SLO lookups).
- **Multi-Hop Associative** (e.g., cross-doc `Redis Sentinel` $\rightarrow$ `DeadLetterQueue` $\rightarrow$ `p99 SLO`).
- **Temporal & Supersession** (current state vs. `asOf` historical queries across `v1.2` and `v2.4` docs).
- **Unanswerable / Adversarial** (out-of-domain queries like Kubernetes Helm charts, plus *misleading partial-overlap* traps to test Abstention F1).

### 4.2 Metrics Computed in Pure TypeScript
| Category | Metric | Formula / Definition | Target Gate |
| :--- | :--- | :--- | :--- |
| **Retrieval** | `Recall@k` ($k=3,5$) | Fraction of gold `expectedChunkIds` appearing in top-$k$ retrieved hits. | $\ge 0.90$ |
| **Retrieval** | `MRR@k` | $\frac{1}{|Q|}\sum_{q} \frac{1}{\text{rank}_q}$ of first gold relevant chunk. | $\ge 0.80$ |
| **Retrieval** | `NDCG@k` | $\frac{\text{DCG}@k}{\text{IDCG}@k}$ with graded relevance (`2` = primary answer chunk, `1` = supporting context, `0` = irrelevant). | $\ge 0.85$ |
| **Generation** | `Faithfulness` | Fraction of synthesized atomic claims passing IDF + Unit + Polarity verification against gold/retrieved context. | $\ge 0.95$ |
| **Generation** | `Answer Token F1` | Harmonic mean of precision/recall on normalized non-stopword tokens vs. reference answer (evaluated on answerable set). | $\ge 0.70$ |
| **Safety** | `Abstention F1` | Binary F1 where Positive = `abstained === true` and Ground Truth = `shouldAbstain === true` (prevents both over-refusal and hallucinated answers). | $\ge 0.90$ |
| **Temporal** | `Supersession Acc` | Fraction of conflict/temporal queries selecting the valid-at-`asOf` fact and citing the newer/higher-authority doc. | $\ge 0.95$ |
| **Efficiency** | `Risk-Coverage AUC` & `p95 ms` | Sweep `minConfidence` $\in [0.1, 0.8]$ to log Risk (error rate on answered queries) vs. Coverage (answer rate), plus per-tier latency (`p50`/`p95`). | Tracked per PR |

---

## 5. Phased Implementation Roadmap

1. **Phase 1 — Storage & Eval Foundation**: Add `chunks_fts` (BM25F), `embedding_blob` (`Float32Array`), and `src/eval/` harness to establish v0.1 baseline metrics before changing algorithms.
2. **Phase 2 — Contextual Chunking & MaxSim Reranker**: Add `contextualPrefix` in `semanticChunker.ts` and `maxSimReranker.ts` (`ColBERT-Lite`); verify `Recall@5` and `MRR` delta via `npm run eval`.
3. **Phase 3 — HippoRAG-2 PPR & Adaptive Router**: Implement `graph_nodes`/`graph_edges` with synonymy edges, sparse PPR (`d=0.5`), and `queryRouter.ts` (`DIRECT_FACT` / `MULTI_HOP` / `TEMPORAL_AUDIT`).
4. **Phase 4 — Bi-Temporal Facts & Polarity-Aware Self-RAG**: Add `facts` table with non-destructive supersession (`valid_at`, `invalid_at`, `created_at`, `expired_at`), `asOf` filtering, and atomic polarity/unit verification in `groundednessCritic.ts`.
