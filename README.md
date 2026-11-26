# Siftline

**A zero-dependency, self-corrective bi-temporal graph RAG engine** built from first principles in native TypeScript on Node.js (`>= 24`, verified on `v26.10.0`) with built-in `node:sqlite`.

Designed for high-stakes enterprise retrieval where naive vector search fails: **conflicting/outdated docs, multi-hop runbooks, subtle numeric hallucinations, and unanswerable queries**. Runs **100% offline out-of-the-box** and upgrades seamlessly with Gemini, OpenAI, or Ollama.

---

## Why Siftline?

Most RAG demos wrap an ORM around cosine similarity and hope the LLM figures out stale or missing context. **Siftline** treats retrieval and generation as an **auditable epistemic loop**:

1. **Contextual Retrieval & Structure-Aware Chunking** — Preserves Markdown code fences, tables, and lists while prepending a situated `contextualPrefix` (`[Doc | Source | Date | Auth | Section | Siblings]`) before indexing and embedding.
2. **FTS5 BM25F + Float32 BLOB Storage** — Uses SQLite `chunks_fts` (`porter unicode61`, fielded BM25F weights across `entities`, `heading_path`, `contextual_prefix`, and `body`) alongside `Float32Array` binary `BLOB` embeddings with dimension/model mismatch guards—eliminating full-table JSON scans.
3. **HippoRAG-2 Sparse Personalized PageRank (PPR)** — Builds a bipartite Entity–Passage + cosine-thresholded Synonymy (`>= 0.80`) graph in SQLite and runs 18-step sparse power-iteration PPR (`d = 0.50`, degree-normalized) for multi-hop associative recall.
4. **ColBERT-Lite Token-Space MaxSim Reranker** — Reranks top RRF candidates with 64-dim multi-scale token hash vectors (distinguishing exact literals like `45s` vs `45ms`), corpus IDF weighting, and a 6-token sliding-window phrase-proximity bonus.
5. **Bi-Temporal Fact Ledger & Non-Destructive Supersession** — Extracts `(subject, predicate, object, unit, polarity, valid_at, invalid_at)` triples at ingest, resolves conflicts by `(valid_at, authority)` without deleting history, and supports point-in-time `--as-of <YYYY-MM-DD>` queries.
6. **Adaptive-RAG Query Router** — Classifies queries into `DIRECT_FACT`, `MULTI_HOP`, or `TEMPORAL_AUDIT` to dynamically allocate PPR traversal, query decomposition, and correction budgets.
7. **CRAG Grader & Polarity-Aware Self-RAG Critic** — Grades retrieval via IDF-weighted coverage (`CORRECT | AMBIGUOUS | INCORRECT`), decomposes/expands missing concepts, verifies every synthesized atomic clause (unit exactness + negation polarity), repairs unsupported drafts, and **abstains** when evidence is insufficient.

---

## Architecture

```mermaid
flowchart TD
    Q["User Query + Optional --as-of"] --> R["Adaptive Query Router (DIRECT_FACT | MULTI_HOP | TEMPORAL_AUDIT)"]
    R --> S1["Hybrid Candidate Gen: FTS5 BM25F + Float32 Cosine + Sparse PPR"]
    S1 --> S2["RRF Fusion + ColBERT-Lite Token MaxSim Reranker"]
    S2 --> CRAG{"CRAG Retrieval Grader\n(IDF Coverage + Bi-Temporal Conflicts)"}
    CRAG -- "AMBIGUOUS / INCORRECT" --> LOOP["Query Decomposition + Sibling/PPR Expansion"]
    LOOP --> CRAG
    CRAG -- "INCORRECT after budget" --> ABSTAIN["Calibrated Abstention (0 Hallucinations)"]
    CRAG -- "CORRECT / Resolved" --> GEN["Grounded Synthesis [citations]"]
    GEN --> CRITIC{"Self-RAG Critic\n(Atomic Clause + Unit + Polarity)"}
    CRITIC -- "Unsupported claims" --> REPAIR["Repair Draft / Prune Ungrounded"]
    REPAIR --> CRITIC
    CRITIC -- "Verified" --> OUT["Cited Answer + Full Epistemic Trace"]
```

---

## Verified Benchmark Scorecards (Offline `local` Mode)

### 1. Golden Self-Correction Suite (`npm run eval`, 5 docs, 16 cases)

| Metric | Score |
| :--- | :--- |
| **Recall@3 / Recall@5** | `87.5%` / `100.0%` |
| **MRR@5 / NDCG@5** | `0.958` / `0.978` |
| **Faithfulness** | `100.0%` |
| **Key Fact Recall** | `93.1%` |
| **Supersession Accuracy** | `100.0%` |
| **Abstention F1** | `1.000` (`P=1.00`, `R=1.00`, `TP=4`, `FP=0`, `FN=0`, `TN=12`) |
| **Risk-Coverage AUC** | `0.0000` (`0.0%` error risk across `0.1–0.8` confidence thresholds) |
| **Latency (`p50` / `p95`)** | `19.5 ms` / `65.5 ms` |

### 2. Noisy Enterprise Suite & 4-Way Ablation (`node src/cli/main.ts eval --suite enterprise --ablate`, 20 docs, 20 cases)

Evaluated across Markdown specs, YAML/JSON configs, postmortem tables, raw access logs, multi-hop chains, bi-temporal revisions, and adversarial traps:

| Configuration | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Key Fact | Supersession | Abstention F1 | `p50` / `p95` ms |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Single-Pass Baseline** (No PPR/MaxSim/Repair) | `83.3%` | `85.6%` | `0.933` | `0.885` | `78.9%` | `100.0%` | `0.909` | `5.5 / 19.9` |
| **+ Self-Correction Loop** | `83.3%` | `85.6%` | `0.933` | `0.885` | `78.9%` | `100.0%` | `0.909` | `77.0 / 363.1` |
| **+ ColBERT-Lite MaxSim** | `90.0%` | `93.3%` | `1.000` | `0.961` | `82.2%` | `100.0%` | `1.000` | `49.5 / 516.1` |
| **Full Siftline Engine** (PPR + MaxSim + Bi-Temporal) | **`90.0%`** | **`95.6%`** | **`1.000`** | **`0.977`** | **`82.2%`** | **`100.0%`** | **`1.000`** | `83.0 / 438.4` |

- **Unit & Integration Tests:** `npm test` passes across all suites (`tests/siftline.test.ts`, `tests/v2-modules.test.ts`, `tests/server-and-ops.test.ts`).

---

## Quickstart

```bash
# 1. Run the self-correction demo (contradictions, multi-hop, abstention)
npm run demo

# 2. Run the golden & 20-doc enterprise ablation benchmarks
npm run eval -- --verbose
node src/cli/main.ts eval --suite enterprise --ablate

# 3. Run unit & integration tests
npm test

# 4. Start the HTTP REST API server
npm run serve

# 5. Interactive REPL
npm run repl
```

### HTTP REST API & Docker

```bash
# Start server locally (optional SIFTLINE_API_KEY for Bearer auth)
SIFTLINE_API_KEY=dev-secret node src/cli/main.ts serve --host 127.0.0.1 --port 8787

# Or run via Docker with persistent SQLite volume
docker build -t siftline .
docker run -p 8787:8787 -v siftline_data:/data siftline
```

**Endpoints:**
- `GET /health` — Provider status & global store counts
- `GET /stats?namespace=...` & `GET /docs?namespace=...` — Scoped index inspection
- `POST /ingest` — Incremental SHA-256 ingestion (`{ content, source, namespace }` or `{ directory, namespace }`, skips unchanged docs automatically)
- `POST /query` — Full self-corrective query with `namespace`, `asOf`, `usePPR`, `useMaxSim`, `citations`, `iterations`, and `groundedness`
- `DELETE /docs/:id` — Cascading delete with superseded fact restoration
- `POST /eval` — Run benchmark suite programmatically

### CLI Usage

```bash
# Ingest a directory into an isolated tenant namespace (skips unchanged files via SHA-256)
node src/cli/main.ts ingest ./eval-corpus --namespace customer-a

# Ask with full epistemic trace
node src/cli/main.ts ask "What are the current Gateway cache TTL and auth mode?" --ns customer-a

# Point-in-time bi-temporal audit
node src/cli/main.ts ask "What was the Gateway cache TTL as of 2024-06-01?" --as-of 2024-06-01

# Toggle retrieval stages or output JSON
node src/cli/main.ts ask "How does DeadLetterQueue interact with Redis Sentinel?" --no-ppr --json

# Manage documents
node src/cli/main.ts docs --ns customer-a
node src/cli/main.ts stats --ns customer-a
node src/cli/main.ts delete <docId>
```

**Flags:** `--db <path>`, `--namespace <name>` (`--ns`), `--force`, `--provider <local|gemini|openai|ollama>`, `--top-k <n>`, `--as-of <YYYY-MM-DD>`, `--suite <golden|enterprise>`, `--ablate`, `--host <addr>`, `--port <n>`, `--no-ppr`, `--no-maxsim`, `--verbose` (`-v`), `--json`

**REPL Commands:** `/ingest <path>`, `/ns [name]`, `/delete <docId>`, `/eval [-v] [--json]`, `/stats`, `/docs`, `/logs`, `/clear`, `/help`, `/quit`

---

## Plug-and-Play LLM Providers

Siftline runs **100% offline** by default (`LocalRagProvider` with 512-dim multi-scale embeddings). Set environment variables or pass `--provider` to upgrade synthesis & embeddings with zero code changes:

- **Gemini:** `GEMINI_API_KEY=...` (uses `:batchEmbedContents`, optional `SIFTLINE_MODEL=gemini-2.5-flash`)
- **OpenAI / Compatible:** `OPENAI_API_KEY=...` (optional `OPENAI_BASE_URL`, `SIFTLINE_MODEL=gpt-4o-mini`)
- **Ollama (Local LLM):** `--provider ollama` (uses `OLLAMA_HOST`, `OLLAMA_MODEL`, `nomic-embed-text`)

---

## Project Structure

```text
src/
├── chunking/semanticChunker.ts     # Contextual prefixes + Markdown/code-fence chunker
├── cli/                            # ANSI trace UI + CLI/REPL entrypoint
├── engine/
│   ├── correctiveEvaluator.ts      # IDF-weighted CRAG grader + contradiction resolver
│   ├── factExtractor.ts            # Bi-temporal (S, P, O, unit, polarity) extractor
│   ├── groundednessCritic.ts       # Atomic clause + unit + polarity Self-RAG critic
│   ├── queryRouter.ts              # Adaptive-RAG complexity & temporal router
│   └── ragEngine.ts                # End-to-end self-corrective orchestrator
├── eval/                           # Golden & 20-doc enterprise suites, ablation runner
├── providers/                      # Offline 512-dim engine + Gemini/OpenAI/Ollama adapters
├── retrieval/
│   ├── hybridRetriever.ts          # FTS5 + Float32 + PPR + RRF + MaxSim pipeline
│   ├── maxSimReranker.ts           # ColBERT-Lite token-space MaxSim + proximity bonus
│   └── pprGraph.ts                 # HippoRAG-2 sparse Personalized PageRank
├── server/httpServer.ts            # Zero-dep HTTP REST server + Bearer auth + /health
├── store/sqliteStore.ts            # node:sqlite FTS5, BLOBs, graph & bi-temporal facts
└── utils/text.ts                   # CamelCase tokenizer, clause splitter, Float32 helpers
```
