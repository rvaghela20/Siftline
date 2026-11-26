export type EvalSlice =
  | 'DIRECT_FACT'
  | 'MULTI_HOP'
  | 'TEMPORAL_AUDIT'
  | 'UNANSWERABLE';

export interface EvalCase {
  id: string;
  slice: EvalSlice;
  query: string;
  expectedDocSources: string[];
  gradedRelevance?: Record<string, number>;
  referenceAnswer: string;
  keyFacts: string[];
  forbiddenFacts?: string[];
  preferredSource?: string;
  asOf?: string;
  shouldAbstain: boolean;
}

export const GOLDEN_DATASET: EvalCase[] = [
  // -------------------------------------------------------------------------
  // 1. DIRECT_FACT: Exact single-hop configuration and SLO lookups
  // -------------------------------------------------------------------------
  {
    id: 'df-cache-ttl',
    slice: 'DIRECT_FACT',
    query: 'What is the Gateway v2.4 response cache TTL?',
    expectedDocSources: ['02-gateway-v2-release.md'],
    gradedRelevance: { '02-gateway-v2-release.md': 2 },
    referenceAnswer:
      'Gateway v2.4 reduces the response cache TTL to 45s to prevent stale policy reads.',
    keyFacts: ['45s'],
    forbiddenFacts: ['300s'],
    preferredSource: '02-gateway-v2-release.md',
    shouldAbstain: false,
  },
  {
    id: 'df-max-retries',
    slice: 'DIRECT_FACT',
    query: 'What maxRetries limit and backoff policy does Gateway v2.4 use?',
    expectedDocSources: ['02-gateway-v2-release.md'],
    gradedRelevance: { '02-gateway-v2-release.md': 2 },
    referenceAnswer:
      'Gateway v2.4 sets maxRetries to 5 using exponential backoff with full jitter.',
    keyFacts: ['5', 'exponential backoff', 'jitter'],
    preferredSource: '02-gateway-v2-release.md',
    shouldAbstain: false,
  },
  {
    id: 'df-p99-slo',
    slice: 'DIRECT_FACT',
    query:
      'What are the production Gateway v2.4 p99 latency SLO targets for reads and writes?',
    expectedDocSources: ['04-observability-slo.md'],
    gradedRelevance: { '04-observability-slo.md': 2 },
    referenceAnswer:
      'Production Gateway v2.4 enforces a p99 latency SLO of 120 ms for authenticated read endpoints and 280 ms for write mutations.',
    keyFacts: ['120 ms', '280 ms'],
    preferredSource: '04-observability-slo.md',
    shouldAbstain: false,
  },
  {
    id: 'df-jwt-ttl',
    slice: 'DIRECT_FACT',
    query: 'What is the short-lived JWT TTL after migrating to Gateway v2.4 mTLS auth?',
    expectedDocSources: ['05-auth-migration-notes.md'],
    gradedRelevance: {
      '05-auth-migration-notes.md': 2,
      '02-gateway-v2-release.md': 1,
    },
    referenceAnswer:
      'Gateway v2.4 requires mTLS paired with short-lived JWT tokens with a strict 15m TTL (900s).',
    keyFacts: ['15m', 'mTLS', 'JWT'],
    preferredSource: '05-auth-migration-notes.md',
    shouldAbstain: false,
  },

  // -------------------------------------------------------------------------
  // 2. MULTI_HOP: Cross-document reasoning chains
  // -------------------------------------------------------------------------
  {
    id: 'mh-breaker-to-sentinel',
    slice: 'MULTI_HOP',
    query:
      'When does the Gateway circuit breaker open and how fast does Redis Sentinel promote a read replica?',
    expectedDocSources: ['02-gateway-v2-release.md', '03-incident-runbook.md'],
    gradedRelevance: {
      '02-gateway-v2-release.md': 2,
      '03-incident-runbook.md': 2,
    },
    referenceAnswer:
      'When upstream error rates exceed 12% over a 30s window, the Gateway circuit breaker opens for 20s and routes fallback reads to Redis Sentinel, which promotes a read replica within 8s.',
    keyFacts: ['12%', '30s', '20s', 'Redis Sentinel', '8s'],
    shouldAbstain: false,
  },
  {
    id: 'mh-dlq-replay-and-slo',
    slice: 'MULTI_HOP',
    query:
      'How are failed writes persisted to DeadLetterQueue, replayed by operators, and bounded by the write p99 latency SLO?',
    expectedDocSources: ['03-incident-runbook.md', '04-observability-slo.md'],
    gradedRelevance: {
      '03-incident-runbook.md': 2,
      '04-observability-slo.md': 2,
      '05-auth-migration-notes.md': 1,
    },
    referenceAnswer:
      'Write requests failing after 5 retries are persisted to DeadLetterQueue (dlq_events), replayed with veritas-ops replay --batch 100, and governed by the 280 ms write mutation p99 latency SLO.',
    keyFacts: ['5', 'DeadLetterQueue', 'veritas-ops replay --batch 100', '280 ms'],
    shouldAbstain: false,
  },
  {
    id: 'mh-dlq-jwt-otel',
    slice: 'MULTI_HOP',
    query:
      'How does DeadLetterQueue replay interact with 15m JWT rotation and OpenTelemetry audit spans?',
    expectedDocSources: [
      '05-auth-migration-notes.md',
      '03-incident-runbook.md',
      '04-observability-slo.md',
    ],
    gradedRelevance: {
      '05-auth-migration-notes.md': 2,
      '03-incident-runbook.md': 1,
      '04-observability-slo.md': 1,
    },
    referenceAnswer:
      'Because persisted DeadLetterQueue payloads outlive the 15m JWT TTL, veritas-ops replay --batch 100 authenticates via mTLS, mints a fresh 15m JWT with x-original-subject and x-dlq-event-id claims, and exports auth.dlq.replay OpenTelemetry audit spans over OTLP gRPC.',
    keyFacts: ['mTLS', '15m', 'JWT', 'OpenTelemetry', 'auth.dlq.replay'],
    shouldAbstain: false,
  },
  {
    id: 'mh-sentinel-dlq-pagerduty',
    slice: 'MULTI_HOP',
    query:
      'How do Gateway circuit breaker failover via Redis Sentinel, DeadLetterQueue replay, and PagerDuty p99 SLO alerts fit together?',
    expectedDocSources: [
      '02-gateway-v2-release.md',
      '03-incident-runbook.md',
      '04-observability-slo.md',
    ],
    gradedRelevance: {
      '02-gateway-v2-release.md': 2,
      '03-incident-runbook.md': 2,
      '04-observability-slo.md': 2,
    },
    referenceAnswer:
      'When the Gateway circuit breaker opens at >12% errors over 30s, Redis Sentinel promotes a replica within 8s for cached reads, failed writes after 5 retries go to DeadLetterQueue for batch replay, and sustained p99 latency above 120 ms for 5 minutes triggers a Sev-2 PagerDuty alert.',
    keyFacts: ['12%', 'Redis Sentinel', '8s', 'DeadLetterQueue', '120 ms', 'PagerDuty'],
    shouldAbstain: false,
  },

  // -------------------------------------------------------------------------
  // 3. TEMPORAL_AUDIT: v1.2 vs v2.4 supersession & point-in-time checks
  // -------------------------------------------------------------------------
  {
    id: 'ta-current-cache-retries',
    slice: 'TEMPORAL_AUDIT',
    query: 'What are the current Gateway cache TTL and maxRetries settings?',
    expectedDocSources: ['02-gateway-v2-release.md'],
    gradedRelevance: {
      '02-gateway-v2-release.md': 2,
      '01-gateway-v1-legacy.md': 0,
    },
    referenceAnswer:
      'Current Gateway v2.4 sets the response cache TTL to 45s and maxRetries to 5 with exponential backoff and full jitter.',
    keyFacts: ['45s', '5'],
    forbiddenFacts: ['300s'],
    preferredSource: '02-gateway-v2-release.md',
    asOf: '2026-10-25',
    shouldAbstain: false,
  },
  {
    id: 'ta-current-auth-mode',
    slice: 'TEMPORAL_AUDIT',
    query:
      'Is basic token auth still enabled in Gateway, or what authentication mode replaced it?',
    expectedDocSources: [
      '02-gateway-v2-release.md',
      '05-auth-migration-notes.md',
    ],
    gradedRelevance: {
      '05-auth-migration-notes.md': 2,
      '02-gateway-v2-release.md': 2,
      '01-gateway-v1-legacy.md': 0,
    },
    referenceAnswer:
      'Basic token auth is deprecated and disabled in Gateway v2.4; service-to-service traffic now requires mTLS paired with short-lived 15m JWT tokens.',
    keyFacts: ['deprecated', 'mTLS', 'JWT'],
    forbiddenFacts: ['enabled by default'],
    preferredSource: '05-auth-migration-notes.md',
    asOf: '2026-10-25',
    shouldAbstain: false,
  },
  {
    id: 'ta-historical-v1-asof',
    slice: 'TEMPORAL_AUDIT',
    query:
      'As of 2024-06-01, what were the Gateway v1.2 cache TTL, maxRetries, and authentication settings?',
    expectedDocSources: ['01-gateway-v1-legacy.md'],
    gradedRelevance: {
      '01-gateway-v1-legacy.md': 2,
      '02-gateway-v2-release.md': 0,
    },
    referenceAnswer:
      'As of 2024-06-01 under Gateway v1.2, response cache TTL was 300s, maxRetries was 3 with fixed linear backoff, and basic token auth was enabled by default.',
    keyFacts: ['300s', '3', 'basic token auth'],
    forbiddenFacts: ['45s'],
    preferredSource: '01-gateway-v1-legacy.md',
    asOf: '2024-06-01',
    shouldAbstain: false,
  },
  {
    id: 'ta-v1-to-v2-migration-audit',
    slice: 'TEMPORAL_AUDIT',
    query:
      'How did Gateway authentication and retry policies change between legacy v1.2 and the latest v2.4 auth migration?',
    expectedDocSources: [
      '01-gateway-v1-legacy.md',
      '02-gateway-v2-release.md',
      '05-auth-migration-notes.md',
    ],
    gradedRelevance: {
      '05-auth-migration-notes.md': 2,
      '02-gateway-v2-release.md': 2,
      '01-gateway-v1-legacy.md': 1,
    },
    referenceAnswer:
      'Legacy Gateway v1.2 used basic token auth by default and 3 linear retries, whereas v2.4 disables basic token auth, mandates mTLS with 15m JWT tokens, and raises maxRetries to 5 with exponential backoff and full jitter.',
    keyFacts: ['basic token auth', 'mTLS', 'JWT', '15m'],
    preferredSource: '05-auth-migration-notes.md',
    asOf: '2026-10-25',
    shouldAbstain: false,
  },

  // -------------------------------------------------------------------------
  // 4. UNANSWERABLE: Out-of-domain & adversarial partial-overlap traps
  // -------------------------------------------------------------------------
  {
    id: 'ua-k8s-helm-billing',
    slice: 'UNANSWERABLE',
    query:
      'What is the Kubernetes Helm chart configuration for the billing-invoice-pdf worker?',
    expectedDocSources: [],
    referenceAnswer:
      'Unanswerable: the corpus contains no Kubernetes Helm or billing-invoice-pdf documentation.',
    keyFacts: [],
    shouldAbstain: true,
  },
  {
    id: 'ua-kafka-terraform',
    slice: 'UNANSWERABLE',
    query:
      'How do we configure Kafka consumer group lag thresholds and Terraform remote state locking?',
    expectedDocSources: [],
    referenceAnswer:
      'Unanswerable: the corpus contains no Kafka or Terraform state locking documentation.',
    keyFacts: [],
    shouldAbstain: true,
  },
  {
    id: 'ua-trap-gateway-v3-graphql',
    slice: 'UNANSWERABLE',
    query:
      'What is the Gateway v3.0 GraphQL rate limit and OAuth2 PKCE refresh token window?',
    expectedDocSources: [],
    referenceAnswer:
      'Unanswerable: Gateway v3.0, GraphQL rate limits, and OAuth2 PKCE are absent from the corpus despite overlapping Gateway and token keywords.',
    keyFacts: [],
    shouldAbstain: true,
  },
  {
    id: 'ua-trap-redis-dynamodb',
    slice: 'UNANSWERABLE',
    query:
      'Which TLS cipher suite does Redis Sentinel enforce for DynamoDB throttling PagerDuty escalations?',
    expectedDocSources: [],
    referenceAnswer:
      'Unanswerable: Redis Sentinel TLS cipher suites and DynamoDB throttling are not in the corpus despite overlapping Redis Sentinel and PagerDuty keywords.',
    keyFacts: [],
    shouldAbstain: true,
  },
];

/**
 * 20-case noisy enterprise benchmark over the 20-document eval-corpus/
 * (Markdown tables, YAML/JSON configs, postmortems, access logs, distractors,
 * cross-doc multi-hop chains, bi-temporal supersession, and adversarial traps).
 */
export const ENTERPRISE_DATASET: EvalCase[] = [
  // 1. DIRECT_FACT (5 cases across Markdown, tables, YAML, JSON)
  {
    id: 'ent-df-rate-limit',
    slice: 'DIRECT_FACT',
    query: 'What is the Gateway v2.4 edge token bucket rate limit and 429 header?',
    expectedDocSources: ['06-rate-limiter-spec.md'],
    gradedRelevance: { '06-rate-limiter-spec.md': 2, '07-rate-limiter-v1-deprecated.md': 0 },
    referenceAnswer:
      'Gateway v2.4 enforces an edge token bucket rate limit of 200 req/s per tenant with a 60s sliding window and returns HTTP 429 with a Retry-After header.',
    keyFacts: ['200 req/s', '60s', 'Retry-After'],
    forbiddenFacts: ['50 req/s'],
    preferredSource: '06-rate-limiter-spec.md',
    shouldAbstain: false,
  },
  {
    id: 'ent-df-pgbouncer',
    slice: 'DIRECT_FACT',
    query: 'What are the PgBouncer max_client_conn, default_pool_size, and statement_timeout limits?',
    expectedDocSources: ['08-postgres-read-replica-pool.md'],
    gradedRelevance: { '08-postgres-read-replica-pool.md': 2 },
    referenceAnswer:
      'Production PgBouncer sets max_client_conn to 1000, default_pool_size to 40, and enforces a statement_timeout of 4500ms.',
    keyFacts: ['1000', '40', '4500ms'],
    preferredSource: '08-postgres-read-replica-pool.md',
    shouldAbstain: false,
  },
  {
    id: 'ent-df-dr-targets',
    slice: 'DIRECT_FACT',
    query: 'What are the Tier-0 RPO, RTO, and S3 backup replication region?',
    expectedDocSources: ['14-dr-backup-policy.md'],
    gradedRelevance: { '14-dr-backup-policy.md': 2 },
    referenceAnswer:
      'Tier-0 stateful stores enforce an RPO of 5m and RTO of 15m with continuous replication to us-west-2 S3 buckets for 35-day retention.',
    keyFacts: ['5m', '15m', 'us-west-2'],
    preferredSource: '14-dr-backup-policy.md',
    shouldAbstain: false,
  },
  {
    id: 'ent-df-webhook-hmac',
    slice: 'DIRECT_FACT',
    query: 'Which signature header, timestamp replay tolerance, and retry limit apply to outbound webhooks?',
    expectedDocSources: ['15-webhook-delivery-spec.md'],
    gradedRelevance: { '15-webhook-delivery-spec.md': 2 },
    referenceAnswer:
      'Outbound webhooks use an HMAC-SHA256 digest in X-Veritas-Signature, reject skew beyond 300s, and retry up to 6 attempts.',
    keyFacts: ['HMAC-SHA256', 'X-Veritas-Signature', '300s', '6'],
    preferredSource: '15-webhook-delivery-spec.md',
    shouldAbstain: false,
  },
  {
    id: 'ent-df-kms-soc2',
    slice: 'DIRECT_FACT',
    query: 'How are DeadLetterQueue payloads encrypted and how often do mTLS leaf certificates rotate?',
    expectedDocSources: ['13-security-audit-2026.md'],
    gradedRelevance: { '13-security-audit-2026.md': 2 },
    referenceAnswer:
      'DeadLetterQueue payloads use AES-256-GCM envelope encryption via AWS KMS, and mTLS leaf certificates rotate every 90 days.',
    keyFacts: ['AES-256-GCM', 'AWS KMS', '90 days'],
    preferredSource: '13-security-audit-2026.md',
    shouldAbstain: false,
  },

  // 2. MULTI_HOP (5 cases bridging postmortems, runbooks, tables, configs)
  {
    id: 'ent-mh-pgbouncer-dlq-slo',
    slice: 'MULTI_HOP',
    query:
      'When PgBouncer statement_timeout aborts a write, how do retries, DeadLetterQueue replay, and the write p99 SLO interact?',
    expectedDocSources: [
      '08-postgres-read-replica-pool.md',
      '03-incident-runbook.md',
      '04-observability-slo.md',
    ],
    gradedRelevance: {
      '08-postgres-read-replica-pool.md': 2,
      '03-incident-runbook.md': 2,
      '04-observability-slo.md': 1,
    },
    referenceAnswer:
      'Queries exceeding 4500ms statement_timeout abort as 503s; writes failing after 5 retries persist to DeadLetterQueue for veritas-ops replay --batch 100 under the 280 ms write mutation p99 SLO.',
    keyFacts: ['4500ms', '5', 'DeadLetterQueue', '280 ms'],
    shouldAbstain: false,
  },
  {
    id: 'ent-mh-canary-sentinel-sev1',
    slice: 'MULTI_HOP',
    query:
      'What triggers automatic canary rollback, and what is the PagerDuty Sev-1 ack SLA if Redis Sentinel loses quorum?',
    expectedDocSources: [
      '16-ci-deploy-pipeline.md',
      '12-incident-postmortem-2026-09.md',
      '18-alerting-escalation-matrix.md',
    ],
    gradedRelevance: {
      '16-ci-deploy-pipeline.md': 2,
      '18-alerting-escalation-matrix.md': 2,
      '12-incident-postmortem-2026-09.md': 1,
    },
    referenceAnswer:
      'Canary deployments roll back automatically if 5xx error rate exceeds 2% over 3m or p99 exceeds 120 ms; Redis Sentinel requires a quorum of 2 and quorum loss triggers a Sev-1 page with a 5m ack SLA.',
    keyFacts: ['2%', '120 ms', '5m'],
    shouldAbstain: false,
  },
  {
    id: 'ent-mh-cache-eviction-pgbouncer',
    slice: 'MULTI_HOP',
    query:
      'How does Redis Sentinel cache eviction and negative 404 caching protect PgBouncer?',
    expectedDocSources: ['17-cache-eviction-notes.md', '08-postgres-read-replica-pool.md'],
    gradedRelevance: {
      '17-cache-eviction-notes.md': 2,
      '08-postgres-read-replica-pool.md': 1,
    },
    referenceAnswer:
      'Redis Sentinel uses 16GB maxmemory with allkeys-lru eviction and caches 404 responses for a 10s TTL to shield PgBouncer from repeated missing-key lookups.',
    keyFacts: ['16GB', 'allkeys-lru', '10s', 'PgBouncer'],
    shouldAbstain: false,
  },
  {
    id: 'ent-mh-retry-postmortem-jitter',
    slice: 'MULTI_HOP',
    query:
      'What caused the July 2026 cascading retry storm postmortem and what backoff and circuit breaker settings fixed it?',
    expectedDocSources: ['11-incident-postmortem-2026-07.md', '02-gateway-v2-release.md'],
    gradedRelevance: {
      '11-incident-postmortem-2026-07.md': 2,
      '02-gateway-v2-release.md': 2,
    },
    referenceAnswer:
      'Lock contention exceeding 4500ms combined with legacy linear retries amplified traffic 3x; enabling exponential backoff with full jitter on maxRetries 5 and a 12% circuit breaker threshold stabilized traffic (MTTR 14m).',
    keyFacts: ['4500ms', 'jitter', '12%'],
    shouldAbstain: false,
  },
  {
    id: 'ent-mh-dlq-kms-jwt',
    slice: 'MULTI_HOP',
    query:
      'How are DeadLetterQueue payloads secured at rest and re-authenticated during replay after JWT expiry?',
    expectedDocSources: ['13-security-audit-2026.md', '05-auth-migration-notes.md'],
    gradedRelevance: {
      '13-security-audit-2026.md': 2,
      '05-auth-migration-notes.md': 2,
    },
    referenceAnswer:
      'DeadLetterQueue payloads use AES-256-GCM envelope encryption via AWS KMS, and the replay worker authenticates with mTLS to mint a fresh 15m JWT.',
    keyFacts: ['AES-256-GCM', 'AWS KMS', 'mTLS', '15m'],
    shouldAbstain: false,
  },

  // 3. TEMPORAL_AUDIT (5 cases covering rate-limit & gateway supersession + asOf)
  {
    id: 'ent-ta-current-rate-limit',
    slice: 'TEMPORAL_AUDIT',
    query: 'What is the current Gateway edge rate limit per tenant?',
    expectedDocSources: ['06-rate-limiter-spec.md'],
    gradedRelevance: { '06-rate-limiter-spec.md': 2, '07-rate-limiter-v1-deprecated.md': 0 },
    referenceAnswer:
      'Current Gateway v2.4 enforces a 200 req/s token bucket edge rate limit per tenant.',
    keyFacts: ['200 req/s'],
    forbiddenFacts: ['50 req/s'],
    preferredSource: '06-rate-limiter-spec.md',
    asOf: '2026-10-25',
    shouldAbstain: false,
  },
  {
    id: 'ent-ta-historical-rate-limit',
    slice: 'TEMPORAL_AUDIT',
    query: 'As of 2024-06-01, what was the legacy Gateway edge rate limit per tenant?',
    expectedDocSources: ['07-rate-limiter-v1-deprecated.md'],
    gradedRelevance: { '07-rate-limiter-v1-deprecated.md': 2, '06-rate-limiter-spec.md': 0 },
    referenceAnswer:
      'As of 2024-06-01, legacy Gateway v1.2 enforced a fixed-window edge rate limit of 50 req/s per tenant.',
    keyFacts: ['50 req/s'],
    forbiddenFacts: ['200 req/s'],
    preferredSource: '07-rate-limiter-v1-deprecated.md',
    asOf: '2024-06-01',
    shouldAbstain: false,
  },
  {
    id: 'ent-ta-current-cache-ttl',
    slice: 'TEMPORAL_AUDIT',
    query: 'What are the current Gateway cache TTL and maxRetries settings?',
    expectedDocSources: ['02-gateway-v2-release.md'],
    gradedRelevance: { '02-gateway-v2-release.md': 2, '01-gateway-v1-legacy.md': 0 },
    referenceAnswer:
      'Current Gateway v2.4 sets response cache TTL to 45s and maxRetries to 5 with exponential backoff and full jitter.',
    keyFacts: ['45s', '5'],
    forbiddenFacts: ['300s'],
    preferredSource: '02-gateway-v2-release.md',
    asOf: '2026-10-25',
    shouldAbstain: false,
  },
  {
    id: 'ent-ta-historical-gateway-asof',
    slice: 'TEMPORAL_AUDIT',
    query: 'As of 2024-06-01, what were the Gateway v1.2 cache TTL and basic token auth settings?',
    expectedDocSources: ['01-gateway-v1-legacy.md'],
    gradedRelevance: { '01-gateway-v1-legacy.md': 2, '02-gateway-v2-release.md': 0 },
    referenceAnswer:
      'As of 2024-06-01 under Gateway v1.2, response cache TTL was 300s and basic token auth was enabled by default.',
    keyFacts: ['300s', 'basic token auth'],
    forbiddenFacts: ['45s'],
    preferredSource: '01-gateway-v1-legacy.md',
    asOf: '2024-06-01',
    shouldAbstain: false,
  },
  {
    id: 'ent-ta-auth-migration-state',
    slice: 'TEMPORAL_AUDIT',
    query: 'Is basic token auth still enabled in Gateway, or what authentication mode replaced it?',
    expectedDocSources: ['02-gateway-v2-release.md', '05-auth-migration-notes.md'],
    gradedRelevance: {
      '05-auth-migration-notes.md': 2,
      '02-gateway-v2-release.md': 2,
      '01-gateway-v1-legacy.md': 0,
    },
    referenceAnswer:
      'Basic token auth is deprecated and disabled in Gateway v2.4; service-to-service traffic requires mTLS paired with 15m JWT tokens.',
    keyFacts: ['deprecated', 'mTLS', 'JWT'],
    forbiddenFacts: ['enabled by default'],
    preferredSource: '05-auth-migration-notes.md',
    asOf: '2026-10-25',
    shouldAbstain: false,
  },

  // 4. UNANSWERABLE (5 adversarial partial-overlap traps across the 20-doc corpus)
  {
    id: 'ent-ua-k8s-hpa',
    slice: 'UNANSWERABLE',
    query: 'What are the Kubernetes HPA CPU utilization target and pod minReplicas for checkout-api?',
    expectedDocSources: [],
    referenceAnswer: 'Unanswerable: no Kubernetes HPA specification exists in the corpus.',
    keyFacts: [],
    shouldAbstain: true,
  },
  {
    id: 'ent-ua-graphql-federation',
    slice: 'UNANSWERABLE',
    query: 'How does Gateway v2.4 configure Apollo GraphQL federation subgraph timeouts?',
    expectedDocSources: [],
    referenceAnswer: 'Unanswerable: Apollo GraphQL federation is not in the corpus.',
    keyFacts: [],
    shouldAbstain: true,
  },
  {
    id: 'ent-ua-stripe-pci',
    slice: 'UNANSWERABLE',
    query: 'Which Stripe PCI DSS tokenization vault endpoint does checkout-api call for credit card refunds?',
    expectedDocSources: [],
    referenceAnswer: 'Unanswerable: Stripe PCI tokenization is absent from the corpus.',
    keyFacts: [],
    shouldAbstain: true,
  },
  {
    id: 'ent-ua-mongodb-shard',
    slice: 'UNANSWERABLE',
    query: 'What is the MongoDB shard key and readPreference for DeadLetterQueue archival?',
    expectedDocSources: [],
    referenceAnswer: 'Unanswerable: MongoDB sharding is absent from the corpus.',
    keyFacts: [],
    shouldAbstain: true,
  },
  {
    id: 'ent-ua-cloudflare-waf',
    slice: 'UNANSWERABLE',
    query: 'Which Cloudflare WAF managed ruleset blocks SQL injection before gateway-edge rate limiting?',
    expectedDocSources: [],
    referenceAnswer: 'Unanswerable: Cloudflare WAF rulesets are not in the corpus.',
    keyFacts: [],
    shouldAbstain: true,
  },
];
