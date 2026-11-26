---
title: Incident Runbook — Failover & Replay
updatedAt: 2026-09-02
authority: 0.90
tags: runbook, redis, dlq
---

# Incident Response Runbook

## Redis Sentinel Failover

If the Gateway circuit breaker opens during primary database degradation, `Redis Sentinel` promotes a read replica within 8s and serves cached responses.

## DeadLetterQueue Replay

Write requests that fail after 5 retries are persisted to `DeadLetterQueue` (`dlq_events`). Operators replay drained payloads using `veritas-ops replay --batch 100` once health checks stabilize.
