---
title: Auth Migration Notes — v1.2 to v2.4 mTLS & JWT
updatedAt: 2026-10-20
authority: 0.92
tags: gateway, auth, migration, mtls, jwt, dlq, opentelemetry
---

# Gateway Auth Migration (v1.2 to v2.4)

## Deprecation of Basic Token Auth

Gateway v1.2 relied on basic token auth enabled by default for internal service calls. As of Gateway v2.4, basic token auth is deprecated and disabled across all production routes. Every service-to-service call now requires mutual TLS (`mTLS`) paired with short-lived `JWT` tokens carrying a strict 15m TTL (`900s`).

## JWT Rotation and Key Distribution

Signing keys rotate automatically every 6 hours via the internal `JWKS` endpoint with a 20m grace window for active key ID (`kid`) validation. Gateway nodes reject expired caller `JWT` credentials beyond the 15m TTL and enforce `mTLS` peer identity verification on every connection.

## DeadLetterQueue Replay with JWT Rotation

Write requests persisted to `DeadLetterQueue` (`dlq_events`) often outlive the caller's original 15m `JWT` TTL before operators drain them. During `veritas-ops replay --batch 100`, the replay worker authenticates using a dedicated `mTLS` service identity (`spiffe://prod/dlq-replay`) and mints a fresh 15m `JWT` preserving the original `x-original-subject` and `x-dlq-event-id` audit claims.

## OpenTelemetry Audit Spans

Every `JWT` key rotation and `DeadLetterQueue` replay batch exports structured `OpenTelemetry` audit spans (`auth.jwt.rotate` and `auth.dlq.replay`) via OTLP gRPC to the collector cluster. Each audit span attaches `jwt.kid`, `mtls.spiffe_id`, `dlq.batch_size`, and `replay.status`, while replayed writes remain governed by the 280 ms write mutation p99 latency SLO.
