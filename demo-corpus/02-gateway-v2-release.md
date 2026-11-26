---
title: Gateway v2.4 Production Spec
updatedAt: 2026-08-15
authority: 0.95
tags: gateway, production, auth, caching
---

# Gateway Configuration (v2.4 Current)

## Caching and Retries

Gateway v2.4 reduces the response cache TTL to 45s to prevent stale policy reads.
The upstream client now sets `maxRetries` to 5 using exponential backoff with full jitter.

## Authentication Mode

Basic token auth is deprecated and disabled in Gateway v2.4; all service-to-service traffic requires mTLS paired with short-lived JWT tokens.

## Circuit Breaker

When upstream error rates exceed 12% over a 30s window, the Gateway circuit breaker opens for 20s and routes fallback reads to `Redis Sentinel`.
