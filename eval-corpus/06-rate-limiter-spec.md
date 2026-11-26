---
title: Rate Limiter v2 Specification
updatedAt: 2026-09-18
authority: 0.94
tags: gateway, rate-limit, traffic
---

# Edge Rate Limiter (v2)

## Token Bucket & Sliding Window

Gateway v2.4 enforces an edge token bucket rate limit of 200 req/s per tenant with a 60s sliding window counter backed by `Redis Sentinel`.
Exceeding 200 req/s returns HTTP `429` with a `Retry-After` header calculated from remaining window tokens.
