---
title: Redis Cache Eviction & Negative Caching
updatedAt: 2026-08-29
authority: 0.86
tags: redis, cache, eviction
---

# Cache Memory & Negative TTL Policy

## Eviction & 404 Caching

`Redis Sentinel` cluster nodes allocate 16GB `maxmemory` using the `allkeys-lru` eviction policy.
Negative caching stores upstream `404` responses for a short 10s TTL to shield `PgBouncer` from repeated missing-key lookups.
