---
title: Postmortem INC-2026-09 — Redis Sentinel Quorum Hardening
updatedAt: 2026-09-10
authority: 0.91
tags: postmortem, redis, sentinel, quorum
---

# Redis Sentinel Split-Brain Prevention

## Quorum & Write Fencing

To eliminate split-brain promotions during network partitions, `Redis Sentinel` requires a `quorum` of 2 sentinels across 3 availability zones.
Primary nodes enforce `min-replicas-to-write` 1 and `min-replicas-max-lag` 5s so stale primaries refuse writes immediately.
