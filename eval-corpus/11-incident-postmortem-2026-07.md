---
title: Postmortem INC-2026-07 — Cascading Retry Storm
updatedAt: 2026-07-22
authority: 0.88
tags: postmortem, retries, incident
---

# Postmortem INC-2026-07

## Incident Timeline

| Time (UTC) | Event |
| :--- | :--- |
| 14:02 | Primary DB experienced lock contention exceeding 4500ms `statement_timeout` |
| 14:05 | Legacy linear retries amplified traffic 3x before circuit breaker opened |
| 14:16 | Traffic stabilized after enabling full jitter backoff (`MTTR` 14m) |

## Corrective Action

Enabled exponential backoff with full jitter on `maxRetries` 5 and lowered circuit breaker threshold to 12%.
