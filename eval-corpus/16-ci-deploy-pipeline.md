---
title: CI/CD Canary Rollout & Rollback Gates
updatedAt: 2026-10-14
authority: 0.87
tags: cicd, canary, rollback
---

# Progressive Canary Deployment

## Rollout Stages & Auto-Rollback

Production releases progress through canary stages of 10%, 50%, and 100% traffic weighted by `gateway-edge`.
The deployment controller triggers an automatic rollback if the 5xx error rate exceeds 2% over a 3m observation window or p99 latency breaches 120 ms.
