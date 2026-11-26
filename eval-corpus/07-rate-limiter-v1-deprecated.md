---
title: Legacy Rate Limiter v1 Policy
updatedAt: 2024-02-14
authority: 0.45
tags: gateway, rate-limit, legacy
---

# Edge Rate Limiter (v1 Legacy)

## Fixed Window Cap

Legacy Gateway v1.2 uses a fixed-window edge rate limit of 50 req/s per tenant without `Retry-After` headers.
Exceeded requests drop immediately with HTTP `429` once the per-minute bucket fills.
