---
title: Gateway v1 Legacy Architecture
updatedAt: 2024-03-10
authority: 0.50
tags: gateway, legacy, auth
---

# Gateway Configuration (v1.2 Legacy)

## Caching and Retries

In Gateway v1.2, the response cache TTL is set to 300s across all public endpoints.
Upstream requests use a default `maxRetries` limit of 3 with fixed linear backoff.

## Authentication Mode

Legacy Gateway v1.2 supports basic token auth, which is enabled by default for internal service calls.
