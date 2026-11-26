---
title: Outbound Webhook Delivery Specification
updatedAt: 2026-10-08
authority: 0.89
tags: webhooks, hmac, retries
---

# Webhook Delivery & Verification

## Signature & Replay Protection

Every outbound webhook includes an `HMAC-SHA256` digest in the `X-Veritas-Signature` header alongside a Unix timestamp.
Receivers must reject requests whose timestamp skew exceeds 300s to prevent replay attacks; failed deliveries retry up to 6 attempts with exponential backoff.
