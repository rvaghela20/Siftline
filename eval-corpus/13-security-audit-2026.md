---
title: Security Audit & KMS Encryption Standard
updatedAt: 2026-10-01
authority: 0.93
tags: security, kms, soc2, mtls
---

# Security & Compliance Controls (2026)

## Encryption & Certificate Rotation

All `DeadLetterQueue` (`dlq_events`) payloads and backup snapshots use envelope encryption with `AES-256-GCM` keys managed in `AWS KMS`.
Service `mTLS` leaf certificates rotate automatically every 90 days via SPIFFE workload attestation (`SOC2` Type II control CC6.1).
