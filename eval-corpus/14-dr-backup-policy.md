---
title: Disaster Recovery & Backup Policy
updatedAt: 2026-09-28
authority: 0.90
tags: dr, backup, rpo, rto
---

# Disaster Recovery Objectives

## Recovery Targets

Tier-0 stateful stores enforce a Recovery Point Objective (`RPO`) of 5m and a Recovery Time Objective (`RTO`) of 15m.
PostgreSQL WAL segments and encrypted snapshots replicate continuously to `us-west-2` S3 buckets with 35-day retention.
