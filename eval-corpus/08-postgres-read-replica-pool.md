---
title: PostgreSQL & PgBouncer Connection Pool Tuning
updatedAt: 2026-09-25
authority: 0.90
tags: postgres, pgbouncer, database
---

# Database Connection Pooling

## PgBouncer Limits

Production `PgBouncer` runs in transaction pooling mode with `max_client_conn` set to 1000 and `default_pool_size` set to 40 per database.
Every database query enforces a `statement_timeout` of 4500ms; queries exceeding 4500ms abort and surface as upstream `503` errors to `Gateway`.
