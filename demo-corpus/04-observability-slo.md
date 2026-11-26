---
title: Observability & Latency SLOs
updatedAt: 2026-10-12
authority: 0.85
tags: observability, slo, opentelemetry
---

# Service Level Objectives

## Latency Targets

Production Gateway v2.4 enforces a p99 latency SLO of 120 ms for authenticated read endpoints and 280 ms for write mutations.

## Tracing and Alerts

All spans are exported via OpenTelemetry OTLP gRPC to the collector cluster. Sustained p99 latency above 120 ms for 5 minutes triggers a Sev-2 PagerDuty alert.
