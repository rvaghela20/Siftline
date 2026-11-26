---
title: Alerting & PagerDuty Escalation Matrix
updatedAt: 2026-10-15
authority: 0.90
tags: alerting, pagerduty, sla
---

# On-Call Escalation Matrix

## Severity SLAs

| Severity | Trigger Example | Ack SLA | Escalation Target |
| :--- | :--- | :--- | :--- |
| Sev-1 | Full outage or `Redis Sentinel` quorum loss | 5m | Incident Commander + Platform Lead |
| Sev-2 | Sustained p99 latency above 120 ms for 5m | 15m | Primary Service On-Call |
| Sev-3 | Non-critical `DeadLetterQueue` warning | Next business day | Owning Team Slack |
