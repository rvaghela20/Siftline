---
title: Developer Local Onboarding FAQ
updatedAt: 2026-05-01
authority: 0.55
tags: onboarding, local-dev, faq
---

# Local Development Setup

## Docker Compose Sandbox

For local laptop testing only, `docker-compose.dev.yml` starts a single-node Redis instance on port 6379 and mocks JWT validation with a static dev secret.
Never apply local sandbox settings to staging or production `Gateway` deployments.
