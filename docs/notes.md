# llmcore notes

This service prioritizes first-token latency by sending a short, fast prefix from a small model and then streaming a full response from a larger model.

## Design intent

- Target: voice assistant UX where a sub-200ms acknowledgment matters.
- Strategy: small-model prefix + large-model continuation.
- Tradeoff: prefix quality is less important than timing.

## API surface

- `/v1/chat/completions` streams token chunks.
- `/metrics` exposes aggregate latency stats.
- `/metrics/reset` clears counters.

## Configuration

All runtime config is via environment variables in `.env.example`.
