# HUMANS.md — modelfisher

A guide for humans navigating and developing this codebase. Written
2026-11-18 per the org-wide rule that every agent-developed repo
carries one.

## What this is

A "fisherman" that catches all working models in a user's API
subscriptions and writes them into a GoModel gateway config. It
probes each provider's API, filters to chat models, verifies they are
free/callable, and builds ranked virtual models. Output:
`config/config.yaml` (the GoModel config) + `probe_cache.json`
(probe results and resume state).

## Code map (one file per domain)

| File | Role |
|---|---|
| `sync_config.py` | Provider + benchmark + agent + discovery-source + TypeSafe model registry. The ONLY file users edit. |
| `sync.py` | CLI + phase orchestration, shared helpers (config I/O, sanitize, model-id normalization), gateway auto-reload after every config write. |
| `providers.py` | Provider domain: quirks (auth, fetch, filter, probe) and the sync pipeline (probe cache, resume, single-provider loop, HTTP-0 bulk retry, cross-provider VMs). No URLs. |
| `benchmarks.py` | Benchmark domain (Artificial Analysis etc.); field mappings live here. |
| `agents.py` | Agent domain: config sync for all clients (opencode, goose, ...). |
| `discovery.py` | OPTIONAL AI domain: fish for free providers/campaigns beyond the registry, using Jev for the judgments. Never loaded by a plain sync. Writes `discovery_report.org` at the project root (the leads as a human TODO list) + `config/discovery_report.json`; `--discover-apply` persists to `config/discovered_providers.json`. |
| `images.py` | Media domain: the `modelfisher image` CLI (caught generators or campaign media providers, over GoModel routes). |
| `Dockerfile`, `docker-compose.yml`, `uv.lock`, `scripts/` | The Docker + UV deployment lanes. |

## Invariants and gotchas

- `sync_config.py` is the user-editable registry; the other domains
  are not. Respect the split when adding providers.
- The probe cache is the resume mechanism: never invalidate it
  casually; a full re-probe costs real API calls.
- The optional discovery pass must stay optional — a plain `sync`
  never loads it (Jev dependency stays behind the flag).
- Docker + UV project: package management goes through `uv`, not
  pip; scripts under `scripts/`.
- The working tree may carry an unstaged deletion of `llm-chat.org`
  from an ongoing session; it is not this file's business.

## Developing

```sh
uv sync           # environment
uv run python sync.py --help    # the CLI
docker compose up # the containerized lane
```

Branch law: work lands on `ai/main`.
