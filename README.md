# ModelFisher

Catch every **working free model** in your API subscriptions and serve them all through one [GoModel](https://gomodel.enterpilot.io) gateway.

ModelFisher probes each provider's API, filters to chat models, verifies they are free and callable, and writes the survivors into a GoModel gateway config (`config/config.yaml`) — then syncs them into your coding agents' configs (OpenCode, Goose, Qoder, MiniMax Code, Cline, Kilo Code) and ranks them by benchmarks.

## What it does

- **Fishes free models** from provider APIs (Groq, Gemini, OpenRouter, Cloudflare, Z.ai, ollama-cloud, and any OpenAI-compatible host) — probing each model, caching failures, resuming where it left off.
- **Builds virtual models**: `free` (all free chat models), per-provider pools, cross-provider family pools, benchmark-ranked pools (`aa-coding`, `aa-intelligence`), a `multimodal` pool, and harness-only pools.
- **Keeps free models even when their quota is spent** — a 429 naming a monthly/weekly/daily limit keeps the model declared and pooled.
- **Syncs agent configs** so every coding agent uses the gateway: OpenCode, Goose, Qoder, MiniMax Code, Cline, Kilo Code (+ Devin's air-gapped models.json).
- **Reloads the gateway** (`gomodel --reload`) after every config write, so a sync never leaves its output unread.
- **Optional AI discovery** (`--discover`): fishes for *new* free providers/campaigns beyond your registry, with typed Jev judgments and a human-readable TODO report.

## Quick start

```bash
# 1. Add your provider keys to .env (GROQ_API_KEY, GEMINI_API_KEY, ...)

# 2. Run a sync (probes every provider, builds config.yaml, syncs agent configs)
uv run modelfisher sync

# Or in Docker (canonical — keys come from .env via env_file):
docker compose run --rm modelfisher
docker compose up gomodel
```

Then point any OpenAI-compatible client at `http://localhost:8080/v1` with your `GOMODEL_MASTER_KEY`.

## Commands

```bash
uv run modelfisher sync              # full sync (providers + VMs + benchmarks + agents)
uv run modelfisher agents            # agent config sync only
uv run modelfisher benchmarks        # benchmark sync only
uv run modelfisher image "a fox in snow"   # draw one, through the gateway
uv run discover                      # sync + the optional AI discovery pass
uv run sync --providers groq,zai     # specific providers
uv run python scripts/sync.py --list-providers
```

## Configuration

**`scripts/sync_config.py` is the only file you edit.** It holds:

- `PROVIDERS` — the provider registry: GoModel built-ins, custom-named types, hardcoded models, or any OpenAI-compatible `base_url`. Optional keys per entry: `free_suffix`, `keyless`, `media`, `client_only`, `aggregate_vm_excluded`, `client_agents`, `expires`/`campaign` (self-removing temporary offers), `api_key_env`.
- `BENCHMARKS` — ranking sources (Artificial Analysis, arena's WebDev leaderboard via its CC-BY-4.0 dataset).
- `AGENTS` — which coding-agent configs to write, with per-agent options.
- `DISCOVERY`, `TYPESAFE`, `GATEWAY_RELOAD` — the optional AI pass, the Jev judgment routes, and gateway reload knobs.

API keys live in `.env` (`{NAME_UPPER}_API_KEY` convention, e.g. `CLOUDFLARE_API_KEY`), never in the repo.

## How a sync runs

1. **Provider sync** — fetch each provider's listing, filter to chat, probe every model (cache + resume; a spent *period* quota keeps the model).
2. **Cross-provider VMs** — families served by ≥2 providers get a pool.
3. **Benchmark sync** — rank pools best-first, switch strategy to `failover`.
4. **Image pools** — every pool gets an `-image` sibling holding only generators proven to draw (`--probe-images`).
5. **Agent config sync** — write the gateway into every configured client's config.
6. **Gateway auto-reload** — `gomodel --reload` inside the container, after every write.

## Docs

- **[AGENTS.md](AGENTS.md)** — the full project context: every design decision, measured behaviour, and gotcha.
- **[AI-REVIEW.org](AI-REVIEW.org)** — the review checklist (TODO tree) for anyone reading the code.