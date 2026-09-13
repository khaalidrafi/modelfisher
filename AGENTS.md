# LLMFisher — Agent Context

LLMFisher is a "fisherman" that catches all **working models** in a user's API subscriptions and writes them into a GoModel (`gomodel.enterpilot.io`) gateway config. It probes each provider's API, filters to chat models, verifies they are free/callable, and builds ranked virtual models.

## Architecture (4-file design)

| File | Role | User edits? |
|------|------|-------------|
| `sync_config.py` | Provider + benchmark + agent registry. **Only file users edit.** | ✅ Yes |
| `sync.py` | CLI + phase orchestration, plus the common helpers shared across domains (config I/O, sanitize, VM/list helpers, model-id normalization). | ❌ No |
| `providers.py` | Provider domain: quirks (auth, fetch, filter, probe) AND the provider sync pipeline (probe cache, resume, single-provider sync loop, HTTP-0 bulk retry, cross-provider VMs). No URLs. | ❌ No |
| `benchmarks.py` | Benchmark domain: sync (Artificial Analysis, etc.). Field mappings live here. | ❌ No |
| `agents.py` | Agent domain: config sync for all clients (opencode, goose, ...) — registry + per-agent syncers. | ❌ No |

**Output:** `config/config.yaml` (GoModel config) + `probe_cache.json` (probe results + resume state).

## Development Environment

**This is a Docker + UV project.**

- **UV**: Fast Python package manager and resolver (replaces pip/poetry)
- **Docker**: Containerized deployment
- **Scripts location**: `scripts/` directory
- **Run command**: `uv run llmfisher sync [args]` (or `uv run sync [args]`)
- **Dependencies**: Managed via `pyproject.toml` or `uv.lock`
- **Environment variables**: Passed via Docker env or `.env` file at runtime

### Running scripts with UV

**Preferred:** console scripts (installed into `.venv/bin` by `uv sync`/`uv run`):

```bash
uv run llmfisher sync              # full sync (providers + VMs + benchmarks + agents)
uv run llmfisher agents            # agent config sync only
uv run llmfisher benchmarks        # benchmark sync only
uv run sync --providers groq,zai   # `sync` alias runs the full sync
uv run llmfisher --help            # command overview
```

Standalone module runs also work (same code paths):

```bash
uv run python scripts/sync.py                      # full sync
uv run python scripts/sync.py --providers groq,zai # specific providers
uv run python scripts/sync.py --fresh              # ignore cache + start over
uv run python scripts/sync.py --cross-only         # rebuild cross-provider VMs only
uv run python scripts/sync.py --benchmarks         # benchmark sync only
uv run python scripts/sync.py --agents             # agent config sync only
uv run python scripts/sync.py --list-providers     # show configured providers
uv run python scripts/agents.py                    # agent config sync
uv run python scripts/benchmarks.py                # benchmark sync
```

All flags from the table below work with any of the above forms.

### Docker considerations

- API keys are injected as environment variables at container runtime
- `probe_cache.json` should be mounted as a volume for persistence across runs
- `config/config.yaml` is the output that GoModel gateway reads
- Container should have network access to all provider APIs

## Provider resolution logic (`sync_config.py` → `providers.py`)

`PROVIDERS` dict in `sync_config.py` supports 4 entry types:

1. **`"builtin"` dict** → GoModel built-in providers. Maps `name → API URL`. URLs are used ONLY for probing; NEVER written to config.yaml (GoModel knows them). Auth resolved via `BUILTIN_AUTH` in providers.py.
   Currently: `gemini`, `groq`, `openrouter`, `zai`.

2. **Entry with `"type"` key** → custom-named built-in. e.g. `"ollama-cloud": {"type": "ollama", "base_url": ...}`. `base_url` IS written to config.yaml.

3. **Entry with `"models"` key** → hardcoded models, NO API calls. (Currently unused — zai uses builtin entry instead.)

4. **Entry with NO `"type"` key** → defaults to `type: "openai"`. `base_url` required and IS written to config.yaml. e.g. cloudflare, opencode, bai, gmi.

Key env var convention: `{NAME_UPPER}_API_KEY` (e.g. `CLOUDFLARE_API_KEY`). Override via `"api_key_env"` key.

## Sync flow (order matters; orchestrated by `sync.py`)

1. **Provider sync** (`providers.py`) — probe each provider API (fetch → filter chat → probe).
   - Resume support: tracks `_sync_state` in `probe_cache.json`. On CTRL+C, saves state; next run resumes from last fully-synced provider.
   - `--start-over` ignores resume state. `--fresh` = `--ignore-cache` + `--start-over`.
   - `--all` is default when no flag given.
2. **Cross-provider VMs** — built ONCE after ALL providers complete (not per-provider).
3. **Benchmark sync** (`benchmarks.py`) — runs after cross-provider. Skippable via `--no-benchmarks`.
4. **Agent config sync** (`agents.py`) — runs after the config save. Skippable via `--no-agents`.

## Multimodal (image) detection

Two methods for building a `multimodal` virtual model:

1. **Metadata-based** (default when `--probe-multimodal` is passed): reads `input_modalities` from each provider's `/models` endpoint. Zero API calls, instant. Providers that don't expose this field get heuristic fallback (Gemini: name/description; Cloudflare: task/tags; Z.ai: hardcoded in `providers.py`).
2. **Brute-force** (`--probe-multimodal-all`): sends a tiny 2x2 PNG image request to every working model during the probe phase. Models returning 200 are confirmed multimodal. Expensive but definitive — catches models that metadata misses (e.g. Cloudflare's `llama-3.2-11b-vision-instruct`).

Both flags can be combined: metadata filters first, then brute-force fills in any gaps. Use `--probe-multimodal-all` alone to skip metadata and brute-force everything.

## Virtual model naming conventions

- **`free`** — global VM aggregating all free chat models from all providers.
- **`<provider>`** — per-provider VM (e.g. `gemini`, `groq`). NO `-free` suffix.
- **Cross-provider VMs** — marked with `[cross-provider]` in description. Built by normalizing model IDs (strip provider prefix, `:free`/`-free` suffixes, keep alphanumeric). Models present in ≥2 providers get a cross-provider VM.
- **Benchmark VMs** — e.g. `aa-intelligence`, `aa-coding`. Strategy: `failover`.

## Provider-specific quirks (`providers.py`)

- **Gemini**: `x-goog-api-key` header. Probe via `:generateContent`. 400/503 = rate_limited_but_free. 429 + `RESOURCE_EXHAUSTED` = paid. Filter excludes embedding/imagen/veo/tts/audio/video.
- **Groq**: Bearer auth. Filter excludes `whisper`.
- **OpenRouter**: Bearer auth. Filter keeps only models ending `:free` OR with `pricing.prompt == "0" && pricing.completion == "0"` (to avoid charging credits). Injects `openrouter/free` router into provider config (NOT into virtual models).
- **Cloudflare**: `/models` returns 405, so uses native `/client/v4/accounts/{id}/ai/models/search` for fetching. Account ID extracted from base_url. Rate-limit vs paid detected via error text fingerprints.
- **Z.ai**: Hardcoded models in `providers.py`. No API calls at all. `glm-4.6v-flash` is tagged multimodal (`input_modalities: ["text", "image"]`) in `providers.py`.

## Error handling

- `_extract_message(data)` — extracts human-readable message from API errors. Checks if string → return as-is. Else checks `error.message`, `errors[0].message`, `message`. NEVER dumps full error object.
- Transient codes `{408, 409, 425, 429, 500, 502, 503, 504}` → retry with exponential backoff.
- Permanent 4xx → cache failure, skip next run. Cache stored in `probe_cache.json` under `entries.<provider>.<model>`.
- `fetch_models` is wrapped in a retry loop in the provider sync loop (`providers.py`) to handle transient network/HTTP errors during the model listing phase.

## CLI flags (`sync.py`)

```bash
uv run python scripts/sync.py                      # default: sync all providers
uv run python scripts/sync.py --providers groq,zai # specific providers
uv run python scripts/sync.py --fresh              # ignore-cache + start-over
uv run python scripts/sync.py --reprobe            # re-sync all providers + bypass resume
uv run python scripts/sync.py --probe-multimodal   # build multimodal VM from provider metadata
uv run python scripts/sync.py --probe-multimodal-all  # brute-force probe every model with image
uv run python scripts/sync.py --start-over         # ignore resume state only
uv run python scripts/sync.py --ignore-cache       # re-probe cached failures
uv run python scripts/sync.py --clear-cache        # delete probe_cache.json
uv run python scripts/sync.py --cross-only         # rebuild cross-provider VMs only
uv run python scripts/sync.py --benchmarks         # benchmark sync only (no probing)
uv run python scripts/sync.py --agents             # agent config sync only (no probing)
uv run python scripts/sync.py --list-providers     # show configured providers
uv run python scripts/sync.py --no-benchmarks      # skip benchmark sync
uv run python scripts/sync.py --no-agents          # skip agent config sync
uv run python scripts/sync.py --dry-run            # preview without writing
uv run python scripts/sync.py --api-key KEY        # override API key for all providers
uv run python scripts/sync.py --timeout 30         # HTTP timeout per request
uv run python scripts/sync.py --retries 3          # max retries for transient errors
uv run python scripts/sync.py --retry-sleep 5.0    # base sleep between retries
uv run python scripts/sync.py --delay 0.5          # delay between probes
uv run python scripts/sync.py --cache-ttl 0        # TTL for cached failures (hours)
```

## Agent Config Sync (`agents.py`)

One script for all agent/client configs. Which agents get synced is configured via `AGENTS` in `sync_config.py` (one entry per agent; no per-agent scripts):

```python
AGENTS = {
    "opencode": {},                                # → ~/.config/opencode/opencode.jsonc
    "goose": {"set_default": True},                # → ~/.config/goose/custom_providers/gomodel.json
}
```

Goose options: `set_default` (bool), `default_model` (str), `store_secret` (bool, default True — stores `GOMODEL_MASTER_KEY` in goose's secrets.yaml from env or the project `.env`). Per-agent `output` (path) overrides the default.

**`DOTFILES_DIR`** (sync_config.py, e.g. `"$DOTFILES"`): when set, ALL agent configs are written to `DOTFILES_DIR/.config/<filename>` instead of `~/.config/...` — for Guix Home's `home-dotfiles-service`, which symlinks them into place (run `guix home reconfigure` to propagate). Opt an agent out with `"dotfiles": False` in its AGENTS entry to write it directly to `~/.config`. Unset/unresolvable env var → direct writes. GoModel's `config.yaml` is NOT affected — it always lives in the project's `config/` directory. Client-only providers (no-probe, e.g. opencode) and their VMs are excluded from agent model lists — those models only work inside their own client.

```bash
uv run python scripts/agents.py                    # sync all configured agents
uv run python scripts/agents.py --agents goose     # specific agents
uv run python scripts/agents.py --list-agents      # show implemented/configured agents
uv run python scripts/agents.py --dry-run          # preview only
```

sync.py runs agent sync after the config save (skip with `--no-agents`). Per-agent failures are reported and skipped — one broken agent config never crashes the sync.

## BENCHMARKS (`sync_config.py` → `benchmarks.py`)

`BENCHMARKS` dict. Key = benchmark name. Config holds `url`, `paginated`, `rankings` (list of ranking names), and `failover` (list of rankings that should create failover VMs — defaults to all rankings if omitted). Field mappings (ranking name → API field) live in `BENCHMARK_FIELDS` in `benchmarks.py`, NOT in config.

Currently: `"aa"` (Artificial Analysis) with rankings `["intelligence", "coding"]` mapping to `artificial_analysis_intelligence_index` and `artificial_analysis_coding_index`. Default failover: `["coding"]`.

### VM ranking (`VM_BENCHMARK_RANKING` in `sync_config.py`)

Maps list-based VM sources to a ranking spec `"<benchmark>-<ranking>"` (e.g. `{"free": "aa-coding"}`). After each benchmark sync, matching VMs get their targets reordered best-ranked-first and their strategy switched to `failover`. Unranked targets keep their original relative order at the end. Implemented in `apply_vm_rankings()` in `benchmarks.py`; runs inside `run_benchmarks()` (skipped in dry-run).

## Important constraints / gotchas

- NEVER write builtin provider URLs to config.yaml (GoModel knows them).
- Z.ai models are hardcoded — no API calls.
- OpenRouter probing must filter to free models FIRST to avoid charging credits.
- HTTP-0 (connection) failures are cached but NOT ignored: `bulk_retry_http0()` re-probes them in one pass after the provider sync (recovered models are added back to the provider entry + VMs; persistent failures keep their cache entry with a refreshed timestamp). Permanent 4xx (incl. 400) failures are cached and skipped.
- YAML output must be sanitized to prevent `&id`/`*id` anchor/alias spam.
- Expand env vars (`os.path.expandvars`) for probing but write UNEXPANDED `${VAR}` to config.yaml so it stays portable.
- The `free` VM and `<provider>` VMs use `round_robin` by default; VMs listed in `VM_BENCHMARK_RANKING` are switched to `failover` with benchmark-ordered targets. Benchmark VMs use `failover`.
- Legacy scripts (`cloudflare_sync.py`, `google_sync.py`, `groq_sync.py`, `zai_sync.py`, `common.py`, `openai_generic_sync.py`, `aa_sync.py`, `opencode_sync.py`) are superseded and should be deleted/ignored.
- `--probe-multimodal` and `--probe-multimodal-all` flags control multimodal VM construction (see "Multimodal detection" section above).
