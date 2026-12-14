# ModelFisher — Agent Context

ModelFisher is a "fisherman" that catches all **working models** in a user's API subscriptions and writes them into a GoModel (`gomodel.enterpilot.io`) gateway config. It probes each provider's API, filters to chat models, verifies they are free/callable, and builds ranked virtual models.

## Architecture (one file per domain)

| File | Role | User edits? |
|------|------|-------------|
| `sync_config.py` | Provider + benchmark + agent + discovery-source + **TypeSafe model** registry. **Only file users edit.** | ✅ Yes |
| `sync.py` | CLI + phase orchestration, plus the common helpers shared across domains (config I/O, sanitize, VM/list helpers, model-id normalization) and the gateway auto-reload that follows every config write. | ❌ No |
| `providers.py` | Provider domain: quirks (auth, fetch, filter, probe) AND the provider sync pipeline (probe cache, resume, single-provider sync loop, HTTP-0 bulk retry, cross-provider VMs). No URLs. | ❌ No |
| `benchmarks.py` | Benchmark domain: sync (Artificial Analysis, etc.). Field mappings live here. | ❌ No |
| `agents.py` | Agent domain: config sync for all clients (opencode, goose, ...) — registry + per-agent syncers. | ❌ No |
| `discovery.py` | **Optional** AI domain: fish for free providers/campaigns beyond `PROVIDERS`, using Jev for the judgments. Never loaded by a plain `sync`. | ❌ No |
| `images.py` | Media domain: the `modelfisher image` CLI — two routes from one command: a caught generator on GoModel's `/v1/images/generations` (`--target free-image`), or a campaign media provider on the `/p/{provider}/…` passthrough. Reads URLs, keys, models and expiry out of the registry and `config.yaml`. | ❌ No |

**Output:** `config/config.yaml` (GoModel config) + `probe_cache.json` (probe results + resume state). The optional discovery pass writes `discovery_report.org` **at the project root** (the leads, as a human-readable TODO list — where to claim the key and which page states the offer) plus `config/discovery_report.json`; only `--discover-apply` additionally persists finds to `config/discovered_providers.json` (merged into the provider registry by every sync).

## Development Environment

**This is a Docker + UV project.**

- **UV**: Fast Python package manager and resolver (replaces pip/poetry)
- **Docker**: Containerized deployment
- **Scripts location**: `scripts/` directory
- **Run command**: `uv run modelfisher sync [args]` (or `uv run sync [args]`)
- **Dependencies**: Managed via `pyproject.toml` or `uv.lock`
- **Environment variables**: Passed via Docker env or `.env` file at runtime

### Running scripts with UV

**Canonical (Docker):** `docker compose run --rm modelfisher <sync-flags>` — provider keys live in `.env`, which compose injects via `env_file`. The entrypoint prefixes `modelfisher sync`, so pass `--providers groq`, not `sync --providers groq`.

**Model loading is automatic:** every write path ends in `reload_after_write()` → `gomodel --reload` inside the container, so the gateway picks up new providers/VMs immediately. `--no-reload` skips it and prints the command to run manually. What still needs a manual `docker restart <gomodel>`: anything a reload does *not* re-read — `PORT`, `PID_FILE`, `GOMODEL_DEMO_MODE`, and environment changes not in `.env`.

**Local (UV) — same code paths, no gateway reload:**

```bash
uv run modelfisher sync              # full sync (providers + VMs + benchmarks + agents)
uv run discover                    # sync + the OPTIONAL AI discovery pass
uv run discover-login x            # sign x.com into modelfisher's own browser profile, once
uv run modelfisher agents            # agent config sync only
uv run modelfisher benchmarks        # benchmark sync only
uv run modelfisher image --list      # live media providers (campaigns still running)
uv run modelfisher image "a fox in snow"   # draw one, through the gateway
uv run sync --providers groq,zai   # `sync` alias runs the full sync
uv run modelfisher --help            # command overview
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
uv run python scripts/sync.py --list-typesafe        # per Jev route: key, names, and what answers
uv run python scripts/agents.py                    # agent config sync
uv run python scripts/benchmarks.py                # benchmark sync
```

All flags from the table below work with any of the above forms.

### Docker considerations

- **`scripts/` is bind-mounted at `/app/scripts`, so the container loads the live
  code.** The `COPY scripts/` in the Dockerfile remains — it makes the image
  self-contained — but the bind overlays it, and the installed CLI imports from
  `/app/scripts` (`docker compose run --entrypoint python modelfisher -c "import
  scripts.cli; print(scripts.cli.__file__)"` → `/app/scripts/cli.py`). So an edit
  to `providers.py` takes effect on the next `docker compose run` with **no
  rebuild**. The rebuild only costs the layer where `pyproject.toml`/`uv.lock`
  changed (~50 s here for an unchanged dependency set).
  **This mount is not cosmetic, and it is the reason a fixed bug can look alive:**
  without it the container runs whatever `COPY` captured at build time. Measured
  2026-10-11 — the image was built 01:21, `providers.py` was edited 10:32, and a
  10:40 `compose run` re-wrote the `opencode` client-only VM that the 10:32 code
  existed to prune, so the prune looked broken (source string `All opencode
  models (client-only, unprobed)` matched no code in the tree, because it was
  written by the old shape). Verify with a one-liner before trusting any
  "the fix did not work" reading:
  `docker compose run --rm --entrypoint python modelfisher -c "import sys; sys.path.insert(0,'/app/scripts'); import providers; print(providers.__file__)"`
  should say `/app/scripts/providers.py`, and a marker function dropped into that
  file should appear — both confirmed on the mounted setup.
- API keys are injected as environment variables at container runtime
- `probe_cache.json` should be mounted as a volume for persistence across runs
- `config/config.yaml` is the output that GoModel gateway reads
- Container should have network access to all provider APIs
- `/var/run/docker.sock` is mounted `:ro` so a container-run sync can reload the gateway it
  just configured (see "Gateway auto-reload"); no `docker` CLI exists in that image.

## Provider resolution logic (`sync_config.py` → `providers.py`)

`PROVIDERS` dict in `sync_config.py` supports 4 entry types:

1. **`"builtin"` dict** → GoModel built-in providers. Maps `name → API URL`. URLs are used ONLY for probing; NEVER written to config.yaml (GoModel knows them). Auth resolved via `BUILTIN_AUTH` in providers.py.
   Currently: `gemini`, `groq`, `openrouter`, `zai`.

2. **Entry with `"type"` key** → custom-named built-in. e.g. `"ollama-cloud": {"type": "openai", "base_url": ...}`. `base_url` IS written to config.yaml.
   **The `type` you declare is a cost the gateway pays, so check it against the gateway log.**
   Declared as `"ollama"`, GoModel enriches the provider with ollama's *native* `/api/show` once
   per model, **sequentially**, inside one **hardcoded 30 s** deadline (`ollama.go:206`/`:211` and
   `registry_init.go:687`/`:728` at the deployed commit `0866628`), and errors are neither cached
   nor surfaced. Measured on this account: the 09:30Z boot emitted bursts of
   `context deadline exceeded` WARN lines (five inside ~1 ms — the signature of a shared ctx that
   had already expired) and the registry init ran the full 30 s, twice. Re-declared as
   `"openai"` the same gateway registers `name=ollama-cloud type=openai` and logs
   `model registry initialized providers=12 failed_providers=0` **165 ms** after `providers
   resolved`, with **zero** `/api/show` or deadline lines — and the models still work: `/v1/models`
   lists all 7 `ollama-cloud/*` ids and a chat call answers `PONG` in 1.13 s (`finish_reason:
   stop`). modelfisher's own listing/probe path is **identical** for the two types
   (`fetch_models` special-cases only `gemini`), so the field changes nothing but the type string
   in `config.yaml` — which is exactly why it is pinned by a test
   (`test_campaign.py::test_ollama_cloud_is_declared_openai_not_ollama`) rather than left as a
   label preference.

3. **Entry with `"models"` key** → hardcoded models, NO API calls. Each model is written as `{id, description}` plus its `metadata` block verbatim (GoModel's config metadata layer — `metadata.modes` is what advertises a model on `/v1/models` as `image_generation` instead of `chat`). Used by `gmi-image` below, and by zai (`ZAI_HARDCODED_MODELS` in providers.py).

4. **Entry with NO `"type"` key** → defaults to `type: "openai"`. `base_url` required and IS written to config.yaml. e.g. cloudflare, opencode, bai, gmi.

Key env var convention: `{NAME_UPPER}_API_KEY`, with a `-` in the provider name
becoming `_` (`ollama-cloud` → `OLLAMA_CLOUD_API_KEY`). Override via `"api_key_env"`
key — **and only when the variable really exists**: an override naming a variable
nobody sets does not fail loudly, it makes the provider *vanish*. `sync_provider`
prints `⚠️ <ENV> not set, skipping.` and writes nothing, then the "no working
models" path (providers.py, `purge_provider_references`) deletes the entry a previous
run left in `config.yaml`, so the provider disappears from the gateway and stays
gone. Measured: `ollama-cloud` carried `"api_key_env": "OLLAMA_API_KEY"` while `.env`
defines `OLLAMA_CLOUD_API_KEY` (57 chars, injected into both services by
`env_file`), and the sync's whole ollama output was that one skip line. The fix was
to **delete the override** and let the convention name it —
`test_campaign.py::test_ollama_cloud_asks_for_the_key_env_the_convention_gives` keeps
that honest. Same trap on the benchmark side: `{NAME_UPPER}_API_KEY` per source.

**A host that needs no credential at all is the other half of that rule, and it is a
feature, not an accident**: `"keyless": True`. Some free endpoints answer with *no*
key — kilo.ai states it ("The gateway allows unauthenticated access for free models
only. Anonymous requests are identified by IP address and are subject to rate
limiting (200 requests per hour per IP)"), and measured 2026-10-04 the same held for
vlm.run, uncloseai and llm7.io. Before the flag such a provider was **deleted for
having no key**: the skip line wrote nothing, and the no-working-models purge then
dropped the entry. Four rules hold it together (`test_sync.py::TestKeylessProvider`):

- `_headers()` sends **no auth header** for an empty key. `{"Authorization":
  "Bearer "}` is not "no credential" — it is a token, and a host that validates it
  answers 401. This exact mistake made an earlier sweep report these hosts as
  *not* keyless, so "absent, not empty" is a test, not a comment.
- The gate is `not api_key and not prov.get("keyless")` in the three places that
  ask (no-probe, probed, `bulk_retry_http0`). Keyless skips the *credential*, never
  the *probe*: llm7.io serves callable and auth-required ids in one listing, so
  only a probe sorts them.
- The config block **omits `api_key`** (`_api_key_field(prov)`, used by all four
  entry builders) instead of writing `${KILO_API_KEY}` for a variable nobody sets —
  the same empty-token mistake one layer up. `key_env` is still resolved by
  convention, so declaring the key later opens the metered lane with no code edit.

**The declared `type` is a gate, not a label, and the gateway decided it — not the
docs.** GoModel names `KILO_API_KEY` for its native `kilo` type, so a keyless block of
that type is refused at load. Measured 2026-10-04: `providers:["kilo"]` came back as
`configured providers skipped: credentials or base_url did not resolve`, `/v1/models`
listed **0** kilo models, and a call answered `400 unsupported model`. The *same*
`base_url` declared as `vllm` — one of the five types GoModel documents as needing no
API key (vLLM, ollama, SGLang, llama.cpp, llm-d) — registered
(`provider registered name=kilo type=vllm`), listed 17 models, and
`kilo/kilo-auto/free` answered **200**. So `kilo` keeps its **name** (the gateway's own
provider id, so the `KILO_API_KEY` convention matches and declaring a key later opens
the metered lane with one edit: drop `"keyless"`, put `"type": "kilo"` back) while its
**type** is a keyless one. `test_the_declared_type_is_one_gomodel_registers_without_a_credential`
pins that pairing for every keyless entry, because a wrong type fails silently — the
provider is simply not there.

Its `"free_suffix": "free"` is deliberately not `":free"`: measured on the live listing,
401 ids, 17 end in `free` and only 15 in `:free` — the two auto routers
(`kilo-auto/free`, `openrouter/free`) are free but carry no colon, and the filter is
an `endswith` test.

Optional keys on any entry: `"media": True` (a generator, not a chat model), `"keyless": True` (needs no credential — the key env is still named, just never required), `"expires": "YYYY-MM-DD"` + `"campaign": "label"` (a temporary free offer), `"free_suffix": "-free"` (the listing states its own free ids — cut by the suffix, probe nothing — **and the cut applies to the generator half too**, see below), `"client_only": True` (those ids answer only inside their own client) and `"aggregate_vm_excluded": True` (the gateway reaches them, but only through their own VM — never a shared pool). See below.

## Temporary campaigns and media providers (`providers.py`)

Two small concepts that share one code path, for offers like GMI Cloud's
"Hy Image week" that end on a fixed date:

- **Campaign** — `"expires"` is the *inclusive last valid day*, compared as UTC
  **dates** (never datetimes, so a time-of-day can't flip the answer).
  `campaign_expired()` / `campaign_days_left()` / `campaign_label()` implement it;
  `resolve_all_providers()` is the single choke point: an expired entry is dropped
  from the registry with one printed line, and the existing stale-provider purge
  then removes it from config.yaml, every VM and the probe cache. Nothing needs
  to be remembered or unset by hand. An unparseable `"expires"` warns and is kept
  — a typo must never silently delete a provider.
- **Media provider** — `"media": True` means the models never answer
  `/v1/chat/completions`. `is_media()` feeds `is_vm_excluded()`, which every
  chat-only pool already asks (free VM, per-provider VM, cross-provider,
  benchmark, and both agent-config builders in agents.py). A media provider
  gets its `providers.<name>` entry — allowlist mode needs the model declared —
  but no VM and no client model list. `sync_provider` prints the passthrough
  route to use.

GoModel reaches such a model through its **passthrough API**:
`{gateway}/p/<provider>/<suffix>`, where GoModel appends everything after
`/p/<name>/` onto that provider's configured `base_url`. So `gmi-image`'s
`base_url` is GMI's media host (`https://console.gmicloud.ai/api/v1/ie/requestqueue/apikey`)
and the calls are `POST /p/gmi-image/requests` + `GET /p/gmi-image/requests/<id>`.
`/v1/images/generations` cannot be used: it forwards OpenAI's request shape
verbatim, and GMI wraps the model's own arguments in a `payload` object.
Passthrough is beta: no failover, guardrails or caching, and the reply is the
provider's own JSON.

That campaign was extended by a week — `gmicloud.ai/hy-week` still printed
`2026.09.25 – 2026.10.01` when it was re-read on 2026-10-04, and the user's notice
put `"expires"` to `2026-10-08`. **Both claims are on the record because neither
was silently preferred**: a draw on 2026-10-04 answered `402 "Insufficient credits.
Please add more credits to your account."` through the gateway *and* with
`--direct` against `console.gmicloud.ai` — so GMI is billing this account, not
GoModel refusing the passthrough. If the console's offer is re-claimed the date
below pays off; if the 402 stands, the page was right and the entry should go back
to `2026-10-01` (the purge then removes it from config.yaml, every VM and the
cache). The model `description` repeats the day, because that is what a client
shows; `test_gmi_image_description_states_the_expiry_the_sync_enforces` fails if
the two drift apart.

**`images.py`** is the user-facing half: `uv run modelfisher image "prompt"`
(lists live media providers with `--list`, reads everything out of
`sync_config.py`, defaults to the gateway and supports `--direct` to skip it).
`scripts/test_campaign.py` covers expiry arithmetic, the registry filter, the
media gates, the agent-config exclusions and the CLI's request shape.

The Emacs half lives outside this repo, in `$DOTFILES/.emacs.d/personal/hy-image.el`
(see "Recent Session Learnings" below): same passthrough, asynchronous, plus a
gptel tool.

## Listing-declared free tiers, and the two ways to confine a provider (`providers.py` → `agents.py`)

These are registry data in `sync_config.py`, not names in a code set, because each
is a fact about an *offer* that no listing response can be inferred from:

- **`"free_suffix": "-free"`** — the provider states which of its own ids are
  free, so `get_no_probe_filter()` cuts the listing by that suffix and
  `is_no_probe()` skips the model-by-model probe entirely. `tokenharbor` uses `":free"`,
  `kilo` uses `"free"`. **The suffix is a statement about PRICE, not modality, so it
  cuts the generator half of `split_models()` too** — the first kilo sync proved what
  happens otherwise: the cut was applied only to `chat_models`, so all 11 of kilo's
  *paid* generators (`google/gemini-3-pro-image`, `openai/gpt-5-image`, even the
  router `openrouter/auto`) were declared with `modes: [image_generation]` and pooled
  as if free, i.e. offered for a draw that bills. OpenRouter could never hit this: its
  generator test is a price check (`openrouter_image_is_free`), not a suffix.
- **`"client_only": True`** — the caught ids answer **only inside their own
  client**. A client-only provider gets: its `providers.<name>` block in
  `config.yaml` (allowlist mode still checks the `model` field of a chat body),
  **no VM at all** — not even its own `<name>` one — no place in
  `free`/cross-provider/benchmark pools, and no entry in any client's model list.
  The no-probe branch also *prunes* a stale `<name>`/`<name>-agent` VM left by an
  older run and clears its targets from `free`, so a config written before the
  rule heals itself on the next sync. `agents.py` writes them into that client's
  own config instead (see the OpenCode section below).
- **`"aggregate_vm_excluded": True`** — the gateway *can* reach these models, but
  the user kept them out of the shared pools: the provider gets its own `<name>`
  VM, and nothing more. No `free` target, no cross-provider pool, no benchmark
  pool, no `-image` generators pooled, and `apply_vm_rankings` never sees it.
  `put_in_free_vm()` is the one helper that writes `free`, so all three sync flows
  (hardcoded, no-probe, probed) apply the flag identically.

Four predicates, four questions — do not collapse them:

| Predicate | Question | OpenCode today |
|---|---|---|
| `is_vm_excluded()` | may this be named in an aggregate pool? | True → isolated in its own VM |
| `is_client_excluded()` | may any chat client be offered it? | False → callable through the gateway at all |
| `client_may_offer(name, agent)` | may *this* client name it? | `"client_agents": ["opencode"]` → Goose/Qoder never see `opencode/*` |
| `is_no_probe()` | should the listing be trusted over a probe? | True (`free_suffix`) |

- **`"client_agents"` is the fourth question, and `is_client_excluded()` cannot ask
  it.** `is_client_excluded()` is about *any* client, so Zen passes — the gateway
  really does serve `opencode/*` — while upstream confines that free tier to the
  OpenCode client ("OpenCode's free tier can only be used from within OpenCode",
  measured as a 403 on 6 of 7 caught ids). Naming it in Goose or Qoder is therefore
  a list whose every first call fails. `client_may_offer()` answers per-client: no
  `client_agents` key means no restriction (every older entry behaves as before), and
  **an absent `agent` argument refuses a restricted provider**, so a caller that
  forgets to say who is asking cannot re-open the leak. It is applied at the three
  places a model list is built (`collect_model_ids`, `build_gomodel_provider`, and
  the Goose list), each of which now takes the agent name. Measured after the fix:
  OpenCode's two configs carry 134 models and Goose/Qoder carry 124 — the 10-model
  difference is exactly Zen's scoped ids, and no `opencode` name remains in either.

- **OpenRouter stays in code** (`NO_PROBE_PROVIDERS = {"openrouter"}`): its free
  test is a *price* check (`:free`, or a zero prompt+completion) that `filter_chat`
  already applies to its listing, so it needs no extra filter — only the decision
  not to probe. Its entry is a bare string under `"builtin"`, so there is no dict
  to put a key on anyway.

### OpenCode Zen: from client-only to a gateway-routed isolated VM

Declared `"opencode": {"base_url": "https://opencode.ai/zen/v1",
"free_suffix": "-free", "aggregate_vm_excluded": True}`. Zen is OpenCode's built-in
provider (docs: model ids are written `opencode/<model-id>`, the key comes from
`opencode.ai/auth` → `OPENCODE_API_KEY`, credentials via `/connect` into
`~/.local/share/opencode/auth.json`). The user asked for the models to reach
OpenCode **through the gateway**, isolated in the `opencode` VM, so `client_only`
was dropped — and the sync was run live to see what that actually buys:

```
longcat-2.5-preview-free           403   mimo-v2.6-flash-free              403
mimo-v2.5-free                     403   muse-spark-1.2/1.3-contributor-free 403
nemotron-3.5-lightning-free        403   space-bunny-free                  200 pong
```

Zen's own answer for six of the seven caught ids is **"OpenCode's free tier can
only be used from within OpenCode"** — so the `client_only` declaration this
replaced was accurate data, not a guess, and a `round_robin` over the isolated VM
currently fails 6 calls out of 7. `space-bunny-free` is the one id the gateway
route serves. Two docs facts still shape the output and both were read from
`opencode.ai/docs/zen` rather than inferred:

1. **Each Zen model has its own endpoint and its own AI SDK package** —
   `/v1/responses` + `@ai-sdk/openai`, `/v1/messages` + `@ai-sdk/anthropic`,
   `/v1/models/<id>` + `@ai-sdk/google`, `/v1/chat/completions` +
   `@ai-sdk/openai-compatible`. That is why `build_zen_provider()` (the
   `client_only` branch, still supported and still tested) writes **ids only** and
   no `npm` / `options.baseURL`: OpenCode already knows the table.
2. **`enabled_providers` is an allowlist** ("when set, only the specified providers
   will be enabled and all others will be ignored"). So `sync_opencode` appends
   `ZEN_PROVIDER_ID` only to an allowlist the user already wrote, and never
   invents one — inventing one would silently disable every provider the user has.

Two exclusions that apply on **both** routes, because Zen's `/v1/models` answers
only `{created, id, object, owned_by}` — no modality, no endpoint, so *for this one
listing the name is the only evidence there is* (measured: 84 rows, 11 of them
`-free`):

- `is_systemone_model()` (`jev*`) — docs list `Jev 1.13 Free` at
  `https://opencode.ai/zen/v1/systemone`, a decision API, not a chat route. Now cut
  in `filter_chat` itself, so a System One id never reaches `config.yaml`, a VM or
  any client's list (measured live: `opencode/jev-1.13-free` → `404 unsupported
  model`, because it is no longer declared at all).
- `is_image_model()` — a generator is pooled only in `-image` pools, same rule as
  everywhere else.

`scripts/test_sync.py::TestSyncOpencodeZen` is the spec for the `client_only`
branch (block shape, allowlist interaction, both exclusions, the stale-block
prune); `TestOpencodeGatewayRouted` and the `TestSyncProviderNoProbe` flag matrix
are the spec for the `aggregate_vm_excluded` branch.

## Image-generation models: detection, `-image` pools, the images endpoint

Until this feature modelfisher caught *chat* models only, and a generator was
reachable solely by hand-declaring a media provider and calling it through the
passthrough above. Provider listings do report generators — Gemini lists
`gemini-3-pro-image`, Cloudflare lists `@cf/.../flux-1-schnell`, a proxy lists
`gpt-image-2` — so the sync now sees them too. Three rules hold it together, and
`scripts/test_image_models.py` (92 tests) is their spec.

**1. Detection reads *output* capability, never input.** `is_image_model()` asks
one question: does this model emit images? A model that *accepts* images is a
vision chat model and belongs in the `multimodal` VM — the two are one substring
apart, which is why both shapes stay in every test. Evidence order:
`metadata.modes` (what a user declares in `sync_config.py`) → the provider's own
`output_modalities` → the endpoint list (`supported_endpoint_types` containing
`image-generation`, the OpenAI endpoint's own name) → a name read, and the name
read lives in the three fetchers, *not* in the predicate: a declared
`output_modalities: ["text"]` on a model called `image-captioner` must win.
`_fetch_gemini` needs the name read because the native listing carries no modality
field at all; `_fetch_cloudflare` reads `task`'s **right-hand side**
(`Text-to-Image` generates, `Image-to-Text` is chat) rather than matching
"image"; `name_says_image_generation()` matches a known generator family
(`imagen`, `flux`, `cogview`, `dall-e`, `hy-image`, …) or an `image`/`img` token
followed only by qualifiers (`-preview`, `-2`, `-exp`).

**2. A generator leaves the chat pipeline entirely.** `split_models()` is the one
gate: `filter_chat()` drops `is_image_model()` entries first, so a generator is
never probed *as a chat model* (the only probe that means anything for one *is* a
real draw, which costs the picture — see rule 4), never a chat-VM target, never in
`free`/per-provider/cross-provider/benchmark pools, and never in a client's model
list. Both `sync_provider` flows
that fetch a listing (`probed`, `no-probe`) add the generators to
`providers.<name>.models` with `model_config_entry()` stamping
`metadata.modes: ["image_generation"]` — the field that makes `/v1/models`
advertise it as an image model instead of a chat one — while `vm_models` stays
chat-only. A provider whose *only* catches are generators gets no `<name>` VM and
is dropped from `free`. `gmi-image` (a declared media provider) is unchanged:
passthrough, never pooled, because `is_media()` → `is_vm_excluded()`.

**3. Every pool gets an `-image` sibling, and nothing without the suffix holds a
generator.** `build_image_vms(config, cache)` runs once after benchmarks (sync step 3b)
and reads only the finished `config.yaml`, mirroring `build_cross_provider_vms` — but
it pools only what rule 4 has proven, through `poolable_image_models(config, cache)`.
It runs on every path that can create or rewrite a pool, so no pool is ever left
without its sibling: the main sync, `--cross-only`, `sync --benchmarks`, and
`benchmarks.py`'s own CLI.
Rule: a VM named `X` gets `X-image` holding the generators of the providers `X`
draws from — `free-image`, `<provider>-image`, `multimodal-image`,
`aa-intelligence-image`, `aa-coding-image`, … Pools named after a model family
(the `[cross-provider]` ones) are the exception and are rebuilt from the families
that **two or more providers serve as generators** (normalizing ids exactly the
way the chat builder does), because copying a chat family's provider set onto an
image pool would name flux `gpt-oss-120b-image` — a pool that says something
false. Naming consequence to expect: a family already called
`gemini-2.5-flash-image` yields `gemini-2.5-flash-image-image`; the suffix is the
invariant, not cosmetics, so a second one is never invented for looks. A pool with
no generators is not created, and a sibling whose generators disappeared is
pruned — but never a name matching a declared provider (`gmi-image` is a
provider, not a pool). **A declared provider's name is authoritative, and that is
one rule read from three places**: `pool()` inside `build_image_vms` refuses to
write a pool over it and prints the skip (so a user is never left hunting a missing
pool in `config.yaml`), `images.py → choose_target` sends a name that is both a
media provider and a stale pool to the **passthrough** (the route that actually
answers for it), and `image_pool_violations()` exempts a provider's own VM from the
chat-in-`-image` direction (provider `x-image` legitimately has a per-provider
CHAT VM called `x-image`) while still flagging a generator inside it. The shape
this caught: `sync_config.py` declares `gmi-image`, so provider `gmi` with a caught
generator wanted the sibling `gmi-image` — which would have hijacked the very name
the campaign's passthrough is typed with. **Strategy is `round_robin`, not `failover`**, including
for benchmark siblings (which inherit the *provider set*, never a ranking — AA
scores no image model here): GoModel's own image docs say the images endpoints
have no failover, no guardrails and no response cache, and that modes/categories
"drive dashboard grouping only — routing never blocks on them". So a generator in
a chat pool would be forwarded to `/v1/chat/completions` by the gateway without
complaint; **the only guard is the one modelfisher builds**, and it is checked, not
just enforced: `image_pool_violations()` runs at the top of `save_config`
— the one write choke point — and prints an `invariant broken` list naming each
offender rather than trusting any builder.

**4. A generator is pooled only after it has actually drawn.** What a listing
declares is *modality*; what makes a pool usable is a picture. `verify_image_models()`
(`providers.py`, opt-in `--probe-images`) posts one small draw per declared generator
to **`{gateway}/v1/images/generations`** — through the gateway, never the provider's
own API, because the gateway is what a client calls — and files the verdict in
`probe_cache.json` under a top-level `"images"` tree (deliberately *not*
`entries.<provider>`, where `bulk_retry_http0()` would re-probe a `status == 0`
record as a CHAT model and could add a generator to a chat pool).
A verdict is only a pass when the **reply carries a URL or base64 image**: a 200 that
answers text is a failure, and a refusal is never retried (a retry is a second draw,
and a second draw on a metered model is a second charge). `IMAGE_VERDICT_TTL_HOURS =
24 * 30` because a free model can go paid and a paywalled one can join a free tier —
a month is long enough that an ordinary run spends nothing, short enough that a
change is caught without a rebuild; `--ignore-cache` re-asks.
The probe runs **after** `reload_after_write()` (`sync.py → image_probe_phase`),
because allowlist mode checks the `model` field of an image body against what the
gateway has actually *read*: probe first and a working generator is filed as broken.
Unproven generators stay **declared** (so the route works the day the account or the
gateway changes) and simply hold no pool; `modelfisher image --list` prints each one
with the HTTP status and the provider's own sentence, and a typed `--target` that
exists but has never drawn says so rather than looking like a typo.

**Measured 2026-10-09, and it is the reason this rule exists**: the 19 generators the
first version of the feature pooled — every one of them chosen by a name read, on a
route GoModel documents as having **no failover** — answered `400`/`429`. 10 were
`cloudflare` `{"code":7000,"message":"No route for that URI"}` (GoModel has no
Workers-AI image translation at all: the generators draw on Cloudflare, the gateway
cannot forward them), 8 were `gemini` `429 "You exceeded your current quota, please
check your plan and billing details … generate_content_free_tier_requests, limit: 0"`
(a **paywall**, previously mis-filed by the chat rule as "free but quota spent"), 1 was
`bai` `400 credit insufficient balance: balance=0 required=107056`. So
`--probe-images` drew 19 and proved 0, `config.yaml` now holds **0 `-image` pools and
19 declared generators**, and every refusal cost nothing (a `limit: 0`, a `balance=0`
and a no-route all answer before any picture is made) — which is also why none of them
belongs in a pool. **Honest bottom line for this account today: there is no working
free image route on this gateway** (`gmi-image` expired 2026-10-08 and was purged).
Two consequences for the reader, both measured the same day: GoModel wraps an upstream
error as the `message` *string* of its own error object, so the provider's sentence is
two JSON layers down (`error_detail()` unwraps it — `verdict_message` otherwise showed
escaped JSON where it should have said "No route for that URI"); and a recorded refusal
is truncated at 500 chars, which can cut that JSON in half, so `draw_once()` extracts
the sentence *before* storing rather than saving bytes to be parsed later.

**Endpoint and CLI.** `POST {gateway}/v1/images/generations` with an OpenAI-shaped
body (`model`, `prompt`, plus any provider field forwarded verbatim; no `stream`
— the docs answer 400 for it). A **virtual model name works on this route**, so
`--target free-image` round-robins the caught generators. `images.py` now serves
two routes from one command: `--list` prints both, `--target` picks (a pool, a
provider → its pool, a `provider/model`, or a media provider), and the media
passthrough branch is preserved untouched. `--direct` refuses for a caught model
— only the gateway knows a builtin provider's URL. A `--reference` must be a URL
the *provider* fetches on **either** route (`check_references()` is called by both
`draw_through_gateway` and `generate`); a local file is refused with a pointer to
`/v1/images/edits`, which is the multipart route.

**`choose_target` reads a typed name strictly, and says so.** Order matters and
each step is a refusal to guess: a media provider wins its own name (before any
pool, so `--target gmi-image` keeps meaning the passthrough that works even if a
`config.yaml` written before the pool guard holds a `gmi-image` pool); a
`--target <provider> --model <id>` pair means **that one model**, checked before
the bare provider name resolves to its pool, because otherwise `--model` was
silently dropped; a `--model` with no `--target` is refused outright (a bare id
names no provider, and defaulting to `free-image` would be a command that lied);
an unknown name is printed back with every name that does exist. `--json` prints
the raw reply on **both** routes (it used to be honoured only on the passthrough).
`--seed 0` is sent as a seed on both routes — `if seed:` threw away exactly the
value that pins a run. A response that is not JSON, or a poll whose GET failed,
is a `SystemExit` naming the status and a body snippet, never a traceback; so is
`--out` naming a directory or a path whose parent is a file. `reply_image_url`
trusts no shape: `"outcome": "queued"` is no picture, and a `media_urls` entry
that is a bare URL string is still one.

**Free-tier discipline applies to the image too.** OpenRouter *bills* image output
even on a `:free` id, so `openrouter_image_is_free()` keeps a generator only when
its `pricing` block is **a non-empty object, names an image price**
(`IMAGE_PRICE_KEYS` = `image` / `image_output`) **and every field is zero** —
`"-1"` (unpublished), a missing block and a block stating only prompt/completion
are all refused, because silence about a price is not evidence of a free one, and
an all-zero chat price says nothing about a draw. A `pricing` that is not an
object (a listing answering `"pricing": "0"`) is refused too rather than raising
`AttributeError` inside `split_models` — which runs on the sync's main path, where
`sync.py` catches nothing but KeyboardInterrupt, so one bad row used to abort the
whole run with no config written. Measured: every OpenRouter image model is paid,
so OpenRouter contributes none.

Measured live (canonical `docker compose run`; the scripts/ bind means no rebuild is
needed for a code change — see Docker considerations):

```
  🖼  10 image model(s) — declared for /v1/images/generations, kept out of chat, not probed
  `-image` virtual models: 30 model(s) pooled, kept out of every chat pool
  ✅ goose: /root/.config/goose/custom_providers/gomodel.json (79 models)   # was 88
  INVARIANT offenders: []  |  -image pools holding a non-generator: []
  /v1/models: 135 models, 45 with modes=[image_generation]
```

Two live findings worth re-checking before doubting the code:

- **A plain sync proves nothing about new detections.** The first run printed
  `Image-generation pooled: 0` because resume state said "All 11 requested
  provider(s) already synced. Skipping" — no listing was re-read, so no generator
  could be seen. **`--start-over`** (ignore resume, keep the probe cache — cheap)
  is the flag that re-fetches listings; `--fresh` also throws away the cache.
- **Which providers the images endpoint can actually serve** (each call reached
  the provider and returned its own named error, so the route itself works):
  `gemini` ✓ translated OpenAI→Gemini (refused upstream with `429`,
  `generate_content_free_tier_requests … limit: 0` — this key has no image quota);
  `cloudflare` ✗ `400 {"code":7000,"message":"No route for that URI"}` — GoModel
  has no Workers-AI image translation, exactly the shape of the `gmi-image`
  passthrough argument; `bai` ✗ `502 provider host could not be resolved`;
  `navyai` ✗ `403 insufficient_plan` ("Free plan is temporarily paused").
  A picture was drawn through the gateway on the media branch in the same session
  (`--target gmi-image` → 6.5 MB PNG), so the passthrough half is regression-safe.
- **A container run needs no `--gateway` any more.** Inside `docker compose run` the
  gateway is `http://gomodel:8080`, not `localhost:8080`, and both `modelfisher image` and
  `--probe-images` resolve that from `sync.gateway_root()` instead of a default of their
  own — see "The gateway root is one resolver, not four". A hand-typed
  `--gateway http://localhost:8080` is rewritten too, so the old reflex still works.


## Sync flow (order matters; orchestrated by `sync.py`)

1. **Provider sync** (`providers.py`) — probe each provider API (fetch → `split_models` (generators vs chat) → probe chat only).
   - Resume support: tracks `_sync_state` in `probe_cache.json`. On CTRL+C, saves state; next run resumes from last fully-synced provider. **A run that resumes everything re-reads no listing, so a newly-implemented capability shows up as nothing — use `--start-over` to re-fetch.**
   - `--start-over` ignores resume state. `--fresh` = `--ignore-cache` + `--start-over`.
   - `--all` is default when no flag given.
2. **Optional AI discovery** (`discovery.py`) — ONLY when `--discover` is passed. Reads the listing pages in `sync_config.py → DISCOVERY`, splits them into provider blocks in code, and asks Jev for the typed judgments. Runs before cross-provider VMs so a `--discover-apply` find is synced and folded into the VMs in the same run. With `--discover-agent` a gateway **chat** model reads one linked docs/signup page per block first and its quoted wording joins the evidence Jev judges — it adds evidence, never a decision (see "Optional agentic reading"). With `--discover-official` the vendor's own pricing page is read after the endpoint probe and the same bars are re-asked there — it reports confirmed / not-confirmed / unreadable and never drops a lead (see "Optional official-site confirmation").
3. **Cross-provider VMs** — built ONCE after ALL providers complete (not per-provider).
4. **Benchmark sync** (`benchmarks.py`) — runs after cross-provider. Skippable via `--no-benchmarks`.
4b. **Image-generation pools** (`providers.py → build_image_vms`) — LAST among the pool builders, because a sibling mirrors every pool that now exists, including the benchmark and multimodal ones. No draw happens here: pooling costs nothing because it reads only recorded verdicts (rule 4), and the one flag that *does* spend (`--probe-images`) runs afterwards, in `sync.py → image_probe_phase`, once the gateway has read the config. See "Image-generation models".
5. **Agent config sync** (`agents.py`) — runs after the config save. Skippable via `--no-agents`.
6. **Gateway auto-reload** (`sync.py → reload_after_write`) — after every path that writes `config.yaml`, the running gateway is told to re-read it (`gomodel --reload`). Skippable via `--no-reload`. See "Gateway auto-reload".

## Gateway auto-reload (`sync.py → reload_gateway`)

**A written `config.yaml` is not a loaded one.** GoModel reads `config/config.yaml` at
process start and on `gomodel --reload`, and nothing else (docs, `advanced/cli.org`:
"Configuration reload") — so before this existed, every sync left its own output unread
until someone restarted the container. That was the recurring "my new provider is not on
`/v1/models`" report, and it is why the reload is now automatic on every write path.

`reload_after_write(args)` is the one place that calls it, and all four write paths go
through it: the main sync (after the summary's `Config written:` line), `--cross-only`,
`--benchmarks`, and `benchmarks.py`'s own CLI (which writes only when it created a VM).
`--dry-run` never reloads — it wrote nothing. `--no-reload` skips the reload and prints the
command to type instead, because "the sync succeeded" and "the gateway is current" are two
different claims and the code never conflates them.

Why the reload is *executed inside the container* rather than signalled from outside:

- `docker kill --signal=HUP` was measured here and did **not** pick up a new provider;
  `docker exec <c> /gomodel --reload` does (see the measurement below). The docs call HUP
  "equivalent", but only the documented `--reload` was reproducible here.
- The gateway image has **no shell** (`docker exec … sh` fails: OCI exec error), so the
  command is the absolute `/gomodel --reload` with `AttachStdout`/`AttachStderr` on, and no
  `WorkingDir` is sent — Docker runs an exec in the container's own workdir (`/app`), which
  is where the `data/gomodel.pid` that `--reload` reads lives. A raw `kill -HUP` was
  therefore not an option.
- There is **no `docker` CLI** in the modelfisher image *or* on the Guix host shell, while
  `/var/run/docker.sock` is mounted `:ro` into the container by `docker-compose.yml`. So
  `_unix_api()` speaks Docker's HTTP API directly over the unix socket via `http.client` —
  no dependency, and the same code works from inside the container and from the host
  (the host user is in the `docker` group, so a host-side `uv run modelfisher sync` reloads
  too). The sequence is `GET /containers/json` → `POST /containers/{id}/exec` →
  `POST /exec/{id}/start` → `GET /exec/{id}/json`, and the reply is Docker's framed stream
  (`_demux`: 8-byte header per chunk), which is why the gateway's own log line is readable.
- The container is matched by a name *hint* (`gomodel`), shortest name winning, because
  compose names the service `modelfisher-gomodel-1` and `docker compose run` adds
  `-run-<hash>` suffixes. Knobs live in `sync_config.py → GATEWAY_RELOAD`
  (`socket`, `container`, `command`, `timeout`), merged over `DEFAULT_RELOAD` at call time
  like `TYPESAFE`/`DISCOVERY`.

**Safety comes from the docs' own guarantee**, which the code reports instead of hiding:
`--reload` loads and validates the file **first** and exits non-zero rather than swapping in
a bad config, and the listening socket is held for the process lifetime. So a non-zero exit
prints `reload refused (exit N): the gateway kept the config it was already running —
config.yaml is written but not active`. Nothing else about the sync changes: one failed
reload never fails a sync (every path is `try/except`, and each returns `False` with one
line naming `docker exec <container> /gomodel --reload`).

What a reload does **not** change (docs): `PORT`, `PID_FILE`, `GOMODEL_DEMO_MODE`; in-memory
session affinity and live logs reset, rate-limit windows survive. `POST /admin/runtime/refresh`
is *not* a substitute — it refreshes provider catalogs/admin data without re-reading
configuration.

Measured live here, on the canonical command (`docker compose run --rm modelfisher …`; with
the scripts/ bind a code change needs no rebuild — see Docker considerations):

```
Purging stale provider(s) not in sync_config.py: jev
Cross-provider VMs: 6
     modelfisher-gomodel-1: INFO config file loaded path=config/config.yaml providers=7
     modelfisher-gomodel-1: reload requested (pid 1)
  gateway reloaded: modelfisher-gomodel-1 read the new config
```

`providers=8 → providers=7` is the proof the gateway read *this* file (the dead `jev` block
purged), with no restart; `/v1/models` then answered 99 models and none named `jev/*`. The
refusal branch was provoked on purpose by appending invalid YAML and reloading: exit 1, the
gateway's parse error printed, `/v1/models` still `200` throughout — the old config kept
serving, exactly as documented. `scripts/test_sync.py::TestGatewayReload` covers the whole
conversation offline (a faked `api=` table), plus `--no-reload`, dry-run, the missing-socket
line, the frames, and the registry merge. An autouse fixture in that file makes any
*un-stubbed* reload attempt raise, so no test can silently reload a live gateway.

**One-shot boot order, unchanged and harmless**: `docker compose up` runs modelfisher first,
and the gateway is not listening yet, so that pass prints `no running container named like
'gomodel'` and gomodel then starts and reads the fresh file. `--reload` matters for the
later, interactive path — any sync run while the gateway is up.

## The gateway root is one resolver, not four (`sync.py → gateway_root`)

**The gateway's base URL is not one string, and every consumer used to have its own
answer to it.** Two environments run this repo:

| Where the code runs | The gateway is | Measured 2026-10-18 |
|---|---|---|
| a host shell (`uv run …`) | `http://localhost:8080` | 200 |
| `docker compose run` | `http://gomodel:8080` | localhost → `[Errno 111] Connection refused`, gomodel → 200, with `/.dockerenv` present |

`docker-compose.yml` deliberately does **not** set `GOMODEL_BASE_URL`, because
`agents.py` turns that variable into the `baseUrl` it writes for *host-side* clients,
where `localhost:8080` is the only value that resolves. So the same setting has to mean
different things to different consumers, and the environment — not the file — has to
decide which one this run is in. Three helpers in `sync.py` do it:

- `in_container()` — the two marker files a runtime leaves behind (`/.dockerenv`,
  Podman's `/run/.containerenv`). No env var a person can set wrong, no hostname guess.
- `container_aware_gateway_url(url)` — rewrites a **loopback** host to the compose
  service name, inside a container only. Idempotent and narrow: a real hostname or a LAN
  address is somebody's actual gateway and never becomes a service name; only the host is
  replaced, so a mapped port or a path survives.
- `gateway_root()` — `$GOMODEL_BASE_URL` still wins (that is how a remote gateway is
  named) and the swap is applied to *that* value too, because a hand-typed
  `--gateway http://localhost:8080` inside `compose run` means this machine's gateway.

Applied to the places that **call** the gateway: `images.py` (its `--gateway` default,
resolved at *parse* time so a container run needs no flag), `providers.py →
verify_image_models` (the `--probe-images` draw), `discovery.py → _route_url` (every Jev
route whose base is the gateway) and `discovery.py → gateway_chat_url` (the
`--discover-agent` reader). **Not** `agents.py`: a client config written for the host must
keep `localhost`, and `gomodel` would not resolve there.

What this replaced: `DEFAULT_IMAGE_GATEWAY` (providers.py), `DEFAULT_GATEWAY` (images.py)
and `AGENT_BASE_ENV`/`AGENT_BASE_DEFAULT` (discovery.py) — four constants each inventing
the same answer, and the documented workaround was for the user to type
`--gateway http://gomodel:8080` by hand. `test_the_gateway_root_is_resolved_in_one_place`
in `scripts/test_sync.py` asserts those names do **not** exist on those modules, so a
per-domain default cannot come back quietly; the reader's own claim is
`test_the_readers_gateway_is_the_one_this_environment_can_reach` in `test_discovery.py`.

**One consequence for whoever edits the tests**: inside the container
`in_container()` is `True`, so any assertion naming `http://localhost:8080` from the real
registry would fail there and pass on the host. Tests that compare a URL therefore pin the
environment explicitly (`monkeypatch.setattr("sync.in_container", lambda: False)`) rather
than inheriting it — the assertion then means the same thing in both places.

## Multimodal (image) detection

Two methods for building a `multimodal` virtual model:

1. **Metadata-based** (default when `--probe-multimodal` is passed): reads `input_modalities` from each provider's `/models` endpoint. Zero API calls, instant. Providers that don't expose this field get heuristic fallback (Gemini: name/description; Cloudflare: task/tags; Z.ai: hardcoded in `providers.py`).
2. **Brute-force** (`--probe-multimodal-all`): sends a tiny 2x2 PNG image request to every working model during the probe phase. Models returning 200 are confirmed multimodal. Expensive but definitive — catches models that metadata misses (e.g. Cloudflare's `llama-3.2-11b-vision-instruct`).

Both flags can be combined: metadata filters first, then brute-force fills in any gaps. Use `--probe-multimodal-all` alone to skip metadata and brute-force everything.

**This section is about image *input*.** A model that accepts a picture is a vision chat model and lives here; a model that *emits* one is a generator and lives in "Image-generation models" above. The two are one substring apart in a provider's listing, which is why `is_image_model()` reads `output_modalities` and never `input_modalities`, and why a generator is dropped before the multimodal probe could ever see it.

## Harness-only models (`<provider>-harness` VM) and per-model context limits

Two fixes for the same reported symptom — *"Keeps interrupting!"* — a chat call
through a shared pool dying mid-stream. The two causes are different and so are
the fixes; both are measured, neither is inferred from a listing.

**Cause 1: a pool that contains a model the client can never call.** OpenRouter
answers a plain API probe for `thinkingmachines/inkling:free` (and its
`-small`) with **403 "…is only available on agentic harnesses. Try plugging it
into a coding agent…"** (measured 2026-10-10). The model is free and real, but
from a non-harness client every call fails, and inside a `failover` pool that
failure looks like an interrupt: the request reaches the leg, the leg 403s, and
the stream dies. So such an id gets its **own `<provider>-harness` VM**
(`openrouter-harness`) and appears in **no shared pool** — not `free`, not the
per-provider VM, not cross-provider families, not any benchmark pool, not the
`multimodal` VM, and not in a client's model list.

- **Detection is by response, never by a hardcoded id list** — the user's
  explicit correction. `is_harness_reason()` reads the probe's own error
  sentence; `is_harness_model()` takes the stamped `_probe_reason` first and
  falls back to listing metadata (`description`/`name`/`id`) for a provider that
  states harness-only in its own words. The no-probe flow (`free_suffix`
  providers such as openrouter/kilo) therefore still sends **one** classification
  probe per candidate: the listing states the *price*, nothing about the request
  context the endpoint demands.
- **The verdict lives only in the pool.** A config model entry carries no flag
  GoModel would not choke on, so downstream builders re-derive the set with
  `harness_targets(config)` — every `provider/model` name held by any
  `<name>-harness` pool — and subtract it. That is how `build_cross_provider_vms`,
  `benchmarks.build_target_map` and `build_multimodal_vm` stay honest, and the
  same subtraction gates the two client-list builders in `agents.py`
  (`collect_model_ids`, `build_gomodel_provider`). A harness refusal is **never
  cached as a failure** — the model is not broken, the client class is.
- **The `-harness` pool *name* stays in a client's list; its bare ids do not.**
  Goose/Qoder are agentic harnesses, so the pool is exactly the route they can
  use; typing `openrouter/thinkingmachines/inkling:free` directly is the 403 the
  pool was built to route around. Measured after the fix: goose 95 models (was
  97), qoder/minimax 118 (were 120), zero bare `inkling` ids in any client file,
  `openrouter-harness` present in all.
- **The `-harness` VM keeps the provider's models allowlisted.** The pool's
  targets are `openrouter/<id>`, and allowlist mode checks the `model` field of
  every chat body, so the declaration must survive even though no shared pool
  may name the id. `kilo/thinkingmachines/inkling-small:free` **stays pooled**:
  Kilo's refusal sentence is a *daily-limit* wording → the
  free-but-quota-spent rule, not a harness. The wording decides, never the model.
- `scripts/test_sync.py::TestHarnessOnlyModels` (7 tests) is the spec: the
  reason-words signal, `harness_targets`, the cross-provider and benchmark
  subtractions, a mocked end-to-end no-probe sync (harness VM created, `free`
  clean, id still declared), the multimodal subtraction, and the client-list rule.

**Cause 2: one blanket context limit for every provider.** The agent configs
wrote `context_limit: 128000` (and MiniMax `limit.context`) for *every* model,
but Groq's ceiling is **`max_tokens ≤ 16384`** — so any long turn on a pool
containing a Groq leg (which `aa-coding` and `free` both do) was over the
provider's cap. `build_custom_provider` (Goose) and `build_minimax_entry`
(mcode) now take the limit **per model id**: a `groq/`-prefixed entry gets
`context_limit: 16384` / `limit: {context: 16384, output: 4096}`, everything else
keeps 128000. Verified on the live files: all 7 `groq/*` entries in Goose's
`gomodel.json` and in `~/.minimax/config.yaml` carry 16384, and a request to
`aa-coding` answered `PONG` through `groq/qwen/qwen3.8-27b`. Tests:
`TestPerModelAgentLimits` + the updated `TestGooseProvider::test_shape`.

## Virtual model naming conventions

- **`free`** — global VM aggregating all free chat models from all providers.
- **`<provider>`** — per-provider VM (e.g. `gemini`, `groq`). NO `-free` suffix.
  The gateway serves these bare names, and `agents.py` writes them into a client's
  model list **only for a client that has not opted out** — Goose carries
  `"model_names_only": True`, so its picker holds `provider/model` ids plus the pools
  whose name cannot be mistaken for a model (`free`, `multimodal`, `aa-*`), while
  Qoder/OpenCode/MiniMax still get the per-provider aliases. Both facts were measured
  on the live gateway, because the complaint "goose is showing me provider names
  instead of models" is about the *list*, not the routing: `groq` and `gemini` answer
  **200** either way (2026-10-07, after the flag: `gemini` → 200 with `gemini` gone
  from Goose's file). And the only entry absent from `/v1/models` is
  `openrouter/free`, a built-in router alias rather than a VM, which answers **200**
  anyway. So an *unlisted* name is not a dead one; a name that used to be a VM and is
  in no current config is the actual symptom, and that is the stale-leg bug above.
- **`<provider>-harness`** — a provider's harness-only models (see "Harness-only
  models"). Strategy `failover`, and the only pool allowed to name them.
- **Cross-provider VMs** — marked with `[cross-provider]` in description. Built by normalizing model IDs (strip provider prefix, `:free`/`-free` suffixes, keep alphanumeric). Models present in ≥2 providers get a cross-provider VM. **A normalized family name can collide with a VM another builder owns, so `AGGREGATE_VM_SOURCES` (`free`, `multimodal`, `openrouter-stealth`) plus the declared provider names are never family pools** — and the marker sweep cannot delete them, so a `--cross-only` run on a config the old builder already damaged does not vanish the pool. Measured 2026-10-04: `kilo-auto/free` and `openrouter/free` both normalize to `free`, so two providers made the family `free`, and it *took over* the aggregate VM — 68 free chat targets replaced by 3 router targets, `[cross-provider]` stamped on the description, every client pointed at `free` left with three models. `put_in_free_vm()` (the one writer of `free`) reclaims the description, so the damage heals on the next provider sync.
- **Benchmark VMs** — e.g. `aa-intelligence`, `aa-coding`. Strategy: `failover`.
- **Image pools** — every pool above has an `<name>-image` sibling holding that pool's providers' generators (`free-image`, `gemini-image`, `multimodal-image`, `aa-coding-image`, and the family pools `gemini-3-pro-image-image`). A generator may **only** be named in a pool whose name ends in `-image`; strategy is always `round_robin`, because the images endpoint has no failover. See "Image-generation models".

## Provider-specific quirks (`providers.py`)

- **Gemini**: `x-goog-api-key` header. Probe via `:generateContent`. 400/503 = rate_limited_but_free. 429 + `RESOURCE_EXHAUSTED` = paid. Filter excludes embedding/imagen/veo/tts/audio/video. The native listing carries **no modality field**, so `_fetch_gemini` stamps `output_modalities` from `name_says_image_generation()` — the one place a name read is the only evidence (and it must not widen to `gemini-2.5-flash`, which *accepts* images and emits text).
- **Groq**: Bearer auth. Filter excludes `whisper`.
- **OpenRouter**: Bearer auth. Filter keeps only models ending `:free` OR with `pricing.prompt == "0" && pricing.completion == "0"` (to avoid charging credits). Injects `openrouter/free` router into provider config (NOT into virtual models). **Image models are the exception to that rule**: OpenRouter bills image output even on a `:free` id, so a generator is kept only when its whole `pricing` block is present and every field is zero (`openrouter_image_is_free()`) — measured, all of OpenRouter's image models are paid, so none is caught.
- **Cloudflare**: `/models` returns 405, so uses native `/client/v4/accounts/{id}/ai/models/search` for fetching. Account ID extracted from base_url. Rate-limit vs paid detected via error text fingerprints. `task` names the *direction*, read as the right-hand side of `X-to-Y`: `Text-to-Image` is a generator, `Image-to-Text` (llava) is vision chat — a substring test on "image" would put both in the wrong pool.
- **Z.ai**: Hardcoded models in `providers.py`. No API calls at all. `glm-4.6v-flash` is tagged multimodal (`input_modalities: ["text", "image"]`) in `providers.py`.

## Error handling

- `_extract_message(data)` — extracts human-readable message from API errors. Checks if string → return as-is. Else checks `error.message`, `errors[0].message`, `message`. NEVER dumps full error object.
- **A failed listing fetch prints the provider's own sentence, not just its status** —
  `providers.fetch_failure_reason(exc)` is the one helper both fetch paths (the no-probe
  branch and the retried probed loop) print under `❌ Failed to fetch models`. It returns
  `""` when there is no response, so a transport error never grows an invented reason.
  Measured 2026-10-19: Zen answered `401 {"error":{"code":"api_key_expired","message":
  "This API key has expired. Create a new API key in OpenCode Console … Signing in again
  will not renew this key."}}` and the old line was a bare `Auth failed: HTTP 401` — which
  reads as *no key in .env*, the opposite fix from *a key that died*. A status code names a
  category; only the body names the fix. Tests:
  `test_sync.py::TestSyncProviderNoProbe::test_a_fetch_failure_prints_the_providers_own_reason`.
- Transient codes `{408, 409, 425, 429, 500, 502, 503, 504}` → retry with exponential backoff. **One 429 is not**: a body naming a *period allowance* (`is_period_quota_exhausted()` / `USAGE_LIMIT_INDICATORS` — "you have reached your monthly usage limit", weekly/daily limits, "quota exceeded", "free allocation") returns `RATE_LIMITED_BUT_FREE` immediately, because backing off cannot un-spend a month. See "Free but quota-exhausted".
- Permanent 4xx → cache failure, skip next run. Cache stored in `probe_cache.json` under `entries.<provider>.<model>`.
- `fetch_models` is wrapped in a retry loop in the provider sync loop (`providers.py`) to handle transient network/HTTP errors during the model listing phase.

## Free but quota-exhausted: a spent monthly limit keeps the model (`providers.py`)

**"Not answering right now" is not "not free"**, and conflating them deleted whole
providers: `sync_provider` drops a provider's `config.yaml` entry (and purges its VM
targets) when *nothing* worked, so an account that had simply spent its monthly quota
came back with no provider at all. The user's rule: **"Even if I reach monthly limits,
config should include free models."**

One predicate decides it — `is_period_quota_exhausted()` on the 429 body, in
`_probe_openai_compat` — and it returns `RATE_LIMITED_BUT_FREE`, which `.is_free`
already counts as working (the same status the Gemini 400-quirk and Cloudflare
rate-limit branches have always returned). So the model is: **declared** in
`providers.<name>.models`, **pooled** in `free` and in `<provider>`, **written** into
every client's model list, and printed as `⏳ (free, quota spent)` with a provider-line
count instead of a green tick.

- **The wording is the evidence, never the status code.** A bare `429 Too Many Requests` stays transient: retried, and a failure when the retries run out — a per-minute throttle says nothing about whether the model is free.
- **A 402 stays a real rejection** ("this model is not included in your free usage"). So does `insufficient credits`: a spent *balance* is not a spent *allowance*.
- **The match short-circuits the retry loop on purpose** — the print line `⏳ HTTP 429, retry 1/3` never appears for these, and that wasted wall clock is what the check buys back.
- Cloudflare's `CF_RATE_LIMIT_INDICATORS` and Gemini's `429 + RESOURCE_EXHAUSTED → PAID` are the same approach with vendor-specific answers; Gemini's answer is Google's semantics for its own quota API, and is deliberately not generalised to OpenAI-compatible hosts.

Measured live (canonical `docker compose build` + `run --providers ollama-cloud
--start-over`) on the account that prompted this — 17 caught models, 11 of them 402,
6 of them 429:

```
  Probing 6 models...
  ⏳ (free, quota spent) gemma4:31b        … ×6
  Result: 6 working / 6 probed / 11 cached
  ⏳ 6 of them are free but answered with a spent quota — declared and pooled anyway
  ✅ ollama-cloud       tested=6    working=6    cached_skip=11
  📊 ollama-cloud: 6 targets        (and free: 68 targets)
```

then, straight at the gateway, to prove the difference between *unconfigured* and
*out of quota*: `ollama-cloud/gpt-oss:20b` answers **429 from ollama** ("you
(khalidrafi) have reached your monthly usage limit, upgrade for higher limits"), not
GoModel's allowlist refusal — so the model reached the provider, and it will work the
day the month resets. `scripts/test_sync.py::TestQuotaExhaustedIsFree` (15 tests) is
the spec, including the two-fingerprints-tables tests and the end-to-end
provider-stays-in-config claim.

### The rule also covers no-probe providers — and a vanished provider is a URL bug first

The convention is **"Even if I reach monthly limits, config should include free
models."** It is stated for *probed* providers, because that is where a 429 can
be seen at all. It already holds, structurally, for a **no-probe** provider too,
and it is worth saying why, because the two routes reach the same outcome by
opposite means:

| Route | Where "is it free?" is decided | A consumed allowance |
|---|---|---|
| probed | the probe answer | `429` + a period-quota wording → `RATE_LIMITED_BUT_FREE` → **kept** |
| no-probe (`free_suffix`) | the listing's own suffix | **never asked** — the listing still states which ids are free, so they are kept |

`tokenharbor` is the no-probe case (`"free_suffix": ":free"`): it is cut from the
listing by suffix and never probed, so a spent monthly allowance cannot remove it
at all. That is the desired behaviour, not an accident of skipping probes.

**The corollary, and the bug this found.** `tokenharbor` had produced **zero**
models for weeks, with nothing in `probe_cache.json` and no entry in
`config.yaml` — which reads exactly like "the allowance is spent". It was not.
Its `base_url` was `https://api.tokenharbor.ai/v1`, and that host answers:

```
https://api.tokenharbor.ai/v1/models → 404 {"message":"Application not found"}
https://tokenharbor.ai/v1/models     → 200, 64 models, 4 ending ":free"
```

**A 404 listing is an empty listing.** There is no error a reader can see, so a
wrong hostname is indistinguishable from a provider that offers nothing — and it
survived every run, every test and every review, because the tests mock the
fetch. So, in order:

1. **Zero models is a URL bug until proven otherwise.** One `curl` of the vendor's
   `/v1/models` settles it; the host is in `sync_config.py`, and the vendor's own
   docs show the real one (`https://tokenharbor.ai/v1` — no `api.` subdomain) in
   every example.
2. **Only then is quota the explanation**, and even then the model stays (above).
3. The rule that would have caught this at the source: *a provider that was
   working and suddenly reports zero models is a fetch failure, not a verdict on
   the offer.* `fetch_models` retrying does not help a 404 — it is not transient.

Measured after the fix (2026-10-06, live `thk_live_…` key): 64 listed, 4 free —
`mimo-v2.5:free`, `mimo-v2.6-flash:free`, `deepseek-v4-flash:free`,
`deepseek-v4.1-flash:free`.

## CLI flags (`sync.py`)

```bash
uv run python scripts/sync.py                      # default: sync all providers
uv run python scripts/sync.py --providers groq,zai # specific providers
uv run python scripts/sync.py --fresh              # ignore-cache + start-over
uv run python scripts/sync.py --reprobe            # re-sync all providers + bypass resume
uv run python scripts/sync.py --probe-multimodal   # build multimodal VM from provider metadata
uv run python scripts/sync.py --probe-multimodal-all  # brute-force probe every model with image
uv run python scripts/sync.py --probe-images       # ONE real draw per declared generator (costs a picture; needs GOMODEL_MASTER_KEY)
uv run python scripts/sync.py --image-gateway URL  # where --probe-images sends the draw (default: gateway_root(), which already knows a container reaches the gateway as `gomodel`)
uv run python scripts/sync.py --start-over         # ignore resume state only
uv run python scripts/sync.py --ignore-cache       # re-probe cached failures
uv run python scripts/sync.py --clear-cache        # delete probe_cache.json
uv run python scripts/sync.py --cross-only         # rebuild cross-provider VMs only
uv run python scripts/sync.py --benchmarks         # benchmark sync only (no probing)
uv run python scripts/sync.py --agents             # agent config sync only (no probing)
uv run python scripts/sync.py --list-providers     # show configured providers
uv run python scripts/sync.py --list-typesafe        # per Jev route: key, names, and what answers
uv run python scripts/sync.py --no-benchmarks      # skip benchmark sync
uv run python scripts/sync.py --no-agents          # skip agent config sync
uv run python scripts/sync.py --discover           # opt in to the AI discovery pass
uv run python scripts/sync.py --discover-limit 5   # stop after N candidates (cost cap)
uv run python scripts/sync.py --discover-driver browser-use  # page driver: chromium (default) | browser-use | cua-driver
uv run python scripts/sync.py --discover-click "#show-more"  # click this CSS selector first (browser-use only)
uv run python scripts/sync.py --discover-verify    # confirm each find serves a model list
uv run python scripts/sync.py --discover-apply     # ask which finds to add, then persist + sync them
uv run python scripts/sync.py --discover-agent      # one hop of chat-model reading per candidate (needs --discover)
uv run python scripts/sync.py --discover-official   # re-check each lead on the vendor's own site (needs --discover)
uv run python scripts/sync.py --dry-run            # preview without writing (and so: no reload)
uv run python scripts/sync.py --no-reload          # write config.yaml but do not tell the gateway
uv run python scripts/sync.py --api-key KEY        # override API key for all providers
uv run python scripts/sync.py --timeout 30         # HTTP timeout per request
uv run python scripts/sync.py --retries 3          # max retries for transient errors
uv run python scripts/sync.py --retry-sleep 5.0    # base sleep between retries
uv run python scripts/sync.py --delay 0.5          # delay between probes
uv run python scripts/sync.py --cache-ttl 0        # TTL for cached failures (hours)
uv run python scripts/sync.py --cache-file /tmp/c.json  # probe cache somewhere else
```

### Image generation (`images.py`, via `modelfisher image`)

```bash
uv run modelfisher image --list                       # image pools/models + live media providers
uv run modelfisher image "a lighthouse at dawn, watercolour"          # default: free-image
uv run modelfisher image --target gemini-image "..."   # that provider's generators
uv run modelfisher image --target gemini/gemini-3-pro-image "..."    # one model
uv run modelfisher image --target gmi-image "..."      # a media provider → passthrough
uv run modelfisher image --size 1024x1536 --out sea.png "..."
uv run modelfisher image --reference https://example.com/ref.png "..."   # a URL only
uv run modelfisher image --direct --target gmi-image "..."   # skip the gateway (media only)
```

Needs `GOMODEL_MASTER_KEY`; the gateway base URL comes from `sync.gateway_root()` —
`$GOMODEL_BASE_URL` if set, else `http://localhost:8080` on the host and
`http://gomodel:8080` inside `docker compose run` (so no `--gateway` to type there any
more; see "The gateway root is one resolver, not four"). `--direct` is refused for a
caught model: only the
gateway knows a builtin provider's URL. `--target` accepts a pool, a provider
(→ its `-image` pool), a `provider/model`, or a media provider; an unknown name is
printed back with every name that does exist. A `--reference` that is a local path
is refused with a pointer to `/v1/images/edits`, the multipart route.

**A name that exists but has never drawn is refused with its reason, not as a typo.**
`--list` prints the pools and models the gateway can serve, then every declared
generator that holds no pool with the HTTP status and the provider's own sentence from
its recorded verdict (`images.py → unproven_reasons()` reads `cache["images"]`, and
`error_detail()` unwraps GoModel's `{"error":{"message":"<provider body>"}}` wrapper so
the line says `No route for that URI` rather than 200 characters of escaped JSON).
Measured 2026-10-09 with nothing poolable, the old wording told the user to "run the
sync" for models the sync had already caught — the missing thing was a picture, so the
line now names `--probe-images` instead.

## Optional AI Discovery (`discovery.py`)

Fishes for **free providers beyond the user's `PROVIDERS` registry**, and for ongoing free campaigns. Strictly opt-in: a plain `uv run modelfisher sync` never imports the domain (every `import discovery` in `sync.py` is inside `main()`), needs no browser, no AI call and no extra dependency.

Division of labour (TypeSafe's documented pattern — code locates, Jev only judges):

- **Code (deterministic)**: fetch each seed page (static GET first; headless-Chromium render when the page is a JS shell), split it into provider blocks (markdown headings *and* table rows, with the rows of several tables merged per provider name so a base-URL row carries the free-tier facts from the directory row), regex out candidate base URLs, drop hosts the user already configured, then apply the thresholds.
- **Jev (raw `POST {route base_url}/v1/systemone`, every route in `TYPESAFE["routes"]` tried in order until one answers; deliberately no SDK dependency)**: narrow typed judgments per block — `free_chat_now`, `openai_compatible`, `needs_payment` (Noul), `endpoint` (Choice, restricted to the URLs code found plus `"none"`), `durability` (Score), `same_vendor` (Noul against the user's configured providers, which is how "another host for a vendor you already have" is caught when no string match can see it). All questions for a batch share one state and go out in ONE request (`TYPESAFE["batch_size"]`, default 8) — the documented fan-out win.
- A find is accepted only when every judgment clears its bar; the prompts, levels and thresholds sit in one reviewable constants block at the top of `discovery.py` (`FREE_TIER_MIN`, `OPENAI_COMPAT_MIN`, `PAYMENT_MAX`, `ENDPOINT_CONF_MIN`, `DURABILITY_MIN`, `SAME_VENDOR_MAX`). Jev can never invent a host: its worst answer is `none`. The bars are checked in one place — `gate_checks()` — which returns `(label, passed)` pairs; `accept()` and the rejection report both read it (see the report bullets below), so nothing can be dropped without saying why.
- **A dated campaign clears `DURABILITY_MIN` by its date, not by Jev's `durability` score** (`campaign_end()` in `discovery.py`). `DURABILITY_LEVELS[0]` is "expires within days, or a one-off signup credit", so a strict `>= 1.0` bar threw away exactly the time-limited offers the feature is for — and the registry *already* self-removes an entry once its `expires` day passes (`resolve_all_providers()`), so a one-week offer costs nothing after the week. Rules, all deterministic and all read off the page's own words:
  - the date must sit next to a deadline word (`until|through|expires|ends|valid until|…`) — otherwise `14.4k requests/day` and a model id like `gpt-4o-2026-10-05` both parse as deadlines and every provider named after one would be filed away expiring. Measured on the two live seed pages: 41 blocks, **zero** dates read; on GMI's real campaign page, `Free for 7 days` → `2026-10-05`.
  - `basis: calendar` — the page names a day; it is copied verbatim, because `expires` is the *inclusive last valid day* and no arithmetic is involved.
  - `basis: signup_relative` — the page counts a window ("valid 7 days", "30-day free trial") and nobody can know when the key gets claimed, so the day is found-date + window: the *earliest* claim possible. A later signup ends sooner than this date, never later, so the entry can only disappear early. Days/weeks only; "3 months" is too vague to turn into a day.
  - a date already **past** rejects the find even when Jev rated the tier standing — the page said the offer ends, and said so in the past.
  - the date is attached **only to a short-lived find** (`durability` below the bar). A standing-tier block that merely mentions a launch promo keeps no `expires`: dating it would delete a working provider when the promo ends.
  - carry-through: `accept()` → `expires`/`campaign`/`expiry_basis`/`window_days` → the picker line (`ends <date>`), the Org report's `Ends:` line, `apply_steps` (sign up before the date), `run_discovery_phase`'s `resolve_provider` cfg **and** `as_registry()` → `discovered_providers.json`, so a lead found today self-removes after its day. `expiry_basis`/`window_days` stay in the reports and never reach the registry — `expires`/`campaign` are the only two keys `providers.py` reads.

Seed sources: `DISCOVERY = {"sites": [...], "driver": "chromium", "click": None}` in `sync_config.py` (daily-refreshed "free LLM API" directories). Add or remove pages there; `driver`/`click` are optional and only override what `--discover-driver`/`--discover-click` would otherwise pick.

**A seed is worth its fetch only if the parser can use what it prints**, so measure
before adding (2026-10-07, five seeds live, four candidates rejected on the record in
the registry comment): `extract_api_urls()` needs a literal endpoint-shaped URL
(`/v1`, `/api/…`, `/chat/completions`) inside the *static* bytes, and `campaign_end()`
needs a date beside a deadline word. `lmspeed.net/free` has 300 table cells and *no*
provider endpoint — every lead of a seed like that dies at the "endpoint chosen" bar,
which is a wasted fetch, not a finding. A client-side table (a GitHub Pages widget, a
Next.js shell) reads as 0 endpoints for the same reason. The two that were added score
**44 blocks each naming an endpoint** (`nejib1/Free-LLM`) and **dated offers in the exact
shape the code reads** (`mvalentsev/awesome-free-ai-coding`: `(until 2026-10-13)`; its 84
`verified 2026-10-05` stamps are the negative case the deadline-word guard correctly
ignores). Measure with `discovery.dedupe_sections(discovery.source_blocks(url, text))`
and note the argument order — `source_blocks(site, text)`, and passing them the other way
round returns 0 blocks, which looks like a dead seed and is not one.

**A measured pass, and the number the report does not give you** (2026-10-07, five seeds,
`--discover-verify --discover-agent --discover-official` host-side so the Org file landed
where a person can read it): 28 leads accepted, **12 serve a model list with no
credential**, and of those 12 **exactly one answers a chat call keyless** —
`gen.pollinations.ai`, and only for 2 of its 306 ids (both `-free` community generators;
`openai/gpt-5.4-nano` and even `community/…muse-glimmer-30b:free` answer `401 A valid API
key is required`). `verified: True` means *the listing is public*, never *the tier is
free* — the same split `keyless` had to learn the hard way, so ask the host with one real
`/chat/completions` call before declaring a `"keyless": True` entry. The vendor tier read
14 of 28 pages: 4 "confirmed", 10 stated no free tier, 14 gave nothing — and a
confirmation can be a list of EU countries, which is the borderline-`durability` lesson
again. Keyless hosts decay: `vlm.run/v1/models` now answers `404` with an HTML app shell
and `api.unclose.ai` does not resolve, both of which the 2026-10-04 measurement called
keyless.

**The job stops at the lead.** Discovery's deliverable is a *found campaign*, not a configured provider: signing up for the free account and adding the provider entry is the user's job. So every accepted find carries the human half of the story, pulled deterministically out of the page text (never re-invented by the model) — `signup_links` (anchor/href pairs whose label or URL looks like a signup/console/`claim` page — a one-time grant sits behind `/claim` as often as `/signup` — endpoint excluded), `offer` (the page's own free-tier sentence), `models` (model names named in the block) — plus generated `Steps:` naming the exact `export {PROVIDER_UPPER}_API_KEY=...` variable and the exact `PROVIDERS` line to paste into `sync_config.py`. `--discover-apply` is the opt-in that skips past that boundary and registers the find itself; it is never implied. **And it asks first**: `choose_candidates()` numbers every lead with its verification state, quoted offer and provenance, then adds only what the user names (`1,3`, `all`, or nothing). A bare Enter adds **nothing** — the safe default, because a chosen lead is merged into every later sync. Without a tty (CI, a pipe, `--dry-run`) it cannot ask, so it keeps the old bulk behaviour; `_interactive_stdin()` is the single switch. The report still lists every lead found, chosen or not, with `selected` marking the ones adopted.

Outputs (all reviewable, none required):

- `discovery_report.org` — **at the project root**, not in `config/`: this file is a to-do list a person opens and works through, while `config/` holds what the gateway and the sync read (it is gitignored, and `org_report_path()` is the single place the location is decided). The file meant for a person: one `TODO` heading per lead, and the heading opens with the two links that pay off — `Claim it:` (the page's own signup/key `[[url][label]]` links, or the vendor's registered domain derived from the endpoint host when the listing named no link at all) and `Offer details:` (which page spells the offer out, chosen by who actually read it: the vendor page `--discover-official` reached, else the page that tier *opened but could not read* — recorded as `official.tried`, because a real browser sees what a static GET does not, and a person should get the address rather than the directory row; else the agent tier's one-hop page; else the listing itself, said so) — then endpoint, key variable, provenance (`[[site]] under "heading"`), verification result, quoted offer, model list and the steps above. The Jev probabilities ride along as a `Judgment:` footnote, and the vendor's own words/numbers sit under `Offer details:`. Written by every non-dry `--discover` run; `sync --discover` prints its path. **Measured caveat, because the printed path lies about durability:** inside `docker compose run` that path is `/app/discovery_report.org`, and only `config/` and `probe_cache.json` are mounted — `scripts/` and the root are *baked* into the image — so the pass writes the one file meant for a person somewhere it cannot be read, and `--rm` deletes it. The host copy is whatever an older run left (here: dated 2026-09-29 while the container printed its own path on 2026-10-04). Until the mount is settled, get it through with an explicit bind of the existing file: `docker compose run --rm -v "$PWD/discovery_report.org:/app/discovery_report.org" modelfisher --discover …` — binding a file that *already exists* is safe, whereas naming one that does not is how `probe_cache.json` came back a root-owned directory.
- `config/discovery_report.json` — same run, machine-shaped: sites, driver/click, the thresholds used, each accepted candidate with its judgment probabilities, `endpoint_confidence`, verification result and provenance (`source_site`, `source_heading`, `discovered_on`), and every **rejected** block under `"rejected"`.
- A rejection is data, not a lost line: `gate_checks()` returns the seven bars **with their names** (`free tier`, `openai-compatible`, `needs no payment`, `durability` / `expiry date already passed`, `not already configured`, `endpoint chosen`, `endpoint confidence`), `accept()` decides from that list and `rejected_bars()` explains from the same list, so a print line can never claim a reason the code did not check. `run_discovery(..., rejected=[])` collects them, the JSON carries them, and the Org file ends with a `* Blocks that fell under a bar` table (one row per block, its numbers beside the bar it missed). Measured on the three live seeds: 9 of 32 judged blocks dropped, and 8 of the 9 on `openai-compatible` — which is why tuning that bar against real rows is possible at all, and why `Zhipu AI` (same-vendor 0.58) is the one rejection that was a correct catch, not a threshold.
- `config/discovered_providers.json` — only with `--discover-apply`: plain `PROVIDERS`-shaped data (`{name: {"base_url", "api_key_env"}}`) merged by `resolve_all_providers(extra=...)` on **every** later sync, so a find keeps working with no AI involved. Delete an entry to stop syncing that provider.

`--discover-verify` (implied by `--discover-apply`) does one deterministic `GET {base_url}/models` per find — reachable and serving models is what separates a real endpoint from a plausible-looking one, and no key is needed for many providers.

Keys: the AI layer needs **the key of at least one route** — each entry in
`TYPESAFE["routes"]` names its own `api_key_env` (`GOMODEL_MASTER_KEY` for the gateway,
`TYPESAFE_API_KEY` for the direct hop, `OPENROUTER_API_KEY` for the billed one), and a
route whose variable is unset is skipped rather than tried. With no key on any route the
phase prints one skip line naming every variable it asked for, and the sync continues
unchanged. Each find is written up as
`{PROVIDER_UPPER}_API_KEY`, which the user supplies once — from then on it is an ordinary
provider entry that the normal pipeline probes.

**How to check whether a key exists without ever printing it** — and the trap that made this
file's own agent report a false finding. Audit *names*, never values, but match the shape this
repo's `.env` actually has: **every line is `export NAME=value`**, so a `^[A-Z_][A-Z0-9_]*=`
grep matches nothing but the word `export`, and a key that is present reads as absent. Parse
`^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=` instead, and when a "key not set" line appears,
check the file's mtime against the log's: `TYPESAFE_API_KEY` was missing at 02:03 and *added*
at 02:15, so a stale skip line was diagnosed as a permanent config gap rather than re-measured.
Compose itself handles the `export` prefix — `docker compose run --rm --entrypoint python
modelfisher -c 'import os; print(bool(os.getenv("TYPESAFE_API_KEY")), len(os.getenv("TYPESAFE_API_KEY") or ""))'`
is the presence-and-length proof, which checks delivery into the container without exposing
the secret.

### TypeSafe models (`sync_config.py` → `TYPESAFE`)

Which model does the judging, and on whose host, is registry data, not code.
`TYPESAFE = {base_url, api_key_env, model, batch_size, timeout, retries, models,
routes}`; `discovery.py` keeps the same values as `DEFAULT_TYPESAFE` and merges the
registry over them **at call time** (`typesafe_config()`), so a partial block — or
none at all, as in an older `sync_config.py` — still works, and a test can point the
layer at a fake host. `"routes"` is the ordered fallback list (next section); when it
is absent the block's own triple is the only route, which is what an older registry
still gets. Precedence for the model name: `TYPESAFE_MODEL` env > the route's `model`
> `jev-latest`. The env override applies to **every** route, so it is a one-host knob
used across all of them — a name shaped for one host 400s at the next, which is why
the registry, not the env, normally carries the shape.

**Jev is a decision model, not a chat one** — no `/v1/chat/completions`, just `state` in and
probabilities out. `TYPESAFE` beside `DISCOVERY` tells `discovery.py` where to send the
judgment requests; the next section covers which host answers and what a name means there.

### Which hosts answer Jev, in what order, and what a model name means there

Three hosts serve the one decision API from this account, and all three are now
configured — as `TYPESAFE["routes"]`, an **ordered list of triples** tried in turn
until one answers (`routes()` / `usable_routes()` / `_ask_on_route()` in
`discovery.py`). A route carries `{label, base_url, api_key_env, model}` and inherits
anything it does not name from the block itself, so the shared parts (key budget,
timeout) are written once.

Why the unit is a triple and not a host: each of these was put to the live host, and
each wants a **different credential and a different name shape**. A fallback hop that
re-paired the failed route's name with the next host's key would be a guess about
something this file has already measured — so `_ask_on_route()` sends the route's own
key with the route's own name, and nothing else carries over.

| Order | Route (`label`) | Host | Key env | Name shape | Measured here |
|---|---|---|---|---|---|
| 1 | `gateway` | GoModel native `POST {gateway}/v1/systemone` | `GOMODEL_MASTER_KEY` | provider-qualified: `jev/jev-1.13.0`, `jev/jev-latest` | measured 2026-10-18 on v0.1.99: `jev/jev-1.13.0` answered a noul 200 (0.71), `jev/jev-latest` resolved to `jev-1.13.0`; a chat body with the same name refused with GoModel's own 400; the real batched `_judge_request` answered through the gateway (765 input tokens) |
| 2 | `typesafe` | `https://api.typesafe.ai` (raw `POST {base}/v1/systemone`, deliberately no SDK) | `TYPESAFE_API_KEY` | a bare name: `jev-latest`, `jev-preview`, the pinned `jev-1.13.0` | `jev-1.13.0` answered one noul question for 312 input tokens; `GET /v1/models` lists only the aliases |
| 3 | `openrouter` | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | publisher-scoped: `typesafe/jev-1.13`, `~typesafe/jev-latest` | answered 2026-10-18 as `typesafe/jev-1.13-20260917` for 312 input tokens — the third route works, it is just billed |

GoModel needs **v0.1.98+** for its native `/v1/systemone`, and TypeSafe's own key in
the *gateway's* environment (`JEV_API_KEY=${TYPESAFE_API_KEY}` in docker-compose.yml).
The gateway is first because it is the only route that keeps the audit trail: every
judgment lands in the gateway's usage records and its cost resolves against the
`metadata.pricing` block on the `jev` provider's ids. The direct hops are the
fallback, so they must not be the default. A route whose key env is unset is
**skipped, never POSTed to** — an unauthenticated request would spend a round trip and
print a 401 that reads like a bad key rather than an absent one. When no route has a
key, one line names every env var the pass asked for.

**A fourth shape exists and is not a route**: the passthrough
`POST {gateway}/p/<name>/v1/systemone`, which this repo used before the native route
existed. It is where the publisher-scoped names above were learned; it forwards exactly
as sent, so it gets no virtual models, guardrails or caching.

**The three name shapes are not interchangeable and mixing them fails loudly**: on
`api.typesafe.ai` both `jev-1.13` and `typesafe/jev-1.13` answer `400 Unknown model`
(measured), while through a gateway a name must also be one the gateway has been told about,
because allowlist mode checks the `model` field of every System One body.
`test_the_key_and_the_model_name_match_the_host_they_are_sent_to` asserts the block's own
triple, `test_every_route_carries_the_name_shape_its_own_host_answers_to` asserts it per
route, so a half-edited registry cannot be committed quietly.

A base_url may be written with or without its version root: `https://openrouter.ai/api/v1`
is how OpenRouter documents itself and how every `PROVIDERS` entry here is written, and
`_route_url()` strips a trailing `/v1` before appending the endpoint, because
`/api/v1/v1/systemone` is a 404 that reads like a dead host. `test_a_base_url_that_names_the_version_root_is_not_doubled`
pins it. A `$VAR`/`${VAR}` in a base_url is expanded at call time, and a loopback gateway
is rewritten to the compose service name inside a container (see "The gateway root is one
resolver, not four").

**Why the build is pinned rather than the alias**: `jev-latest` and `jev-preview` resolve to
`jev-1.13.0` today, and an alias moves when TypeSafe ships — a moved alias can drop a 0.61
probability under `FREE_TIER_MIN` with no change on our side. The accept bars were tuned
against real passes on this build, so the route's `model` names the build. One run can
disagree with no edit at all: `TYPESAFE_MODEL=jev-preview`.

`--list-typesafe` answers three *different* questions per route — what the registry asks
for, what that host lists, and what actually replied — and listing is the weak proof:
TypeSafe's own `/v1/models` shows **only the aliases**, so a pinned build is never in it
and `check_model()` is the proof that counts (one tiny question, and the build id from the
response's `model` field). It walks **every** route rather than only the first, because a
single answer cannot show a dead route and a dead first route is exactly what the fallback
would hide; a row whose key is missing prints `off: <ENV> is not set`. Measured live inside
`docker compose run` on 2026-10-18: all three rows answered, each for 312 input tokens, and
the gateway row was the one named as `judging:`. `list_models(route)` normalises the
upstream (`{"models": …}`) and gateway/OpenRouter (`{"data": […]}`) shapes to a `name`, so
one caller works against any of the three hosts.

- **OpenRouter serves the same System One API** (`typesafe/jev-1.13`,
  `~typesafe/jev-latest`, and even `jaredpalmer/kev-4b`) at the same $0.042/Mtok, and a
  `typesafe/jev-router` entry is listed there but **refused** by `/v1/systemone` — a router
  that picks a model is a chat idea, and System One wants a build. It is route 3 for that
  reason and not because it is dead: `typesafe/jev-1.13` answered 200 on 2026-10-18 as
  `typesafe/jev-1.13-20260917` (312 input tokens). So it *works* and is billed — an account
  with no OpenRouter subscription should keep it last, and delete it if the key goes away,
  because a fallback that succeeds quietly moves the cost off the gateway's records.
- **A `jev` entry with no `base_url` defaults to `https://api.typesafe.ai`** in GoModel, and
  `"media": True` is still the non-chat gate for one: declared in config.yaml (allowlist mode
  needs the model), never probed, never folded into a chat VM, never offered to Goose/OpenCode.
  Chat routes with a jev model return `400` pointing at `/v1/systemone`.
- **Cost tracking through the gateway is wired**: GoModel records usage under the model
  that **answered**, and price resolution is operator override → **config.yaml model
  metadata** → catalog, with Jev absent from that catalog — so `metadata.pricing` sits on
  every declared id (`input_per_mtok: 0.042` only; output tokens are free).

**`PROVIDERS` carries a `jev` entry again** (2026-10-18): the gateway-native route above
needed it, and what it holds is TypeSafe's own instance, not the old OpenRouter-backed one
that this account cannot pay for. The block is `"type": "jev"`, `base_url
https://api.typesafe.ai`, `api_key_env JEV_API_KEY`, `"media": True`, and the two ids
`jev-1.13.0` / `jev-latest` declared with their pricing metadata — so it is written to
`config.yaml` (allowlist mode checks the `model` field of a System One body), never probed,
never pooled, never named in a client's model list. The credential reaches the gateway as
`JEV_API_KEY=${TYPESAFE_API_KEY}` in docker-compose.yml: one key on the host, expanded in
the *gateway's* environment when it loads `${JEV_API_KEY}`. A compose-level env change
needs a container recreate (`docker compose up -d gomodel`), not `--reload`.
`test_a_jev_provider_is_declared_without_ever_being_probed_or_pooled` pins the shape;
`test_the_registry_judges_on_the_gateway` pins the live `TYPESAFE` triple (gateway host,
`GOMODEL_MASTER_KEY`, `jev/`-prefixed name).

Cost/limit behaviour (from the docs, and observed): **$42 per billion input tokens,
output free**, 1,200 requests/min and 250k tokens/s, 64k tokens per request with 32k for
`state` plus the longest single question. A two-site discovery pass cost ~17k input
tokens (well under a cent), and `system_one` prints the answering version and its input
tokens per request. `JEV_RETRY` covers the documented retryables — **429 and 529**
(overload) plus the transient transport codes, **and 520**, which was measured rather
than read: one Jev call came back 520 from the edge and the next identical call returned
200, so through a proxy chain that hop must not cost a whole batch — and honours
`retry-after` when the response carries it, otherwise exponential backoff. A **400**
(unknown model, observed when checking a made-up name) and a **422** (malformed question)
are permanent: one attempt, then skip the site. Every failure still degrades to `None`,
never to a crash.

Page driver choice (`--discover-driver`, or `DISCOVERY["driver"]` in `sync_config.py`): how a page whose text is not in the static HTML gets read. **No driver is a dependency of the default sync** — and none is a dependency at all unless you install it:

| Driver | What it is | Costs | Verified here |
|---|---|---|---|
| `chromium` (default) | one-shot `chromium --headless=new --dump-dom` — no daemon, no display, no Python package; `--virtual-time-budget=6000` lets JS run first | ~14 s | yes: rendered a JS-inserted listing (localhost demo) and the extractor found its endpoint |
| `browser-use` | managed CDP session through the *system* chromium (`BrowserProfile(executable_path=...)`), so it can wait and **click** one CSS selector (`--discover-click`) before reading | ~40-110 s, 104 extra packages via `uv run --with browser-use` | yes: same page, DOM read through `Page.evaluate`; `BROWSER_USE_TIMEOUT = 180` because browser start alone took ~50 s |
| `cua-driver` | computer-use: bind a **live window** (`list_windows` → `get_browser_state` pid+window_id → `browser_navigate` → `get_window_state`) and read its accessibility text | needs `$DISPLAY`/`$WAYLAND_DISPLAY` + a running `cua-driver serve` + one visible browser window | refusal paths only (this shell is headless: it prints one line and yields nothing) |

`--discover-driver` beats the config; an unknown name warns and uses `chromium`. Each driver returns text or `None` — a driver that cannot run never aborts a `--discover` pass.

**Honest bottom line on the heavier drivers** (measured, not assumed): the fishing job is HTTP + one typed-judgment API, so nothing outside a browser helps. cua-driver cannot render a page headlessly (its browser tools refuse without `window_id`; `check_permissions` reports Accessibility off and XSendEvent input untestable without a display), so it is the wrong tool for automatic fishing and the right tool only if you ever want a page that exists *inside a logged-in desktop session*. And a click is rarely needed: `--dump-dom` already sees content a page hides behind a "show more" toggle, because `display:none` markup is in the DOM — browser-use only wins when the content is fetched *by* the click (lazy pagination). Keep `chromium` unless a real seed page proves otherwise.

Browser-family note for Guix: browser-use/Playwright cannot exec their downloaded browser build (no FHS), which is why both tiers above point at the system `chromium` binary (`CHROMIUM_BIN`).

### Signing in: `modelfisher discover-login`

Some announcements are only visible after a login, so there is a **second, durable
profile** — and it is deliberately not the throwaway one. `/tmp/modelfisher-render-profile`
(`BROWSER_PROFILE`) stays headless, stateless and wipeable; `AUTH_PROFILE_DIR`
(`~/.cache/modelfisher/browser`, override `MODELFISHER_BROWSER_PROFILE`) is persistent and
holds a real session. Keeping them apart is a safety property, not tidiness: a public-page
render must never run inside the profile that carries the user's identity, and a `/tmp`
cleanup must never cost a login. **Neither is the user's daily `~/.config/chromium`** —
`login_command()` always passes `--user-data-dir`, so bookmarks, extensions and existing
logins stay out of it.

`modelfisher discover-login [site]` (also `uv run discover-login`, or
`uv run python scripts/discovery.py`) opens `LOGIN_URLS[site]` **headed**, once, and a
human signs in by eye. `browser_login()` then judges success by whether the profile
*created* `Default/Cookies` — modelfisher never reads that file, so no credential enters
the repo, `config.yaml`, the reports or the environment. Refusals are one line each and
return `False`: no `chromium` on `PATH`, or no `$DISPLAY`/`$WAYLAND_DISPLAY` (true of
every agent shell here, false of the desktop session on `:0` — run it from there).
The profile is `chmod 0700`. Nothing in the default sync or a plain `--discover` pass
uses this profile; it only matters if a logged-in source is added to `DISCOVERY`.

**ToS caveat, recorded once so nobody re-decides it blindly**: X's terms (tightened in
2023) forbid crawling/scraping/automated access without written approval, and that is a
contract term — it does not depend on whether detection could tell an agentic workflow
from a hand-driven one. Read-only, rate-respecting browsing is the low-risk end of that,
but the account is what carries the risk. Prefer a purpose-made account, and never let a
logged-in driver post, like or follow.

### Optional X.com source (`DISCOVERY["x"]`)

The one source that needs the durable profile above, and still opt-in: `x_pages()`
turns `DISCOVERY["x"] = {"searches": [...], "accounts": [...]}` into `https://x.com/search?q=…&f=live`
pages then `https://x.com/<handle>` pages, and `run_discovery_phase()` appends them to
`sites` — an empty block adds *nothing*, so no browsing and no second profile is touched.
A bare handle is accepted however it was typed (`@novabits`, `" novabits "`); anything X
could not accept is named and skipped rather than turned into a URL that 404s. A search
string is passed through as typed: it is a query, not an identity.

What is different, and what is not:

- **Different**: `fetch_page` sends any x.com/twitter.com host (`is_x_source`) straight
  to `read_logged_in` — a static GET of a timeline is a shell with no posts in it. It
  refuses in one line when the profile has no `Default/Cookies` (naming `modelfisher
  discover-login x`), prints that the browsing is read-only and which profile it used,
  and returns `""` on every refusal, so the pass continues with the other sources.
- **Different**: `source_blocks` cuts a *post* per block (`split_posts`) instead of a
  heading, using X's own test contract — `data-testid="tweetText"` / `data-testid="User-Name"`
  / `<time datetime>` (CSS classes are generated per build, these are not). The author
  and posting date are put at the *head of the evidence*, because "who said it, when" is
  what a reader weighs a claim against, and Jev sees it in the same state. `unwrap_links`
  undoes X's `t.co` wrapper (X puts the real address in the anchor's *text*), so the
  signup page survives and a shortener never reaches a report. A promoted slot without
  `tweetText` is not a post, and its ad URL never enters the endpoint list.
- **Identical**: everything after that. `extract_api_urls` finds the URLs, `new_sections`
  drops hosts you already configured (by host, before any API spend), the same six
  questions go to Jev, the same thresholds decide, and an `endpoint` can still only be a
  URL *code* saw — a post can no more invent a host than a listing page could.
- **Reported**: the JSON report carries `"x": [...]` beside `"sites"`, and the Org file
  lists every source under `Sources:`, marking the signed-in ones — so a person can tell
  after the fact which pages this pass browsed with an account on the line.

Driver honesty about scrolling (a timeline is lazy-loaded, so this is where drivers
actually differ): `chromium --dump-dom` sees the **first screenful** and says so;
`browser-use` performs `X_SCROLLS = 6` scroll steps before reading the DOM;
`cua-driver` refuses the profile outright, because it binds a window somebody else
opened. **Measured here, not assumed**: with a session file present, a real chromium
render of an X search exceeded `BROWSER_TIMEOUT = 60` on this machine (Celeron/4 GB) and
the pass continued with nothing — so the live X path is only exercised end to end from the
desktop, signed in, with `--discover-driver browser-use`. Its tests run against a
hand-written fixture of the `data-testid` contract, so a silent regression there is
possible if X changes; the failure mode is zero posts, never an invented lead.

Tests: `scripts/test_discovery.py` (offline — the network and Jev are mocked, so the suite never spends API credit).

### Optional agentic reading (`--discover-agent`)

The third tier of the same pass: after Jev-eligible blocks are split and before they are
judged, a **chat model on the user's own gateway** follows one link per block and reports
what that page states. It exists because a directory row says "free tier" and nothing else,
while the vendor's own docs page says the deadline, the exact quota and the model names.

It is **one hop, evidence only** — the strictest boundary in this file:

| Thing | Rule |
|---|---|
| Opt-in | `--discover-agent` *and* `--discover`; without `--discover` nothing in `discovery.py` loads at all. `agent_enabled()` tests `is True`, so a truthy string or a MagicMock cannot open the tier |
| Route | `POST {gateway_root()}/v1/chat/completions` with `GOMODEL_MASTER_KEY` — the same gateway, the same key, the default `free` VM. `gateway_root()` is what makes a container-run pass reach the gateway at all (`gomodel`, not `localhost`). Deliberately *not* `api_root()`, which follows the Jev routes: one of those is api.typesafe.ai, where there is no chat route |
| What it may add | one labelled line of **quoted page wording** into the block's `text` (the evidence Jev reads), and `agent` provenance for the report |
| What it may not add | a host. `urls` grows only via `extract_api_urls()` on markup **code** fetched, so a confident sentence can never put a new endpoint into the Choice Jev is offered — the same rule that keeps Jev from inventing a host |
| Which links | `agent_links()`: only URLs already inside the block (markdown anchors, then bare URLs), only those matching `_AGENT_LINK_HINT` (docs/api/signup/pricing/console/free/promo/…), never the endpoint under judgment (its root answers JSON, it does not state terms), capped by `max_hops` |
| Refused link | anything on `X_HOSTS` — following a link into a signed-in source would browse with a person's account as a side effect; that risk is taken deliberately in `DISCOVERY["x"]` or not at all |
| Budget | `max_pages` for the **whole pass**, not per site, and it counts links **opened**, not links that paid off — it is a cap on work done, and a dead end costs as much wall clock as a read. One print line per site: `agent opened N page(s); M left in this pass`. Measured: `max_pages=1` still made four chat calls and took 383 s before the counting was changed, because only the last page answered |
| Failure | every failure is `None` and the block keeps its original description: no key (one named line), non-200, transport error, a reply with no JSON object. `parse_digest()` takes the first `{…}` via `raw_decode` and requires a `free_tier` key, so a fence or lead-in sentence is a format problem it survives — and prose with no object is dropped rather than guessed. A digest whose fields are **all** empty (`_digest_says_anything()`) adds no line and no `agent` block: that is a login wall, not a vendor with no free tier, and "[read url]" alone would make the evidence look enriched |

Registry: `DISCOVERY["agent"] = {"model": "free", "max_hops": 1, "max_pages": 6}`, read at
call time (`agent_config()` merges over defaults, same convention as `TYPESAFE`).

**Measured on this machine**, not assumed, through the live gateway on one ~500-word page:
the `groq` VM answered in **2.2 s**, the `free` VM in **8–40 s** (round robin over 72
models), `gemini` in **94 s** — and a thinking model on `free` once hit
`finish_reason: "length"` at 400 output tokens, which looks to a user like a page that
would not answer. Hence `AGENT_TIMEOUT = 120`, `AGENT_ANSWER_TOKENS = 1200`, and a
`chat_read()` branch that **names the knob** when a reply is cut off mid-object ("raise
`DISCOVERY['agent']['answer_tokens']` or name a faster model"). Pin a fast vendor VM in
`DISCOVERY["agent"]["model"]` (e.g. `"groq"`) for a pass you actually want finished: on the
live run the default `free` VM hit `ReadTimeout` at 120 s on one page, and that line names
the model knob rather than reporting a broken page.

**Where it actually fires** (measured against the two live seeds): a table row that carries
only a base URL has nothing to follow, so `awesome-freellm-apis` gave **0 of 26** blocks a
readable link, while the second seed gave **6 of 11** — its links are console/api-key pages
(`console.groq.com/keys`, `console.mistral.ai/api-keys`, `aistudio.google.com/app/apikey`…),
which is exactly the signup-half the report wants. So the tier earns its keep on seeds that
write prose, not on pure endpoint tables; add a source to `DISCOVERY["sites"]` and the print
line per site tells you whether it has anything to read.

Cost: the free chat quota of whichever model answers; a full six-page pass is a few thousand
tokens. `--discover-apply` is unaffected — `as_registry()` is a whitelist, so `agent` never
reaches `config/discovered_providers.json`; the persisted file stays plain config data that
works with no AI involved. The Org report shows `Agent read: [[url]]` per lead, with the
quote it produced in `offer`, and Jev — not the reader — remains the thing that accepted it.

Tests: same offline file (`scripts/test_discovery.py`); `requests.post` is mocked, so the
suite never spends quota either. One test asserts the **default** pass makes zero chat calls.

### Optional official-site confirmation (`--discover-official`)

The check that closes the loop the other two tiers only opened: a directory row says
"free", and the **vendor's own site** says whether it still is. It runs after
`--discover-verify` (which answers "does this endpoint exist") and before the picker, so
a person chooses with both claims on screen. Strictly opt-in, and it **reports — it never
deletes a lead**: a page that does not confirm a free tier is a reason to look, not a
verdict, because a pricing page that hides the free tier behind a login or a JavaScript
shell says nothing about whether the key works.

| Thing | Rule |
|---|---|
| Opt-in | `--discover-official` *and* `--discover`; `official_enabled()` tests `is True`, so a truthy string or a MagicMock cannot open the tier |
| Which page | `official_pages()`: a link the source page itself named whose URL says `pricing\|plan\|free\|tier\|promo\|trial\|credit` first, then a guessed `https://<registered-domain>/pricing` and `/free`, then the other named links last |
| The host | `marketing_site()` = the endpoint host with its service subdomain dropped (`api.chutes.ai → chutes.ai`, `integrate.api.nvidia.com → nvidia.com`), keeping the third label on a two-part public suffix (`api.deepmind.co.uk → deepmind.co.uk`, not `uk`). **Only the path is guessed; no host is ever invented** |
| Never offered | the endpoint host itself (it answers JSON, not terms), anything on `X_HOSTS` (following a link into a signed-in source would browse with a person's account as a side effect), and any private/literal address — `_PUBLIC_HOSTS` refuses `127.*`, `10.*`, `172.16.*`, `192.168.*`, `169.254.169.254`, `localhost`, `[::1]`, because untrusted page content chooses the URL this tool then fetches and cloud-metadata theft is the classic shape of that bug |
| Cost per page | a **guessed** path is a plain static GET and is *never* rendered (`official_page(guessed=True)`) — a 404 on a wrong guess must not cost the ~14 s a headless render takes on this machine. A **named** link may render, because a directory wrote it out as the place to read |
| The judgment | three of the *same* questions the discovery pass already asks, re-asked against the vendor page: `free_chat_now`, `needs_payment`, `durability` — `confirm_checks()` reads off the very same `FREE_TIER_MIN` / `PAYMENT_MAX` / `DURABILITY_MIN` constants, so this tier opens no new tuning surface. Batched through `system_one` like the rest (8 leads ≈ one call) |
| Three states | `confirmed: True` (the vendor's page clears the bars), `confirmed: False` (the page states terms that do not), `confirmed: None` with a `note` (nothing to read, budget spent, or Jev unavailable). `None` is never written as `False` — the difference is the whole point, and `official_tally()` keeps the three counts apart in the summary line |
| Budget | `max_pages` counts pages **opened** for the whole pass, dead ends included — a cap on work done, not on work that paid off. Over the budget a lead gets `not checked: pass budget spent` and keeps its place |
| The one thing it changes | if the vendor's page prints a calendar day next to a deadline word, that day **replaces** our guessed `expires` (`expiry_basis: "calendar"`, `window_days: None`) — an authoritative date beats a signup-relative guess, and `resolve_all_providers()` already honours `expires`. Nothing else about the lead moves |
| Registry | `as_registry()` is still a whitelist, so `official` never reaches `config/discovered_providers.json`; the persisted file stays plain config data usable with no AI and no browser |

**Measured live** (one pass over the three seed pages, 23 leads): 35 pages opened, **12
read**, and of those 12 → **2 confirmed, 10 the vendor's page did not state a free tier**;
**11 sites gave nothing** a static GET could read. 88 s and ~29k Jev input tokens
(well under a cent), which is why `DISCOVERY["official"]` defaults to
`{"tries": 3, "max_pages": 36, "paths": ["pricing", "free"]}` — a budget of 8 covered
only 5 leads in 14 s. The honest reading of that split: the tier mostly **refutes**, and a
refutation here is a directory row its own vendor does not back.

And one measured caution about `durability`, because it decides a lead twice: the same
`mistral.ai/pricing` page came back **confirmed** on one pass (free 0.87, pay 0.09,
durability **1.21**) and **not confirmed** on the next — 1.21 sits one hair above
`DURABILITY_MIN = 1.0`, and that page is largely a list of EU countries. The report keeps
all three numbers plus `fell_under`, so a person can see the margin instead of trusting a
flip. (Same lesson as the pinned Jev build: an alias move or a page reflow can shift a
borderline lead, not a settled one.)

Outputs: the JSON report carries `"official": {tries, max_pages, paths}` beside
`"agent"` (null when off) and per lead an `official` block — `url`, `site`, the three
probabilities, `quote` (the vendor's own sentence, first 300 chars — the *page's* words,
not a summary), `checked_on`, `note`, and `tried`: the first page the tier opened when
none could be read (`confirmed: None`), because the address a static GET could not
render is still the address a person can open in a browser. The Org file puts that page
on the lead's `Offer details:` line, with the one-line
outcome, a `#+BEGIN_QUOTE` of the vendor's sentence and `There Jev read: …`; the picker
prints the same line under the directory's own offer, so the two claims sit side by side.

Tests: same offline file. `requests.get` is patched to raise in the default-path test, so
a plain `--discover` provably opens no vendor page at all.

## Agent Config Sync (`agents.py`)

One script for all agent/client configs. Which agents get synced is configured via `AGENTS` in `sync_config.py` (one entry per agent; no per-agent scripts):

```python
AGENTS = {
    "opencode": {},                                # → ~/.config/opencode/opencode.jsonc
    "goose": {"set_default": True, "model_names_only": True},  # → ~/.config/goose/custom_providers/gomodel.json
    "qoder": {"dotfiles": False},                  # → ~/.qoder/settings.json (ONE key in it)
}
```

Goose options: `set_default` (bool), `default_model` (str), `store_secret` (bool, default True — stores `GOMODEL_MASTER_KEY` in goose's secrets.yaml from env or the project `.env`), `model_names_only` (bool — drop pools whose *name* reads like a model, see below). Per-agent `output` (path) overrides the default.

**`"model_names_only": True` (goose today) is the fix for "Goose keeps showing provider
names instead of models".** Measured on the live file: 33 of its 126 entries were bare
pool names — 8 per-provider VMs (`kilo`, `groq`, `openrouter`…) and 15
`[cross-provider]` family pools (`nemotron-3-ultra-550b-a55b`, `gemma-4-26b-a4b-it`,
`laguna-s-2.1`, …). A family pool is *named after a model*, so it is indistinguishable
from the real `kilo/nvidia/nemotron-3-ultra-550b-a55b:free` beside it in a picker; that
is what the complaint meant, and the previous answer ("bare names are virtual models by
design, all 34 exist in config.yaml") was true but not the problem. `vm_reads_like_a_model()`
drops exactly those two kinds, so a person is left with `provider/model` ids plus the
pools nobody mistakes for a model (`free`, `multimodal`, `aa-*`, `arena-webdev*`) — and
those stay because `default_model: free` is one of them, so dropping all pools would
break the config the same run writes. After the fix: **101 entries, 8 bare names, zero
names the gateway does not serve**, both write legs byte-identical, and `free`/`gemini`
re-measured `200` — a dropped *alias* is still callable in the gateway (`gemini` → 200),
the flag only removes it from the client's list. `scripts/test_sync.py::TestGooseModelNamesOnly`
(7 tests) is the spec, including "an absent `agent` never loses a pool" and the other
agents being unchanged.

**OpenCode v2 wants a different block than v1 did — and a missing per-model `limit` is a 400.**
Measured against 2.0.27 (the Guix `opencode2-bin` package), after the user upgraded:
the `gomodel` block must carry `npm: "@ai-sdk/openai-compatible"`, because v2's
ModelResolver refuses a provider without an SDK package (`UnsupportedPackageError`)
before any request is sent; it must carry **no provider-level `id`/`api`/`_generated_by`**,
which v2 logs as "omitted unsupported legacy setting" and then dies on with
`TypeError: Invalid URL` at `LLM.compile`; and it must carry **no `options.apiKey`**,
because v2 does not expand `{env:...}` there — it sent the literal string and the
gateway answered `invalid master key`, so the credential is resolved from
`env: ["GOMODEL_MASTER_KEY"]` instead. Closed by the client's own author in dotfiles
`7768754` (his commit message records the three measurements); until this session the
generator still wrote the v1 shape, so a sync would have undone that hand fix.

Then the prompt bug: **v2 sends `limit.output` as `max_completion_tokens`**, and with no
`limit` in the block it chose a value above Groq's ceiling — the user's prompt failed with
Groq's own sentence, reproduced 2026-10-20 through the gateway on
`groq/qwen/qwen3.8-27b`: `max_completion_tokens=32000` → `` `max_completion_tokens` must
be less than or equal to `16384` `` (`... the maximum value for ... is less than the
context_window for this model`), while `16384` answered `PONG`. `opencode_model_limits()`
is now the one rule, and it matches what Goose and mcode already use: a `groq/` id — or the
bare `groq` pool, which routes only Groq legs — gets `{context: 16384, output: 4096}`;
everything else, including heterogeneous pools such as `aa-coding`, gets
`{context: 128000, output: 4096}`, because 4096 is the measured minimum every leg of this
gateway accepts (see `build_minimax_entry`). v2's schema requires both keys
(`models.<id>.limit: {context, output}`). Verified end to end after regenerating the live
file: `opencode run -m gomodel/groq/qwen/qwen3.8-27b` → `PONG`, `-m gomodel/aa-coding` →
`PONG2`. Spec: `scripts/test_sync.py::TestOpenCodeModelLimits` (5 tests) plus
`test_carries_the_v2_provider_shape`.

**Qoder has no provider file of its own**: its custom providers live inside `~/.qoder/settings.json` under `providers.<id>`, beside the user's own settings (`permissions`, `mcpServers`, `model.name`, a hand-added provider). So `sync_qoder` loads the file, owns exactly ONE key (`QODER_PROVIDER_ID`, plus any older key whose `baseUrl` is the gateway) and rewrites nothing else — verified live: the user's tokenharbor provider and every other block survived.
Its `apiKey` is stored **literally** (Qoder has no `{env:VAR}` indirection — its own provider holds a literal key), which is why its AGENTS entry carries `"dotfiles": False`: a redirected copy would commit a live gateway key into the dotfiles git repo.

**`DOTFILES_DIR`** (sync_config.py, e.g. `"$DOTFILES"`): when set, an agent config is written under it at the **same path it has under `$HOME`** — `~/.config/goose/x.json` → `$DOTFILES/.config/goose/x.json`, `~/.qoder/settings.json` → `$DOTFILES/.qoder/settings.json` — because Guix Home's `home-dotfiles-service` links `dotfiles/<rel>` → `$HOME/<rel>` (run `guix home reconfigure` to propagate). Opt an agent out with `"dotfiles": False` to write only its real path. Unset/unresolvable env var → direct writes. GoModel's `config.yaml` is NOT affected — it always lives in the project's `config/` directory. A client's `gomodel` model list is gated by **`is_client_excluded()`** — media and client-only providers (and System One models) stay out, because a chat client offered a model with no chat route gets a failing first call. An `aggregate_vm_excluded` provider is deliberately **not** excluded by it: keeping a provider out of `free` is a different question from whether a client may call it, and its own VM exists so a client can be pointed at it. The `client_only` branch has its own route: `build_zen_provider()` writes Zen's caught `-free` ids into OpenCode's **own** `provider.opencode` block (ids only, and `opencode` appended to `enabled_providers` when the user set that allowlist — see "OpenCode Zen" above).

**An existing config that does not parse is backed up and then REFUSED — never rebuilt.** `load_json` returns `None` for that, and `_backup_if_unparsed()` returns the `Path` of the copy it wrote (`None` when there was nothing to lose: no file, or a file with no bytes — a 0-byte file is still written through). `sync_opencode` and `sync_qoder` raise `RuntimeError` on it, naming the backup and "Fix the JSON and re-run"; `run_agents` reports the agent as `❌ …` and continues with the others, so one broken file never breaks a sync. Measured, which is why the rule exists: one stray newline inside a generated model's `"id"` key — an accidental keystroke in Emacs — made the dotfiles `opencode.jsonc` invalid JSON, and the rebuild wrote a file holding only `$schema` and the gomodel block. `instructions`, `model`, `small_model`, `snapshot`, `watcher`, `compaction` and `enabled_providers` were all gone; recoverable from the `.bak`, and only recoverable there. The same guard on the YAML side is `set_default_model()`, which refuses a file that is not readable YAML or not a mapping (an empty file is `{}` — nothing to protect).

`_strip_jsonc` (load_json) is stricter than it looks: it must never touch string contents. A JSONC file whose list/object **closes right after a string** (`["a", "b"]`, `{"k": 1, "s": "v"}`) used to lose that string's closing quote to the trailing-comma strip, so `load_json` returned `None` and — before the refusal above — the sync silently rebuilt the client config from scratch. `TestLoadJson.test_string_as_last_array_item` is that regression, and `_backup_if_unparsed` copies the source file's mode onto the backup (these configs hold API keys and are normally 0600).

**A container run cannot write the host's `~/.config`, and now says so.** Inside
`docker compose run` `HOME` is `/root`, so the "original" leg of a dual-write is
`/root/.config/...` — a path in the container's own filesystem, deleted by `--rm` —
while `DOTFILES` is `/dotfiles`, a bind of the **host** dotfiles dir
(docker-compose.yml), so that leg does land on the host. The two legs of one write are
therefore not equivalent, and `leg_reaches_the_host()` is the one predicate that knows
it, reading `HOST_VISIBLE_PREFIXES` (`sync_config.py`) — the prefixes compose really
binds: `/dotfiles` and `/app/config`. **`/app` itself is baked into the image, not
mounted**, so naming it would be the same false promise the `discovery_report.org`
path already made. Measured 2026-10-07, this is how the live Goose config fell a whole
generation behind its dotfiles twin: **10 model names no longer served** (`gemini/
gemini-3.6-flash`, `gemma-4-31b-it`, `kilo/qwen/qwen3.8-27b:free`,
`openrouter/stealth/space-bunny-alpha`, the bare VM `gemma-4-31b-it`…) while every run
in between had printed its own `✅ goose: /root/.config/... (N models)` for the
evaporating path — two success lines that meant different things. So `run_agents` writes
both legs and then prints one `⚠️` per agent naming the leg that did **not** reach the
host and the host-side command that fixes it (`uv run modelfisher agents`). A
single-destination agent has the same trap without a second leg to compare against —
`qoder` carries `"dotfiles": False`, so a container run updates only
`/root/.qoder/settings.json` and leaves the host's real `settings.json` stale in
silence; the warning covers it too. `scripts/test_sync.py::TestDotfilesRedirect` pins
both the mounted and container-local answers and the warning for one-leg agents.

```bash
uv run python scripts/agents.py                    # sync all configured agents
uv run python scripts/agents.py --agents goose     # specific agents
uv run python scripts/agents.py --list-agents      # show implemented/configured agents
uv run python scripts/agents.py --dry-run          # preview only
```

The benchmark file has the same standalone CLI, and one flag the sync does not
expose (a source at a time, e.g. only the free page read):

```bash
uv run python scripts/benchmarks.py --sources arena   # one source; writes config.yaml + reloads
uv run python scripts/benchmarks.py --list-sources    # name | key env | rankings
```

sync.py runs agent sync after the config save (skip with `--no-agents`). Per-agent failures are reported and skipped — one broken agent config never crashes the sync.

## BENCHMARKS (`sync_config.py` → `benchmarks.py`)

`BENCHMARKS` dict. Key = benchmark name. Config holds `url`, `paginated`, `rankings` (list of ranking names), and `failover` (list of rankings that should create failover VMs — defaults to all rankings if omitted). Field mappings (ranking name → API field) live in `BENCHMARK_FIELDS` in `benchmarks.py`, NOT in config.

Sources today:

- `"aa"` (Artificial Analysis) — `rankings: ["intelligence", "coding"]` → `artificial_analysis_intelligence_index`, `artificial_analysis_coding_index`. No `failover` key, so **both** VMs are `failover` (measured in `config.yaml`: `aa-intelligence` failover/66, `aa-coding` failover/65) and both are paginated JSON behind `AA_API_KEY`.
- `"arena"` (arena's Code Arena **WebDev** leaderboard) — `"kind": "public"`, `rankings: ["webdev"]`, field `rating` (arena's bootstrap Elo). Read from **arena's own CC-BY-4.0 dataset** on HuggingFace's `datasets-server`, not from arena.ai's page — see below.

### A `kind: "public"` source: keyless JSON, and why arena is read from its dataset

`source_needs_key()` is the ONE place that decides it (`!= "public"`), used by `fetch_benchmark_data`, `_benchmark_key_available` and `list_sources_line`. A public source has no key, no `api_key_env`, and prints `none (public)` in `--list-sources`. Its rows come from `_fetch_public_items()`, which walks the endpoint **offset by `PUBLIC_PAGE_SIZE` (100) until a page comes back short** — measured: `datasets-server` answers `422 "Parameter 'length' must not be greater than 100"` and the reply carries no total, so a short page is the only end-of-table signal there. Per-protocol mapping lives in `PUBLIC_PARSERS` (keyed by source name, like every other field map); an unknown name is refused by name, printing the parsers that exist.

**The loop counts RAW rows, never filtered items.** `parse_arena_rows()` keeps only `category: "overall"`, so a whole page of another category yields zero items and *still* requested the next page. Stopping on a short item list would silently drop every leaderboard row after that page — the failure is invisible (a valid, shorter VM) so the count is deliberately taken before the filter.

**Why not the page, since arena.ai renders it.** This source was first built as `kind: "page"`: `parse_arena_page()` read the Next.js **flight payload** (`self.__next_f.push([1,"…"])`, first `"entries":[…]` array) out of the rendered HTML, because arena has no public API (measured: every `/api/…` path answers `403 {"error":"Route not allowed"}`). It needed two things that should never have been paired:

- **`requests`' own user agent got a Cloudflare "Just a moment…" 403; a browser string got 200.** So the code presented itself as something it is not, to pass a control the vendor installed.
- **The terms prohibit the fetch anyway**: "access[ing] the Services through programmatic or automated means", and "spiders, robots, scrapers, crawlers … to 'scrape', extract, or download data, **including AI Service names, identifiers, or versions**, from any web pages". `robots.txt` *allows* `/leaderboard/code/webdev` — when the two disagree, the terms bind. A revocable exception is granted only to public search engines.

And the alternative to the costume was worse, not better: a real headless `chromium --dump-dom` of that page (the `discovery.py` driver, system binary) on this machine produced **0 bytes in 120 s** — Cloudflare's JS challenge on a Celeron/4 GB — where `requests` had answered in under a second. `browser-use` is opt-in, lives only in `discovery.py`, costs 40–110 s a page here, and the modelfisher image has no chromium at all, so it cannot run under `docker compose run` either. A heavier browser fetched *specifically to clear a bot filter* is a larger evasion, not a smaller one — and it would still breach the same clause.

What replaced it is the same data with permission: [`lmarena-ai/leaderboard-dataset`](https://huggingface.co/datasets/lmarena-ai/leaderboard-dataset) is arena's own publish-our-numbers dataset, **CC-BY-4.0**, and the `overall` category of its `latest` snapshot is the identical table — measured row-for-row (`claude-opus-5.5-max` 1817.84 at rank 1). `parse_arena_rows()` maps `model_name` → `name` **and** `slug` (it is the only name the dataset gives, and it is the display name the leaderboard shows) and `rating` → `evaluations.rating`, so no matching code changed. One request answers in ~0.6 s with `requests`' own user agent and no headers at all.

The split is not 1:1 with the page and that is the useful part: the `webdev` config's `latest` split holds **300 rows — 137 `overall`, 113 `webdev`, 50 `image_to_webdev`**. `overall` is the 137-row leaderboard the site renders; the other categories re-rank the same models against a narrower task, so reading them as one table would rank a model twice at two different scores. **One dataset config = one ranking**: another category is another `BENCHMARKS` entry with its own `BENCHMARK_FIELDS` row, not a second value in `rankings`.

Failure shape is deliberate and unchanged: a non-200, a body that is not JSON, or a page that yields no rows prints one line and returns `[]` — and a *later* page failing keeps the pages already read, because the ranking is best-first so a shorter head still orders the VM correctly. A third-party outage can cost a skipped source, never an aborted sync.

Measured overlap: **5 of 137** arena rows hit this config's free-tier pool (`qwen3.8-27b`, `gemini/gemini-3.5-flash-lite`, `gemini/gemini-3.1-flash-lite-preview`, and OpenRouter's `inkling` / `inkling-small`), because the leaderboard is dominated by paid flagships (83 of 137 are `Proprietary`). That is the honest size of `arena-webdev`: a short ranked head plus the `VM_FALLBACK_APPEND` tail — and the reason arena is **not** in `VM_RANKING_DEFAULT`, where a 5-model ranking would displace `aa-coding` as the order of every list VM. Name it per-VM in `VM_BENCHMARK_RANKING` instead.

`scripts/test_sync.py::TestArenaWebdevSource` (17 tests) is the spec, including `test_the_html_scraper_is_gone` — it asserts `BROWSER_USER_AGENT`, `parse_arena_page`, `PAGE_PARSERS` and `_flight_payload` do **not** exist on the module, so the deception route cannot come back quietly.

Measured live (canonical `docker compose build` → `run --entrypoint python modelfisher scripts/benchmarks.py --sources arena`):

```
  Benchmark: ARENA
  Fetching rows from offset 0...
  Fetching rows from offset 100...
  Total items: 137
  Matched 5 models against config
```

**A single-source run is noisy by design**: the other sources' rankings are in `VM_RANKING_DEFAULT`, so every list VM prints `ranking 'aa-coding' was not computed this run, skipping` and is left exactly as it was — no reorder and no strategy flip without the data to order by (`apply_vm_rankings` only touches a VM when at least one spec was actually available).

**The rule for the next source like this**: a page is not "public" because it is public to a browser. Read the terms before the endpoint, and look for the vendor's own licensed dataset first — `HuggingFace` and a CC-BY license beat a scraped table even when the scrape works.

### VM ranking (`VM_BENCHMARK_RANKING` in `sync_config.py`)

Maps list-based VM sources to a ranking spec `"<benchmark>-<ranking>"` (e.g. `{"free": "aa-coding"}`). After each benchmark sync, matching VMs get their targets reordered best-ranked-first and their strategy switched to `failover`. Unranked targets keep their original relative order at the end. Implemented in `apply_vm_rankings()` in `benchmarks.py`; runs inside `run_benchmarks()` (skipped in dry-run).

## Important constraints / gotchas

- NEVER write builtin provider URLs to config.yaml (GoModel knows them).
- Z.ai models are hardcoded — no API calls.
- OpenRouter probing must filter to free models FIRST to avoid charging credits.
- HTTP-0 (connection) failures are cached but NOT ignored: `bulk_retry_http0()` re-probes them in one pass after the provider sync (recovered models are added back to the provider entry + VMs; persistent failures keep their cache entry with a refreshed timestamp). Permanent 4xx (incl. 400) failures are cached and skipped.
- YAML output must be sanitized to prevent `&id`/`*id` anchor/alias spam.
- Expand env vars (`os.path.expandvars`) for probing but write UNEXPANDED `${VAR}` to config.yaml so it stays portable.
- A builder writes `round_robin` when it creates a list VM, and **the benchmark step then re-ranks and re-strategises it to `VM_STRATEGY_DEFAULT` (`failover`) for EVERY list VM whose targets any configured ranking covers** — `VM_RANKING_DEFAULT` (today `["aa-coding", "aa-intelligence"]`) applies to all of them, while `VM_BENCHMARK_RANKING` is for naming a ranking for one specific VM. `VM_BENCHMARK_RANKING` is currently `{}`, so it is `VM_RANKING_DEFAULT` that decides strategy, not that map — measured: a full sync flipped six cross-provider family pools (`gpt-oss-120b`, `gpt-oss-20b`, `qwen3.8-27b`, `gemma-4-31b-it`, `gemma-4-26b-a4b-it`, `glm-4.7-flash`) from `round_robin` to `failover` with no `VM_BENCHMARK_RANKING` entry involved. A *scoped* run (`--providers x`) prints `ranking 'aa-coding' was not computed this run, skipping` and leaves strategies alone, which is why the flip only shows up after a whole sync. Benchmark VMs use `failover`. **`-image` pools are always `round_robin`** — the images endpoint documents no failover — and `apply_vm_rankings()` must therefore never touch one; it is kept out by name (`build_image_vms` runs after the benchmark sync and re-asserts the strategy anyway).
- **A host-side run with no benchmark key silently de-ranks the live config, and the
  pools it breaks are exactly the ones every run rebuilds.** The keys live in `.env`,
  which **compose** injects via `env_file` — a `uv run …` in a shell that never sourced
  `.env` therefore has `AA_API_KEY` unset, prints `⚠️  aa: AA_API_KEY not set, skipping.`
  and *continues*. Continuing is the damage: `apply_vm_rankings()` skips any VM whose
  ranking "was not computed this run", so such a VM keeps the `round_robin` its builder
  wrote when it created it. Measured 2026-10-18: the host-side discovery pass after a
  container sync left **19 of 37 pools at `round_robin`** — all 19 `[cross-provider]`
  family pools, because step 3 rebuilds those on *every* run, while a per-provider VM is
  rewritten only when its provider is synced and so kept its older `failover`. No target
  set changed (`free` 93 → 93), the gateway reloaded it, and `git diff --stat` showed 48
  insertions / 48 deletions — noise. **Check a config by strategy, not by membership:**
  `rg -c 'strategy: round_robin' config/config.yaml` (0 is the ranked answer today; the
  `-image` pools are the one legitimate `round_robin` population, and there are 0 of
  those right now). The repair is the canonical **unscoped** `docker compose run --rm
  modelfisher`: resume state means it re-probes almost nothing, yet the benchmark step does
  not depend on the provider fetches, so all 19 came back `failover` in one pass. Do not
  "repair" it with a scoped `--providers` run — that is the still-open narrowing bug (#56).
- **A generator never enters a chat path**: `split_models` → `filter_chat` drops it, so it is not probed *as chat*, not in `free`/per-provider/cross/benchmark/multimodal pools, and not in any client's model list — while STILL declared in `providers.<name>.models` with `metadata.modes: [image_generation]`, because allowlist mode checks the `model` field of an image body too. `image_pool_violations()` re-checks the whole finished config on every `save_config` and prints what broke rather than trusting the builders. GoModel does not enforce this for us: its docs state that modes/categories "drive dashboard grouping only — routing never blocks on them", so `/v1/chat/completions` will happily forward an image model.
- **Being a generator is not evidence it can draw**: pooling additionally needs a fresh verdict in `probe_cache.json → images.<provider>.<model>` (`--probe-images`, 30-day TTL). A name read put 19 generators that answer `400`/`429` into *every* `-image` pool, and with no failover on that endpoint that is one failed draw in N. Declaration stays (the route may work later); only the pool waits for a picture. See rule 4 of "Image-generation models".
- **A resumed sync re-reads no listing**, so capability changes that depend on a provider's `/models` payload (image detection is the case that found this) show up as zero until `--start-over`. Not a bug in the detection — a property of resume state; `--fresh` additionally discards the probe cache.
- **`<benchmark>-<ranking>-image` looks like a benchmark name to a prefix test.** `parse_ranking_spec("aa-intelligence-image")` returns `("aa", "intelligence-image")`, so `_is_benchmark_vm()` was True for an image sibling — and `append_fallback_vms()` (which widens `aa-coding`/`aa-intelligence` with the `free` VM's models, per `VM_FALLBACK_APPEND`) therefore poured **chat** models into an `-image` pool. Found by reading the live config, not by a failing test: on the run that first *created* the pools the benchmark step ran while they did not yet exist, so the very first sync looked clean. Now `_is_benchmark_vm()` refuses any `-image` name, `_resolve_vm_specs()` refuses it too (an `-image` pool is never re-ranked, so its strategy stays `round_robin`), `build_target_map()` offers a benchmark neither a declared generator nor a cross-provider `-image` pool (its second branch selects on the `[cross-provider]` marker, which the image siblings carry), and `save_config` checks the invariant **from both sides in one walk**: `image_pool_violations()` returns a pair — generators held by a pool whose name lacks the suffix, and non-generators held by an `-image` pool.
- **A benchmark source's key requirement is registry data too** — `"kind": "page"` reads a public web page with no credential, and `source_needs_key()` is the ONE place that decides it (used by `fetch_benchmark_data` and by `_benchmark_key_available`, so a page source can appear in `VM_RANKING_DEFAULT` with no key to set). Everything else in `BENCHMARKS` is an API and still refuses to run without `{NAME_UPPER}_API_KEY`. See "BENCHMARKS".
- Legacy scripts (`cloudflare_sync.py`, `google_sync.py`, `groq_sync.py`, `zai_sync.py`, `common.py`, `openai_generic_sync.py`, `aa_sync.py`, `opencode_sync.py`) are superseded and should be deleted/ignored.
- `--probe-multimodal` and `--probe-multimodal-all` flags control multimodal VM construction (see "Multimodal detection" section above).
- **Client model names**: `collect_model_ids` builds `<provider>/<id>` but does NOT double-prefix an id that already starts with its provider (`openrouter/free` stays `openrouter/free`). Measured against the live gateway: it answers both `openrouter/free` and `openrouter/openrouter/free` (a built-in router alias plus the plain join), so the dedupe is what keeps that name valid. Two entries in the current list are dead for a different reason — `groq/compound`, `groq/compound-mini` come from Groq's own listing and 404 upstream in **both** spellings, so they are stale provider data, not a naming bug. Re-syncing `groq` is the fix.
- The AI layer is never implicit: nothing outside `--discover` calls Jev or a browser, and a missing key (every route names its own `api_key_env` in `TYPESAFE["routes"]`; a route with no key is skipped, and with no usable route at all the pass prints one line naming them) degrades to a skip line rather than an error. Persisted finds are plain config data precisely so the default path stays deterministic. Note the split: **Jev asks the gateway first and falls back to the vendor hosts, the optional chat reader never leaves the gateway** — `--discover-agent` posts to `gateway_root()/v1/chat/completions` with `GOMODEL_MASTER_KEY`, because chat is what the gateway serves and a Jev route that points at `api.typesafe.ai` has no chat route at all. A fallback that succeeds quietly also moves the cost off the gateway's audit trail, which is why `_report_usage()` prints the answering route's `label` on every request.
- **GoModel loads `config.yaml` at start and on `gomodel --reload` — and modelfisher now runs that reload for you.** Every write path ends in `reload_after_write()` (see "Gateway auto-reload"), so a sync no longer leaves its own output unread. What still needs a manual `docker restart <gomodel>`: anything a reload does *not* re-read — `PORT`, `PID_FILE`, `GOMODEL_DEMO_MODE`, and environment changes that are not in `.env`. A `400 no provider found for provider type: jev` from the System One passthrough is the classic *stale-config* answer (it named exactly that before the auto-reload existed): ask the gateway to reload before you doubt the key.
- **The gateway's root is not one string, and no domain may answer it on its own** — `http://localhost:8080` on the host, `http://gomodel:8080` inside `docker compose run`, where localhost is *refused* (measured). `sync.gateway_root()` is the single resolver, applied at every place that **calls** the gateway (image CLI, `--probe-images`, the Jev routes, the `--discover-agent` reader) and never at a place that **writes** a client config (`agents.py`: its `baseUrl` is read on the host, where `gomodel` does not resolve). A per-domain `DEFAULT_*_GATEWAY` constant is the bug that made a container pass fail quietly — `test_the_gateway_root_is_resolved_in_one_place` asserts those names stay gone. See "The gateway root is one resolver, not four".
- **Media providers need their entry in config.yaml even though nothing chats to them** — allowlist mode (`CONFIGURED_PROVIDER_MODELS_MODE=allowlist`) checks the `model` field of a passthrough body against the caller's allowlist. Declare the model, create no VM.
- **A client-only provider gets no VM at all** — `"client_only": True` means the `providers.<name>` block is written (allowlist mode needs it) and *nothing else is*: no `<name>` VM, no `<name>-agent` VM, no `free` targets, no goose/qoder model list. `sync_provider` prunes a stale `<name>` VM left by an older run rather than refreshing it, so a `config.yaml` written before the rule heals on the next sync. The models reach the user through that client's own config, written by `agents.py`.
- **`aggregate_vm_excluded` is the *other* confinement, and the two are not interchangeable** — it keeps the `<name>` VM (round_robin) and writes that VM into every client's model list, while `client_only` kills both. Measured live on Zen, because it matters which one to declare: **6 of its 7 caught `-free` ids answer `403 "OpenCode's free tier can only be used from within OpenCode"` through the gateway**, so for Zen only `client_only` gives a working model list, and `aggregate_vm_excluded` gives a pool that fails 6 calls in 7. Ask the endpoint before choosing; the difference is upstream's, not something a listing can say.
- **Passthrough URL derivation**: everything after `/p/<provider>/` is appended to that provider's `base_url`, so a `base_url` ending in `/apikey` plus suffix `requests` is `.../apikey/requests`. Set `base_url` to the provider's real API root, not the page you read about it.
- `probe_cache.json` is in `.gitignore` and bind-mounted by `docker-compose.yml`: if it does not exist when the container starts, **Docker creates it as a root-owned directory**, and every later cache read/write fails (`IsADirectoryError`). Fix with `rmdir probe_cache.json && printf '{}' > probe_cache.json`.
- **A gptel tool must be activated, not just registered.** `gptel-make-tool` (gptel-request.el) stores the struct in `gptel--known-tools` — the menu of things you *could* offer — and `gptel-tools` (what actually goes out with a request) stays `nil`. `hy-image-register-tool` in $DOTFILES therefore pushes the struct onto `gptel-tools` itself. Separately, `gptel-use-tools` is `(choice t force nil)` — **there is no `'confirm` value** — and it defaults to `t`; per-call confirmation comes from the tool's own `:confirm` slot read by `gptel-confirm-tool-calls` (`auto` = tool decides). Verified against gptel 20260906.334; an earlier version of that function registered only, so `generate_image` was silently never offered.
- **gptel cannot generate images, by design.** Upstream issue karthink/gptel#1522: the maintainer states image output needs a whole different UI and is not planned before ~2027. Nothing on MELPA/ELPA/NonGNU does it for gptel (`dall-e-shell` and `org-ai` are their own clients), and MCP image servers are useless here because gptel converts every MCP tool with `mcp-make-text-tool`. Tool *results* are text (`gptel-post-tool-call-functions` documents ":result … serialized to a string"), so the correct shape is: tool writes a PNG, returns a path or a buffer-mode-appropriate link, and let `org-display-inline-images` / `markdown-display-inline-images` render it.

## Recent Session Learnings & Updates (Listing-Declared Free Tiers, Guix Dual-Write, Campaigns & Media)

### 1. No-Probe Providers: one rule, two routes
- **Zero Per-Model Requests**: a provider whose *listing states its own free ids* is cut by suffix and never probed — `openrouter` (a price check in `filter_chat`, so it stays in code as `NO_PROBE_PROVIDERS`), and anything the user declares with `"free_suffix"` in `sync_config.py` (`opencode` → `-free`, `tokenharbor` → `:free`). Both routes mean no per-model request, so no 429s and no spent credits.
- **Not-probed, not-pooled and not-offered are three different facts**: `is_no_probe()` (trust the listing, skip the probe), `is_vm_excluded()` (keep out of the aggregate pools) and `is_client_excluded()` (no chat client may name it) are separate registry keys, so a provider can be any combination — OpenRouter and TokenHarbor are no-probe but *are* in the aggregate pools; OpenCode Zen is no-probe and aggregate-excluded, yet still callable by a client through its own VM. `is_vm_excluded() = is_media() or is_client_only() or is_aggregate_excluded()`, while `is_client_excluded() = is_media() or is_client_only()`.
- **Multimodal Heuristics / Metadata**: Multimodal capabilities for listing-only providers are detected from the `input_modalities` field or name/description fallback rules. Zen states neither, so `is_systemone_model()` and `is_image_model()` are name reads there.

### 2. Guix-Managed & Dual-Write Agent Configs
- **Dual-Write Support (`WRITE_ORIGINAL_DIRS = True`)**: Agent configurations are written simultaneously to their `DOTFILES_DIR` (for Guix Home management) *and* their standard original locations under `~/.config/` for instant local availability.
- **Symlink Unlinking**: File writing utilities (`save_json`, YAML dumpers) automatically detect if target paths in `~/.config/` are symlinked to read-only paths (such as the `/gnu/store/`), securely unlinking them before writing to bypass permission restrictions.

### 3. Temporary Campaigns, Media Providers, and Image Generation
- **Expiry as a data field, not a code path**: `"expires"` + `"campaign"` on any `PROVIDERS` entry turn a time-limited free offer into a self-removing provider. Filtering happens only inside `resolve_all_providers()`, so the sync, the VM builders, the agent writer and the stale-provider purge all inherit it without knowing about it. See "Temporary campaigns and media providers" for the rule details.
- **Media ≠ chat, and the distinction is enforced in one predicate**: `"media": True` (e.g. `gmi-image`) keeps a provider out of probing, out of every virtual model and out of the chat clients' model lists — while STILL being written to config.yaml, because allowlist mode checks the `model` field of a passthrough body. `is_media()` → `is_vm_excluded()` is the chain; `build_gomodel_provider()` in agents.py gates on it too, which is what dropped opencode from 99 to 90 models.
- **Declared metadata is passed through**: a `"metadata"` block on a hardcoded model reaches config.yaml verbatim (`model_config_entry()` in providers.py). `metadata.modes: [image_generation]` is what makes `/v1/models` advertise an image model as an image model rather than a chat one.
- **Two routes, one command**: `scripts/images.py` (`uv run modelfisher image "a red fox"`) picks the gateway's documented `/v1/images/generations` for a generator the sync *caught* (`--target free-image`, `gemini-image`, `gemini/gemini-3-pro-image`), and keeps GoModel's **passthrough** `/p/{provider}/…` for a declared *media* provider (`--target gmi-image`) — because that endpoint forwards an OpenAI-shaped body and GMI's media API wants its parameters under `"payload"`. `hy-image.el` in $DOTFILES is the Emacs client for the passthrough half only (submit → poll → curl → display, plus a gptel tool); it has no `-image`-pool route yet.
- **Emacs here is `emacs -nw`, so "display the image" needs an external renderer**: the GUI branch uses `create-image` inline; the terminal branch shells out to `chafa` and re-applies the ANSI escapes with `ansi-color-apply-on-region`. The PNG is written to disk either way, so a missing renderer costs a picture in the minibuffer message, not the work.
- **Verified end to end** (not assumed): sync → config.yaml with `modes` → `docker restart` of the gateway → `/v1/models` listing `gmi-image/hy-image-v3.5-preview` → `modelfisher image` → a 6.8 MB 2304×1728 PNG → the same generation from the live `emacs -nw` session → 5.75 MB 2720×1520 PNG in `~/Pictures/hy-image/`.
