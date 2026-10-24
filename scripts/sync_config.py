#!/usr/bin/env python3
"""
Provider and benchmark configuration for LLMFisher sync.

THIS IS THE ONLY FILE YOU EDIT.

Structure:
  PROVIDERS = {
      "builtin": { ... },     # GoModel built-in providers: name → API URL
      "<name>": { ... },      # Everything else
  }

  BENCHMARKS = {
      "<name>": { ... },      # Benchmark sources for model ranking
  }

Resolution logic (handled by providers.py / sync.py):
  1. Name in "builtin" dict    → GoModel type = name, URL = value
  2. Entry has "type" key      → custom-named built-in (e.g. ollama-cloud → type: ollama)
  3. Entry has "models" key    → hardcoded models (id, description, metadata),
                                 written straight to config.yaml, NO API calls
  4. Entry has NO "type" key   → defaults to type "openai", base_url required

Optional keys on any entry:
  "api_key_env"  env var holding the key (default {NAME_UPPER}_API_KEY)
  "keyless"      True when the offer needs NO credential: the key env is still
                 named (so a later BYOK entry is a one-line edit) but an unset
                 one never skips the provider, no `api_key` is written to
                 config.yaml, and requests carry no auth header at all
  "media"        True for non-chat generators (image/video/audio): never probed,
                 never in a chat VM, reached via GoModel's passthrough route
  "free_suffix"  the offer names its own free ids by a suffix ("-free", ":free"):
                 cut the listing by it and probe nothing, since a probe from here
                 only fails on a tier the listing already states
  "client_only"  True when those models answer only inside their own client:
                 no VM, no aggregate pool, no other client's list
                 — agents.py writes them into that client's own config instead
  "aggregate_vm_excluded"  True keeps a provider out of the shared pools (`free`,
                 cross-provider, benchmark, multimodal) while still routing it
                 through the gateway: it gets its own `<name>` VM, which a client
                 can be pointed at. Use it when the offer is a quota of its own
                 that a round robin over every free model would spend wrongly.
  "client_agents"  which agent configs may name this provider's models (a list of
                 AGENTS keys, e.g. ["opencode"]). Absent = every chat client gets
                 them. Use it when the host serves the gateway route but confines
                 the offer to its own client, so a model in Goose's or Qoder's
                 list is a call that fails. Scope covers the provider's `<name>`
                 VM too; it is not the same as "client_only", which kills the VM.
  "expires"      YYYY-MM-DD, last day of a temporary campaign — afterwards the
                 entry is dropped from config.yaml automatically
  "campaign"     label printed next to the expiry during sync

IMPORTANT: "builtin" URLs are used ONLY for API probing during sync.
They are NEVER written to config.yaml — GoModel knows them internally.
"""

PROVIDERS = {

    # ------------------------------------------------------------------ #
    # GoModel built-in providers: name → API URL.
    # URLs are used by sync.py for probing only, NOT written to config.yaml.
    # GoModel already knows these internally.
    # ------------------------------------------------------------------ #

    "builtin": {
        "gemini": "https://generativelanguage.googleapis.com/v1beta",
        "groq": "https://api.groq.com/openai/v1",
        "openrouter": "https://openrouter.ai/api/v1",
        "zai": "https://api.z.ai/api/paas/v4",
    },

    # ------------------------------------------------------------------ #
    # Custom-named built-in: uses a known GoModel type under a different
    # name. Specify "type" to tell the system which built-in it is.
    # "base_url" here IS written to config.yaml.
    # ------------------------------------------------------------------ #

    # No "api_key_env" here on purpose: the default is {NAME_UPPER}_API_KEY with
    # the hyphen turned into an underscore, so this provider's variable is
    # OLLAMA_CLOUD_API_KEY — which is the name .env actually defines. It used to
    # declare OLLAMA_API_KEY, a variable nobody sets, and the cost was invisible:
    # the sync printed "OLLAMA_API_KEY not set, skipping", wrote no entry, and the
    # stale-entry purge then dropped ollama-cloud from config.yaml for good.
    "ollama-cloud": {
        "type": "ollama",
        "base_url": "https://ollama.com/v1",
    },

    # Kilo Code's gateway (kilo.ai), named `kilo` so its key variable is the
    # gateway's own KILO_API_KEY.
    #
    # The free lane needs no credential at all: kilo.ai states it ("The gateway
    # allows unauthenticated access for free models only … 200 requests per hour
    # per IP") and it was measured 2026-10-04 — an anonymous GET /models lists
    # 401 ids and 16 of the 17 free-suffixed ones answer a chat call, while the
    # same requests with `Authorization: Bearer <bogus>` answer 401. Hence
    # "keyless": the credential is skipped, the probe still sorts the listing.
    #
    # "type" is vllm, NOT the gateway's native kilo — and that is a measured
    # constraint, not a preference. GoModel resolves a `kilo` provider from
    # KILO_API_KEY, so a keyless block is refused at load with one log line:
    #   configured providers skipped: credentials or base_url did not resolve
    #   providers: ["kilo"]        →  /v1/models listed 0 kilo models
    # Its documented keyless types (vllm, ollama, SGLang, llama.cpp, llm-d —
    # "no API key needed") register from config.yaml with no credential: the same
    # block as type vllm gave `provider registered name=kilo type=vllm`, 17 models
    # on /v1/models, and `kilo/kilo-auto/free` → 200 "OK" through the gateway.
    # vllm is the generic OpenAI-compatible keyless type, and kilo's gateway is
    # exactly that. To use the metered lane instead: set KILO_API_KEY, drop
    # "keyless" and put "type": "kilo" back.
    #
    # "free_suffix" is "free", not ":free": the two auto-routing ids
    # (kilo-auto/free, openrouter/free) are free but carry no colon, and the
    # filter is an endswith test — measured on the live listing, 17 ids end in
    # "free", 15 of those in ":free".
    "kilo": {
        "type": "vllm",
        "base_url": "https://api.kilo.ai/api/gateway",
        "free_suffix": "free",
        "keyless": True,
    },

    # TypeSafe Jev as a first-class gateway provider — the shape
    # test_campaign.py::test_a_jev_provider_is_declared_without_ever_being_probed_or_pooled
    # pins, now real because the installed gateway is v0.1.99 (the native
    # POST {gateway}/v1/systemone needs v0.1.98+; on v0.1.97 it answered
    # "unknown API endpoint"). Through the gateway the call gets audit, usage
    # and guardrails; the passthrough /p/jev/v1/systemone would forward
    # byte-for-byte with none of it.
    #
    # The credential is TypeSafe's own key under the name GoModel's jev type
    # resolves: docker-compose.yml injects JEV_API_KEY=${TYPESAFE_API_KEY}
    # into the gateway container, so .env keeps exactly one line holding that
    # secret and no copy of it exists anywhere else.
    #
    # Name shape on this route is provider-qualified: "jev/jev-1.13.0" (a bare
    # name is api.typesafe.ai's shape, not a gateway's). "media": True is the
    # non-chat gate — declared in config.yaml because allowlist mode checks
    # the `model` of every System One body, never probed, never pooled, never
    # in a client list. Pricing sits on every id because usage is recorded
    # under the answering model and Jev is absent from GoModel's catalog;
    # input tokens only — a System One answer's output tokens are free.
    "jev": {
        "type": "jev",
        "base_url": "https://api.typesafe.ai",
        "api_key_env": "JEV_API_KEY",
        "media": True,
        "models": [
            {"id": "jev-1.13.0",
             "description": "TypeSafe Jev: pinned build (thresholds in "
                            "discovery.py were tuned against it)",
             "metadata": {"pricing": {"currency": "USD",
                                      "input_per_mtok": 0.042,
                                      "output_per_mtok": 0}}},
            {"id": "jev-latest",
             "description": "TypeSafe Jev: alias, moves with each release",
             "metadata": {"pricing": {"currency": "USD",
                                      "input_per_mtok": 0.042,
                                      "output_per_mtok": 0}}},
        ],
    },

    # ------------------------------------------------------------------ #
    # Non-built-in providers: no "type" key → defaults to "openai".
    # base_url is required and IS written to config.yaml.
    # ------------------------------------------------------------------ #

    "cloudflare": {
        "base_url": "https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID}/ai/v1",
    },

    # Cline — the agent company's own API (OpenAI-compatible, api.cline.bot).
    # Owner order 2026-10-22 18:16Z "add cline". The docs-read answer to the
    # auth question is the PLAIN API KEY path (app.cline.bot -> Settings ->
    # API Keys), not the CLI's OAuth back-and-forth: the same key configures
    # the CLI non-interactively (`cline auth -p cline -k ... -m ...`) and
    # drives this gateway leg, so one console action lights both bodies.
    # BURN-TESTED 2026-10-22 ~18:47Z with the Owner's key (R-2-33): POST
    # /api/v1/chat/completions minimax/minimax-m3.1-flash -> 200, correct
    # content, and the billing fields THEMSELVES read zero — usage.cost = 0,
    # usage.market_cost = 0, is_byok = false. The API leg serves M3.1 Flash
    # at $0 as measured; the docs' "free models are only available in the
    # Cline IDE Extension and CLI" is falsified on this account today.
    # Hedges that remain: quota ceiling and promo duration are unknown
    # (their free-promo doctrine says limited-time / limited-quota), so the
    # description keeps an expiry watch.
    # WIRE FACTS the burn test exposed (all live-measured, docs disagree):
    # - Non-stream SUCCESS bodies are ENVELOPED: {"data": <openai body>,
    #   "success": true}; errors come as {"error": ..., "success": false}.
    #   The docs show a plain unwrapped body — the live gateway disagrees.
    # - Streaming is standard OpenAI SSE (plain data: chunks) — unaffected.
    # - max_tokens needs headroom: reasoning tokens burn first, and a 5-token
    #   cap 500s with {"error": "empty response content"}. Keep caps >= ~64.
    "cline": {
        "base_url": "https://api.cline.bot/api/v1",
        "api_key_env": "CLINE_API_KEY",
        # aggregate_vm_excluded (R-2-33, reason updated): FREENESS is verified
        # (usage.cost = 0 measured), but GoModel's openai parser has never
        # parsed this provider's non-stream {"data": ...} envelope — the
        # declared type is a gate, and the GATEWAY decides, not the docs.
        # Stays out of the shared free/arena pools until a gateway-side
        # non-stream call through cline/<model> proves the envelope parses.
        # Its own <name> VM still routes. Remove the flag once verified.
        "aggregate_vm_excluded": True,
        "models": [
            {"id": "minimax/minimax-m3.1-flash",
             "description": "MiniMax M3.1 Flash via Cline — burn-tested live "
                            "2026-10-22: 200 + correct content + usage.cost 0 "
                            "(API leg serves it FREE, is_byok false; quota "
                            "ceiling and promo duration unknown — EXPIRY LAW "
                            "watch). 1M ctx, reasoning model: give max_tokens "
                            "headroom (5-token caps 500 'empty response "
                            "content'). Non-stream answers arrive wrapped in "
                            "a {\"data\": ...} envelope; stream is standard "
                            "SSE. Pricing 0/0 is now a MEASUREMENT.",
             "metadata": {"pricing": {"currency": "USD",
                                      "input_per_mtok": 0,
                                      "output_per_mtok": 0}}},
        ],
    },

    # --- Task 2-21 lanes, RESTORED into the generator (R-2-31 round 2) ----
    # They had been wired into the GENERATED config.yaml only; the next
    # sync (284c79d, adding cline) silently dropped all three — a generated
    # file is an output, never an input. Declared here so every future sync
    # reproduces them; docker-compose injects each key from .env.
    "nvidia-nim": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "NVIDIA_NIM_API_KEY",
        # aggregate_vm_excluded (R-2-32): unverified with a real key — same
        # rule as cline/xplabs. Remove once the first live call verifies.
        "aggregate_vm_excluded": True,
        "models": [
            {"id": "deepseek-ai/deepseek-v4.1-flash",
             "description": "DeepSeek V4.1 Flash on NVIDIA NIM free endpoint "
                            "— free tier ~40 RPM, no per-token billing "
                            "(build.nvidia.com key). 1M ctx, multimodal, MIT "
                            "weights. Added 2026-10-22."},
        ],
    },
    "aimlapi": {
        "base_url": "https://api.aimlapi.com/v1",
        "api_key_env": "AIMLAPI_API_KEY",
        # aggregate_vm_excluded (R-2-32): the free flag itself needs console
        # verification — same rule as cline/xplabs. Remove once verified.
        "aggregate_vm_excluded": True,
        "models": [
            {"id": "minimax/minimax-m3.1-flash",
             "description": "MiniMax M3.1 Flash on AI/ML API — FREE per their "
                            "Oct 2026 table (verify free flag in console). "
                            "1M ctx, reasoning always on. Added 2026-10-22."},
        ],
    },
    "deepseek-official": {
        "base_url": "https://api.deepseek.com",
        "api_key_env": "DEEPSEEK_API_KEY",
        # aggregate_vm_excluded (R-2-32): PAID lanes never belong in the
        # shared free pool (off-peak $0.15/$0.60). This one is permanent
        # unless XPLabs-style promo pricing ever appears.
        "aggregate_vm_excluded": True,
        "models": [
            {"id": "deepseek-flash",
             "description": "DeepSeek V4.1 Flash official — off-peak "
                            "$0.15/$0.60 (cache-hit $0.003), peak 2x 01-04 & "
                            "06-10 UTC Mon-Fri; Search & Fetch tools free "
                            "until 2026-11-01. Added 2026-10-22."},
        ],
    },

    # XPLabs (Experiential Labs) — OpenAI-compatible gateway, one base URL
    # over a 954-model catalog (318 models LISTED for the Owner's key,
    # probed 2026-10-22; callability is another matter: serving answers
    # "insufficient_quota / card_required" until the Owner completes
    # XPLabs' $1 card verification — probed live). Owner provided the xpl_
    # key (R-2-32); it is also sealed onto both chain repos' Actions
    # secrets. Ultra-free promo (R-2-29) covers Luna/Jev/Clef; the catalog
    # has NO M3.1 Flash row (newest MiniMax there = minimax-m3) — verified,
    # not just researched. DATA POLICY: clef-flash is ZDR + no-training on
    # its experiential_cloud leg; jev-latest is NEITHER (typesafe leg) —
    # keep secrets away from jev on this route. Key: XPLABS_API_KEY.
    "xplabs": {
        "base_url": "https://api.experientiallabs.ai/v1",
        "api_key_env": "XPLABS_API_KEY",
        # aggregate_vm_excluded (R-2-32 round-2 review): reachable is not
        # free — nothing here is verified until the first live call, so the
        # lane stays out of the shared free/arena pools. Remove once
        # verified.
        "aggregate_vm_excluded": True,
        "models": [
            {"id": "clef-flash",
             "description": "Experiential Cloud Clef Flash — ultra-free "
                            "promo (R-2-29); ZDR + no-training on its cloud "
                            "leg. UNVERIFIED: serving blocked on the Owner's "
                            "$1 card verification (card_required, probed "
                            "2026-10-22)."},
            {"id": "qwen3.8-27b",
             "description": "Experiential's own documented free-promo test "
                            "model at launch (their quickstart burn target); "
                            "multi-provider waterfall. Same card_required "
                            "block until verified."},
            {"id": "gpt-6-luna",
             "description": "GPT-6 Luna — ultra-free promo (R-2-29), openai "
                            "leg, no-training true (ZDR false). Same "
                            "card_required block until verified."},
        ],
    },

    # OpenCode Zen. Its `-free` ids are free *inside OpenCode* and free nowhere
    # else, so they are declared client_only: no gateway VM, no pool target and
    # no entry in any client's gateway block. The only route that serves them
    # is OpenCode's own `provider.opencode`, which `build_zen_provider()` in
    # agents.py writes — ids only, because each Zen model has its own endpoint
    # and AI SDK package and the client already knows that table.
    # Key: opencode.ai/auth -> Create API key -> OPENCODE_API_KEY.
    "opencode": {
        "base_url": "https://opencode.ai/zen/v1",
        "free_suffix": "-free",
        "api_key_env": "OPENCODE_API_KEY",
        "aggregate_vm_excluded": True,
        # The measured reason, and the flag that answers it: 6 of the 7 caught ids
        # answer 403 "OpenCode's free tier can only be used from within OpenCode"
        # when reached through the gateway, because Zen's free tier is session-bound
        # (OpenCode's `/connect` keeps the key in
        # ~/.local/share/opencode/auth.json). So the earlier gateway-routed shape
        # was a list whose first call failed — in goose and qoder as 9 entries
        # each, and in OpenCode's own config as nine more. `client_only` is the
        # strongest of the four confinements: it implies aggregate_vm_excluded
        # above AND is_client_excluded, so neither half can drift.
        "client_only": True,
        # Kept beside it because it asks a different question and decides for the
        # providers that keep their VM — which client may name a gateway-reachable
        # provider. The name must match an AGENTS key.
        "client_agents": ["opencode"],
    },

    # Ant Ling (Ant Group open platform, api.ant-ling.com/v1 — OpenAI-shape).
    # R-2-61: Owner provided the sk-studio key ("free tokens daily" — a daily
    # free grant on the platform). Burned LIVE direct 2026-10-24: /v1/models
    # 200 (11 ids owned_by AntLing) + chat/completions 200 on Ling-3.0-flash
    # with usage. aggregate_vm_excluded until a gateway-side antling/<model>
    # call proves the parse (same rule as cline/xplabs/nvidia-nim). Reasoning
    # models: reasoning_content burns max_tokens first (cline lesson) — give
    # caps headroom. Chat ids declared; Ming-3.0 audio family (asr/tts) is a
    # different modality and stays undeclared. Key: ANTLING_API_KEY.
    "antling": {
        "base_url": "https://api.ant-ling.com/v1",
        "api_key_env": "ANTLING_API_KEY",
        "aggregate_vm_excluded": True,
        "models": [
            {"id": "Ling-3.0-flash",
             "description": "Ant Ling 3.0 Flash — burn-tested live direct "
                            "2026-10-24: chat/completions 200 + usage; "
                            "reasoning model (reasoning_content burns "
                            "max_tokens first — give caps headroom). Daily "
                            "free grant per Owner; grant size/duration "
                            "undated — EXPIRY LAW watch."},
            {"id": "Ling-3.1-flash",
             "description": "Ant Ling newest flash tier (560B total / 25B "
                            "active per public listings). Daily free grant; "
                            "unprobed."},
            {"id": "Ling-3.0-flash-VL",
             "description": "Ant Ling 3.0 Flash vision leg (image input). "
                            "Daily free grant; unprobed."},
            {"id": "Ling-3.0-tiny",
             "description": "Ant Ling 3.0 small tier. Daily free grant; "
                            "unprobed."},
            {"id": "Ling-2.6-flash",
             "description": "Ant Ling 2.6 flash tier. Daily free grant; "
                            "unprobed."},
            {"id": "Ling-2.6-1T",
             "description": "Ant Ling 2.6 1T-scale tier. Daily free grant; "
                            "unprobed."},
            {"id": "Ring-2.6-1T",
             "description": "Ant Ling Ring reasoning 1T-scale tier. Daily "
                            "free grant; unprobed."},
        ],
    },

    # --- Add more below ---

    "bai": {
        "base_url": "https://api.b.ai/v1",
    },

    # Its free ids carry a `:free` suffix, so the listing states the offer and
    # nothing is probed; see "free_suffix" at the top of this file.
    #
    # The host is `tokenharbor.ai` with NO `api.` subdomain. Measured
    # 2026-10-06, with a live thk_live_… key:
    #     https://api.tokenharbor.ai/v1/models → 404 {"message":"Application not found"}
    #     https://tokenharbor.ai/v1/models     → 200, 64 models, 4 ending ":free"
    #                                            (mimo-v2.5, mimo-v2.6-flash,
    #                                             deepseek-v4-flash,
    #                                             deepseek-v4.1-flash)
    # and the vendor's own docs give `https://tokenharbor.ai/v1` as the OpenAI
    # base URL in every example. The wrong host cost this provider 4 free models
    # SILENTLY: a 404 listing is an empty one, which is indistinguishable from a
    # provider that simply has no free tier. See AGENTS.md — "a provider that
    # vanished" is a URL bug until it is proven otherwise.
    "tokenharbor": {
        "base_url": "https://tokenharbor.ai/v1",
        "free_suffix": ":free",
    },

    "gmi": {
        "base_url": "https://api.gmi-serving.com/v1",
    },

    # navyai is COMMENTED OUT, not deleted, on 2026-10-06: every model answers
    # 403 `insufficient_plan` — "The Free plan is temporarily paused for all
    # users. You can purchase a plan at https://api.navy/dashboard/billing" — and
    # that is a provider-wide pause of the free tier, not this account's
    # exhausted allowance, so the "spent quota still counts as free" rule does
    # not apply and there is nothing to wait out. The listing itself is fine
    # (HTTP 200, 144 models) and the credentials still resolve, so uncommenting
    # this is all it takes if the pause ends.
    #
    # Careful when spot-checking it by hand: `curl` and `requests` get 200, but
    # Python's urllib is refused with 403 Cloudflare "error code: 1010" (its bot
    # signature rule). A urllib probe condemns a provider llmfisher reaches fine.
    # "navyai": {
    #     "base_url": "https://api.navy/v1",
    # },

    # ------------------------------------------------------------------ #
    # Temporary campaigns: a limited-window free offer. "expires" is the LAST
    # day the offer is valid (UTC), after which the entry disappears from every
    # sync — sync.py's stale-provider purge then drops it from config.yaml, the
    # VMs and the probe cache, so nobody has to remember to take it back out.
    #
    # "media": True marks NON-chat models (image/video/audio generation). They
    # are never probed over /chat/completions, never joined into the free /
    # cross-provider / benchmark VMs and never listed in agent configs. GoModel
    # cannot translate GMI's media shape into /v1/images/generations, so they
    # are reached through the passthrough route, which appends whatever comes
    # after /p/<provider>/ onto base_url:
    #
    #   POST {gateway}/p/gmi-image/requests
    #     {"model": "hy-image-v3.5-preview",
    #      "payload": {"prompt": "...", "size": "1920x1080",
    #                  "image": ["https://..."], "seed": 0}}
    #   GET  {gateway}/p/gmi-image/requests/<request_id>   # status/outcome
    #
    # Or just run: uv run llmfisher image "a lighthouse at dawn"
    # ------------------------------------------------------------------ #

    "gmi-image": {
        # GMI's media API, NOT its OpenAI-compatible chat host
        # (https://api.gmi-serving.com/v1, configured above as "gmi").
        "base_url": "https://console.gmicloud.ai/api/v1/ie/requestqueue/apikey",
        # Same credential as the chat provider: one GMI account covers both.
        "api_key_env": "GMI_API_KEY",
        "media": True,
        "campaign": "Hy Image week (https://gmicloud.ai/hy-week)",
        # GMI extended the week by 7 days. Two facts disagree, and both are
        # measured, so they are written down rather than re-decided:
        #   - gmicloud.ai/hy-week, re-read 2026-10-04, still prints the ORIGINAL
        #     window: "2026.09.25 – 2026.10.01" (in the rendered hero *and* in
        #     the page's own JSON payload).
        #   - a draw on 2026-10-04 answers 402 "Insufficient credits. Please add
        #     more credits to your account." — and answers it the SAME way with
        #     --direct, straight to console.gmicloud.ai, so it is GMI billing this
        #     account, not GoModel's passthrough.
        # The date below is the user's notice of the extension, kept as ordered:
        # if the console re-claims the offer the draw starts working before the
        # day. If it stays 402, the page was right — set this back to
        # 2026-10-01 (or delete the entry) and the purge takes it out everywhere.
        "expires": "2026-10-08",
        # Hardcoded: GMI's /v1/models listing is chat-only and never shows the
        # media catalogue, so there is nothing to fetch here.
        "models": [
            {
                "id": "hy-image-v3.5-preview",
                "description": "Tencent Hunyuan Hy-Image 3.5 preview: text-to-image "
                               "plus up to 5 reference images, 1K-2K output (4K by "
                               "size). Free on GMI Cloud until 2026-10-08, per-image "
                               "pricing after that. Generation is synchronous "
                               "(10-60s); passthrough-only, not a chat model.",
                # GoModel's config metadata layer (strongest after pricing
                # overrides): `modes` is what makes this show up on
                # /v1/models as an image model instead of a chat one, so
                # clients can tell. Categories derive from it.
                "metadata": {"modes": ["image_generation"]},
            },
        ],
    },

    # Respan (formerly Keywords AI, YC W24) — hosted BYOK gateway, one
    # OpenAI-compatible endpoint over ~2800 models. Owner-ordered 2026-10-24
    # ("add their key to gomodel for free kimi k3.1"). The listing's own price
    # table marks 29 rows $0 (span-01 family, gemma-4, glm-4.x-flash,
    # apodex-1.1-mini, openrouter fusion/pareto-code/bodybuilder) and the
    # filter_chat respan branch cuts the 2831-row listing to exactly those
    # plus the free-suffixed ids and the kimi-k3 routes — the probe then
    # verifies against the live endpoint instead of trusting the prices.
    #
    # Measured live 2026-10-24 with the Owner's key: EVERY route — zero-priced
    # rows included — answers 401 "Please add your <Provider> API key in
    # Settings -> Providers, or add credits in Settings -> Credits"
    # (code activation_required, is_customer_owned_failure true). Respan is
    # pure BYOK: its Free plan sells observability features (100k logs, 1k
    # scores), never tokens; their pricing page's gateway row is literally
    # "Key vault (BYOK)". Expected probe outcome is 0 working models and no
    # config write; the entry stays so a future credit grant or dashboard
    # BYOK key is caught by the next re-probe. The kimi routes answer the
    # Owner's question with the provider's own sentence: there is no free
    # kimi k3.1 here — kimi-k3.1-pro lists $2/$10.
    #
    # The real free kimi lives elsewhere: Moonshot's coding-kimi-k3-free
    # ($0/$0, 5 RPM / 100 RPD / 1M tokens/day, 1.05M ctx) — see the follow-up
    # hunt before spending any more time on this lane.
    #
    # aggregate_vm_excluded: even if a row turns out callable, Respan legs of
    # models gomodel already serves direct (gemma via gemini, glm via zai,
    # allam via groq, fusion via openrouter) must not join the shared free
    # pool until one is verified; a middleman leg of an existing direct leg
    # only adds latency and a second party logging the traffic.
    "respan": {
        "base_url": "https://api.respan.ai/api/v1",
        "api_key_env": "RESPAN_API_KEY",
        "aggregate_vm_excluded": True,
    },

}

# --------------------------------------------------------------------------- #
# Benchmark sources for model ranking.
# Key is the benchmark name. Minimal config — implementation details
# (field mappings, auth styles) live in benchmarks.py.
#
# api_key_env defaults to {NAME_UPPER}_API_KEY (e.g. "aa" → AA_API_KEY).
# Override only if your env var doesn't follow that convention.
#
# "rankings" lists which rankings to extract. The mapping from ranking
# names to actual API fields is in benchmarks.py.
#
# "failover" lists which rankings should create failover virtual models.
# Rankings in "rankings" but NOT in "failover" get round_robin strategy.
# Defaults to all rankings if "failover" is omitted.
#
# "kind": "public" means the source needs no credential: it is a plain HTTP
# endpoint that answers JSON, and "params" holds the query it wants. The
# function that turns one response into ranked items lives in benchmarks.py
# (PUBLIC_PARSERS), because that mapping is an implementation detail like every
# other field map. Read a public dataset you are licensed to read — a vendor's
# rendered page is not a "public" source, its terms decide that.
# --------------------------------------------------------------------------- #

BENCHMARKS = {

    "aa": {
        "url": "https://artificialanalysis.ai/api/v2/language/models/free",
        "paginated": True,
        "rankings": ["intelligence", "coding"],
    },

    # arena.ai's Code Arena WebDev leaderboard: models judged by humans voting on
    # the websites they built. Read from arena's OWN dataset on HuggingFace —
    # lmarena-ai/leaderboard-dataset, CC-BY-4.0 — because that is where these
    # numbers are licensed for reuse. arena.ai itself has no public API (every
    # /api/… path answers 403 {"error":"Route not allowed"}) and its terms forbid
    # fetching the page programmatically, so the page is not read.
    # Ranked by `rating`, arena's bootstrap Elo; `webdev` is the dataset config,
    # and the `overall` category of its latest snapshot is the 137-row table the
    # site shows (measured: 300 rows in the split — 137 overall, 113 webdev, 50
    # image_to_webdev).
    # Measured overlap with this config's free-tier pool: 5 of 137 rows — arena
    # mostly ranks paid flagships — so `arena-webdev` is a short ranked head plus
    # the VM_FALLBACK_APPEND tail. Not in VM_RANKING_DEFAULT: a 5-model ranking
    # must not displace aa-coding as the order of every list VM. Put
    # "arena-webdev" in VM_BENCHMARK_RANKING for a VM that wants it.
    "arena": {
        "url": "https://datasets-server.huggingface.co/rows",
        "kind": "public",
        "params": {"dataset": "lmarena-ai/leaderboard-dataset",
                   "config": "webdev", "split": "latest"},
        "rankings": ["webdev"],
    },

    # --- Add more benchmark sources below ---
    #
    # A source with several rankings in one JSON reply, and only some of them
    # worth a failover chain:
    #
    # "somewhere": {
    #     "url": "https://somewhere.example/api/leaderboard",
    #     "paginated": True,
    #     "rankings": ["agent", "overall"],
    #     "failover": ["agent"],
    # },
}

# --------------------------------------------------------------------------- #
# Benchmark ranking for list-based virtual models.
#
# VM_RANKING_DEFAULT: ranking spec applied to ALL list-based virtual models
#   (e.g. "free", "<provider>", cross-provider VMs) when the referenced
#   benchmark's API key is present. Set to None to disable. Individual VMs
#   can be excluded via VM_BENCHMARK_RANKING (value None = opt out,
#   string = override the default spec).
#
# VM_BENCHMARK_RANKING: per-VM overrides.
#   Key   = virtual model source, Value = ranking spec or None.
#
# A ranking spec is "<benchmark>-<ranking>" (e.g. "aa-coding"). After every
# sync, the VM's targets are reordered so the best-ranked models come first
# and its strategy is set to VM_STRATEGY_DEFAULT. Models not covered by any
# benchmark keep their original relative order at the end of the target list.
#
# VM_RANKING_DEFAULT / VM_BENCHMARK_RANKING values are Python lists used as an
# ORDERED FALLBACK CHAIN: the first ranking orders as many targets as it
# covers, the next orders only what the previous one left unranked, and so on.
# A single string still works (equivalent to a one-element list). Set to None
# (or []) to disable ranking entirely.
#   VM_RANKING_DEFAULT = ["aa-coding", "aa-intelligence"]  # coding first,
#                                                          # then intelligence
#
# VM_STRATEGY_DEFAULT: routing strategy written into every re-ranked VM —
#   "failover"    try targets in order until one works (default)
#   "round_robin" spread requests evenly across all targets
#
# VM_FALLBACK_APPEND: list of other VM sources whose models get appended to
#   the END of each benchmark VM (e.g. ["free"]). Benchmarks rank a few
#   hundred models; this widens a benchmark VM to the full working pool so
#   failover has somewhere to fall once the ranked head is exhausted.
# --------------------------------------------------------------------------- #

VM_RANKING_DEFAULT = ["aa-coding", "aa-intelligence"]

VM_BENCHMARK_RANKING = {}

VM_STRATEGY_DEFAULT = "failover"

VM_FALLBACK_APPEND = ["free"]

# --------------------------------------------------------------------------- #
# Agent config sync: which client/agent configs to write with the
# discovered models. Key = agent name (implemented in agents.py);
# value = optional per-agent options.
#
#   "opencode": {}                       → $DOTFILES_DIR/.config/opencode.jsonc
#   "goose": {"dotfiles": False}         → ~/.config/goose/custom_providers/gomodel.json
#
# Goose options: "set_default" (bool), "default_model" (str),
#                "store_secret" (bool, default True).
#
# DOTFILES_DIR: Guix Home dotfiles root (e.g. "$DOTFILES"). When set, an agent
# config is written under it at the SAME path it has under $HOME
# (~/.config/goose/… → $DOTFILES/.config/goose/…, ~/.qoder/… → $DOTFILES/.qoder/…)
# and the home-dotfiles service links it back (`guix home reconfigure` to
# propagate). Opt an agent OUT with "dotfiles": False to write it only to its
# real path. Unset/unresolvable env var → direct writes. GoModel's config.yaml is
# NOT affected — it always lives in the project's config/ directory.
# --------------------------------------------------------------------------- #

DOTFILES_DIR = "$DOTFILES"

# Also write directly to original agent paths (e.g. ~/.config/...) in addition
# to DOTFILES_DIR for instant availability without waiting for reconfigure.
WRITE_ORIGINAL_DIRS = True

# Path prefixes that a CONTAINER run can actually deliver to the host, as docker
# compose binds them. Inside `docker compose run` HOME is /root, so ~/.config/...
# is container-local and dies with --rm; only these prefixes survive. Keep it in
# step with the `volumes:` list in docker-compose.yml (/dotfiles, and /app/config
# for config.yaml — /app itself is baked into the image, so a write there is NOT
# on the host). Used by agents.leg_reaches_the_host() to say which leg a person
# can open after the run.
HOST_VISIBLE_PREFIXES = ("/dotfiles", "/app/config")

AGENTS = {
    "opencode": {},
    # `set_default` writes GOOSE_PROVIDER/GOOSE_MODEL into goose's config.yaml, and
    # the same run prunes every provider that bypasses the gateway. Both exist for
    # the same reason: that file used to be hand-written and owned by nobody, so it
    # offered goose a dead provider (tokenharbor), a forbidden one (opencode) and
    # missed two live ones (kilo, ollama-cloud). Let the sync own it.
    # `model_names_only` is the answer to "Goose keeps showing provider names instead
    # of models": 33 of its 126 entries were the per-provider VMs (`kilo`, `groq`) and
    # the `[cross-provider]` family pools (`nemotron-3-ultra-550b-a55b`,
    # `gemma-4-26b-a4b-it`), whose names are indistinguishable from a model id in a
    # picker. Those pools stay callable in the gateway and their models stay in this
    # list as `provider/model`; only the alias that reads like a model goes. `free`,
    # `multimodal` and the benchmark pools remain, because `default_model` below is
    # one of them and nobody reads `aa-coding` as a single model.
    "goose": {"set_default": True, "default_model": "free",
              "model_names_only": True},
    # Qoder keeps its custom providers in ~/.qoder/settings.json, and that file
    # stores the key LITERALLY (its own tokenharbor provider does the same) — no
    # `{env:VAR}` indirection. So it must not be redirected into $DOTFILES, which
    # is a git repo: a gateway key would be committed. "dotfiles": False writes it
    # only to ~/.qoder/, which is 0600 and not version-controlled.
    "qoder": {"dotfiles": False},
    # MiniMax Code (`mcode`) writes `options.apiKey` literally for the same reason
    # qoder does, so it opts out of the $DOTFILES dual-write too. Its config.yaml
    # also holds permissionMode, defaultModelVariant and the user's own signed-in
    # `minimax` provider — only the `gomodel` provider key is ours.
    "minimax": {"dotfiles": False},
}

# --------------------------------------------------------------------------- #
# GoModel auto-reload after a sync writes config.yaml.
#
# Why this exists: GoModel reads `config/config.yaml` at start and on
# `gomodel --reload` — nothing else (docs, advanced/cli.org). So a sync that
# writes the file and stops leaves the gateway serving the PREVIOUS provider
# list, which is the "my new model is not on /v1/models" report. The reload is
# done by scripts/sync.py through Docker's API on /var/run/docker.sock (mounted
# read-only by docker-compose.yml) because no `docker` CLI exists in either
# image, and the gateway image has no shell to send a signal through.
#
# `--reload` is safe by construction: it loads and validates the new file
# FIRST and exits non-zero rather than swapping in a bad config, and the
# listening socket is held for the process lifetime, so requests are not refused
# mid-reload. `--no-reload` on the CLI skips all of it.
#
#   "container"  a name *hint*, not an exact name: compose calls the service
#                `<project>-gomodel-1`, and `docker compose run` adds a
#                `-run-<hash>` suffix. The shortest match wins.
#   "command"    the docs' `docker exec my-gateway /gomodel --reload`. Absolute
#                path, and no working directory is sent: Docker runs an exec in
#                the container's own workdir (/app in this image), which is
#                where ./data/gomodel.pid that --reload reads lives.
# --------------------------------------------------------------------------- #

GATEWAY_RELOAD = {
    "socket": "/var/run/docker.sock",
    "container": "gomodel",
    "command": ["/gomodel", "--reload"],
    # Measured 2026-10-07: a discovery pass left `gateway not reloaded: timed
    # out` at 15 s while the same reload answered in a few seconds once the box
    # was idle. The reload never fails a sync, so the cost of a low number is a
    # silently stale gateway — and this machine is a loaded Celeron, where a
    # valid config can take longer to read than a fast one takes to refuse.
    "timeout": 45,
}

# --------------------------------------------------------------------------- #
# Optional AI-powered discovery (strictly opt-in: only `--discover` reads this).
#
# Where to fish for free tiers / ongoing campaigns beyond the PROVIDERS registry
# above. Every site costs one page fetch plus one Jev request per eight new
# provider blocks, so keep this short and prefer pages that are refreshed often.
#
# "driver" (optional) how a page whose text is not in the static HTML gets read:
#     "chromium"     one-shot headless render, no extra package (default)
#     "browser-use"  managed browser session; can also click "click" first
#     "cua-driver"   drive a live browser window (needs a display + the daemon)
#   Override per run with --discover-driver / --discover-click.
#
# Nothing here is used by a plain `llmfisher sync`, and the finds are reported,
# not configured: signing up and adding the provider is the user's job.
# --------------------------------------------------------------------------- #

DISCOVERY = {
    # Curated lists of free LLM API tiers. Keep this short: every site costs one
    # page fetch plus one Jev request per eight new provider blocks.
    "sites": [
        "https://raw.githubusercontent.com/open-free-llm-api/awesome-freellm-apis/main/README.md",
        "https://raw.githubusercontent.com/amardeeplakshkar/awesome-free-llm-apis/main/README.md",
        # Measured: 13 provider blocks llmfisher does not already have, 6 of them
        # carrying a docs/signup link the reader tier can follow — the richest of
        # the three seeds for prose, and the only one that names per-country hosts.
        "https://raw.githubusercontent.com/mnfst/awesome-free-llm-apis/main/README.md",
        # Measured (2026-10-07): 70,917 bytes, 10 headings, 30 table rows, 258
        # URL-shaped strings that `extract_api_urls` can read — including full
        # chat-completions endpoints (`https://api.kilo.ai/api/gateway/chat/completions`)
        # and key pages (`app.requesty.ai/api-keys`). The reason it is worth its
        # fetch: it prints expiry next to a deadline word, which is exactly what
        # `campaign_end()` requires — "(until 2026-10-13)", "(until 2026-10-09)",
        # "free for as long as the experiment runs", "$25 signup credit, for a
        # limited time". Its 84 "verified 2026-10-05" stamps are the negative case
        # the guard must ignore (a date with no deadline word is not a deadline).
        # The list re-verifies its rows twice a week, so the rows age slowly.
        "https://raw.githubusercontent.com/mvalentsev/awesome-free-ai-coding/main/README.md",
        # Measured: 25,881 bytes, 21 headings, 107 table rows, 75 endpoint URLs —
        # the highest endpoint-per-byte ratio of the seeds, and the only one naming
        # gateways outside the usual vendors (`https://ai-gateway.vercel.sh/v1`,
        # `https://api.aionlabs.ai/v1`, `https://api-inference.modelscope.cn/v1`).
        # Dated campaigns are rarer here, so it fishes for breadth, not for expiry.
        "https://raw.githubusercontent.com/nejib1/Free-LLM/main/README.md",
        # Rejected after measuring, so the choice is on the record and nobody
        # re-adds them: `lmspeed.net/free` (300 table cells but 6 external links
        # and no provider endpoint — every lead would die at the "endpoint chosen"
        # bar), `Ner-Kun/Table_LLM_providers` (README is a 1 KB stub; the rendered
        # table is built client-side, 0 api-ish URLs in the static HTML),
        # `wotai.co/blog/best-free-llm-apis` (a Next.js shell, same reason), and
        # `openrouter.ai/blog/tutorials/free-llm-apis-compared` (names only
        # vendors this registry already has).
    ],
    "driver": "chromium",
    "click": None,
    # Optional X.com source, off until you name something here. A search string or
    # an @account becomes one page read with llmfisher's OWN signed-in profile
    # (~/.cache/llmfisher/browser — sign it in once with `llmfisher discover-login x`
    # from the desktop). Posts are cut up by code and judged by Jev exactly like a
    # listing page; the browsing is read-only (nothing posted, liked or followed),
    # and no cookie is ever read into a report. X's terms forbid automated access
    # without approval, so use a purpose-made account if you turn this on.
    # Needs a driver that can scroll a lazy-loaded timeline: "browser-use".
    "x": {"searches": [], "accounts": []},
    # Optional second tier, only reachable with `sync --discover --discover-agent`.
    # A chat model on YOUR gateway reads one docs/signup page per candidate and
    # reports what that page states, because a directory row says "free" while the
    # vendor's own page says how free. It decides nothing: code picks the links and
    # the endpoint candidates, Jev still judges and still accepts. Costs: one page
    # fetch plus one chat call per block, capped by max_pages for the whole pass.
    # "model" is any VM your gateway serves. Measured here on one ~500-word page:
    # "groq" answered in 2.2 s, the aggregated "free" VM in 8-40 s and once past the
    # 120 s timeout, "gemini" in 94 s — so name a single-vendor VM for a pass you
    # want finished, and keep "free" if you would rather not spend one vendor's quota.
    "agent": {"model": "free", "max_hops": 1, "max_pages": 6},
    # Optional third check, only with `sync --discover --discover-official`. It closes
    # the other half of the loop: a directory row says "free", the VENDOR's own page
    # says whether it is free today. For each lead llmfisher reads the vendor's pricing
    # page (a link the page itself named first, else https://<registered-domain>/pricing
    # and /free — never a host nobody mentioned, never a private address) and puts the
    # same two bars to it again: free-tier, needs-no-payment. It reports; it never
    # deletes a lead, because an unreadable site is an absence of proof, not proof of a
    # paid tier. Costs: up to max_pages page GETs for the whole pass (dead ends count),
    # plus one Jev request per batch of leads — the same batching as discovery.
    # Measured on one live pass over the three seed pages: 23 leads, 34 pages opened,
    # 88 s, ~29k Jev input tokens (well under a cent) — which is why max_pages is set to
    # cover a whole pass instead of stopping after five leads. Of those 23: 2 the vendor's
    # own page confirmed free, 10 pages that do NOT state a free tier (a directory row its
    # vendor does not back), 11 sites that gave nothing a plain GET could read. Raising
    # this or `tries` buys coverage; neither can ever drop a lead.
    # A date the vendor prints replaces our guessed expiry, which is the one outcome
    # worth more than the lead itself.
    "official": {"tries": 3, "max_pages": 36, "paths": ["pricing", "free"]},
}

# --------------------------------------------------------------------------- #
# TypeSafe System One models — the judgment layer behind `--discover`.
#
# Jev takes a `state` plus typed questions and returns a probability per
# question, so it is NOT a chat model and nothing here gets probed. Since
# 2026-10-18 the judgment goes through the gateway: the `jev` provider in
# PROVIDERS above declares the ids, docker-compose injects the TypeSafe key
# into the gateway as JEV_API_KEY, and GoModel v0.1.99 serves the native
# /v1/systemone. What that hop buys: audit, usage priced against the model's
# metadata.pricing, and guardrails on `state`.
#
# The same body reaches two other hosts, and each wants the name in its own
# shape:
#   https://api.typesafe.ai       direct; the bare names jev-1.13.0 /
#                                 jev-latest / jev-preview. This is the fallback
#                                 shape if the gateway hop ever costs more than
#                                 it pays.
#   /p/<name>/v1/systemone        passthrough on any GoModel, byte for byte, none of the
#                                 above; the name is whatever that provider serves, so
#                                 OpenRouter's publisher-scoped typesafe/jev-1.13.
# A name from the wrong shape is refused with 400 Unknown model — measured, not
# theorised: api.typesafe.ai rejects both `jev-1.13` and `typesafe/jev-1.13`,
# and the gateway refuses a bare `jev-1.13.0` as "unsupported model".
# The line in effect is printed by `--list-typesafe`, which also asks one tiny
# question and reports the build that replied.
#
# Pricing/rate limits (docs.typesafe.ai/models, 2026-09): $42 per BILLION input
# tokens ($0.042/Mtok; output is free), 1,200 requests/min and 250k tokens/s,
# 64k tokens per request (32k for the state plus the longest single question).
# A discovery batch is a page's provider blocks with five to six narrow
# questions each, so a full pass costs well under a cent — `batch_size` trades
# cost against the 32k state budget, not against quality. Measured through this
# gateway: 282 input tokens = $0.000011844.
#
# "model" picks the judge. Prefer a PINNED id once you have tuned the accept
# thresholds in discovery.py: an alias moves when TypeSafe ships a release, and
# a moved alias can shift a 0.61 probability below the bar without any change on
# our side. The version that answered is printed per request and can be read
# back from any response's "model" field.
#
# Nothing here is used by a plain `llmfisher sync`. `TYPESAFE_MODEL` in the
# environment overrides "model" for one run, which is how a candidate pin gets
# tried. The key stays in the environment — never in this file.
#
#   uv run llmfisher sync --list-typesafe   # what this key serves, and does it answer
# --------------------------------------------------------------------------- #

TYPESAFE = {
    # The gateway route, live since 2026-10-18: the installed GoModel is v0.1.99
    # (the native /v1/systemone needs v0.1.98+), the `jev` provider above declares
    # the models, and the call was measured end to end — `jev/jev-1.13.0` answered
    # a noul question 200, /v1/chat/completions with the same name refused with
    # GoModel's own "does not support chat completions" 400. Through the gateway
    # every judgment lands in the audit trail and its cost resolves against the
    # metadata.pricing block on the provider's ids ($0.042/Mtok input only).
    #
    # To go back to the direct hop: base_url "https://api.typesafe.ai",
    # api_key_env TYPESAFE_API_KEY, model "jev-1.13.0" — the bare name is
    # api.typesafe.ai's shape; a gateway wants the provider prefix, and mixing
    # them fails every judgment with a 400 that looks like an auth problem
    # (test_discovery.py::test_the_key_and_the_model_name_match_the_host_they_are_sent_to
    # pins the triple). A $VAR or ${VAR} here is expanded from the environment
    # when the call is made.
    "base_url": "http://localhost:8080",
    "api_key_env": "GOMODEL_MASTER_KEY",
    # Pinned, measured twice: the alias `jev/jev-latest` answers as `jev-1.13.0`,
    # and a pinned build is what keeps the accept thresholds below meaning the
    # same thing next month. Only the two ids declared on the provider pass the
    # allowlist — a third build (`jev-preview`) needs declaring there first.
    # Try another name for one run without an edit: TYPESAFE_MODEL=jev/jev-latest.
    "model": "jev/jev-1.13.0",
    "batch_size": 8,          # provider blocks judged per request (fan-out)
    "timeout": 60,            # seconds per request
    "retries": 3,             # on 429/529 + transient codes, honouring retry-after

    # What each name in "model" means, for `--list-typesafe` to print. Gateway
    # shape: the names carry the provider prefix, and /v1/models lists exactly
    # the declared ids. --list-typesafe still sends one tiny question and
    # reports the build that actually replied.
    "models": {
        "jev/jev-1.13.0": "pinned: the build measured today (thresholds tuned against it)",
        "jev/jev-latest": "alias: newest release, answers here as jev-1.13.0 today",
    },
}
