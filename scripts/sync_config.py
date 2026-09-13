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
  3. Entry has NO "type" key   → defaults to type "openai", base_url required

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

    "ollama-cloud": {
        "type": "ollama",
        "base_url": "https://ollama.com/v1",
        "api_key_env": "OLLAMA_API_KEY",
    },

    # ------------------------------------------------------------------ #
    # Non-built-in providers: no "type" key → defaults to "openai".
    # base_url is required and IS written to config.yaml.
    # ------------------------------------------------------------------ #

    "cloudflare": {
        "base_url": "https://api.cloudflare.com/client/v4/accounts/${CLOUDFLARE_ACCOUNT_ID}/ai/v1",
    },

    "opencode": {
        "base_url": "https://opencode.ai/zen/v1",
    },

    # --- Add more below ---

    "bai": {
        "base_url": "https://api.b.ai/v1",
    },


    "gmi": {
        "base_url": "https://api.gmi-serving.com/v1",
    },

    "navyai": {
        "base_url": "https://api.navy/v1",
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
# --------------------------------------------------------------------------- #

BENCHMARKS = {

    "aa": {
        "url": "https://artificialanalysis.ai/api/v2/language/models/free",
        "paginated": True,
        "rankings": ["intelligence", "coding"],
    },

    # --- Add more benchmark sources below ---

    # "arena": {
    #     "url": "https://arena.ai/api/leaderboard",
    #     "rankings": ["webdev", "agent", "overall"],
    #     "failover": ["webdev", "agent"],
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
# and its strategy is switched to "failover". Models not covered by the
# benchmark keep their original relative order at the end of the target list.
# --------------------------------------------------------------------------- #

VM_RANKING_DEFAULT = "aa-coding"

VM_BENCHMARK_RANKING = {}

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
# DOTFILES_DIR: Guix Home dotfiles root (e.g. "$DOTFILES"). When set, ALL
# agent configs are written to DOTFILES_DIR/.config/<filename> and
# symlinked into ~/.config by the home-dotfiles service (`guix home
# reconfigure` to propagate). Opt an agent OUT with "dotfiles": False to
# write it directly to ~/.config. Unset/unresolvable env var → direct
# writes. GoModel's config.yaml is NOT affected — it always lives in the
# project's config/ directory.
# --------------------------------------------------------------------------- #

DOTFILES_DIR = "$DOTFILES"

AGENTS = {
    "opencode": {},
    "goose": {},
}
