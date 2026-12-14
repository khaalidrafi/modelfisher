#!/usr/bin/env python3
"""
Agent config sync for ModelFisher.

Writes the models discovered in GoModel config.yaml into client/agent
configs. Which agents get synced is configured via the AGENTS dict in
sync_config.py (the only file users edit) — one entry per agent, no
per-agent scripts.

Implemented agents (registry in this file):
  opencode → ~/.config/opencode/opencode.jsonc   (single gomodel provider)
  goose    → ~/.config/goose/custom_providers/gomodel.json
             (+ optional GOOSE_PROVIDER/GOOSE_MODEL + secret storage)

Agent-specific options live in the AGENTS config entries, e.g.:
  AGENTS = {
      "opencode": {},
      "goose": {"set_default": True, "default_model": "free"},
  }

Usage:
  uv run python scripts/agents.py                    # sync all configured agents
  uv run python scripts/agents.py --agents goose     # specific agents
  uv run python scripts/agents.py --list-agents      # show configured agents
  uv run python scripts/agents.py --dry-run          # preview only
"""

from __future__ import annotations

import argparse
import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from providers import (is_client_excluded, is_image_model, is_client_only,
                       client_may_offer,
                       is_systemone_model, IMAGE_SUFFIX, harness_targets,
                       HARNESS_SUFFIX)
from sync_config import (AGENTS, DOTFILES_DIR, WRITE_ORIGINAL_DIRS,
                         HOST_VISIBLE_PREFIXES)
from sync import load_config, rule, C

# --------------------------------------------------------------------------- #
# Constants (implementation details — users configure via sync_config.AGENTS)
# --------------------------------------------------------------------------- #

DEFAULT_CONFIG = Path("config/config.yaml")

# NOTE: deliberately NOT expanduser()ed here. A module-level expanduser() bakes
# in the developer's real $HOME at import time, which makes monkeypatching HOME
# in a test useless — the test suite then writes straight into ~/.config and
# clobbers the user's live agent configs. Every user of these constants expands
# at call time instead (see run_agents / sync_goose), so HOME is honoured.
OPENCODE_OUTPUT = Path("~/.config/opencode/opencode.jsonc")

# OpenCode's built-in Zen provider id, and the modelfisher provider name that feeds
# it (opencode.ai/docs/models: a Zen model's full id is `opencode/<model-id>`, so
# the two spellings are already the same string).
ZEN_PROVIDER_ID = "opencode"

GOOSE_OUTPUT = Path("~/.config/goose/custom_providers/gomodel.json")
GOOSE_CONFIG = Path("~/.config/goose/config.yaml")
GOOSE_SECRETS = Path("~/.config/goose/secrets.yaml")
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

# Qoder CLI keeps custom providers inside its single settings.json.
QODER_OUTPUT = Path("~/.qoder/settings.json")

# MiniMax Code (the `mcode` CLI) keeps its providers inside one config.yaml.
MINIMAX_OUTPUT = Path("~/.minimax/config.yaml")

# Cline (CLI + IDE) keeps its providers in a Cline-schema JSON file. The key
# env can be a literal apiKey (there is no {env:VAR} indirection in that schema),
# so it opts out of the $DOTFILES dual-write — see the qoder note below.
CLINE_OUTPUT = Path("~/.cline/data/settings/providers.json")

# Kilo Code (a Cline fork) keeps its providers in kilo.json. It is an
# OpenCode-style `provider` map; the gateway key is written literally, so it
# opts out of $DOTFILES like qoder/minimax do.
KILOCODE_OUTPUT = Path("~/.config/kilo/kilo.json")

# Devin's ONLY documented route to an OpenAI-compatible endpoint is the
# air-gapped models.json (schema v0). The regular CLI (3000.11.228 here) has no
# custom-provider mechanism — its models come from its own backend — so this
# file is inert unless you use the air-gapped build with DEVIN_MODELS_FILE set
# to this path. The key is referenced by ENV NAME, never written literally, so
# this one is safe to dual-write into $DOTFILES.
DEVIN_MODELS_OUTPUT = Path("~/.config/devin/models.json")

GOOSE_PROVIDER_NAME = "gomodel"
GOOSE_DISPLAY_NAME = "GoModel"
GOOSE_BASE_URL = "http://localhost:8080/v1/chat/completions"
# Root of the GoModel gateway (OpenAI-compatible), used by clients that append
# the endpoint path themselves (Qoder's `baseUrl`).
GOMODEL_BASE_URL = "http://localhost:8080/v1"
GOMODEL_KEY_ENV = "GOMODEL_MASTER_KEY"
# goose requires context_limit on every model entry (usize, no serde default).
# Unknown per-model, so use goose's own default.
GOOSE_DEFAULT_CONTEXT_LIMIT = 128000


# --------------------------------------------------------------------------- #
# OpenCode agent
# --------------------------------------------------------------------------- #

def _strip_jsonc(text: str) -> str:
    """Strip // and /* */ comments plus trailing commas, ignoring string contents."""
    out: List[str] = []
    i, n = 0, len(text)
    in_str = False
    last_meaningful = ""  # last non-space token outside strings
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
                # A string is a meaningful token: without this, `last_meaningful`
                # still holds the comma that separated the previous members, so the
                # `]`/`}` closing a list/object whose LAST item is a string looks
                # like a trailing comma — and the pop below would delete the
                # string's closing quote, making the file unparseable.
                last_meaningful = c
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        if c not in " \t\r\n":
            # Drop a trailing comma right before } or ] (guarded on out[-1] so a
            # pop can only ever remove the comma itself, never a quote).
            if c in "}]" and last_meaningful == "," and out and out[-1] == ",":
                out.pop()
            last_meaningful = c
            out.append(c)
        i += 1
    return "".join(out)


def load_json(path: Path):
    """Load JSON/JSONC config.

    Returns:
        dict  — parsed contents (may be {} for a valid empty config)
        None  — existing file failed to parse (caller must back up and refuse)
        {}    — file does not exist
    """
    if not path.exists():
        return {}
    try:
        return json.loads(_strip_jsonc(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, OSError):
        return None


def _backup_if_unparsed(output_path: Path, parsed) -> Optional[Path]:
    """Back up an existing config that would not parse; return that backup.

    None means there was nothing to lose: no file, or a file with no bytes in it.
    A path means the opposite — a hand-edited config with settings in it that
    modelfisher cannot read, so a caller must NOT go on to rebuild it from scratch.
    Measured: one stray newline inside a generated model's `"id"` key (an
    accidental keystroke in Emacs) made the whole OpenCode file invalid JSON, the
    parse returned None, and the rebuild wrote a file holding only `$schema` and
    the gomodel block — `instructions`, `model`, `small_model`, `snapshot`,
    `watcher`, `compaction` and `enabled_providers` were all gone. A backup made
    that recoverable, which is precisely why it must not happen again.
    """
    if not output_path.exists() or parsed is not None:
        return None
    try:
        raw = output_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None  # empty file, nothing to preserve
    backup = output_path.with_suffix(
        output_path.suffix + f".bak.{datetime_stamp()}"
    )
    try:
        backup.write_text(raw, encoding="utf-8")
        # These files hold an API key and are normally 0600; a default-umask copy
        # would make the secret group/world-readable.
        try:
            backup.chmod(output_path.stat().st_mode & 0o777)
        except OSError:
            backup.chmod(0o600)
        print(f"  ⚠️  Existing config failed to parse; backed up to {backup.name}")
    except OSError as e:
        print(f"  ⚠️  Could not back up unparseable config: {e}")
    return backup


def datetime_stamp() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d%H%M%S")


# OpenCode v2 sends a model's `limit.output` as `max_completion_tokens`, and its
# schema requires both keys. 4096 is the measured minimum every leg of this
# gateway accepts (build_minimax_entry records groq/allam's 4096 ceiling), so a
# heterogeneous pool cannot be offered more. 16384 is Groq's own ceiling for its
# larger models — measured 2026-10-20 through the gateway against
# groq/qwen/qwen3.8-27b: max_completion_tokens=32000 was refused with Groq's
# "must be less than or equal to `16384`", and 16384 answered PONG.
OPENCODE_GROQ_LIMIT = {"context": 16384, "output": 4096}
OPENCODE_DEFAULT_LIMIT = {"context": 128000, "output": 4096}


def opencode_model_limits(model_id: str) -> Dict[str, int]:
    """The per-model `limit` v2 needs. A bare `groq` pool routes only Groq legs."""
    if model_id == "groq" or model_id.startswith("groq/") or "groq/" in model_id:
        return dict(OPENCODE_GROQ_LIMIT)
    return dict(OPENCODE_DEFAULT_LIMIT)


def build_gomodel_provider(config: dict,
                           agent: Optional[str] = None) -> Dict[str, Any]:
    """Collect all models from all providers into a single GoModel provider.

    `agent` is the client this block is written for — here, "opencode" — and a
    provider scoped by `"client_agents"` is named only in the configs it lists.

    Chat clients only: media providers (image/audio models, reached through
    GoModel's passthrough API) and client-only providers are skipped, exactly as
    in `collect_model_ids` — listing a model a chat client cannot call would
    only produce a failing request. Image-generation models and every `-image`
    pool are skipped for the same reason: they live on /v1/images/generations.

    Harness-only models (and the `-harness` pool holding them) are skipped for
    the same reason: OpenRouter answers a plain chat call with 403 "…is only
    available on agentic harnesses…", so naming one here is a list whose first
    call fails. The verdict is read off that response and lives in the pool.

    The gate is `is_client_excluded`, not `is_vm_excluded`: a provider the user
    kept out of the aggregate pools (OpenCode Zen today) is still reachable
    through its own VM, and a client is exactly whom that VM is for.

    The block is written in OpenCode **v2**'s shape, measured against 2.0.27:
    `npm` names the SDK package, the credential comes from `env`, and there is no
    provider-level `id`/`api` (v2 calls those "unsupported legacy setting" and
    then fails) and no `apiKey` (v2 does not expand `{env:...}`). Every model
    carries a `limit`, because v2 sends `limit.output` as
    `max_completion_tokens` — see OPENCODE_GROQ_LIMIT for the Groq ceiling this
    fixes.
    """
    go_providers = config.get("providers", {})
    oc_models = {}
    harness = harness_targets(config)

    # Real models from providers
    for prov_name, prov in go_providers.items():
        if not isinstance(prov, dict) or is_client_excluded(prov_name):
            continue
        if not client_may_offer(prov_name, agent):
            continue
        for m in prov.get("models", []):
            mid = m.get("id") if isinstance(m, dict) else m
            if not mid:
                continue
            if isinstance(m, dict) and is_image_model(m):
                continue
            # openrouter/free is a special router — already has provider prefix
            full_id = f"{prov_name}/{mid}" if not mid.startswith(f"{prov_name}/") else mid
            if full_id in harness:
                continue
            oc_models[full_id] = {
                "name": full_id,
                "limit": opencode_model_limits(full_id),
            }

    # Virtual models (free, the per-provider VMs, cross-provider, benchmark)
    for vm in config.get("virtual_models", []):
        if not isinstance(vm, dict):
            continue
        source = vm.get("source", "")
        if not source or is_client_excluded(source):
            continue
        # A per-provider VM is named after its provider, so the scope rule applies
        # to the pool too — leaving `opencode` in Goose's list would keep the leak.
        if not client_may_offer(source, agent):
            continue
        if str(source).endswith(IMAGE_SUFFIX):
            continue
        oc_models[source] = {
            "name": source,
            "limit": opencode_model_limits(source),
        }

    return {
        "name": "GoModel",
        # v2 resolves the provider's SDK package from `npm`; without it the
        # client fails with UnsupportedPackageError before sending a request.
        "npm": "@ai-sdk/openai-compatible",
        "env": ["GOMODEL_MASTER_KEY"],
        # No `apiKey` here: v2 does not expand {env:...} in options (it sent the
        # literal string and the gateway answered "invalid master key") and
        # resolves the credential from `env` instead.
        "options": {
            "baseURL": "http://localhost:8080/v1",
        },
        "models": oc_models,
    }


def prepare_writable(path: Path) -> None:
    """Make `path` a regular writable file before an in-place rewrite.

    Two different obstacles, handled differently:

    * A SYMLINK. Guix Home materialises a dotfiles-managed config as a link into
      the read-only /gnu/store. Opening such a link for writing raises OSError
      errno 30 (EROFS), so drop the link and let the caller write a real file in
      its place. `guix home reconfigure` reinstalls the managed link whenever the
      user wants this file managed again. Only a link we could NOT write through
      is replaced, so a user-owned link (e.g. ~/.config/goose/skills ->
      ~/.agents/skills, which is writable) keeps working, and so does a link into
      a directory that is writable.
    * A REGULAR FILE whose own mode denies writes (0444). Nothing to unlink, so
      the previous version returned here and the caller's `open(path, "w")` then
      failed with EACCES — which is what happened to the live
      ~/.config/goose/config.yaml, and it silently blocked every goose write.
      Add the owner-write bit instead; we are about to rewrite the contents
      anyway, and nothing else about the file changes.
    """
    if path.is_symlink():
        try:
            os.stat(path)  # raises for a dangling link → nothing to preserve, replace it
        except OSError:
            path.unlink()
            return
        if os.access(path, os.W_OK):
            return
        path.unlink()
        return
    if path.exists() and not os.access(path, os.W_OK):
        # Only ever ADDS owner-write: the mode a user chose is otherwise kept,
        # and a file we do not own still raises PermissionError, which run_agents
        # already reports per agent instead of crashing the sync.
        path.chmod(path.stat().st_mode | stat.S_IWUSR)


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prepare_writable(path)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def build_zen_provider(config: dict) -> Optional[Dict[str, Any]]:
    """OpenCode's own block for OpenCode Zen, or None when it should not exist.

    Zen's `-free` ids are free INSIDE OpenCode and unreachable anywhere else, so
    this is where they belong. `client_only: True` in sync_config.py is what routes
    them here instead of into a gateway VM; without that flag the ids are an
    ordinary provider's and belong in the gomodel block, not here.

    The block names model ids and nothing else — no npm, no baseURL. Per
    opencode.ai/docs/zen each Zen model is served on its own endpoint with its own
    AI SDK package (/v1/responses + @ai-sdk/openai, /v1/messages +
    @ai-sdk/anthropic, /v1/models/<id> + @ai-sdk/google, /v1/chat/completions +
    @ai-sdk/openai-compatible), and OpenCode's built-in `opencode` provider already
    knows that table; overriding it with one openai-compatible URL is precisely what
    makes a generic forward fail. Credentials stay the user's: `/connect` stores the
    Zen key in ~/.local/share/opencode/auth.json, so no secret passes through here.

    A System One id (`jev-*-free`, endpoint /v1/systemone) is dropped — OpenCode
    sends chat, and Zen's bare listing (id, created, owned_by only) states no
    modality, so the name is the only evidence available.
    """
    if not is_client_only(ZEN_PROVIDER_ID):
        return None
    prov = (config.get("providers") or {}).get(ZEN_PROVIDER_ID)
    if not isinstance(prov, dict):
        return None
    models: Dict[str, Any] = {}
    for m in prov.get("models", []):
        mid = m.get("id") if isinstance(m, dict) else m
        if not mid or is_systemone_model(mid):
            continue
        if isinstance(m, dict) and is_image_model(m):
            continue
        models[str(mid)] = {"name": str(mid)}
    if not models:
        return None
    return {"_generated_by": "modelfisher", "models": models}


def sync_opencode(config: dict, output_path: Path,
                  options: Optional[Dict[str, Any]] = None,
                  dry_run: bool = False) -> str:
    """Write the single gomodel provider into the OpenCode config."""
    del options  # no opencode-specific options yet
    # A file we cannot read is not an empty file: back it up and refuse rather
    # than rebuild it from scratch and drop the user's own keys.
    oc_config = load_json(output_path)
    backed_up = _backup_if_unparsed(output_path, oc_config)
    if backed_up:
        # `instructions`, `model`, `small_model`, `snapshot`, `watcher`,
        # `compaction` and `enabled_providers` all live in this file beside ours.
        raise RuntimeError(f"{output_path} does not parse — refusing to overwrite "
                           f"a config that may hold your own settings "
                           f"(kept as {backed_up.name}). Fix the JSON and re-run.")
    if oc_config is None:
        oc_config = {}

    # Ensure $schema
    if "$schema" not in oc_config:
        oc_config["$schema"] = "https://opencode.ai/config.json"

    # Set/merge the single gomodel provider
    if "provider" not in oc_config:
        oc_config["provider"] = {}
    oc_config["provider"]["gomodel"] = build_gomodel_provider(config, "opencode")

    # Zen's free models are declared in config.yaml but callable only here, so this
    # is the half that makes the catch usable.
    zen = build_zen_provider(config)
    if zen:
        oc_config["provider"][ZEN_PROVIDER_ID] = zen
        # `enabled_providers` is an allowlist: opencode.ai/docs/config — "When set,
        # only the specified providers will be enabled and all others will be
        # ignored". Without this the block above would sit in a file whose list
        # names only gomodel and do nothing. Absent means everything is enabled, so
        # no key is created, and nothing of the user's is ever removed.
        allowed = oc_config.get("enabled_providers")
        if isinstance(allowed, list) and ZEN_PROVIDER_ID not in allowed:
            allowed.append(ZEN_PROVIDER_ID)
            print(f"  {ZEN_PROVIDER_ID} added to enabled_providers "
                  f"(an allowlist would have left the Zen block inert)")

    # Remove stale per-provider entries left by earlier runs of THIS script.
    # We own an entry if it carries our marker (new runs) or matches the legacy
    # gomodel signature (localhost baseURL, pre-marker runs). Never touch a
    # user's own provider, which has neither.
    for stale in list(oc_config.get("provider", {}).keys()):
        # `gomodel` always, and the Zen block while there is something to write —
        # pruning what was just written would leave the file back where it started.
        if stale == "gomodel" or (zen and stale == ZEN_PROVIDER_ID):
            continue
        entry = oc_config["provider"][stale]
        if not isinstance(entry, dict):
            continue
        is_ours = entry.get("_generated_by") == "modelfisher"
        opts = entry.get("options") or {}
        is_legacy = (entry.get("api") == "openai"
                     and isinstance(opts, dict)
                     and opts.get("baseURL") == "http://localhost:8080/v1")
        if is_ours or is_legacy:
            del oc_config["provider"][stale]

    total_models = len(oc_config["provider"]["gomodel"].get("models", {}))
    # Two counts, because they are two routes: through the gateway, and Zen direct.
    zen_note = f", {len(zen['models'])} Zen" if zen else ""
    if dry_run:
        return f"[DRY RUN] would write {output_path} ({total_models} models{zen_note})"

    save_json(oc_config, output_path)
    return f"{output_path} ({total_models} models{zen_note})"


# --------------------------------------------------------------------------- #
# Goose agent
# --------------------------------------------------------------------------- #

def vm_reads_like_a_model(vm: Dict[str, Any], config: dict) -> bool:
    """Whether this pool's name is indistinguishable from a model id to a reader.

    Two kinds of virtual model are named after a *thing that already exists as a
    name in the list*: a provider (the per-provider VM `kilo`, `groq`, ...) and a
    model family (the `[cross-provider]` pools `nemotron-3-ultra-550b-a55b`,
    `gemma-4-26b-a4b-it`, ...). A person opening a client's model picker cannot
    tell those from real models, which is what "it shows provider names instead of
    models" means: 33 of 126 Goose entries were such pools, one third of the list.

    The pools that read as pools — `free`, `multimodal`, the benchmark `aa-*` and
    `arena-webdev*` ones — stay, because a client's default model is one of them
    (Goose is configured with `model: free`), and their names promise a pool
    rather than a model.
    """
    source = str(vm.get("source", ""))
    if source in (config.get("providers") or {}):
        return True
    return "[cross-provider]" in str(vm.get("description", ""))


def collect_model_ids(config: dict,
                      agent: Optional[str] = None) -> List[str]:
    """All callable model ids: real provider models + virtual models.

    `agent` names the client this list is written for ("goose", "qoder"). A
    provider scoped with `"client_agents"` is named only in the configs it lists,
    and its per-provider VM goes the same way; no agent means a scoped provider
    is left out, never offered to everything.

    A client-only provider and its VMs are excluded — those models answer only
    inside their own client. An aggregate-excluded one (OpenCode Zen, routed
    through the gateway into its own `opencode` VM) is NOT: the gateway serves
    it, which is the whole reason the pool exists.

    `"model_names_only": True` on an AGENTS entry drops the pools whose *name*
    reads like a model (see vm_reads_like_a_model): the per-provider VM and the
    `[cross-provider]` family pools. Their models stay in the list under their own
    `provider/model` ids, and the pools the reader cannot mistake — `free`,
    `multimodal`, the benchmark ones — stay, because a client's configured default
    is usually one of those. Goose carries the flag; the other clients are unchanged.

    So are image-generation models and every `-image` pool: a chat client sends
    /v1/chat/completions, and GoModel routes a generator on /v1/images/generations
    only, so naming one here is a list whose first call fails. (`-image` is a
    name test, so a provider literally named `<x>-image` that also chats would be
    skipped with its pools — the naming convention says generator, and gmi-image
    follows it.)
    """
    models: List[str] = []
    seen = set()
    # Read at call time, so a test (or a per-run experiment) that swaps AGENTS
    # changes the answer without an import dance.
    names_only = bool((AGENTS.get(agent or "") or {}).get("model_names_only"))
    # Harness-only ids are reachable through their own `-harness` VM, which
    # stays in the list; the bare `provider/model` is not, because a chat call
    # at it is the 403 the VM exists to route around.
    harness = harness_targets(config)

    for prov_name, prov in config.get("providers", {}).items():
        if not isinstance(prov, dict) or is_client_excluded(prov_name):
            continue
        if not client_may_offer(prov_name, agent):
            continue
        for m in prov.get("models", []):
            mid = m.get("id") if isinstance(m, dict) else m
            if not mid:
                continue
            if isinstance(m, dict) and is_image_model(m):
                continue
            full = str(mid) if str(mid).startswith(f"{prov_name}/") else f"{prov_name}/{mid}"
            if full in harness:
                continue
            if full not in seen:
                seen.add(full)
                models.append(full)

    for vm in config.get("virtual_models", []):
        if not isinstance(vm, dict):
            continue
        source = vm.get("source", "")
        if not source or source in seen or is_client_excluded(source):
            continue
        if not client_may_offer(source, agent):
            continue
        if str(source).endswith(IMAGE_SUFFIX):
            continue
        if names_only and vm_reads_like_a_model(vm, config):
            continue
        seen.add(source)
        models.append(source)

    return models


def pick_default_model(models: List[str]) -> str:
    """Default Goose model: the benchmark-ranked `free` VM when available."""
    if "free" in models:
        return "free"
    return models[0] if models else "gpt-4o"


def build_custom_provider(models: List[str]) -> Dict[str, Any]:
    def get_context_limit(m: str) -> int:
        if m.startswith("groq/") or "groq/" in m:
            return 16384
        return GOOSE_DEFAULT_CONTEXT_LIMIT

    return {
        "name": GOOSE_PROVIDER_NAME,
        "engine": "openai",
        "display_name": GOOSE_DISPLAY_NAME,
        "description": "GoModel gateway: discovered free models + ranked virtual models",
        "api_key_env": GOMODEL_KEY_ENV,
        "base_url": GOOSE_BASE_URL,
        "models": [{"name": m, "context_limit": get_context_limit(m)}
                   for m in models],
        "supports_streaming": True,
        "requires_auth": True,
        # GoModel is a gateway that can fail over to Groq, which rejects
        # `reasoning_content` on assistant messages. Default Goose behavior
        # for OpenAI-engine custom providers is to preserve/replay thinking
        # via `reasoning_content`, which Groq then 400s ("property
        # 'reasoning_content' is unsupported"). Disable it for this gateway
        # so Goose never emits `reasoning_content` (thinking blocks stay in
        # the local session; they just aren't replayed to the API).
        "preserves_thinking": False,
    }


def _read_env_value(env_file: Path, var: str) -> str:
    """Read VAR from a .env file ('export VAR=x', optional quotes)."""
    if not env_file.exists():
        return ""
    for line in env_file.read_text(encoding="utf-8").splitlines():
        m = re.match(rf'(?:export\s+)?{re.escape(var)}\s*=\s*(.*)', line)
        if m:
            val = m.group(1).strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                val = val[1:-1]
            return val
    return ""


def resolve_secret(env_var: str, env_file: Path) -> str:
    """Find the gateway key: environment first, then the project .env file."""
    val = os.getenv(env_var, "")
    if val:
        return val
    return _read_env_value(env_file, env_var)


def store_secret(secrets_path: Path, env_var: str, value: str, dry_run: bool = False) -> bool:
    """Store the key in goose's secrets.yaml so plain `goose run` works
    without exporting anything. Returns True if written."""
    config: Dict[str, Any] = {}
    if secrets_path.exists():
        try:
            with open(secrets_path) as f:
                config = yaml.safe_load(f) or {}
        except yaml.YAMLError:
            print(f"  ⚠️  {secrets_path} is not valid YAML; not touching it.")
            return False
    if config.get(env_var) == value:
        print(f"  Secret {env_var} already stored in {secrets_path}")
        return True
    config[env_var] = value
    if not dry_run:
        secrets_path.parent.mkdir(parents=True, exist_ok=True)
        prepare_writable(secrets_path)
        with open(secrets_path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=True, default_flow_style=False)
        print(f"  Stored {env_var} in {secrets_path} "
              f"({'merged, ' + str(len(config)) + ' secrets' if len(config) > 1 else 'first entry'})")
    else:
        print(f"  [DRY RUN] Would store {env_var} in {secrets_path}")
    return True


def set_default_model(goose_config_path: Path, model: str, dry_run: bool = False) -> None:
    """Set GOOSE_PROVIDER/GOOSE_MODEL, preserving all other config keys."""
    config: Dict[str, Any] = {}
    if goose_config_path.exists():
        # `store_secret` already refuses to touch an unparseable secrets file, and
        # for the same reason here: `or {}` would turn a YAML error into a silent
        # rewrite that drops every other key the user set in goose's config.
        try:
            loaded = yaml.safe_load(goose_config_path.read_text(encoding="utf-8"))
        except (yaml.YAMLError, OSError) as e:
            raise RuntimeError(f"{goose_config_path} is not readable YAML "
                               f"({type(e).__name__}) — not touching it") from e
        if loaded is None:
            loaded = {}  # an empty file is a config with nothing in it yet
        if not isinstance(loaded, dict):
            raise RuntimeError(f"{goose_config_path} does not hold a mapping "
                               f"(got {type(loaded).__name__}) — not touching it")
        config = loaded
    config["GOOSE_PROVIDER"] = GOOSE_PROVIDER_NAME
    config["GOOSE_MODEL"] = model

    if not dry_run:
        goose_config_path.parent.mkdir(parents=True, exist_ok=True)
        prepare_writable(goose_config_path)
        with open(goose_config_path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False, width=1000)
    print(f"  GOOSE_PROVIDER={GOOSE_PROVIDER_NAME} GOOSE_MODEL={model} "
          f"-> {goose_config_path}" + (" [DRY RUN]" if dry_run else ""))


def prune_goose_providers(goose_config_path: Path, dry_run: bool = False) -> List[str]:
    """Reduce goose's config.yaml to the gateway. Returns the providers removed.

    goose's `providers:` map used to be hand-written and owned by nobody: it
    listed `gomodel` (the gateway) beside cloudflare, gemini, groq, opencode,
    zai, openrouter and tokenharbor — seven entries that bypass GoModel and hand
    goose the user's raw vendor key. Because no code wrote it, it only ever
    rotted, and rotted in both directions at once:

      * `tokenharbor` was still selectable, but the gateway does not serve it at
        all — its own "unsupported model" 404 enumerates every model it has and
        tokenharbor appears in none of them;
      * `opencode` was still selectable, which this repo deliberately forbids
        outside OpenCode (six of its seven free ids 403 in any other client);
      * the providers modelfisher catches now — kilo, ollama-cloud — were missing.

    Patching that file by hand fixes one copy and leaves the other rotting, which
    is why it came back. Pruning here makes the gateway the only provider goose
    can name, and the model list comes from the custom-provider JSON that
    sync_goose already rewrites every run.

    The gateway's own block is left verbatim: goose resolves `free` through its
    base_url and api_key_env, so rebuilding it would be a regression, not a fix.
    """
    if not goose_config_path.exists():
        return []

    try:
        loaded = yaml.safe_load(goose_config_path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError) as e:
        raise RuntimeError(f"{goose_config_path} is not readable YAML "
                           f"({type(e).__name__}) — not touching it") from e
    if loaded is None:
        return []
    if not isinstance(loaded, dict):
        # Same guard as set_default_model, for the same reason: `or {}` here would
        # turn a YAML shape we did not expect into a silent rewrite that drops
        # every other key the user set in goose's config.
        raise RuntimeError(f"{goose_config_path} does not hold a mapping "
                           f"(got {type(loaded).__name__}) — not touching it")

    providers = loaded.get("providers")
    if not isinstance(providers, dict):
        return []

    stale = [name for name in providers if name != GOOSE_PROVIDER_NAME]
    if not stale:
        return []

    for name in stale:
        del providers[name]
    # The default must not keep pointing at a provider we just deleted.
    loaded["active_provider"] = GOOSE_PROVIDER_NAME

    if not dry_run:
        prepare_writable(goose_config_path)
        with open(goose_config_path, "w") as f:
            yaml.safe_dump(loaded, f, sort_keys=False, default_flow_style=False,
                           width=1000)
    print(f"  Removed {len(stale)} direct-vendor provider(s) from "
          f"{goose_config_path} — goose reaches models through {GOOSE_PROVIDER_NAME}: "
          f"{', '.join(sorted(stale))}" + (" [DRY RUN]" if dry_run else ""))
    return stale


def goose_config_paths(goose_config_path: Path) -> List[Path]:
    """Every copy of goose's config.yaml this run must fix, live path first.

    `GOOSE_OUTPUT` (the custom-provider JSON) is already dual-written by
    run_agents, but goose's own config.yaml never was — it was passed straight
    through. So a run could prune the live file and leave the $DOTFILES source
    rotting, or the reverse, and whichever copy Guix Home happened to have
    materialised is the one goose would read. "Fix it in both" is the only
    version that survives a reconfigure, so both are written here.
    """
    paths = [goose_config_path]
    mirrored = resolve_output(goose_config_path)
    if mirrored != goose_config_path:
        paths.append(mirrored)
    return paths


def sync_goose(config: dict, output_path: Path,
               options: Optional[Dict[str, Any]] = None,
               dry_run: bool = False,
               goose_config_path: Optional[Path] = None,
               secrets_path: Optional[Path] = None,
               env_file: Optional[Path] = None) -> str:
    """Write the Goose custom provider JSON (+ optional defaults/secret).

    Options (from AGENTS["goose"] in sync_config.py):
      set_default: bool   — also set GOOSE_PROVIDER/GOOSE_MODEL (default False)
      default_model: str  — model for set_default (default: the `free` VM)
      store_secret: bool  — store GOMODEL_MASTER_KEY in goose secrets.yaml
                            (default True; read from env or the project .env)
    """
    options = options or {}
    goose_config_path = goose_config_path or GOOSE_CONFIG.expanduser()
    secrets_path = secrets_path or GOOSE_SECRETS.expanduser()
    env_file = env_file or ENV_FILE

    models = collect_model_ids(config, "goose")
    provider = build_custom_provider(models)

    if options.get("store_secret", True):
        secret = resolve_secret(GOMODEL_KEY_ENV, env_file)
        if secret:
            store_secret(secrets_path, GOMODEL_KEY_ENV, secret, dry_run=dry_run)
        else:
            print(f"  ⚠️  {GOMODEL_KEY_ENV} not found in env or {env_file} — "
                  f"export it before starting a Goose session")

    if not dry_run:
        save_json(provider, output_path)

    # Unconditional, and before set_default: pruning is a correctness fix (goose
    # must not bypass the gateway with a raw vendor key), not a preference.
    for cfg in goose_config_paths(goose_config_path):
        prune_goose_providers(cfg, dry_run=dry_run)

    if options.get("set_default"):
        model = options.get("default_model") or pick_default_model(models)
        for cfg in goose_config_paths(goose_config_path):
            set_default_model(cfg, model, dry_run=dry_run)

    return f"{output_path} ({len(models)} models)" + (" [DRY RUN]" if dry_run else "")


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

# --------------------------------------------------------------------------- #
# Qoder CLI agent
# --------------------------------------------------------------------------- #

QODER_PROVIDER_ID = "qoder-custom-00000000-llmf-isher-gomodel0"


def sync_qoder(config: dict, output_path: Path,
               options: Optional[Dict[str, Any]] = None,
               dry_run: bool = False) -> str:
    """Merge the GoModel gateway (and every discovered model) into Qoder's
    own settings.json, under its `providers` custom-provider map.

    Qoder has no separate provider file: custom OpenAI-compatible providers
    live in ~/.qoder/settings.json as
        "providers": { "qoder-custom-<uuid>": { baseUrl, apiKey, type,
                       protocol, authType, displayName, model, models[] } }
    We own exactly one key (QODER_PROVIDER_ID) and never touch the rest.
    """
    del options  # no qoder-specific options yet
    settings = load_json(output_path)
    backed_up = _backup_if_unparsed(output_path, settings)
    if backed_up:
        # More reason to refuse here than anywhere: this file also holds the user's
        # permissions, mcpServers, model name and their own providers, and a
        # rebuild from scratch writes only the key we own.
        raise RuntimeError(f"{output_path} does not parse — refusing to overwrite "
                           f"a config that may hold your own settings "
                           f"(kept as {backed_up.name}). Fix the JSON and re-run.")
    if settings is None:
        settings = {}

    models = collect_model_ids(config, "qoder")
    key = resolve_secret(GOMODEL_KEY_ENV, ENV_FILE)

    entry = {
        "baseUrl": GOMODEL_BASE_URL,
        "apiKey": key,
        "type": "openai-compatible",
        "protocol": "openai",
        "authType": "bearer",
        "displayName": "GoModel",
        "model": pick_default_model(models),
        "models": [{"model": m, "displayName": m} for m in models],
    }

    providers = settings.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        # The SAME dict, not a second one: the two lines below mutate `providers`,
        # so a fresh settings.json (no "providers" key yet) used to keep an empty
        # map in the file and silently drop the whole GoModel entry — the write
        # looked successful and the return string even counted the models.
        settings["providers"] = providers
    # Drop stale GoModel entries from earlier runs (our id, or ours by URL).
    for stale in [k for k, v in providers.items()
                  if isinstance(v, dict) and (k == QODER_PROVIDER_ID
                  or v.get("baseUrl") == GOMODEL_BASE_URL)]:
        del providers[stale]
    providers[QODER_PROVIDER_ID] = entry

    if dry_run:
        return f"[DRY RUN] would write {output_path} ({len(models)} models)"

    save_json(settings, output_path)
    return f"{output_path} ({len(models)} models)"


# --------------------------------------------------------------------------- #
# MiniMax Code (mcode)
# --------------------------------------------------------------------------- #

# The provider key we own inside ~/.minimax/config.yaml. It is deliberately NOT
# "minimax": that name is the user's own provider, and a syncer that overwrote it
# would replace a signed-in account's model catalog with gateway routes.
MINIMAX_PROVIDER_ID = "gomodel"

# The gateway speaks OpenAI chat-completions. The built-in MiniMax provider in
# this file uses @ai-sdk/anthropic because MiniMax's own endpoint takes Anthropic
# messages — copying that npm here would make mcode POST /v1/messages at a
# server that only routes /v1/chat/completions. Confirmed by `mcode provider add
# --help`, whose --api-format choices are anthropic-messages,
# openai-completions and openai-responses.
MINIMAX_NPM = "@ai-sdk/openai-compatible"

# mcode wants a `limit` per model. GoModel does not publish a context window or
# an output cap per routed model, so these are the gateway client's own defaults
# rather than a guess about each provider behind it.
MINIMAX_DEFAULT_CONTEXT = 128000
# 4096, not something roomier, and this one is measured rather than chosen.
# mcode derives max_tokens from `limit.output`, and the pool is heterogeneous:
# with 8192 every call routed to groq/allam-2-7b was rejected by upstream Groq
# with "max_tokens must be less than or equal to 4096". One provider's ceiling
# has to be the client's, or the default model fails on a round-robin draw.
# Raise it only if every provider in the gateway tolerates the higher value.
MINIMAX_DEFAULT_OUTPUT = 4096


def build_minimax_entry(models: List[str], key: str) -> Dict[str, Any]:
    """One mcode provider entry for the gateway.

    The shape was read off a live ~/.minimax/config.yaml and then proved against
    the real CLI (`mcode exec --config ... --model gomodel/free` answered), not
    inferred. Note `models` is a MAP keyed by id — mcode's picker looks ids up in
    it — while every other agent in this file writes a list.
    """
    def get_limits(m: str) -> Dict[str, int]:
        if m.startswith("groq/") or "groq/" in m:
            return {"context": 16384, "output": 4096}
        return {"context": MINIMAX_DEFAULT_CONTEXT, "output": MINIMAX_DEFAULT_OUTPUT}

    return {
        "name": GOOSE_DISPLAY_NAME,
        "npm": MINIMAX_NPM,
        "models": {
            m: {
                "name": m,
                "attachment": "true",
                "reasoning": "false",
                "tool_call": "true",
                "temperature": "true",
                "limit": get_limits(m),
            }
            for m in models
        },
        "model_order": list(models),
        "options": {"apiKey": key, "baseURL": GOMODEL_BASE_URL},
    }


def sync_minimax(config: dict, output_path: Path,
                 options: Optional[Dict[str, Any]] = None,
                 dry_run: bool = False,
                 env_file: Optional[Path] = None) -> str:
    """Merge the GoModel gateway into MiniMax Code's own ~/.minimax/config.yaml.

    This file is the user's, and holds everything about how their agent behaves
    (logLevel, permissionMode, defaultModelVariant, their own `minimax` provider
    with its model catalog and key). So we own exactly one key inside `provider:`
    — MINIMAX_PROVIDER_ID — and touch nothing else, the same bargain sync_qoder
    strikes with settings.json.

    Two rules that are easy to get wrong:

      * `defaultModel` is only filled in when absent. mcode rewrites this file
        itself as it runs, and the user's own default (their signed-in MiniMax
        model) is a choice, not stale data to correct.
      * `options.apiKey` holds the key LITERALLY — there is no {env:VAR}
        indirection — which is why AGENTS["minimax"] opts out of the $DOTFILES
        dual-write. $DOTFILES is a git repo; a gateway key committed to it is the
        whole risk.
    """
    del options  # no minimax-specific options yet
    env_file = env_file or ENV_FILE

    settings: Dict[str, Any] = {}
    if output_path.exists():
        try:
            settings = yaml.safe_load(output_path.read_text(encoding="utf-8")) or {}
        except (yaml.YAMLError, OSError) as e:
            raise RuntimeError(f"{output_path} is not readable YAML "
                               f"({type(e).__name__}) — not touching it") from e
        if not isinstance(settings, dict):
            raise RuntimeError(f"{output_path} does not hold a mapping "
                               f"(got {type(settings).__name__}) — not touching it")

    models = collect_model_ids(config, "minimax")
    key = resolve_secret(GOMODEL_KEY_ENV, env_file)
    entry = build_minimax_entry(models, key)

    providers = settings.get("provider")
    if not isinstance(providers, dict):
        providers = {}
        # The SAME dict, not a second one: the mutations below write into
        # `providers`, so a fresh config would otherwise keep an empty map and
        # silently drop the whole gateway entry.
        settings["provider"] = providers
    # Drop a stale gateway entry from an earlier run (ours by name, or ours by
    # URL) so a renamed id cannot leave two half-live providers behind.
    for stale in [k for k, v in providers.items()
                  if isinstance(v, dict)
                  and (k == MINIMAX_PROVIDER_ID
                       or (v.get("options") or {}).get("baseURL") == GOMODEL_BASE_URL)]:
        del providers[stale]
    providers[MINIMAX_PROVIDER_ID] = entry

    if not settings.get("defaultModel"):
        settings["defaultModel"] = f"{MINIMAX_PROVIDER_ID}/{pick_default_model(models)}"

    if dry_run:
        return f"[DRY RUN] would write {output_path} ({len(models)} models)"

    prepare_writable(output_path)
    with open(output_path, "w") as f:
        yaml.safe_dump(settings, f, sort_keys=False, default_flow_style=False,
                       width=1000)
    if not key:
        print(f"  ⚠️  {GOMODEL_KEY_ENV} not found in env or {env_file} — "
              f"the gateway provider will be rejected until it is set")
    return f"{output_path} ({len(models)} models)"


# --------------------------------------------------------------------------- #
# Cline (CLI + IDE)
# --------------------------------------------------------------------------- #

# The provider id we own inside Cline's providers.json. "gomodel" is ours; the
# user's built-in "cline" (OAuth) entry and any others are left untouched.
CLINE_PROVIDER_ID = "gomodel"


def build_cline_entry(models: List[str], key: str) -> Dict[str, Any]:
    """One Cline-schema provider entry for the gateway.

    Shape from Cline's own schema (sdk/packages/core ProviderSettingsSchema):
    a `settings` object with provider/apiKey/baseUrl/model/protocol/client
    plus a modelCatalog pointing at the gateway's OpenAI-compatible /v1/models
    so Cline auto-discovers every model rather than a hand-maintained list.
    """
    return {
        "provider": CLINE_PROVIDER_ID,
        "apiKey": key,
        "baseUrl": GOMODEL_BASE_URL,
        "model": pick_default_model(models),
        "protocol": "openai-chat",
        "client": "openai-compatible",
        "maxTokens": 16384,
        "contextWindow": 128000,
        "capabilities": ["streaming", "tools"],
        "modelCatalog": {"url": f"{GOMODEL_BASE_URL}/models"},
    }


def sync_cline(config: dict, output_path: Path,
               options: Optional[Dict[str, Any]] = None,
               dry_run: bool = False,
               env_file: Optional[Path] = None) -> str:
    """Merge the GoModel gateway into Cline's ~/.cline/data/settings/providers.json.

    We own exactly one key in `providers` (CLINE_PROVIDER_ID) — the user's own
    OAuth `cline` entry and any other provider are preserved. A file that does
    not parse is backed up and refused, never rebuilt.
    """
    del options  # no cline-specific options yet
    env_file = env_file or ENV_FILE

    settings = load_json(output_path)
    backed_up = _backup_if_unparsed(output_path, settings)
    if backed_up:
        raise RuntimeError(f"{output_path} does not parse — refusing to overwrite "
                           f"a config that may hold your own providers/session "
                           f"(kept as {backed_up.name}). Fix the JSON and re-run.")
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise RuntimeError(f"{output_path} does not hold a mapping — not touching it")

    models = collect_model_ids(config, "cline")
    key = resolve_secret(GOMODEL_KEY_ENV, env_file)
    from datetime import datetime, timezone
    entry = {
        "settings": build_cline_entry(models, key),
        "updatedAt": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "tokenSource": "manual",
    }

    providers = settings.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        settings["providers"] = providers
    # Drop a stale gateway entry from earlier runs (ours by id, or ours by URL).
    for stale in [k for k, v in providers.items()
                  if isinstance(v, dict)
                  and (k == CLINE_PROVIDER_ID
                       or (v.get("settings") or {}).get("baseUrl") == GOMODEL_BASE_URL)]:
        del providers[stale]
    providers[CLINE_PROVIDER_ID] = entry
    # Point Cline at the gateway by default, but leave the choice to the user's
    # existing lastUsedProvider if they already picked something else.
    settings.setdefault("version", 1)
    settings.setdefault("modes", {})
    settings.setdefault("lastUsedProvider", CLINE_PROVIDER_ID)

    if dry_run:
        return f"[DRY RUN] would write {output_path} ({len(models)} models)"

    save_json(settings, output_path)
    if not key:
        print(f"  ⚠️  {GOMODEL_KEY_ENV} not found in env or {env_file} — "
              f"the gateway provider will be rejected until it is set")
    return f"{output_path} ({len(models)} models)"


# --------------------------------------------------------------------------- #
# Kilo Code (CLI + IDE)
# --------------------------------------------------------------------------- #

# The provider id we own inside kilo.json. "gomodel" is ours — never "kilo",
# which is the user's own gateway provider.
KILOCODE_PROVIDER_ID = "gomodel"


def build_kilocode_entry(models: List[str], key: str) -> Dict[str, Any]:
    """One OpenCode-style provider entry for Kilo Code's kilo.json.

    Model ids are a MAP keyed by id (Kilo looks them up there). The gateway key
    is written literally because this config opts out of $DOTFILES (a git repo).
    """
    def get_limits(m: str) -> Dict[str, int]:
        if m.startswith("groq/") or "groq/" in m:
            return {"context": 16384, "output": 4096}
        return {"context": 128000, "output": 16384}

    return {
        "name": GOOSE_DISPLAY_NAME,
        "options": {"apiKey": key, "baseURL": GOMODEL_BASE_URL},
        "models": {
            m: {
                "name": m,
                "tool_call": True,
                "attachment": True,
                "limit": get_limits(m),
            }
            for m in models
        },
    }


def sync_kilocode(config: dict, output_path: Path,
                  options: Optional[Dict[str, Any]] = None,
                  dry_run: bool = False,
                  env_file: Optional[Path] = None) -> str:
    """Merge the GoModel gateway into Kilo Code's ~/.config/kilo/kilo.json.

    We own exactly one key in `provider` (KILOCODE_PROVIDER_ID); the user's own
    providers and settings survive. An unparseable file is backed up and refused.
    """
    del options  # no kilocode-specific options yet
    env_file = env_file or ENV_FILE

    settings = load_json(output_path)
    backed_up = _backup_if_unparsed(output_path, settings)
    if backed_up:
        raise RuntimeError(f"{output_path} does not parse — refusing to overwrite "
                           f"a config that may hold your own providers/settings "
                           f"(kept as {backed_up.name}). Fix the JSON and re-run.")
    if settings is None:
        settings = {}
    if not isinstance(settings, dict):
        raise RuntimeError(f"{output_path} does not hold a mapping — not touching it")

    models = collect_model_ids(config, "kilocode")
    key = resolve_secret(GOMODEL_KEY_ENV, env_file)
    entry = build_kilocode_entry(models, key)

    providers = settings.get("provider")
    if not isinstance(providers, dict):
        providers = {}
        settings["provider"] = providers
    for stale in [k for k, v in providers.items()
                  if isinstance(v, dict)
                  and (k == KILOCODE_PROVIDER_ID
                       or (v.get("options") or {}).get("baseURL") == GOMODEL_BASE_URL)]:
        del providers[stale]
    providers[KILOCODE_PROVIDER_ID] = entry

    # Default model only when absent, so a user's chosen model is not replaced.
    settings.setdefault("model", f"{KILOCODE_PROVIDER_ID}/{pick_default_model(models)}")

    if dry_run:
        return f"[DRY RUN] would write {output_path} ({len(models)} models)"

    save_json(settings, output_path)
    if not key:
        print(f"  ⚠️  {GOMODEL_KEY_ENV} not found in env or {env_file} — "
              f"the gateway provider will be rejected until it is set")
    return f"{output_path} ({len(models)} models)"


# --------------------------------------------------------------------------- #
# Devin (air-gapped models.json)
# --------------------------------------------------------------------------- #

DEVIN_MODELS_FILE_ENV = "DEVIN_MODELS_FILE"


def build_devin_models(config: dict, models: List[str]) -> Dict[str, Any]:
    """A Devin air-gapped models.json (schema v0) pointing at the gateway.

    One entry per discovered model, all at the gateway's OpenAI-compatible
    /v1 base_url with the key by env NAME (GOMODEL_MASTER_KEY) — the schema
    forbids inline keys. Entry fields are restricted to the strict v0 schema;
    unknown fields are rejected by `devin models validate`.
    """
    def limits(m: str) -> Dict[str, int]:
        if m.startswith("groq/") or "groq/" in m:
            return {"context": 16384, "output": 4096}
        return {"context": 128000, "output": 16384}

    def capabilities(m: str) -> List[str]:
        caps = ["parallel_tool_calls"]
        if m.startswith("multimodal") or m.endswith("-image") or "vision" in m.lower():
            caps.insert(0, "vision")
        return caps

    entries = []
    for i, m in enumerate(models):
        lim = limits(m)
        entry: Dict[str, Any] = {
            "name": m,
            "display_name": m,
            "base_url": GOMODEL_BASE_URL,
            "api_key": {"env": GOMODEL_KEY_ENV},
            "api": "chat_completions",
            "capabilities": capabilities(m),
            "max_context_tokens": lim["context"],
            "max_output_tokens": lim["output"],
        }
        if i == 0:
            entry["default"] = True
        entries.append(entry)

    return {"schema_version": 0, "models": entries}


def sync_devin(config: dict, output_path: Path,
               options: Optional[Dict[str, Any]] = None,
               dry_run: bool = False,
               env_file: Optional[Path] = None) -> str:
    """Write the Devin air-gapped models.json for the gateway.

    NOTE: the regular Devin CLI ignores this file; it only takes effect in the
    air-gapped build with DEVIN_MODELS_FILE pointing here. No key value is
    written (env-name indirection only), so no dotfiles opt-out is needed.
    """
    del options, env_file  # key is by env name; no env_file read needed
    models = collect_model_ids(config, "devin")
    data = build_devin_models(config, models)

    if dry_run:
        return f"[DRY RUN] would write {output_path} ({len(models)} models; air-gapped only)"

    save_json(data, output_path)
    return f"{output_path} ({len(models)} models; air-gapped only)"


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

AGENT_SYNCERS: Dict[str, Callable[..., str]] = {
    "opencode": sync_opencode,
    "goose": sync_goose,
    "qoder": sync_qoder,
    "minimax": sync_minimax,
    "cline": sync_cline,
    "kilocode": sync_kilocode,
    "devin": sync_devin,
}

def agent_default_output(name: str) -> Path:
    """Default output path for an agent, resolved at CALL time.

    Deliberately not a module-level dict of pre-expanded paths: an import-time
    expanduser() pins whatever $HOME the test runner (or sync) happens to have,
    and a frozen dict makes monkeypatching agents.GOOSE_OUTPUT useless. Both
    mistakes let a test suite write straight into the developer's ~/.config.
    """
    defaults = {
        "opencode": OPENCODE_OUTPUT,
        "goose": GOOSE_OUTPUT,
        "qoder": QODER_OUTPUT,
        "minimax": MINIMAX_OUTPUT,
        "cline": CLINE_OUTPUT,
        "kilocode": KILOCODE_OUTPUT,
        "devin": DEVIN_MODELS_OUTPUT,
    }
    return defaults.get(name, Path(f"~/.config/{name}"))


def resolve_output(path: Path) -> Path:
    """Map an agent config output into the Guix Home dotfiles directory.

    DOTFILES_DIR set (e.g. "$DOTFILES") → the SAME path it has under $HOME, hung
    off DOTFILES_DIR. That keeps every client's own layout: a config-home
    dotfiles service links `dotfiles/<rel>` to `$HOME/<rel>`, so
    ~/.config/goose/x.json → $DOTFILES/.config/goose/x.json and
    ~/.qoder/settings.json → $DOTFILES/.qoder/settings.json. Anchoring on $HOME
    (rather than hunting for a `.config` segment and keeping what follows) is what
    stops a non-.config client being flattened somewhere nothing links back from.

    A path NOT under $HOME — a test's fake home, or an explicit
    `AGENTS[name]["output"]` — falls back to its first dot-directory, for the same
    reason. Unset/unresolvable DOTFILES_DIR, or no dot-directory at all, returns
    the path unchanged.
    """
    raw = os.path.expandvars(str(DOTFILES_DIR)).strip() if DOTFILES_DIR else ""
    if not raw or "$" in raw:
        return path
    absolute = path.expanduser().absolute()
    try:
        return Path(raw).expanduser() / absolute.relative_to(Path.home())
    except ValueError:
        pass
    parts = absolute.parts
    for idx, part in enumerate(parts[1:], start=1):   # skip a bare "/" root
        if part.startswith("."):
            return Path(raw).expanduser() / Path(*parts[idx:])
    return path


def in_container() -> bool:
    """Whether this process is inside a container rather than on the host.

    Its own function so a test can state the answer instead of patching
    Path.exists, which pathlib shares with every file check in the syncer.
    """
    return Path("/.dockerenv").exists()


def leg_reaches_the_host(path: Path) -> bool:
    """Whether a write to this path survives the run for a person to read.

    Inside `docker compose run` HOME is /root, so a `~/.config/...` write lands in
    the container's own filesystem and dies with `--rm`. Only the prefixes compose
    really binds arrive on the host — HOST_VISIBLE_PREFIXES in sync_config.py, kept
    in step with the `volumes:` list there (/dotfiles, and /app/config; note that
    /app itself is BAKED into the image, so a write under it is not on the host).
    Measured 2026-10-07: this is how the live goose config fell a whole generation
    behind its dotfiles twin (10 model names no longer served) while every run in
    between printed `✅ goose: ... (N models)` for the evaporating leg. A
    single-leg agent has the same trap — `qoder` opts out of the redirect, so a
    container run updates only /root/.qoder/settings.json and leaves the host's
    real settings.json stale with nothing printed at all.
    """
    if not in_container():
        return True
    return str(path).startswith(HOST_VISIBLE_PREFIXES)


def run_agents(config: dict, selected: Optional[List[str]] = None,
               dry_run: bool = False) -> Dict[str, str]:
    """Sync all (or selected) configured agents. Returns {agent: summary}.

    Per-agent failures (e.g. a read-only output path) are reported and
    skipped — one broken agent config never crashes the whole sync.
    """
    if not config:
        print("  ❌ Empty GoModel config — nothing to sync")
        return {}

    if selected:
        unknown = [s for s in selected if s not in AGENT_SYNCERS]
        if unknown:
            print(f"  Unknown agents: {', '.join(unknown)}")
            print(f"  Available: {', '.join(sorted(AGENT_SYNCERS))}")
            return {}
        chosen = {k: AGENTS.get(k, {}) for k in selected}
    else:
        chosen = AGENTS

    if not chosen:
        print("  No agents configured (AGENTS in sync_config.py).")
        return {}

    results: Dict[str, str] = {}
    for name, agent_options in chosen.items():
        syncer = AGENT_SYNCERS.get(name)
        if syncer is None:
            print(f"  ⚠️  Unknown agent '{name}' in AGENTS config, skipping.")
            continue
        # `options` MUST reach the syncer: AGENTS["goose"]["set_default"] /
        # "store_secret" are read there. Dropping them silently re-enabled the
        # secret store on every write and lost the default-model switch.
        options = dict(agent_options or {})
        output = Path(options.pop("output", None)
                      or agent_default_output(name)).expanduser()
        # Per-agent "dotfiles": False opts out of the Guix Home redirect.
        outputs = [resolve_output(output)] if options.pop("dotfiles", True) else [output]
        if WRITE_ORIGINAL_DIRS and output not in outputs:
            # Dual-write: also drop the config at its real ~/.config path, so a
            # client works immediately instead of waiting for a reconfigure.
            outputs.append(output)

        for out in outputs:
            print(f"\n  {C.BOLD}Agent: {name}{C.RESET} -> {out}")
            try:
                results[name] = syncer(config, out, options, dry_run=dry_run)
                print(f"  {C.GREEN}✅ {name}:{C.RESET} {results[name]}")
            except OSError as e:
                hint = ""
                if e.errno == 30:  # EROFS — read-only file system
                    hint = (" (path is read-only — e.g. a GNU store symlink managed"
                            " by Guix home. Set 'output' in AGENTS['" + name +
                            "'] or remove this agent from AGENTS.)")
                print(f"  ❌ {name}: {e}{hint}")
            except Exception as e:  # never let one broken agent crash the sync
                print(f"  ❌ {name}: {type(e).__name__}: {e}")

        lost = [out for out in outputs if not leg_reaches_the_host(out)]
        if lost and not dry_run:
            # Say which leg a person can actually open, and how to write the one
            # this run could not reach — not one ✅ per path that means two things.
            reached = [str(o) for o in outputs if leg_reaches_the_host(o)]
            where = (f"Only {reached[0]} reached the host" if reached
                     else "Nothing from this run reached the host")
            print(f"  ⚠️  {name}: this run is inside a container, so"
                  f" {', '.join(str(o) for o in lost)} is a container-local path"
                  f" that dies with --rm. {where} — refresh the client's own"
                  f" config with a host-side `uv run modelfisher agents`.")
    return results


# --------------------------------------------------------------------------- #
# CLI (standalone usage)
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ModelFisher agent config sync: write discovered models into client configs.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                   help="GoModel config.yaml path")
    p.add_argument("--agents", type=str,
                   help="Comma-separated agent names (default: all configured)")
    p.add_argument("--list-agents", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_agents:
        print(f"{'Agent':<12} {'Output'}")
        print(f"{'-'*12} {'-'*60}")
        for name in sorted(AGENT_SYNCERS):
            status = "configured" if name in AGENTS else "available"
            # Resolve the path the way run_agents will, per agent: an "output"
            # override and a "dotfiles": False opt-out both change where the file
            # actually lands, so printing the plain default would be a lie.
            options = dict(AGENTS.get(name) or {})
            out = Path(options.pop("output", None)
                       or agent_default_output(name)).expanduser()
            if options.pop("dotfiles", True):
                out = resolve_output(out)
            print(f"{name:<12} {out}  [{status}]")
        return

    config = load_config(args.config)
    selected = None
    if args.agents:
        selected = [s.strip() for s in args.agents.split(",") if s.strip()]

    print("=" * 70)
    print("ModelFisher Agent Config Sync")
    print(f"  Config: {args.config}")
    if args.dry_run:
        print("  Mode:   DRY RUN")
    print("=" * 70)

    results = run_agents(config, selected=selected, dry_run=args.dry_run)

    rule("AGENT SYNC SUMMARY")
    for name, summary in results.items():
        print(f"  {C.GREEN}✅ {name}:{C.RESET} {summary}")
    if not results:
        print("  No agent configs written.")
    if args.dry_run:
        print(f"\n  {C.YELLOW}[DRY RUN] Nothing written.{C.RESET}")


if __name__ == "__main__":
    main()
