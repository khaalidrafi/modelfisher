#!/usr/bin/env python3
"""
Agent config sync for LLMFisher.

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
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from providers import is_vm_excluded
from sync_config import AGENTS, DOTFILES_DIR
from sync import load_config, rule, C

# --------------------------------------------------------------------------- #
# Constants (implementation details — users configure via sync_config.AGENTS)
# --------------------------------------------------------------------------- #

DEFAULT_CONFIG = Path("config/config.yaml")

OPENCODE_OUTPUT = Path("~/.config/opencode/opencode.jsonc").expanduser()

GOOSE_OUTPUT = Path("~/.config/goose/custom_providers/gomodel.json").expanduser()
GOOSE_CONFIG = Path("~/.config/goose/config.yaml").expanduser()
GOOSE_SECRETS = Path("~/.config/goose/secrets.yaml").expanduser()
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

GOOSE_PROVIDER_NAME = "gomodel"
GOOSE_DISPLAY_NAME = "GoModel"
GOOSE_BASE_URL = "http://localhost:8080/v1/chat/completions"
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
            # Drop a trailing comma right before } or ]
            if c in "}]" and last_meaningful == ",":
                out.pop()
            last_meaningful = c
            out.append(c)
        i += 1
    return "".join(out)


def load_json(path: Path):
    """Load JSON/JSONC config.

    Returns:
        dict  — parsed contents (may be {} for a valid empty config)
        None  — existing file failed to parse (caller should back up before overwrite)
        {}    — file does not exist
    """
    if not path.exists():
        return {}
    try:
        return json.loads(_strip_jsonc(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, OSError):
        return None


def _backup_if_unparsed(output_path: Path, parsed) -> None:
    """If an existing config file failed to parse, back it up before overwriting."""
    if not output_path.exists() or parsed is not None:
        return
    try:
        raw = output_path.read_text(encoding="utf-8").strip()
    except OSError:
        return
    if not raw:
        return  # empty file, nothing to preserve
    backup = output_path.with_suffix(
        output_path.suffix + f".bak.{datetime_stamp()}"
    )
    try:
        backup.write_text(raw, encoding="utf-8")
        print(f"  ⚠️  Existing config failed to parse; backed up to {backup.name}")
    except OSError as e:
        print(f"  ⚠️  Could not back up unparseable config: {e}")


def datetime_stamp() -> str:
    from datetime import datetime
    return datetime.now().strftime("%Y%m%d%H%M%S")


def build_gomodel_provider(config: dict) -> Dict[str, Any]:
    """Collect all models from all providers into a single GoModel provider."""
    go_providers = config.get("providers", {})
    oc_models = {}

    # Real models from providers
    for prov_name, prov in go_providers.items():
        if not isinstance(prov, dict):
            continue
        for m in prov.get("models", []):
            mid = m.get("id") if isinstance(m, dict) else m
            if not mid:
                continue
            # openrouter/free is a special router — already has provider prefix
            full_id = f"{prov_name}/{mid}" if not mid.startswith(f"{prov_name}/") else mid
            oc_models[full_id] = {
                "id": full_id,
                "name": full_id,
            }

    # Virtual models (free, cross-provider, benchmark VMs)
    for vm in config.get("virtual_models", []):
        if not isinstance(vm, dict):
            continue
        source = vm.get("source", "")
        if not source:
            continue
        oc_models[source] = {
            "id": source,
            "name": source,
        }

    return {
        "id": "gomodel",
        "name": "GoModel",
        "api": "openai",
        "_generated_by": "llmfisher",
        "env": ["GOMODEL_MASTER_KEY"],
        "options": {
            "apiKey": "{env:GOMODEL_MASTER_KEY}",
            "baseURL": "http://localhost:8080/v1",
        },
        "models": oc_models,
    }


def save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def sync_opencode(config: dict, output_path: Path,
                  options: Optional[Dict[str, Any]] = None,
                  dry_run: bool = False) -> str:
    """Write the single gomodel provider into the OpenCode config."""
    del options  # no opencode-specific options yet
    # Safety net: if the file exists but was unparseable, back it up before
    # overwriting so no user settings are silently lost.
    oc_config = load_json(output_path)
    _backup_if_unparsed(output_path, oc_config)
    if oc_config is None:
        oc_config = {}

    # Ensure $schema
    if "$schema" not in oc_config:
        oc_config["$schema"] = "https://opencode.ai/config.json"

    # Set/merge the single gomodel provider
    if "provider" not in oc_config:
        oc_config["provider"] = {}
    oc_config["provider"]["gomodel"] = build_gomodel_provider(config)

    # Remove stale per-provider entries left by earlier runs of THIS script.
    # We own an entry if it carries our marker (new runs) or matches the legacy
    # gomodel signature (localhost baseURL, pre-marker runs). Never touch a
    # user's own provider, which has neither.
    for stale in list(oc_config.get("provider", {}).keys()):
        if stale == "gomodel":
            continue
        entry = oc_config["provider"][stale]
        if not isinstance(entry, dict):
            continue
        is_ours = entry.get("_generated_by") == "llmfisher"
        opts = entry.get("options") or {}
        is_legacy = (entry.get("api") == "openai"
                     and isinstance(opts, dict)
                     and opts.get("baseURL") == "http://localhost:8080/v1")
        if is_ours or is_legacy:
            del oc_config["provider"][stale]

    total_models = len(oc_config["provider"]["gomodel"].get("models", {}))

    if dry_run:
        return f"[DRY RUN] would write {output_path} ({total_models} models)"

    save_json(oc_config, output_path)
    return f"{output_path} ({total_models} models)"


# --------------------------------------------------------------------------- #
# Goose agent
# --------------------------------------------------------------------------- #

def collect_model_ids(config: dict) -> List[str]:
    """All callable model ids: real provider models + virtual models.

    Client-only providers (no-probe, e.g. opencode) and their VMs are
    excluded — those models only work inside their own client.
    """
    models: List[str] = []
    seen = set()

    for prov_name, prov in config.get("providers", {}).items():
        if not isinstance(prov, dict) or is_vm_excluded(prov_name):
            continue
        for m in prov.get("models", []):
            mid = m.get("id") if isinstance(m, dict) else m
            if not mid:
                continue
            full = str(mid) if str(mid).startswith(f"{prov_name}/") else f"{prov_name}/{mid}"
            if full not in seen:
                seen.add(full)
                models.append(full)

    for vm in config.get("virtual_models", []):
        if not isinstance(vm, dict):
            continue
        source = vm.get("source", "")
        if not source or source in seen or is_vm_excluded(source):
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
    return {
        "name": GOOSE_PROVIDER_NAME,
        "engine": "openai",
        "display_name": GOOSE_DISPLAY_NAME,
        "description": "GoModel gateway: discovered free models + ranked virtual models",
        "api_key_env": GOMODEL_KEY_ENV,
        "base_url": GOOSE_BASE_URL,
        "models": [{"name": m, "context_limit": GOOSE_DEFAULT_CONTEXT_LIMIT}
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
        with open(goose_config_path) as f:
            config = yaml.safe_load(f) or {}
    config["GOOSE_PROVIDER"] = GOOSE_PROVIDER_NAME
    config["GOOSE_MODEL"] = model

    if not dry_run:
        goose_config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(goose_config_path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False, width=1000)
    print(f"  GOOSE_PROVIDER={GOOSE_PROVIDER_NAME} GOOSE_MODEL={model} "
          f"-> {goose_config_path}" + (" [DRY RUN]" if dry_run else ""))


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
    goose_config_path = goose_config_path or GOOSE_CONFIG
    secrets_path = secrets_path or GOOSE_SECRETS
    env_file = env_file or ENV_FILE

    models = collect_model_ids(config)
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

    if options.get("set_default"):
        model = options.get("default_model") or pick_default_model(models)
        set_default_model(goose_config_path, model, dry_run=dry_run)

    return f"{output_path} ({len(models)} models)" + (" [DRY RUN]" if dry_run else "")


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #

AGENT_SYNCERS: Dict[str, Callable[..., str]] = {
    "opencode": sync_opencode,
    "goose": sync_goose,
}

AGENT_DEFAULT_OUTPUTS: Dict[str, Path] = {
    "opencode": OPENCODE_OUTPUT,
    "goose": GOOSE_OUTPUT,
}


def resolve_output(path: Path) -> Path:
    """Map an agent config output into the Guix Home dotfiles directory.

    DOTFILES_DIR set (e.g. "$DOTFILES") → DOTFILES_DIR/.config/<rel> —
    the home-dotfiles service symlinks it back into ~/.config.  The relative
    path under .config is preserved (e.g. opencode/opencode.jsonc,
    goose/custom_providers/gomodel.json).  Unset/empty (or unresolvable env
    var) returns the path unchanged.
    """
    raw = os.path.expandvars(str(DOTFILES_DIR)).strip() if DOTFILES_DIR else ""
    if not raw or "$" in raw:
        return path
    # Find the last .config/ segment and keep everything after it.
    parts = list(path.expanduser().absolute().parts)
    try:
        cfg_idx = len(parts) - 1 - parts[::-1].index(".config")
        rel = Path(*parts[cfg_idx + 1:]) if cfg_idx + 1 < len(parts) else Path(path.name)
    except (ValueError, IndexError):
        rel = Path(path.name)
    return Path(raw).expanduser() / ".config" / rel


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
    for name, options in chosen.items():
        syncer = AGENT_SYNCERS.get(name)
        if syncer is None:
            print(f"  ⚠️  Unknown agent '{name}' in AGENTS config, skipping.")
            continue
        options = dict(options or {})
        output = options.pop("output", None) or AGENT_DEFAULT_OUTPUTS.get(name)
        output = Path(output).expanduser()
        if options.pop("dotfiles", True):
            # Guix-managed by default when DOTFILES_DIR is set; an agent can
            # opt out with "dotfiles": False to write directly to ~/.config.
            output = resolve_output(output)
        print(f"\n  {C.BOLD}Agent: {name}{C.RESET} -> {output}")
        try:
            results[name] = syncer(config, output, options, dry_run=dry_run)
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
    return results


# --------------------------------------------------------------------------- #
# CLI (standalone usage)
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LLMFisher agent config sync: write discovered models into client configs.")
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
            cfg = AGENTS.get(name, {})
            status = "configured" if name in AGENTS else "available"
            print(f"{name:<12} {AGENT_DEFAULT_OUTPUTS[name]}  [{status}]")
        return

    config = load_config(args.config)
    selected = None
    if args.agents:
        selected = [s.strip() for s in args.agents.split(",") if s.strip()]

    print("=" * 70)
    print("LLMFisher Agent Config Sync")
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
