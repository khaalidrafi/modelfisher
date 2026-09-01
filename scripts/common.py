#!/usr/bin/env python3
"""Shared utilities for all GoModel sync scripts.

Imported by ollama_sync.py, google_sync.py, cloudflare_sync.py, groq_sync.py
and cross_sync.py so config I/O, virtual-model management and YAML safety are
implemented exactly once.
"""

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

# Default location of the GoModel config file (override with --config).
DEFAULT_CONFIG = Path("config/config.yaml")

# Marker in the description of cross-provider VMs so cross_sync.py can find
# (and later clean up) the entries it owns.
CROSS_MARKER = "[cross-provider]"


# --------------------------------------------------------------------------- #
# Config I/O
# --------------------------------------------------------------------------- #

def load_config(path: Path) -> dict:
    """Load an existing GoModel config.yaml, or return {} if missing/empty."""
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def save_config(config: dict, path: Path, header_lines: Optional[List[str]] = None) -> None:
    """Write config to YAML, sanitizing first to prevent &id/*id anchors."""
    config = sanitize(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for line in header_lines or []:
            f.write(f"# {line}\n")
        yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False)


def sanitize(obj: Any) -> Any:
    """Rebuild dicts/lists so PyYAML never emits anchor/alias references."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


# --------------------------------------------------------------------------- #
# Config structure helpers
# --------------------------------------------------------------------------- #

def ensure_providers(config: dict) -> dict:
    if "providers" not in config or not isinstance(config["providers"], dict):
        config["providers"] = {}
    return config["providers"]


def ensure_virtual_models(config: dict) -> list:
    if "virtual_models" not in config or not isinstance(config["virtual_models"], list):
        config["virtual_models"] = []
    return config["virtual_models"]


# --------------------------------------------------------------------------- #
# Virtual model CRUD
# --------------------------------------------------------------------------- #

def find_vm_index(vms: list, source: str) -> Optional[int]:
    for i, vm in enumerate(vms):
        if isinstance(vm, dict) and vm.get("source") == source:
            return i
    return None


def get_or_create_vm(vms: list, source: str, description: str) -> dict:
    idx = find_vm_index(vms, source)
    if idx is not None:
        vm = vms[idx]
        if not isinstance(vm.get("targets"), list):
            vm["targets"] = []
        return vm
    vm = {"source": source, "description": description,
          "strategy": "round_robin", "targets": []}
    vms.append(vm)
    return vm


def remove_vms_by_prefix(vms: list, prefix: str) -> list:
    return [vm for vm in vms
            if not (isinstance(vm, dict) and str(vm.get("source", "")).startswith(prefix))]


def remove_vms_by_marker(vms: list, marker: str, valid_sources: set) -> list:
    return [vm for vm in vms
            if not (isinstance(vm, dict)
                    and str(vm.get("description", "")).startswith(marker)
                    and vm.get("source") not in valid_sources)]


def update_provider_targets_in_vm(vm: dict, provider_prefix: str,
                                  new_targets: List[Dict]) -> None:
    """Drop this provider's old targets from vm, then append the new ones."""
    vm["targets"] = [t for t in vm.get("targets", [])
                     if not (isinstance(t, dict)
                             and str(t.get("model", "")).startswith(provider_prefix))]
    vm["targets"].extend(new_targets)


# --------------------------------------------------------------------------- #
# Provider / alias cleanup
# --------------------------------------------------------------------------- #

def remove_providers_by_prefix(providers: dict, prefix: str,
                               keep: Optional[str] = None) -> None:
    for k in [k for k in providers if k.startswith(prefix) and k != keep]:
        del providers[k]


def remove_obsolete_aliases(config: dict, provider: str) -> None:
    aliases = config.get("aliases")
    if isinstance(aliases, dict):
        config["aliases"] = {k: v for k, v in aliases.items()
                             if k != provider and not str(k).startswith(provider + "/")}
        if not config["aliases"]:
            del config["aliases"]


# --------------------------------------------------------------------------- #
# Model ID normalization (used by cross_sync.py)
# --------------------------------------------------------------------------- #

def normalize_model_id(model_id: str) -> str:
    s = str(model_id).strip().lower()
    s = re.sub(r"^@[a-z0-9._-]+/", "", s)      # @cf/org/... -> org/...
    if "/" in s:
        s = s.rsplit("/", 1)[-1]               # keep final segment
    s = s.replace(":", "-")                     # ollama tag -> dash
    s = re.sub(r"[:_-]?free$", "", s)          # strip :free / -free
    s = re.sub(r"-{2,}", "-", s)
    return s.strip("-")


# --------------------------------------------------------------------------- #
# Argparse
# --------------------------------------------------------------------------- #

def make_parser(description: str, default_config: Path = DEFAULT_CONFIG):
    import argparse
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=default_config,
                        help=f"Path to GoModel config.yaml (default: {default_config})")
    return parser
