#!/usr/bin/env python3
"""
Unified LLMFisher sync orchestrator.

Catches all working models in the user's API subscriptions and writes
them into a GoModel gateway config. Domain logic lives in dedicated
modules: providers.py (provider quirks + sync pipeline), benchmarks.py,
agents.py — this file holds the CLI, phase orchestration, and the
common helpers shared across those domains.

Usage:
  python sync.py                      # syncs all providers (default)
  python sync.py --providers groq,zai # syncs specific providers
  python sync.py --fresh              # ignores cache and starts over
  python sync.py --cross-only         # rebuild cross-provider VMs only
  python sync.py --benchmarks         # benchmark sync only
  python sync.py --agents             # agent config sync only
  python sync.py --list-providers     # list configured providers
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from sync_config import BENCHMARKS, AGENTS


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

DEFAULT_CONFIG = Path("config/config.yaml")
DEFAULT_CACHE = Path("probe_cache.json")


# --------------------------------------------------------------------------- #
# Console styling — zero dependencies, auto-disabled when output is not a TTY.
# --------------------------------------------------------------------------- #

_USE_COLOR = sys.stdout.isatty()

def _esc(code: str) -> str:
    return code if _USE_COLOR else ""


class C:
    """ANSI color/style wrappers; no-op when not attached to a terminal."""
    BOLD = _esc("\033[1m")
    CYAN = _esc("\033[36m")
    GREEN = _esc("\033[32m")
    YELLOW = _esc("\033[33m")
    RED = _esc("\033[31m")
    DIM = _esc("\033[2m")
    RESET = _esc("\033[0m")

    @staticmethod
    def w(code: str, text: str) -> str:
        return f"{code}{text}{C.RESET}" if _USE_COLOR else text


def rule(title: str, char: str = "=") -> None:
    """Print a styled section divider with an embedded title."""
    line = char * 70
    print(f"{C.DIM}{line}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  {title}{C.RESET}")
    print(f"{C.DIM}{line}{C.RESET}")


def banner() -> None:
    """Print the LLMFisher startup banner."""
    fish = (
        "        __    _     __  __                 \n"
        "       / /   | |   / / / /  ___  _ __ ___  \n"
        "      / /    | |  / / / /  / _ \\| '__/ _ \\ \n"
        "     / /__   | | / / / /  | (_) | | |  __/ \n"
        "    /_____|  |_|/_/ /_/    \\___/|_|  \\___| \n"
    )
    print(f"{C.CYAN}{fish}{C.RESET}")
    print(f"{C.BOLD}{C.GREEN}  LLMFisher{C.RESET} — catch every working model in your subscriptions")
    print(f"{C.DIM}  https://github.com/your/llmfisher{C.RESET}\n")


# --------------------------------------------------------------------------- #
# Common helpers (shared across providers, benchmarks and agents domains)
# --------------------------------------------------------------------------- #

def sanitize(obj: Any) -> Any:
    """Recursively sanitize YAML output to prevent anchor/alias spam."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def load_config(path: Path) -> dict:
    """Load a YAML config file. Returns empty dict if missing."""
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def save_config(config: dict, path: Path, header_lines: Optional[List[str]] = None) -> None:
    """Save a YAML config file with optional header comments.

    Key order is normalized: virtual_models always comes after providers.
    """
    config = sanitize(config)
    ordered = {}
    for key in ("providers", "virtual_models"):
        if key in config:
            ordered[key] = config[key]
    for key in config:
        if key not in ordered:
            ordered[key] = config[key]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for line in header_lines or []:
            f.write(f"# {line}\n")
        yaml.safe_dump(ordered, f, sort_keys=False, default_flow_style=False, width=1000)


def ensure_virtual_models(config: dict) -> list:
    """Ensure config has a virtual_models list, return it."""
    if "virtual_models" not in config or not isinstance(config["virtual_models"], list):
        config["virtual_models"] = []
    return config["virtual_models"]


def normalize_model_id(model_id: str) -> str:
    """Normalize a model ID for cross-provider matching.

    Strips provider prefixes, :free/-free suffixes, and non-alphanumeric chars.
    """
    s = str(model_id).strip().lower()
    s = re.sub(r"^@[a-z0-9._-]+/", "", s)
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    s = s.replace(":", "-")
    s = re.sub(r"[:_-]free$", "", s)
    s = re.sub(r"-{2,}", "-", s)
    return s.strip("-")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LLMFisher: catch all working models in your API subscriptions.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python sync.py                      # syncs all providers (default)
  python sync.py --providers groq,zai # syncs specific providers
  python sync.py --fresh              # ignores cache and starts over
  python sync.py --cross-only         # rebuild cross-provider VMs only
  python sync.py --list-providers     # list configured providers
""")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--cache-file", type=Path, default=DEFAULT_CACHE)

    group = p.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="Sync all configured providers (default)")
    group.add_argument("--providers", type=str, help="Comma-separated list of providers to sync")
    group.add_argument("--cross-only", action="store_true")
    group.add_argument("--benchmarks", action="store_true",
                       help="Run the benchmark sync only (no provider probing)")
    group.add_argument("--agents", action="store_true",
                       help="Sync agent configs only (no provider probing)")
    group.add_argument("--list-providers", action="store_true")

    p.add_argument("--api-key", type=str)
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--retry-sleep", type=float, default=5.0)
    p.add_argument("--delay", type=float, default=0.5)
    p.add_argument("--cache-ttl", type=float, default=0)
    p.add_argument("--ignore-cache", action="store_true")
    p.add_argument("--clear-cache", action="store_true")
    p.add_argument("--start-over", action="store_true",
                   help="Ignore resume state and start from the first provider")
    p.add_argument("--fresh", action="store_true",
                   help="Combine --ignore-cache and --start-over")
    p.add_argument("--reprobe", action="store_true",
                   help="Re-probe all models (including cached failures) and bypass resume state")
    p.add_argument("--probe-multimodal", action="store_true",
                   help="Build virtual model from multimodal (image) models detected in provider metadata")
    p.add_argument("--probe-multimodal-all", action="store_true",
                   help="Brute-force probe EVERY working model for multimodal support (sends a tiny image to each)")
    p.add_argument("--no-benchmarks", action="store_true",
                   help="Skip benchmark sync after provider sync")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    # Domain modules are imported here (not at module level) so they can
    # import this module's common helpers without an import cycle.
    from providers import (
        resolve_all_providers, get_hardcoded_models,
        load_cache, save_cache, plan_resume, bulk_retry_http0,
        build_cross_provider_vms, purge_provider_references,
        remove_empty_providers, sync_provider,
        build_multimodal_vm,
    )
    from benchmarks import run_benchmarks
    from agents import run_agents

    args = parse_args()
    all_providers = resolve_all_providers()

    if args.list_providers:
        print(f"{'Name':<18} {'Type':<12} {'Key Env':<28} {'Probe URL':<45} {'Write URL'}")
        print(f"{'-'*18} {'-'*12} {'-'*28} {'-'*45} {'-'*9}")
        for name, prov in sorted(all_providers.items()):
            hardcoded = get_hardcoded_models(name)
            probe_info = "(hardcoded)" if hardcoded else (prov['probe_url'] or '(none)')
            print(f"{name:<18} {prov['gomodel_type']:<12} {prov['key_env']:<28} "
                  f"{probe_info[:45]:<45} "
                  f"{'yes' if prov['write_url'] else 'no'}")
        return

    if args.clear_cache and args.cache_file.exists():
        args.cache_file.unlink()
        print(f"Cleared cache: {args.cache_file}")

    if args.fresh:
        args.ignore_cache = True
        args.start_over = True

    config = load_config(args.config)
    cache = load_cache(args.cache_file)

    if args.cross_only:
        removed = remove_empty_providers(config)
        if removed:
            print(f"Removing provider(s) with no working models: {', '.join(removed)}")
            purge_provider_references(config, removed)
        count = build_cross_provider_vms(config)
        if not args.dry_run:
            save_config(config, args.config, header_lines=[
                "GoModel config.yaml",
                f"Last auto-updated (cross-provider): {datetime.now().isoformat()}",
                f"Cross-provider virtual models: {count}",
                "Auto-managed by sync.py --cross-only",
            ])
        print(f"Cross-provider VMs: {count}")
        return

    if args.benchmarks:
        benchmark_results = run_benchmarks(config, args.config, dry_run=args.dry_run)
        if not args.dry_run:
            save_config(config, args.config, header_lines=[
                "GoModel config.yaml",
                f"Last auto-updated (benchmarks): {datetime.now().isoformat()}",
                f"Benchmark VMs: {', '.join(benchmark_results.keys())}",
                "Auto-managed by sync.py --benchmarks",
            ])
        print("BENCHMARK SUMMARY")
        for vm_name, count in benchmark_results.items():
            print(f"  📊 {vm_name}: {count} targets")
        return

    if args.agents:
        agent_results = run_agents(config, dry_run=args.dry_run)
        print("AGENT SYNC SUMMARY")
        for agent, summary in agent_results.items():
            print(f"  🤖 {agent}: {summary}")
        return

    if args.providers:
        names = [p.strip() for p in args.providers.split(",") if p.strip()]
    else:
        # Default to --all
        args.all = True
        names = sorted(all_providers.keys())

    unknown = [n for n in names if n not in all_providers]
    if unknown:
        print(f"Unknown providers: {', '.join(unknown)}")
        print(f"Available: {', '.join(sorted(all_providers.keys()))}")
        sys.exit(1)

    # --- Resume logic ---
    sync_state = cache.get("_sync_state", {})
    if args.providers or args.reprobe:
        # Explicit provider selection or --reprobe: always (re)sync all providers.
        # Bypass resume state entirely (no skip, no clobber of --all state).
        names = list(names)
        persist_state = False
        # Reset resume state so a later plain sync starts clean (no stale skip).
        cache["_sync_state"] = {"target_providers": names, "completed": []}
    else:
        names, reset_state = plan_resume(names, sync_state, args.start_over)
        if reset_state:
            cache["_sync_state"] = {"target_providers": names, "completed": []}
        persist_state = True

    banner()
    rule("LLMFisher Unified Sync")
    print(f"  {C.BOLD}Config:{C.RESET}    {args.config}")
    if args.providers:
        print(f"  {C.BOLD}Providers:{C.RESET} {', '.join(names)}")
    else:
        print(f"  {C.BOLD}Providers:{C.RESET} ALL ({len(names)})")
    if args.fresh:
        print(f"  {C.BOLD}Mode:{C.RESET}      {C.YELLOW}FRESH{C.RESET} (ignore-cache + start-over)")
    elif args.reprobe:
        print(f"  {C.BOLD}Mode:{C.RESET}      {C.YELLOW}REPROBE{C.RESET} (bypass resume, re-sync all providers)")
    elif args.start_over:
        print(f"  {C.BOLD}Mode:{C.RESET}      START-OVER")
    if args.no_benchmarks:
        print(f"  {C.BOLD}Benchmarks:{C.RESET} skipped (--no-benchmarks)")
    if args.dry_run:
        print(f"  {C.BOLD}Mode:{C.RESET}      {C.YELLOW}DRY RUN{C.RESET}")

    # --- 1. Provider sync ---
    results: List[Tuple[str, int, int, int]] = []
    all_multimodal: List[Tuple[str, str]] = []

    try:
        for name in names:
            tested, working, cached_skip, multimodal = sync_provider(name, all_providers[name], config, cache, args)
            results.append((name, tested, working, cached_skip))
            all_multimodal.extend(multimodal)
            
            # Mark as completed in state (only for --all runs, not targeted
            # runs). Only count it if it was actually attempted — a hard skip
            # (missing key, no probe URL, fetch error) returns (0,0,0) and must
            # not be treated as "done", or it would be permanently skipped.
            if persist_state and (tested > 0 or working > 0):
                cache.setdefault("_sync_state", {}).setdefault("completed", []).append(name)
            if not args.dry_run:
                save_cache(cache, args.cache_file)
                
    except KeyboardInterrupt:
        print(f"\n\n⚠️  Interrupted! State saved. Run again to resume, or use --start-over.")
        if not args.dry_run:
            save_cache(cache, args.cache_file)
        sys.exit(130)

    # --- 1b. Bulk retry of cached connection failures (HTTP 0) ---
    bulk_retry_http0(all_providers, config, cache, args)

    # --- 1c. Multimodal VM (from input_modalities metadata) ---
    multimodal_count = 0
    if all_multimodal:
        multimodal_count = build_multimodal_vm(config, all_multimodal)
        print(f"  {C.BOLD}Multimodal VM:{C.RESET} {multimodal_count} models (from metadata)")
    elif args.probe_multimodal:
        print(f"  {C.BOLD}Multimodal VM:{C.RESET} 0 models (none detected in provider metadata)")

    # --- 2. Cross-provider sync: ONCE after all providers ---
    rule("Building cross-provider virtual models")
    cross_count = build_cross_provider_vms(config)
    print(f"  {C.BOLD}Cross-provider VMs:{C.RESET} {cross_count}")

    # Drop providers that produced no working models (and their VM targets)
    removed = remove_empty_providers(config)
    if removed and not args.dry_run:
        print(f"  {C.YELLOW}Removing provider(s) with no working models: "
              f"{', '.join(removed)}{C.RESET}")
        purge_provider_references(config, removed)

    # --- 3. Benchmark sync: after cross-provider ---
    benchmark_results: Dict[str, int] = {}
    if not args.no_benchmarks and BENCHMARKS:
        rule("Running benchmark sync")
        benchmark_results = run_benchmarks(config, args.config, dry_run=args.dry_run)

    # --- Save config ---
    if not args.dry_run:
        header_lines = [
            "GoModel config.yaml",
            f"Last auto-updated (sync.py): {datetime.now().isoformat()}",
            f"Providers synced: {', '.join(names)}",
            f"Cross-provider virtual models: {cross_count}",
        ]
        if multimodal_count > 0:
            header_lines.append(f"Multimodal virtual models: {multimodal_count}")
        header_lines.append("Auto-managed by sync.py")
        save_config(config, args.config, header_lines=header_lines)

    # --- 4. Agent config sync (opencode, goose, ...) — always runs at last ---
    agent_results: Dict[str, str] = {}
    if AGENTS:
        rule("Syncing agent configs")
        agent_results = run_agents(config, dry_run=args.dry_run)

    # --- Summary ---
    rule("SYNC SUMMARY")
    for name, tested, working, cached_skip in results:
        icon = f"{C.GREEN}✅{C.RESET}" if working > 0 else f"{C.YELLOW}⚠️{C.RESET}"
        print(f"  {icon} {C.BOLD}{name:<18}{C.RESET} "
              f"tested={tested:<4} working={C.GREEN}{working:<4}{C.RESET} "
              f"cached_skip={cached_skip}")
    print(f"  {C.DIM}{'─'*60}{C.RESET}")
    print(f"  {C.BOLD}Cross-provider VMs:{C.RESET} {cross_count}")
    if multimodal_count > 0:
        print(f"  {C.BOLD}Multimodal VM:{C.RESET} {multimodal_count} models")
    for vm_name, count in benchmark_results.items():
        print(f"  {C.CYAN}📊 {vm_name}:{C.RESET} {count} targets")
    for agent, summary in agent_results.items():
        print(f"  {C.GREEN}🤖 {agent}:{C.RESET} {summary}")
    if args.dry_run:
        print(f"\n  {C.YELLOW}[DRY RUN] Config NOT written.{C.RESET}")
    else:
        print(f"\n  {C.GREEN}Config written:{C.RESET} {args.config}")


if __name__ == "__main__":
    main()
