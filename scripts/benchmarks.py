#!/usr/bin/env python3
"""
Benchmark sync for LLMFisher.

Fetches model rankings from benchmark sources, matches them against models
in GoModel config.yaml, and creates ranked virtual models.

Reads BENCHMARKS config from sync_config.py.
Implementation details (API field mappings) live here, not in the config.

Usage:
  python benchmarks.py                     # run all benchmark sources
  python benchmarks.py --sources aa        # run specific source
  python benchmarks.py --list-sources      # show available sources
  python benchmarks.py --dry-run           # preview without writing
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import re

import requests

from sync_config import BENCHMARKS, VM_BENCHMARK_RANKING, VM_RANKING_DEFAULT
from providers import is_vm_excluded, CLIENT_TIER_SEGMENTS
from sync import load_config, save_config, ensure_virtual_models, normalize_model_id, rule, C


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

DEFAULT_CONFIG = Path("config/config.yaml")

# --------------------------------------------------------------------------- #
# Benchmark-specific implementation details.
# Maps: benchmark_name → { ranking_name → API field path }
# Users never see this. They just list ranking names in sync_config.py.
# --------------------------------------------------------------------------- #

BENCHMARK_FIELDS: Dict[str, Dict[str, str]] = {
    "aa": {
        "intelligence": "artificial_analysis_intelligence_index",
        "coding": "artificial_analysis_coding_index",
    },
}


def benchmark_match_key(model_id: str) -> str:
    """Canonical key for matching model IDs against benchmark entries.

    Same as normalize_model_id, but additionally treats '.', '_', and
    whitespace as '-' separators and drops client-tier segments
    (e.g. opencode's muse-spark-1.3-contributor-free is benchmarked
    as "Muse Spark 1.3").
    """
    s = normalize_model_id(model_id)
    s = re.sub(r"[._\s]+", "-", s).strip("-")
    parts = [p for p in s.split("-") if p and p not in CLIENT_TIER_SEGMENTS]
    return "-".join(parts)


# --------------------------------------------------------------------------- #
# Target map
# --------------------------------------------------------------------------- #

def build_target_map(config: dict) -> Dict[str, str]:
    target_map = {}

    if "providers" in config:
        # No-probe providers (e.g. opencode) are excluded entirely: their
        # models only work inside their own client and must not appear in
        # benchmark VMs. The `opencode` VM itself still gets ranked via
        # cross-normalized matching in apply_vm_rankings.
        for prov_name, prov_data in config["providers"].items():
            if not isinstance(prov_data, dict) or "models" not in prov_data:
                continue
            if is_vm_excluded(prov_name):
                continue
            for m in prov_data["models"]:
                mid = m.get("id") if isinstance(m, dict) else m
                if not mid:
                    continue
                target_map[benchmark_match_key(str(mid))] = f"{prov_name}/{mid}"

    if "virtual_models" in config:
        for vm in config["virtual_models"]:
            if isinstance(vm, dict) and "[cross-provider]" in vm.get("description", ""):
                source = vm.get("source", "")
                target_map[benchmark_match_key(source)] = source

    return target_map


# --------------------------------------------------------------------------- #
# Benchmark fetching
# --------------------------------------------------------------------------- #

def _get_api_key(source_name: str, source_cfg: Dict[str, Any]) -> str:
    """Resolve API key. Default env var: {NAME_UPPER}_API_KEY."""
    key_env = source_cfg.get("api_key_env") or f"{source_name.upper()}_API_KEY"
    return os.getenv(key_env, "")


def fetch_benchmark_data(source_name: str, source_cfg: Dict[str, Any]) -> List[Dict]:
    url = source_cfg["url"]
    api_key = _get_api_key(source_name, source_cfg)
    paginated = source_cfg.get("paginated", False)

    if not api_key:
        key_env = source_cfg.get("api_key_env") or f"{source_name.upper()}_API_KEY"
        print(f"  ⚠️  {source_name}: {key_env} not set, skipping.")
        return []

    headers = {"accept": "application/json", "x-api-key": api_key}
    all_items = []

    if paginated:
        page = 1
        while True:
            print(f"  Fetching page {page}...")
            try:
                r = requests.get(url, headers=headers, params={"page": page}, timeout=30)
            except requests.RequestException as e:
                print(f"  ❌ Request failed: {e}")
                return []

            if r.status_code != 200:
                print(f"  ❌ HTTP {r.status_code}: {r.text[:200]}")
                return []

            data = r.json()
            page_items = data.get("data", [])
            all_items.extend(page_items)

            pagination = data.get("pagination", {})
            has_more = pagination.get("has_more", False)
            total_pages = pagination.get("total_pages", 1)
            print(f"    Got {len(page_items)} items (page {page}/{total_pages})")

            if not has_more or page >= total_pages:
                break
            page += 1
    else:
        print(f"  Fetching...")
        try:
            r = requests.get(url, headers=headers, timeout=30)
        except requests.RequestException as e:
            print(f"  ❌ Request failed: {e}")
            return []

        if r.status_code != 200:
            print(f"  ❌ HTTP {r.status_code}: {r.text[:200]}")
            return []

        data = r.json()
        if isinstance(data, dict) and "data" in data:
            all_items = data["data"]
        elif isinstance(data, list):
            all_items = data
        else:
            print(f"  ❌ Unexpected response shape: {type(data).__name__}")
            return []

    print(f"  Total items: {len(all_items)}")
    return all_items


# --------------------------------------------------------------------------- #
# Matching and ranking
# --------------------------------------------------------------------------- #

def match_and_rank(items: List[Dict], source_name: str,
                   ranking_names: List[str],
                   target_map: Dict[str, str]) -> Dict[str, List[str]]:
    """
    Match benchmark items against config models and rank by each ranking.

    VM names follow the pattern: {source}-{ranking}
    e.g. "aa-intelligence", "aa-coding"
    """
    fields = BENCHMARK_FIELDS.get(source_name, {})
    config_models = set(target_map.keys())

    # Match items (benchmark names/slugs vs config models, via match keys)
    matches = []
    for item in items:
        key_name = benchmark_match_key(item.get("name", ""))
        key_slug = benchmark_match_key(item.get("slug", ""))

        if key_name in config_models or key_slug in config_models:
            matches.append({
                "key_slug": key_slug,
                "key_name": key_name,
                "item": item,
            })

    print(f"  Matched {len(matches)} models against config")

    # Rank by each ranking
    ranked: Dict[str, List[str]] = {}

    for ranking_name in ranking_names:
        field_name = fields.get(ranking_name)
        if not field_name:
            print(f"  ⚠️  No field mapping for '{source_name}/{ranking_name}', skipping.")
            continue

        vm_name = f"{source_name}-{ranking_name}"
        scored = []

        for m in matches:
            evaluations = m["item"].get("evaluations", {})
            score = evaluations.get(field_name)
            if score is not None:
                scored.append((score, m))

        scored.sort(key=lambda x: x[0], reverse=True)

        seen = set()
        targets = []
        for score, m in scored:
            target = target_map.get(m["key_slug"]) or target_map.get(m["key_name"])
            if target and target not in seen:
                targets.append(target)
                seen.add(target)

        ranked[vm_name] = targets

    return ranked


# --------------------------------------------------------------------------- #
# Config update
# --------------------------------------------------------------------------- #

def update_benchmark_vms(config: dict, source_name: str,
                         ranked: Dict[str, List[str]],
                         failover_rankings: Optional[set] = None) -> None:
    vms = ensure_virtual_models(config)

    for vm_name, targets in ranked.items():
        if not targets:
            continue

        # Remove existing VM with this name
        config["virtual_models"] = [
            vm for vm in config["virtual_models"]
            if not (isinstance(vm, dict) and vm.get("source") == vm_name)
        ]
        vms = config["virtual_models"]

        ranking_label = vm_name.replace(f"{source_name}-", "")
        description = (f"Ranked by {source_name.upper()} {ranking_label} "
                       f"({len(targets)} models)")

        strategy = "failover" if (failover_rankings is None
                                  or ranking_label in failover_rankings) else "round_robin"

        vms.append({
            "source": vm_name,
            "description": description,
            "strategy": strategy,
            "targets": [{"model": t} for t in targets],
        })


# --------------------------------------------------------------------------- #
# Benchmark ranking for existing list-based VMs (e.g. "free")
# --------------------------------------------------------------------------- #

def parse_ranking_spec(spec: str) -> Optional[tuple]:
    """Parse "<benchmark>-<ranking>" (e.g. "aa-coding") into ("aa", "coding").

    Matches against known BENCHMARKS keys so benchmark names containing
    hyphens and ranking names containing hyphens both work.
    Returns None if the spec doesn't reference a configured benchmark.
    """
    if not isinstance(spec, str):
        return None
    for benchmark in BENCHMARKS:
        if spec.startswith(f"{benchmark}-"):
            return benchmark, spec[len(benchmark) + 1:]
    return None


def _resolve_vm_spec(vm: dict) -> Optional[str]:
    """Resolve the ranking spec for a VM.

    Precedence: explicit override in VM_BENCHMARK_RANKING (string = use it,
    None = opt out), else VM_RANKING_DEFAULT for list-based VMs.
    Benchmark VMs (source matches "<benchmark>-<ranking>") are never re-ranked.
    Returns None if the VM should not be ranked.
    """
    if not isinstance(vm, dict):
        return None
    source = vm.get("source", "")
    if not source or not isinstance(vm.get("targets"), list):
        return None
    if _is_benchmark_vm(source):
        return None

    override = VM_BENCHMARK_RANKING.get(source) if VM_BENCHMARK_RANKING else None
    if source in (VM_BENCHMARK_RANKING or {}):
        return override if isinstance(override, str) else None
    if not VM_RANKING_DEFAULT:
        return None
    default_parsed = parse_ranking_spec(VM_RANKING_DEFAULT)
    if default_parsed is None:
        return None
    benchmark_name, _ = default_parsed
    # Default applies only when the benchmark's API key is available
    api_key_env = (BENCHMARKS.get(benchmark_name, {}).get("api_key_env")
                   or f"{benchmark_name.upper()}_API_KEY")
    if not os.getenv(api_key_env):
        return None
    return VM_RANKING_DEFAULT


def _is_benchmark_vm(source: str) -> bool:
    """True if source is itself a benchmark VM (e.g. "aa-coding")."""
    return parse_ranking_spec(source) is not None


def apply_vm_rankings(config: dict, ranked: Dict[str, List[str]],
                      dry_run: bool = False) -> Dict[str, int]:
    """Reorder targets of list-based VMs by benchmark ranking.

    By default ALL list-based VMs are ranked with VM_RANKING_DEFAULT when the
    benchmark's API key is set; per-VM overrides come from VM_BENCHMARK_RANKING.

    For each ranked VM, targets present in the benchmark ranking are ordered
    best-first and moved to the front; remaining targets keep their original
    relative order at the end. The VM strategy is switched to "failover".

    Returns: {vm_source: total_target_count} for VMs that were re-ranked.
    """
    if not ranked:
        return {}

    vms = ensure_virtual_models(config)
    applied: Dict[str, int] = {}

    for vm in vms:
        if not isinstance(vm, dict):
            continue
        source = vm.get("source", "")
        spec = _resolve_vm_spec(vm)
        if not spec:
            continue

        parsed = parse_ranking_spec(spec)
        if parsed is None:
            print(f"  ⚠️  {source}: unknown ranking spec '{spec}' "
                  f"(expected '<benchmark>-<ranking>'), skipping.")
            continue
        benchmark_name, ranking_name = parsed

        rank_order = ranked.get(f"{benchmark_name}-{ranking_name}")
        if rank_order is None:
            print(f"  ⚠️  {source}: ranking '{benchmark_name}-{ranking_name}' "
                  f"was not computed this run, skipping.")
            continue

        targets_list = [t.get("model") for t in vm.get("targets", [])
                        if isinstance(t, dict) and t.get("model")]
        if not targets_list:
            print(f"  ⚠️  {source}: VM has no targets, skipping ranking.")
            continue

        # Match targets to the ranking by benchmark match key, so e.g.
        # openrouter/minimax/minimax-m3:free matches ranked "minimax-m3".
        by_key: Dict[str, str] = {}
        for t in targets_list:
            by_key.setdefault(benchmark_match_key(t), t)
        rank_ranked = []
        seen = set()
        for t in rank_order:
            actual = by_key.get(benchmark_match_key(t))
            if actual and actual not in seen:
                rank_ranked.append(actual)
                seen.add(actual)
        rank_unranked = [t for t in targets_list if t not in seen]
        ordered = rank_ranked + rank_unranked

        if dry_run:
            print(f"  [DRY RUN] {source}: would re-rank by "
                  f"{benchmark_name}-{ranking_name} "
                  f"({len(ordered)} targets, strategy → failover)")
            continue

        vm["targets"] = [{"model": t} for t in ordered]
        vm["strategy"] = "failover"
        applied[source] = len(ordered)
        print(f"  ✅ {source}: re-ranked by {benchmark_name}-{ranking_name} "
              f"({len(ordered)} targets, strategy → failover)")

    return applied


# --------------------------------------------------------------------------- #
# Public API (callable from sync.py)
# --------------------------------------------------------------------------- #

def run_benchmarks(config: dict, config_path: Path,
                   sources: Optional[List[str]] = None,
                   dry_run: bool = False) -> Dict[str, int]:
    """
    Run all (or selected) benchmark sources and update config.
    Returns: {vm_name: target_count}
    """
    if not BENCHMARKS:
        print("  No benchmark sources configured.")
        return {}

    if sources:
        selected = {k: v for k, v in BENCHMARKS.items() if k in sources}
        unknown = [s for s in sources if s not in BENCHMARKS]
        if unknown:
            print(f"  Unknown benchmark sources: {', '.join(unknown)}")
            print(f"  Available: {', '.join(BENCHMARKS.keys())}")
            return {}
    else:
        selected = BENCHMARKS

    target_map = build_target_map(config)
    print(f"  Config has {len(target_map)} matchable models")

    results: Dict[str, int] = {}

    for source_name, source_cfg in selected.items():
        rule(f"Benchmark: {source_name.upper()}")

        items = fetch_benchmark_data(source_name, source_cfg)
        if not items:
            continue

        ranking_names = source_cfg.get("rankings", [])
        if not ranking_names:
            print(f"  ⚠️  No rankings defined for {source_name}, skipping.")
            continue

        failover_cfg = source_cfg.get("failover")
        failover_rankings = set(failover_cfg) if failover_cfg is not None else None

        ranked = match_and_rank(items, source_name, ranking_names, target_map)

        # Reorder list-based VMs (e.g. "free") by benchmark ranking
        vm_ranked = apply_vm_rankings(config, ranked, dry_run=dry_run)
        results.update(vm_ranked)

        if dry_run:
            for vm_name, targets in ranked.items():
                print(f"  [DRY RUN] {vm_name}: {len(targets)} targets")
                results[vm_name] = len(targets)
        else:
            update_benchmark_vms(config, source_name, ranked, failover_rankings)
            for vm_name, targets in ranked.items():
                results[vm_name] = len(targets)
                print(f"  ✅ {vm_name}: {len(targets)} targets")

    return results


# --------------------------------------------------------------------------- #
# CLI (standalone usage)
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="LLMFisher benchmark sync: rank models by external benchmarks.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--sources", type=str, help="Comma-separated benchmark source names")
    p.add_argument("--list-sources", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_sources:
        print(f"{'Source':<10} {'Key Env':<20} {'Rankings'}")
        print(f"{'-'*10} {'-'*20} {'-'*40}")
        for name, cfg in BENCHMARKS.items():
            key_env = cfg.get("api_key_env") or f"{name.upper()}_API_KEY"
            rankings = ", ".join(cfg.get("rankings", []))
            print(f"{name:<10} {key_env:<20} {rankings}")
        return

    config = load_config(args.config)

    sources = None
    if args.sources:
        sources = [s.strip() for s in args.sources.split(",") if s.strip()]

    print("=" * 70)
    print("LLMFisher Benchmark Sync")
    print(f"  Config: {args.config}")
    if args.dry_run:
        print("  Mode:   DRY RUN")
    print("=" * 70)

    results = run_benchmarks(config, args.config, sources=sources, dry_run=args.dry_run)

    if not args.dry_run and results:
        save_config(config, args.config, header_lines=[
            "GoModel config.yaml",
            f"Last benchmark sync: {datetime.now().isoformat()}",
            f"Benchmark VMs: {', '.join(results.keys())}",
            "Auto-managed by benchmarks.py",
        ])

    print(f"\n{'='*70}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*70}")
    for vm_name, count in results.items():
        print(f"  ✅ {vm_name}: {count} targets")
    if not results:
        print("  No benchmark VMs created.")
    if args.dry_run:
        print("\n  [DRY RUN] Config NOT written.")


if __name__ == "__main__":
    main()
