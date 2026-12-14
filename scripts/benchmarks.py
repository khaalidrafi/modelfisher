#!/usr/bin/env python3
"""
Benchmark sync for ModelFisher.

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
from typing import Any, Callable, Dict, List, Optional

import re

import requests

from sync_config import BENCHMARKS, VM_BENCHMARK_RANKING, VM_RANKING_DEFAULT, VM_STRATEGY_DEFAULT, VM_FALLBACK_APPEND
from providers import (is_image_model, is_vm_excluded, build_image_vms, load_cache,
                       harness_targets,
                       CLIENT_TIER_SEGMENTS, IMAGE_SUFFIX)
from sync import (load_config, save_config, ensure_virtual_models, normalize_model_id,
                  rule, C, reload_after_write, DEFAULT_CACHE)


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
    # arena's rows carry the score in `rating` (the bootstrap Elo of that
    # arena). `webdev` is the dataset config it reads, and one config is one
    # ranking — the `overall` category of its latest snapshot.
    "arena": {
        "webdev": "rating",
    },
}


def benchmark_match_key(model_id: str) -> str:
    """Canonical key for matching model IDs against benchmark entries.

    Same as normalize_model_id, but additionally treats '.', '_', and
    whitespace as '-' separators and drops client-tier segments
    (e.g. opencode's muse-spark-1.3-contributor-free is benchmarked
    as "Muse Spark 1.3"). Also strips parenthetical qualifiers and
    trailing date/version tags for robust benchmark matching.
    """
    s = normalize_model_id(model_id)
    # Strip parenthetical annotations like (Reasoning, Max Effort) or (xhigh)
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"[._\s]+", "-", s).strip("-")
    parts = [p for p in s.split("-") if p and p not in CLIENT_TIER_SEGMENTS]
    return "-".join(parts)


# --------------------------------------------------------------------------- #
# Target map
# --------------------------------------------------------------------------- #

def build_target_map(config: dict) -> Dict[str, str]:
    """What a benchmark may point at: the chat models and chat pools in config.

    A generator is never a matchable target, in either of its two shapes — the
    declared model itself, or the `-image` pool built around it. Both would reach
    a benchmark VM, which is a chat pool ranked by a chat benchmark, and the
    images endpoint has no failover to rank in the first place.
    """
    target_map = {}

    # A harness-only id answers a plain chat call with a refusal, so it may not
    # be what a ranked chat pool fails over to — even though it stays declared.
    harness = harness_targets(config)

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
                # `declared_image_models` reads the same entries, so asking the
                # same predicate is what keeps a generator out of both halves.
                if isinstance(m, dict) and is_image_model(m):
                    continue
                mid = m.get("id") if isinstance(m, dict) else m
                if not mid:
                    continue
                if f"{prov_name}/{mid}" in harness:
                    continue
                target_map[benchmark_match_key(str(mid))] = f"{prov_name}/{mid}"

    if "virtual_models" in config:
        for vm in config["virtual_models"]:
            if isinstance(vm, dict) and "[cross-provider]" in vm.get("description", ""):
                source = vm.get("source", "")
                if source.endswith(IMAGE_SUFFIX):
                    continue
                target_map[benchmark_match_key(source)] = source

    return target_map


# --------------------------------------------------------------------------- #
# Benchmark fetching
# --------------------------------------------------------------------------- #

def source_needs_key(source_cfg: Dict[str, Any]) -> bool:
    """`kind: "public"` is a keyless HTTP endpoint that answers JSON; anything
    else is a private API and needs one. Decides both the fetch and whether the
    source can ever appear in VM_RANKING_DEFAULT (see _benchmark_key_available)."""
    return source_cfg.get("kind", "api") != "public"


# HuggingFace's datasets-server will not return more than this many rows per
# request (measured: length=200 answers 422 "Parameter 'length' must not be
# greater than 100") and says no total, so a public source is walked offset by
# offset until a page comes back short.
PUBLIC_PAGE_SIZE = 100

# Which row of arena's dataset is a row of the leaderboard. See parse_arena_rows.
ARENA_CATEGORY = "overall"


def parse_arena_rows(payload: Dict[str, Any]) -> List[Dict]:
    """arena's own leaderboard rows, in the item shape match_and_rank reads.

    The source is lmarena-ai/leaderboard-dataset (CC-BY-4.0) on HuggingFace's
    datasets-server: arena publishes its own numbers there, which is where this
    ranking is read. arena.ai itself has no public API (measured: every /api/…
    path answers 403 "Route not allowed") and its terms forbid fetching the page
    programmatically — the licensed dataset and the scraped table were the same
    137 rows, so nothing is lost by asking permission first.

    Each row becomes {"name": model_name, "slug": model_name, "evaluations":
    {"rating": …}}. `model_name` is the display name the leaderboard shows and
    the only name the dataset gives, so it is both halves of the match.

    Only `category: "overall"` counts. Measured on the `webdev` config's `latest`
    split: 300 rows — 137 `overall`, 113 `webdev`, 50 `image_to_webdev` — and the
    other categories re-rank the same models against a narrower task, so reading
    them as one table would rank a model twice at two different scores.
    """
    items: List[Dict] = []
    for entry in payload.get("rows") or []:
        row = entry.get("row") if isinstance(entry, dict) else None
        if not isinstance(row, dict) or row.get("category") != ARENA_CATEGORY:
            continue
        name, rating = row.get("model_name"), row.get("rating")
        if name and rating is not None:
            items.append({"name": str(name), "slug": str(name),
                          "evaluations": {"rating": rating}})
    return items


# Which function turns a `kind: "public"` source's JSON into items. Keyed by
# source name, so sync_config.py stays the minimal registry it is for every
# other domain.
PUBLIC_PARSERS: Dict[str, Callable[[Any], List[Dict]]] = {
    "arena": parse_arena_rows,
}


def _fetch_public_items(source_name: str, source_cfg: Dict[str, Any]) -> List[Dict]:
    parser = PUBLIC_PARSERS.get(source_name)
    if parser is None:
        known = ", ".join(sorted(PUBLIC_PARSERS)) or "none yet"
        print(f"  ⚠️  {source_name}: kind 'public' has no parser in benchmarks.py "
              f"(known: {known}), skipping.")
        return []

    url = source_cfg["url"]
    params = dict(source_cfg.get("params") or {})
    size = int(source_cfg.get("page_size") or PUBLIC_PAGE_SIZE)
    items: List[Dict] = []
    offset = 0
    while True:
        print(f"  Fetching rows from offset {offset}...")
        try:
            r = requests.get(url, timeout=30,
                             params={**params, "offset": offset, "length": size})
        except requests.RequestException as e:
            print(f"  ❌ Request failed: {e}")
            break
        if r.status_code != 200:
            print(f"  ❌ HTTP {r.status_code}: {r.text[:200]}")
            break
        try:
            payload = r.json()
        except ValueError:
            print(f"  ❌ {url} answered 200 with a body that is not JSON: "
                  f"{r.text[:120]}")
            break
        if not isinstance(payload, dict):
            print(f"  ❌ {url} answered a {type(payload).__name__}, not an object.")
            break

        # The page length is judged on RAW rows, never on the filtered ones: a
        # whole page the parser rejects is still a full page, and stopping there
        # would silently drop every leaderboard row after it.
        raw = payload.get("rows") or []
        items.extend(parser(payload))
        if len(raw) < size:
            break                     # a short page is the last page
        offset += size

    if items:
        print(f"  Total items: {len(items)}")
        return items
    # Say it once, and say what it costs: the source is skipped, no VM is written.
    print(f"  ❌ no rows parsed from {url}: that dataset/config/split holds no "
          f"leaderboard rows. Source skipped.")
    return []


def _get_api_key(source_name: str, source_cfg: Dict[str, Any]) -> str:
    """Resolve API key. Default env var: {NAME_UPPER}_API_KEY."""
    key_env = source_cfg.get("api_key_env") or f"{source_name.upper()}_API_KEY"
    return os.getenv(key_env, "")


def list_sources_line(name: str, source_cfg: Dict[str, Any]) -> str:
    """One --list-sources row. A public source prints no key env, because naming
    one would send the reader off to set a variable the fetch never asks for."""
    key_env = ("none (public)" if not source_needs_key(source_cfg)
               else source_cfg.get("api_key_env") or f"{name.upper()}_API_KEY")
    return f"{name:<10} {key_env:<20} {', '.join(source_cfg.get('rankings', []))}"


def fetch_benchmark_data(source_name: str, source_cfg: Dict[str, Any]) -> List[Dict]:
    url = source_cfg["url"]
    if not source_needs_key(source_cfg):
        return _fetch_public_items(source_name, source_cfg)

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
# Multimodal-only variants of ranking VMs (e.g. "aa-coding-multimodal")
# --------------------------------------------------------------------------- #

def build_multimodal_intersection_vms(config: dict,
                                      ranked: Dict[str, List[str]],
                                      dry_run: bool = False) -> Dict[str, int]:
    """For each benchmark ranking VM (e.g. "aa-coding"), create a
    "<name>-multimodal" variant containing only the targets that also appear
    in the "multimodal" virtual model.

    The "multimodal" VM is built by providers.py (metadata / brute-force) and
    is expected to already exist in config. Targets keep their benchmark
    ranking order. Returns: {variant_name: target_count}.
    """
    vms = ensure_virtual_models(config)

    # Collect the set of models present in the multimodal VM.
    multimodal_set: set = set()
    for vm in vms:
        if isinstance(vm, dict) and vm.get("source") == "multimodal":
            for t in vm.get("targets", []):
                if isinstance(t, dict) and t.get("model"):
                    multimodal_set.add(t["model"])

    if not multimodal_set:
        return {}

    results: Dict[str, int] = {}

    for vm_name, targets in ranked.items():
        mm_targets = [t for t in targets if t in multimodal_set]
        if not mm_targets:
            continue

        variant_name = f"{vm_name}-multimodal"

        # Remove any stale variant, then append (in-place list handling).
        config["virtual_models"] = [
            vm for vm in config["virtual_models"]
            if not (isinstance(vm, dict) and vm.get("source") == variant_name)
        ]
        vms = config["virtual_models"]

        if dry_run:
            print(f"  [DRY RUN] {variant_name}: {len(mm_targets)} multimodal targets")
            results[variant_name] = len(mm_targets)
            continue

        vms.append({
            "source": variant_name,
            "description": (f"Ranked by {vm_name} — multimodal models only "
                           f"({len(mm_targets)} models)"),
            "strategy": "failover",
            "targets": [{"model": t} for t in mm_targets],
        })
        results[variant_name] = len(mm_targets)
        print(f"  ✅ {variant_name}: {len(mm_targets)} multimodal targets")

    return results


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


def normalize_specs(spec: Any) -> List[str]:
    """Coerce a ranking config value into an ordered list of specs.

    Accepts a single string ("aa-coding") or a Python list of strings used as
    fallbacks ("[\"aa-coding\", \"aa-intelligence\"]" = rank by coding, then
    rank whatever coding didn't cover by intelligence). Anything else → [].
    """
    if isinstance(spec, str):
        return [spec]
    if isinstance(spec, (list, tuple)):
        return [s for s in spec if isinstance(s, str) and s]
    return []


def _benchmark_key_available(spec: str) -> bool:
    """True when the benchmark behind a "<benchmark>-<ranking>" spec can run.

    An API source can run when its key is set; a `kind: "public"` source always
    can, because there is no key to set — without that, VM_RANKING_DEFAULT could
    never name `arena-webdev` and the chain would silently skip it.
    """
    parsed = parse_ranking_spec(spec)
    if parsed is None:
        return False
    benchmark_name = parsed[0]
    source_cfg = BENCHMARKS.get(benchmark_name, {})
    if not source_needs_key(source_cfg):
        return True
    api_key_env = (source_cfg.get("api_key_env")
                   or f"{benchmark_name.upper()}_API_KEY")
    return bool(os.getenv(api_key_env))


def _resolve_vm_specs(vm: dict) -> List[str]:
    """Resolve the ordered ranking specs for a VM (fallbacks included).

    Precedence: explicit override in VM_BENCHMARK_RANKING (str or list = use
    it, None = opt out), else VM_RANKING_DEFAULT for list-based VMs.
    Benchmark VMs (source matches "<benchmark>-<ranking>") are never re-ranked.
    The default is applied only when its benchmark has an API key (so an
    unrankable source never displaces a working order); an explicit override is
    always honoured — the user asked for it, and apply_vm_rankings still skips
    specs that were not computed this run.
    """
    if not isinstance(vm, dict):
        return []
    source = vm.get("source", "")
    if not source or not isinstance(vm.get("targets"), list):
        return []
    if _is_benchmark_vm(source):
        return []
    # An `-image` pool is never re-ranked, by name and not by call order:
    # `apply_vm_rankings` would switch its strategy to VM_STRATEGY_DEFAULT
    # (failover), and the images endpoint documents that it has none — so the
    # config would describe a route that cannot do what it says. Its targets are
    # also not comparable: a benchmark scores chat quality, and AA scores no
    # image model on this account. `build_image_vms` gives the pool its parent's
    # provider set instead, which is the only claim it can actually keep.
    if source.endswith(IMAGE_SUFFIX):
        return []

    registry = VM_BENCHMARK_RANKING or {}
    if source in registry:
        return normalize_specs(registry[source])

    return [s for s in normalize_specs(VM_RANKING_DEFAULT)
            if _benchmark_key_available(s)]


def _is_benchmark_vm(source: str) -> bool:
    """True if source is itself a benchmark VM (e.g. "aa-coding").

    An `-image` sibling is NOT one, however much it starts like one:
    `parse_ranking_spec("aa-intelligence-image")` happily returns
    ("aa", "intelligence-image"), and reading that as "this is a benchmark pool"
    let `append_fallback_vms` pour the free **chat** models into a pool whose
    whole purpose is the images endpoint. The suffix is the owner's mark —
    `build_image_vms` writes those pools and nothing else may widen them.
    """
    if isinstance(source, str) and source.endswith(IMAGE_SUFFIX):
        return False
    return parse_ranking_spec(source) is not None


def apply_vm_rankings(config: dict, ranked: Dict[str, List[str]],
                      dry_run: bool = False) -> Dict[str, int]:
    """Reorder targets of list-based VMs by benchmark ranking.

    By default ALL list-based VMs are ranked with VM_RANKING_DEFAULT when the
    benchmark's API key is set; per-VM overrides come from VM_BENCHMARK_RANKING.

    Ranking specs form an ORDERED FALLBACK CHAIN (Python lists, e.g.
    ["aa-coding", "aa-intelligence"]): the first ranking orders as many targets
    as it covers, the next orders only what the previous one left unranked, and
    so on. Whatever no benchmark covers keeps its original relative order at the
    very end. Strategy is set to VM_STRATEGY_DEFAULT.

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
        specs = _resolve_vm_specs(vm)
        if not specs:
            continue

        targets_list = [t.get("model") for t in vm.get("targets", [])
                        if isinstance(t, dict) and t.get("model")]
        if not targets_list:
            print(f"  ⚠️  {source}: VM has no targets, skipping ranking.")
            continue

        # Chain the fallbacks: each ranking orders only what's still unranked.
        remaining = list(targets_list)
        ordered: List[str] = []
        available: List[str] = []   # specs that could be applied at all
        used_specs: List[str] = []  # specs that actually ordered something
        for spec in specs:
            if parse_ranking_spec(spec) is None:
                print(f"  ⚠️  {source}: unknown ranking spec '{spec}' "
                      f"(expected '<benchmark>-<ranking>'), skipping.")
                continue
            rank_order = ranked.get(spec)
            if rank_order is None:
                print(f"  ⚠️  {source}: ranking '{spec}' was not computed "
                      f"this run, skipping.")
                continue
            available.append(spec)

            # Match targets to the ranking by benchmark match key, so e.g.
            # openrouter/minimax/minimax-m3:free matches ranked "minimax-m3".
            by_key: Dict[str, str] = {}
            for t in remaining:
                by_key.setdefault(benchmark_match_key(t), t)
            picked: List[str] = []
            matched = set()
            for t in rank_order:
                actual = by_key.get(benchmark_match_key(t))
                if actual and actual not in matched:
                    picked.append(actual)
                    matched.add(actual)
            if not picked:
                continue
            ordered.extend(picked)
            remaining = [t for t in remaining if t not in matched]
            used_specs.append(spec)

        if not available:
            # No usable ranking for this VM: leave its order and strategy alone.
            continue
        ordered.extend(remaining)  # unbenchmarkable models keep their order

        strategy = VM_STRATEGY_DEFAULT or "failover"
        # A VM whose models no benchmark covers keeps its order but still becomes
        # a failover list, exactly as before the fallback-chain change.
        label = " → ".join(used_specs or available)

        if dry_run:
            print(f"  [DRY RUN] {source}: would re-rank by {label} "
                  f"({len(ordered)} targets, strategy → {strategy})")
            continue

        vm["targets"] = [{"model": t} for t in ordered]
        vm["strategy"] = strategy
        applied[source] = len(ordered)
        print(f"  ✅ {source}: re-ranked by {label} "
              f"({len(ordered)} targets, strategy → {strategy})")

    return applied


def append_fallback_vms(config: dict, dry_run: bool = False) -> Dict[str, int]:
    """Append other VMs' targets to the end of each benchmark VM.

    VM_FALLBACK_APPEND (a Python list, e.g. ["free"]) widens the benchmark
    ranking VMs (aa-coding, aa-intelligence, …) with the models of those VMs
    that the benchmark didn't cover, keeping the donor's order. A benchmark
    ranks a few hundred models while the working pool is bigger — the appended
    tail is what failover falls through to once the ranked head is exhausted.

    Returns: {benchmark_vm: appended_count}.
    """
    specs = [s for s in (VM_FALLBACK_APPEND or []) if isinstance(s, str) and s]
    if not specs:
        return {}

    vms = ensure_virtual_models(config)
    by_source = {vm.get("source"): vm for vm in vms if isinstance(vm, dict)}

    results: Dict[str, int] = {}
    for source in specs:
        donor = by_source.get(source)
        if not isinstance(donor, dict) or not isinstance(donor.get("targets"), list):
            print(f"  ⚠️  fallback VM '{source}' not found, skipping.")
            continue
        donor_models = [t.get("model") for t in donor["targets"]
                        if isinstance(t, dict) and t.get("model")]
        if not donor_models:
            continue

        for vm in vms:
            if not isinstance(vm, dict):
                continue
            name = vm.get("source", "")
            # Multimodal variants must stay multimodal-only — never widen them.
            if name.endswith("-multimodal"):
                continue
            if not _is_benchmark_vm(name) or not isinstance(vm.get("targets"), list):
                continue
            existing = [t.get("model") for t in vm["targets"]
                        if isinstance(t, dict) and t.get("model")]
            if source in existing:
                continue
            if dry_run:
                print(f"  [DRY RUN] {name}: would append fallback VM reference '{source}'")
                results[name] = results.get(name, 0) + 1
                continue
            vm["targets"].append({"model": source})
            vm["description"] = (f"{vm.get('description', name)} + fallback '{source}'")
            results[name] = results.get(name, 0) + 1

    for name, n in results.items():
        if not dry_run:
            print(f"  ✅ {name}: appended fallback VM reference '{source}'")
    return results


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
    # Every source's "<benchmark>-<ranking>" orders, MERGED, applied ONCE after
    # the loop. Ranking inside the loop meant each pass saw only its own source:
    # AA's pass ranked all 33 list-based VMs, then ARENA's pass re-ran the same
    # function holding only `arena-webdev` and printed "ranking 'aa-coding' was
    # not computed this run" for every VM. Harmless by luck (no usable spec
    # leaves the order alone), but a trap: the moment arena-webdev joins the
    # chain, a 6-model arena ranking gets applied on its own and clobbers the
    # 690-model AA order — precisely what the sync_config.py comment forbids.
    all_ranked: Dict[str, List[str]] = {}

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
        all_ranked.update(ranked)

        if dry_run:
            for vm_name, targets in ranked.items():
                print(f"  [DRY RUN] {vm_name}: {len(targets)} targets")
                results[vm_name] = len(targets)
        else:
            update_benchmark_vms(config, source_name, ranked, failover_rankings)
            for vm_name, targets in ranked.items():
                results[vm_name] = len(targets)
                print(f"  ✅ {vm_name}: {len(targets)} targets")

        # Multimodal-only variants (e.g. "aa-coding-multimodal"): targets from
        # the ranking VM that are also in the "multimodal" VM.
        mm_results = build_multimodal_intersection_vms(config, ranked, dry_run=dry_run)
        results.update(mm_results)

    # One pass over every list-based VM (free, per-provider, cross-provider) with
    # all sources' rankings in hand, so the chain in VM_RANKING_DEFAULT can name
    # any of them and each orders only what the previous one left unranked.
    vm_ranked = apply_vm_rankings(config, all_ranked, dry_run=dry_run)
    results.update(vm_ranked)

    # Widen benchmark VMs with the models of VMs listed in VM_FALLBACK_APPEND
    # (runs after all sources so every benchmark VM exists — and after ranking,
    # so the appended tail carries the ranked order rather than the raw one).
    rule("Fallback VM append (VM_FALLBACK_APPEND)")
    appended = append_fallback_vms(config, dry_run=dry_run)
    if not appended:
        print("  nothing appended")
    results.update({f"{k} (+)": v for k, v in appended.items()})

    return results


# --------------------------------------------------------------------------- #
# CLI (standalone usage)
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ModelFisher benchmark sync: rank models by external benchmarks.")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--sources", type=str, help="Comma-separated benchmark source names")
    p.add_argument("--list-sources", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--cache-file", type=Path, default=None,
                   help="Probe cache holding the image draw verdicts (default: the "
                        "project's probe_cache.json) — an `-image` pool is built from "
                        "that evidence, so this CLI needs to read it")
    # The same auto-reload the sync paths get: this CLI writes GoModel's
    # config.yaml too, and the gateway only reads that file at start or on
    # `gomodel --reload`.
    p.add_argument("--no-reload", action="store_true",
                   help="After writing config.yaml, do not ask the gateway to re-read it")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.list_sources:
        print(f"{'Source':<10} {'Key Env':<20} {'Rankings'}")
        print(f"{'-'*10} {'-'*20} {'-'*40}")
        for name, cfg in BENCHMARKS.items():
            print(list_sources_line(name, cfg))
        return

    config = load_config(args.config)
    cache = load_cache(args.cache_file or DEFAULT_CACHE)

    sources = None
    if args.sources:
        sources = [s.strip() for s in args.sources.split(",") if s.strip()]

    print("=" * 70)
    print("ModelFisher Benchmark Sync")
    print(f"  Config: {args.config}")
    if args.dry_run:
        print("  Mode:   DRY RUN")
    print("=" * 70)

    results = run_benchmarks(config, args.config, sources=sources, dry_run=args.dry_run)

    # `sync.py --benchmarks` does the same: this file creates VMs, so the
    # `-image` siblings have to be rebuilt here too, or running this CLI on its
    # own would leave the new pools with no image equivalent until the next sync.
    image_count = build_image_vms(config, cache)

    if not args.dry_run and results:
        save_config(config, args.config, header_lines=[
            "GoModel config.yaml",
            f"Last benchmark sync: {datetime.now().isoformat()}",
            f"Benchmark VMs: {', '.join(results.keys())}",
            f"Image-generation pools: {image_count} model(s)",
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
    elif results:
        # Only when the file above was really written — a pass that created no
        # VM changed nothing for the gateway to re-read.
        reload_after_write(args)


if __name__ == "__main__":
    main()
