#!/usr/bin/env python3
"""Create/update cross-provider virtual models in the GoModel config.yaml.

Scans providers.*.models[].id, normalizes model names, and for any model
hosted by >= 2 providers creates (or updates) a virtual model that
round-robins between them.

Parallel structure to the provider sync scripts:
    1. gather_cross_models() -> normalized-name -> [targets]
    2. update_config()       -> merge into config.yaml
"""

import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from gomodel_common import (
    CROSS_MARKER, DEFAULT_CONFIG, ensure_virtual_models, load_config,
    make_parser, normalize_model_id, remove_vms_by_marker, save_config,
)


# --- Gather + normalize ---------------------------------------------------- #

def gather_cross_models(config: dict) -> Dict[str, List[Dict]]:
    """Return {normalized_name: [targets]} for models on >= 2 providers."""
    providers = config.get("providers", {})
    if not isinstance(providers, dict):
        sys.exit("Error: 'providers' section missing or invalid.")

    targets_by_norm: Dict[str, List[Dict]] = defaultdict(list)
    for prov_name, prov_data in providers.items():
        if not isinstance(prov_data, dict):
            continue
        for m in prov_data.get("models", []):
            mid = m.get("id") if isinstance(m, dict) else m
            if not mid:
                continue
            norm = normalize_model_id(str(mid))
            if norm:
                targets_by_norm[norm].append(
                    {"provider": prov_name, "id": str(mid),
                     "target": f"{prov_name}/{mid}"})

    return {norm: ts for norm, ts in targets_by_norm.items()
            if len({t["provider"] for t in ts}) >= 2}


# --- Config merge ---------------------------------------------------------- #

def update_config(config: dict, cross_models: Dict[str, List[Dict]]) -> None:
    vms = ensure_virtual_models(config)

    # Update existing cross-provider VMs in place.
    updated = set()
    for vm in vms:
        if isinstance(vm, dict) and vm.get("source") in cross_models:
            ts = cross_models[vm["source"]]
            provs = sorted({t["provider"] for t in ts})
            vm["targets"] = [{"model": t["target"]} for t in ts]
            vm["description"] = f"{CROSS_MARKER} {vm['source']} across {', '.join(provs)}"
            vm["strategy"] = "round_robin"
            updated.add(vm["source"])

    # Add any new cross-provider VMs.
    for norm, ts in cross_models.items():
        if norm not in updated:
            provs = sorted({t["provider"] for t in ts})
            vms.append({
                "source": norm,
                "description": f"{CROSS_MARKER} {norm} across {', '.join(provs)}",
                "strategy": "round_robin",
                "targets": [{"model": t["target"]} for t in ts],
            })

    # Remove obsolete cross-provider VMs (model dropped from a provider).
    config["virtual_models"] = remove_vms_by_marker(vms, CROSS_MARKER,
                                                   set(cross_models))


# --- Entrypoint ------------------------------------------------------------ #

def main() -> None:
    parser = make_parser("Create/update cross-provider virtual models.")
    args = parser.parse_args()

    if not args.config.exists():
        sys.exit(f"Error: {args.config} not found.")

    config = load_config(args.config)
    cross_models = gather_cross_models(config)

    if not cross_models:
        print("No cross-provider models found.")
        return

    update_config(config, cross_models)
    save_config(config, args.config, header_lines=[
        "GoModel config.yaml",
        f"Last auto-updated (cross-provider): {datetime.now().isoformat()}",
        f"Cross-provider virtual models: {len(cross_models)}",
        "Auto-managed by cross_sync.py",
    ])

    print(f"Updated {args.config}")
    print(f"Synced {len(cross_models)} cross-provider virtual model(s):\n")
    for norm, ts in sorted(cross_models.items()):
        provs = sorted({t["provider"] for t in ts})
        print(f"  {norm}")
        print(f"    providers: {', '.join(provs)}")
        for t in ts:
            print(f"      - {t['target']}")
        print()


if __name__ == "__main__":
    main()
