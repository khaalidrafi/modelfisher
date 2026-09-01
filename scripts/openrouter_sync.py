#!/usr/bin/env python3
"""Fetch OpenRouter free models, test availability, and update the main GoModel config.yaml.

CRITICAL CONSTRAINTS APPLIED:
1. CHAT ONLY: Strictly filters for `text->text` models with `"0"` pricing.
2. NO YAML ANCHORS: Uses inline list comprehensions to prevent &id... / *id... spam.
3. NO SELF-REFERENCING VMs: Omits individual openrouter/<model> VMs.
4. GLOBAL RESILIENCE: Omits per-provider resilience blocks (uses GoModel global defaults).
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import requests
import yaml

CONFIG_FILE = Path("config/config.yaml")

# --------------------------------------------------------------------------- #
# Fetch + test
# --------------------------------------------------------------------------- #

def fetch_free_chat_models() -> List[Dict]:
    """Fetch all models from OpenRouter and filter strictly for free chat models."""
    url = "https://openrouter.ai/api/v1/models"
    print("Fetching OpenRouter models (public catalog)...")
    
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        all_models = response.json().get("data", [])
    except Exception as e:
        print(f"Error fetching models: {e}")
        return []

    free_chat_models = []
    for m in all_models:
        pricing = m.get("pricing", {})
        architecture = m.get("architecture", {})
        model_id = m.get("id", "")
        
        # 1. Must be strictly free (OpenRouter uses string "0" for free pricing)
        if pricing.get("prompt") != "0" or pricing.get("completion") != "0":
            continue
            
        # 2. Must be a text-to-text chat model (exclude images, audio, embeddings)
        modality = architecture.get("modality", "")
        if modality != "text->text":
            continue
            
        # 3. Exclude known embedding models just in case
        if "embedding" in model_id.lower():
            continue
            
        free_chat_models.append(m)
        
    return free_chat_models

def test_model(api_key: str, model_id: str) -> bool:
    """Test if an OpenRouter model is currently responding."""
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        # OpenRouter sometimes requires this for free tier tracking
        "X-Title": "GoModel Sync Script", 
    }
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 5,
    }

    try:
        response = requests.post(url, json=payload, headers=headers, timeout=30)
        # OpenRouter might return 429 if rate limited, but 200 means it works
        return response.status_code == 200
    except Exception:
        return False

# --------------------------------------------------------------------------- #
# Config merge
# --------------------------------------------------------------------------- #

def load_config(path: Path) -> dict:
    if not path.exists(): return {}
    with open(path) as f: return yaml.safe_load(f) or {}

def update_config(free_models: List[Dict], config_path: Path):
    print(f"\nUpdating {config_path}...")
    config = load_config(config_path)
    
    if "providers" not in config or not isinstance(config["providers"], dict):
        config["providers"] = {}
    if "virtual_models" not in config or not isinstance(config["virtual_models"], list):
        config["virtual_models"] = []

    # --- 1. Provider block (No resilience block - relies on global config) ---
    config["providers"]["openrouter"] = {
        "type": "openrouter",
        "api_key": "${OPENROUTER_API_KEY}",
        "models": [
            {"id": m["id"], "description": m.get("description", "")}
            for m in free_models
        ]
    }

    vms = config["virtual_models"]
    
    # --- 2. Update "free" virtual model ---
    free_vm_index = next((i for i, vm in enumerate(vms) if isinstance(vm, dict) and vm.get("source") == "free"), None)
    if free_vm_index is not None:
        free_vm = vms[free_vm_index]
        targets = free_vm.get("targets", [])
        targets = [t for t in targets if not t.get("model", "").startswith("openrouter/")]
        # CRITICAL FIX: Inline list comprehension prevents YAML anchor spam
        targets.extend([{"model": f"openrouter/{m['id']}"} for m in free_models])
        free_vm["targets"] = targets
    else:
        vms.append({
            "source": "free",
            "description": "All free chat models from all providers",
            "targets": [{"model": f"openrouter/{m['id']}"} for m in free_models],
            "strategy": "round_robin"
        })
        
    # --- 3. Update "openrouter-free" virtual model ---
    or_free_index = next((i for i, vm in enumerate(vms) if isinstance(vm, dict) and vm.get("source") == "openrouter-free"), None)
    # CRITICAL FIX: Inline list comprehension prevents YAML anchor spam
    or_free_vm = {
        "source": "openrouter-free",
        "description": "All free OpenRouter chat models",
        "targets": [{"model": f"openrouter/{m['id']}"} for m in free_models],
        "strategy": "round_robin"
    }
    if or_free_index is not None:
        vms[or_free_index] = or_free_vm
    else:
        vms.append(or_free_vm)
        
    # --- 4. CLEAN UP obsolete individual "openrouter/<model>" virtual models ---
    config["virtual_models"] = [
        vm for vm in vms
        if not (isinstance(vm, dict) and vm.get("source", "").startswith("openrouter/"))
    ]

    # --- Write ---
    config_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat()
    with open(config_path, "w") as f:
        f.write("# GoModel config.yaml\n")
        f.write(f"# Last auto-updated (openrouter): {timestamp}\n")
        f.write(f"# Working OpenRouter CHAT models: {len(free_models)}\n")
        yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False)

    print(f"  -> {len(free_models)} chat models synced.")

# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="Sync OpenRouter free CHAT models into GoModel.")
    parser.add_argument("--config", type=Path, default=CONFIG_FILE)
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("Error: Set OPENROUTER_API_KEY")

    models = fetch_free_chat_models()
    if not models:
        sys.exit("No free chat models found in OpenRouter catalog.")

    print(f"Found {len(models)} free text->text models. Testing availability...\n")

    free_models: List[Dict] = []
    skipped_count = 0

    for model in models:
        model_id = model["id"]
        print(f"Testing: {model_id}", end=" -> ", flush=True)

        if test_model(api_key, model_id):
            free_models.append(model)
            print("✅ Available")
        else:
            print("❌ Not available / Rate limited")
            skipped_count += 1

        time.sleep(0.5) # Be nice to OpenRouter's free tier during testing

    print(f"\n{len(free_models)} working OpenRouter CHAT models found ({skipped_count} failed tests).")
    update_config(free_models, args.config)

    print(f"\n{'='*60}")
    print(f"Updated {args.config}")
    print(f"\nEndpoints maintained:")
    print(f"  1. 'free'                — all free chat models (incl. openrouter)")
    print(f"  2. 'openrouter-free'     — all free OpenRouter chat models")
    print(f"  3. 'openrouter/<model>'  — per-model direct access (handled natively)")

if __name__ == "__main__":
    main()
