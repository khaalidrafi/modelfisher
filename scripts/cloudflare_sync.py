#!/usr/bin/env python3
"""Sync Cloudflare Workers AI CHAT models into the main GoModel config.yaml.

Standard sync-script structure:
    1. fetch_models()   -> list of {"id", "description", "task"}
    2. is_chat_model()  -> keep chat models only
    3. test_model()     -> verify the model is free + working
    4. update_config()  -> merge into config.yaml
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import requests

from common import (
    DEFAULT_CONFIG, ensure_providers, ensure_virtual_models, get_or_create_vm,
    load_config, make_parser, remove_obsolete_aliases, remove_providers_by_prefix,
    remove_vms_by_prefix, save_config, update_provider_targets_in_vm,
)

# --- Constants ------------------------------------------------------------- #
PROVIDER_NAME = "cloudflare"
API_KEY_ENV = "CLOUDFLARE_API_KEY"
ACCOUNT_ID_ENV = "CLOUDFLARE_ACCOUNT_ID"
CF_API_BASE = "https://api.cloudflare.com/client/v4"
RATE_LIMIT_DELAY = 0.3

# Error-message fingerprints used to classify a failed test call.
RATE_LIMIT_INDICATORS = [
    "daily free allocation", "used up your daily",
    "upgrade to cloudflare's workers paid plan", "10,000 neurons",
    "rate limit", "quota exceeded", "free allocation",
]
PAID_INDICATORS = [
    "paid plan", "upgrade required", "not available on free",
    "requires payment", "premium model",
]
EXCLUDE_KEYWORDS = [
    "embedding", "bge", "e5", "gte", "plamo", "embeddinggemma",   # embeddings
    "flux", "stable-diffusion", "dreamshaper", "phoenix", "lucid", "sd",  # images
    "melotts", "aura", "deepgram", "whisper", "speech", "tts",    # audio
]


# --- Fetch + test ---------------------------------------------------------- #

def check_credentials() -> None:
    if not os.getenv(API_KEY_ENV) or not os.getenv(ACCOUNT_ID_ENV):
        sys.exit(f"Error: set {ACCOUNT_ID_ENV} and {API_KEY_ENV}")


def fetch_models() -> List[Dict]:
    account_id = os.environ[ACCOUNT_ID_ENV]
    api_key = os.environ[API_KEY_ENV]
    url = f"{CF_API_BASE}/accounts/{account_id}/ai/models/search"
    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}
    print("Fetching Cloudflare models...")
    all_models: List[Dict] = []
    page = 1
    while True:
        params = {"page": page, "per_page": 100}
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=30)
            data = resp.json()
            if not data.get("success"):
                print(f"API error: {data.get('errors')}")
                break
            all_models.extend(data["result"])
            if page * 100 >= data.get("result_info", {}).get("total_count", 0):
                break
            page += 1
            time.sleep(0.2)
        except Exception as e:
            print(f"Error fetching models: {e}")
            break
    return [{"id": m["name"],
             "description": m.get("description", ""),
             "task": m.get("task", {}).get("name", ""),
             "examples": m.get("examples", [])}
            for m in all_models]


def is_chat_model(model: Dict) -> bool:
    task = model.get("task", "").lower()
    if task in ["text generation", "image-to-text", "translation", "summarization"]:
        return True
    if any(k in model["id"].lower() for k in EXCLUDE_KEYWORDS):
        return False
    return False


def get_test_input(model: Dict) -> Dict:
    examples = model.get("examples")
    if examples:
        inp = examples[0].get("input")
        if inp:
            return inp
    return {"messages": [{"role": "user", "content": "Hi"}]}


def test_model(model: Dict) -> Tuple[bool, str]:
    account_id = os.environ[ACCOUNT_ID_ENV]
    api_key = os.environ[API_KEY_ENV]
    url = f"{CF_API_BASE}/accounts/{account_id}/ai/run"
    headers = {"Authorization": f"Bearer {api_key}",
               "Content-Type": "application/json"}
    payload = {"model": model["id"], "input": get_test_input(model)}
    try:
        response = requests.post(url, json=payload, headers=headers, timeout=60)
        if response.status_code == 200:
            return True, "available"
        text = response.text.lower()
        try:
            data = response.json()
            msgs = " ".join(e.get("message", "") for e in data.get("errors", []))
            if data.get("error"):
                msgs += " " + str(data["error"])
            text = (msgs + " " + response.text).lower()
        except Exception:
            pass
        if any(i in text for i in RATE_LIMIT_INDICATORS):
            return True, "rate_limited_but_free"
        if any(i in text for i in PAID_INDICATORS):
            return False, "paid_model"
        return False, f"http_{response.status_code}"
    except Exception as e:
        return False, f"exception: {e}"


# --- Config merge ---------------------------------------------------------- #

def update_config(free_models: List[Dict], config_path: Path) -> None:
    print(f"\nUpdating {config_path}...")
    config = load_config(config_path)
    providers = ensure_providers(config)
    vms = ensure_virtual_models(config)

    # 1. Provider block: rewrite (OpenAI-compatible endpoint).
    providers[PROVIDER_NAME] = {
        "type": "openai",
        "api_key": f"${{{API_KEY_ENV}}}",
        "base_url": f"{CF_API_BASE}/accounts/${{{ACCOUNT_ID_ENV}}}/ai/v1",
        "models": [{"id": m["id"], "description": m.get("description", "")}
                   for m in free_models],
    }

    # 2. Legacy cleanup (safe no-ops if nothing to remove).
    remove_providers_by_prefix(providers, f"{PROVIDER_NAME}-", keep=PROVIDER_NAME)
    remove_obsolete_aliases(config, PROVIDER_NAME)

    # 3. "free" virtual model: replace this provider's targets.
    free_vm = get_or_create_vm(vms, "free", "All free chat models from all providers")
    update_provider_targets_in_vm(
        free_vm, f"{PROVIDER_NAME}/",
        [{"model": f"{PROVIDER_NAME}/{m['id']}"} for m in free_models])

    # 4. "<provider>-free" virtual model: rewrite targets.
    pfree_vm = get_or_create_vm(vms, f"{PROVIDER_NAME}-free",
                                f"All free {PROVIDER_NAME} chat models")
    pfree_vm["targets"] = [{"model": f"{PROVIDER_NAME}/{m['id']}"} for m in free_models]

    # 5. Remove individual "<provider>/<model>" VMs (GoModel routes these natively).
    config["virtual_models"] = remove_vms_by_prefix(vms, f"{PROVIDER_NAME}/")

    # 6. Write.
    save_config(config, config_path, header_lines=[
        "GoModel config.yaml",
        f"Last auto-updated ({PROVIDER_NAME}): {datetime.now().isoformat()}",
        f"Working {PROVIDER_NAME} chat models: {len(free_models)}",
        f"Auto-managed by cloudflare_sync.py",
    ])
    print(f"  -> {len(free_models)} {PROVIDER_NAME} chat models synced.")


# --- Entrypoint ------------------------------------------------------------ #

def main() -> None:
    parser = make_parser(f"Sync {PROVIDER_NAME} chat models into GoModel.")
    args = parser.parse_args()

    check_credentials()

    models = fetch_models()
    if not models:
        sys.exit("No models found.")
    print(f"Found {len(models)} total models.")

    chat_models = [m for m in models if is_chat_model(m)]
    skipped = len(models) - len(chat_models)
    if skipped:
        print(f"Skipped {skipped} non-chat model(s).")

    free_models: List[Dict] = []
    for m in chat_models:
        print(f"Testing: {m['id']}", end=" -> ", flush=True)
        ok, reason = test_model(m)
        if ok:
            free_models.append(m)
            print("✅" if reason == "available" else f"⏸️  ({reason})")
        else:
            print(f"❌ {reason}")
        time.sleep(RATE_LIMIT_DELAY)

    print(f"\n{len(free_models)} working {PROVIDER_NAME} chat models "
          f"({skipped} non-chat skipped).")
    update_config(free_models, args.config)

    print(f"\n{'=' * 60}")
    print(f"Updated {args.config}")
    print(f"  Total tested:     {len(chat_models)}")
    print(f"  Free chat models: {len(free_models)}")
    print(f"  Paid/unavailable: {len(chat_models) - len(free_models)}")
    print(f"\nEndpoints:")
    print(f"  free                 — all free chat models (incl. {PROVIDER_NAME})")
    print(f"  {PROVIDER_NAME}-free — all free {PROVIDER_NAME} chat models")
    print(f"  {PROVIDER_NAME}/<id> — direct (native GoModel routing)")


if __name__ == "__main__":
    main()
