#!/usr/bin/env python3
"""Sync Ollama Cloud CHAT models into the main GoModel config.yaml.

Standard sync-script structure:
    1. fetch_models()   -> list of {"id", "description"}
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
PROVIDER_NAME = "ollama"
API_KEY_ENV = "OLLAMA_API_KEY"
OLLAMA_NATIVE_API = "https://ollama.com"     # native API (/api/tags, /api/chat)
GOMODEL_BASE_URL = "https://ollama.com/v1"   # OpenAI-compatible base for GoModel
RATE_LIMIT_DELAY = 0.0


# --- Fetch + test ---------------------------------------------------------- #

def check_credentials() -> None:
    if not os.getenv(API_KEY_ENV):
        sys.exit(f"Error: set {API_KEY_ENV}")


def fetch_models() -> List[Dict]:
    url = f"{OLLAMA_NATIVE_API}/api/tags"
    headers = {"Authorization": f"Bearer {os.environ[API_KEY_ENV]}"}
    print("Fetching Ollama Cloud models...")
    response = requests.get(url, headers=headers, timeout=30)
    if response.status_code == 429:
        print("Rate limit on fetch list.")
        return []
    response.raise_for_status()
    return [{"id": m["name"], "description": f"Ollama Cloud: {m['name']}"}
            for m in response.json().get("models", [])]


def is_chat_model(model: Dict) -> bool:
    model_id = model["id"].lower()
    if any(k in model_id for k in ["embed", "clip", "whisper", "tts", "speech"]):
        return False
    return True


def is_payment_required(error_msg: str) -> bool:
    if not error_msg:
        return False
    e = error_msg.lower()
    return any(p in e for p in ["requires a subscription", "extra usage"])


def test_model(model: Dict) -> Tuple[bool, str]:
    url = f"{OLLAMA_NATIVE_API}/api/chat"
    headers = {"Authorization": f"Bearer {os.environ[API_KEY_ENV]}",
               "Content-Type": "application/json"}
    payload = {"model": model["id"],
               "messages": [{"role": "user", "content": "Reply with ok"}],
               "stream": False,
               "options": {"num_predict": 5, "temperature": 0}}
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        if response.status_code == 429:
            return False, "rate_limit"
        try:
            data = response.json()
            if is_payment_required(data.get("error", "")):
                return False, "paid"
            if response.status_code not in (200, 201):
                return False, f"http_{response.status_code}"
            if "message" in data:
                return True, "available"
        except Exception:
            pass
        return False, "invalid_response"
    except requests.exceptions.Timeout:
        return False, "timeout"
    except Exception as e:
        return False, f"exception: {e}"


# --- Config merge ---------------------------------------------------------- #

def update_config(free_models: List[Dict], config_path: Path) -> None:
    print(f"\nUpdating {config_path}...")
    config = load_config(config_path)
    providers = ensure_providers(config)
    vms = ensure_virtual_models(config)

    # 1. Provider block: rewrite.
    providers[PROVIDER_NAME] = {
        "type": "ollama",
        "api_key": f"${{{API_KEY_ENV}}}",
        "base_url": GOMODEL_BASE_URL,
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
        f"Auto-managed by {PROVIDER_NAME}_sync.py",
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
