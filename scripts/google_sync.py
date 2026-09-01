#!/usr/bin/env python3
"""Sync Google Gemini CHAT models into the main GoModel config.yaml.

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
PROVIDER_NAME = "gemini"
API_KEY_ENV = "GEMINI_API_KEY"
API_BASE = "https://generativelanguage.googleapis.com/v1beta"
RATE_LIMIT_DELAY = 0.0

MODE_MAP = {
    "chat": "chat",
    "embeddings": "embedding",
    "image": "image_generation",
    "video": "chat",       # vision models support chat endpoints
    "audio": "audio_speech",
    "robotics": "chat",    # robotics models support chat endpoints
}


# --- Fetch + test ---------------------------------------------------------- #

def check_credentials() -> None:
    if not os.getenv(API_KEY_ENV):
        sys.exit(f"Error: set {API_KEY_ENV}")


def fetch_models() -> List[Dict]:
    print("Fetching Google models...")
    response = requests.get(
        f"{API_BASE}/models",
        headers={"x-goog-api-key": os.environ[API_KEY_ENV]},
        timeout=30,
    )
    response.raise_for_status()
    return [{"id": m["name"].replace("models/", ""),
             "description": m.get("description", "") or m.get("displayName", "")}
            for m in response.json()["models"]]


def get_model_mode(model_id: str) -> str:
    name = model_id.lower()
    if "embedding" in name:
        return MODE_MAP["embeddings"]
    if any(k in name for k in ["image", "banana", "paint"]):
        return MODE_MAP["image"]
    if any(k in name for k in ["omni", "veo", "video"]):
        return MODE_MAP["video"]
    if any(k in name for k in ["tts", "transcribe", "live-translate", "audio"]):
        return MODE_MAP["audio"]
    if "robotics" in name:
        return MODE_MAP["robotics"]
    return MODE_MAP["chat"]


def is_chat_model(model: Dict) -> bool:
    return get_model_mode(model["id"]) == "chat"


def test_model(model: Dict) -> Tuple[bool, str]:
    try:
        response = requests.post(
            f"{API_BASE}/models/{model['id']}:generateContent",
            headers={"x-goog-api-key": os.environ[API_KEY_ENV],
                     "Content-Type": "application/json"},
            json={"contents": [{"parts": [{"text": "Say ok"}]}],
                  "generationConfig": {"maxOutputTokens": 5, "temperature": 0}},
            timeout=90,
        )
    except requests.exceptions.Timeout:
        return False, "timeout"
    except requests.RequestException as e:
        return False, f"network: {e}"

    if "native-audio" in model["id"].lower():
        return False, "skip_native_audio"
    if response.status_code == 503:
        return True, "rate_limited_but_free"
    if response.status_code == 429:
        try:
            data = response.json()
        except requests.JSONDecodeError:
            data = {}
        if data.get("error", {}).get("status") == "RESOURCE_EXHAUSTED":
            return False, "paid_quota"
        return False, "rate_limit"
    if response.status_code == 400:
        return True, "rate_limited_but_free"
    if response.status_code == 200:
        return True, "available"
    if response.status_code == 404:
        return False, "no_chat_api"
    return False, f"http_{response.status_code}"


# --- Config merge ---------------------------------------------------------- #

def update_config(free_models: List[Dict], config_path: Path) -> None:
    print(f"\nUpdating {config_path}...")
    config = load_config(config_path)
    providers = ensure_providers(config)
    vms = ensure_virtual_models(config)

    # 1. Provider block: rewrite.
    providers[PROVIDER_NAME] = {
        "type": "gemini",
        "api_key": f"${{{API_KEY_ENV}}}",
        "models": [{"id": m["id"], "description": m.get("description", "")}
                   for m in free_models],
    }

    # 2. Legacy cleanup (safe no-ops if nothing to remove).
    remove_providers_by_prefix(providers, f"{PROVIDER_NAME}-", keep=PROVIDER_NAME)
    remove_obsolete_aliases(config, PROVIDER_NAME)
    # Extra Google-specific legacy cleanup: old scripts used provider "google".
    if "google" in providers:
        del providers["google"]
    remove_obsolete_aliases(config, "google")

    # 3. "free" virtual model: replace this provider's targets.
    free_vm = get_or_create_vm(vms, "free", "All free chat models from all providers")
    update_provider_targets_in_vm(
        free_vm, f"{PROVIDER_NAME}/",
        [{"model": f"{PROVIDER_NAME}/{m['id']}"} for m in free_models])
    # Also drop legacy "google/..." targets from the free group.
    free_vm["targets"] = [t for t in free_vm["targets"]
                          if not str(t.get("model", "")).startswith("google/")]

    # 4. "<provider>-free" virtual model: rewrite targets.
    pfree_vm = get_or_create_vm(vms, f"{PROVIDER_NAME}-free",
                                f"All free {PROVIDER_NAME} chat models")
    pfree_vm["targets"] = [{"model": f"{PROVIDER_NAME}/{m['id']}"} for m in free_models]

    # 5. Remove individual per-model VMs (GoModel routes these natively).
    vms = remove_vms_by_prefix(vms, f"{PROVIDER_NAME}/")
    vms = remove_vms_by_prefix(vms, "google/")   # legacy
    config["virtual_models"] = vms

    # 6. Write.
    save_config(config, config_path, header_lines=[
        "GoModel config.yaml",
        f"Last auto-updated ({PROVIDER_NAME}): {datetime.now().isoformat()}",
        f"Working {PROVIDER_NAME} chat models: {len(free_models)}",
        f"Auto-managed by google_sync.py",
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
