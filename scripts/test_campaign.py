#!/usr/bin/env python3
"""Tests for temporary campaigns and media providers.

A *campaign* is a provider entry that is only free (or only exists) for a
limited window — GMI Cloud's "Hy Image week" is the real example. The whole
point of the feature is that nobody has to remember to take it back out: once
`expires` has passed, the entry is gone from the resolved registry, and the
stale-provider purge in sync.py already removes it from config.yaml, the VMs
and the probe cache.

A *media* provider serves non-chat models (image/video/audio generation). Those
must never be probed as chat, folded into the free/cross-provider/benchmark VMs,
or listed in agent configs — GoModel reaches them through the passthrough route.

Run with: uv run python -m pytest scripts/test_campaign.py -v
"""

import datetime as dt
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from providers import (  # noqa: E402
    campaign_days_left,
    campaign_expired,
    get_hardcoded_models,
    is_media,
    is_vm_excluded,
    resolve_all_providers,
    resolve_provider,
    sync_provider,
)
from sync_config import PROVIDERS  # noqa: E402

DAY = dt.date(2026, 10, 1)


# --------------------------------------------------------------------------- #
# Expiry arithmetic
# --------------------------------------------------------------------------- #

def test_no_expiry_means_permanent():
    assert campaign_expired({"base_url": "https://x/v1"}, now=DAY) is False
    assert campaign_days_left({}, now=DAY) is None


def test_future_campaign_is_active():
    cfg = {"expires": "2026-10-01"}
    assert campaign_expired(cfg, now=dt.date(2026, 9, 27)) is False
    assert campaign_days_left(cfg, now=dt.date(2026, 9, 27)) == 4


def test_expiry_date_is_inclusive_last_day():
    # "expires: 2026-10-01" means the offer is still live during Oct 1.
    assert campaign_expired({"expires": "2026-10-01"}, now=DAY) is False
    assert campaign_expired({"expires": "2026-10-01"}, now=DAY + dt.timedelta(days=1)) is True


def test_expired_campaign_is_dropped():
    assert campaign_expired({"expires": "2026-01-01"}, now=DAY) is True


def test_bad_expiry_never_silently_kills_a_provider():
    # An unparseable date must not drop a working provider: warn, keep serving.
    cfg = {"expires": "sometime in the fall"}
    assert campaign_expired(cfg, now=DAY) is False
    assert campaign_days_left(cfg, now=DAY) is None


def test_days_left_goes_negative_after_expiry():
    assert campaign_days_left({"expires": "2026-09-20"}, now=DAY) == -11


# --------------------------------------------------------------------------- #
# Registry resolution
# --------------------------------------------------------------------------- #

def _registry():
    return {
        "always": {"base_url": "https://a.example/v1"},
        "live": {"base_url": "https://b.example/v1", "expires": "2099-01-01"},
        "dead": {"base_url": "https://c.example/v1", "expires": "2000-01-01"},
    }


def test_expired_providers_never_reach_the_registry(monkeypatch):
    monkeypatch.setattr("providers.PROVIDERS", _registry())
    resolved = resolve_all_providers()
    assert set(resolved) == {"always", "live"}
    assert "dead" not in resolved


def test_resolution_carries_campaign_fields():
    cfg = {"base_url": "https://x/v1", "media": True,
           "expires": "2099-01-01", "campaign": "demo week"}
    prov = resolve_provider("demo", cfg, {})
    assert prov["gomodel_type"] == "openai"
    assert prov["is_media"] is True
    assert prov["expires"] == "2099-01-01"
    assert prov["campaign"] == "demo week"


# --------------------------------------------------------------------------- #
# Hardcoded models (entry type 3: no API calls at all)
# --------------------------------------------------------------------------- #

def test_models_key_is_read_generically(monkeypatch):
    monkeypatch.setattr("providers.PROVIDERS", {
        "svc": {"base_url": "https://x/v1", "models": ["a", {"id": "b"}]},
    })
    models = get_hardcoded_models("svc")
    assert [m["id"] for m in models] == ["a", "b"]


def test_provider_without_models_key_is_not_hardcoded(monkeypatch):
    monkeypatch.setattr("providers.PROVIDERS", {"svc": {"base_url": "https://x/v1"}})
    assert get_hardcoded_models("svc") is None


# --------------------------------------------------------------------------- #
# Media providers stay out of the chat pools
# --------------------------------------------------------------------------- #

def test_media_provider_is_vm_excluded(monkeypatch):
    monkeypatch.setattr("providers.PROVIDERS", {"svc": {"media": True}})
    assert is_media("svc") is True
    assert is_vm_excluded("svc") is True


def test_media_models_are_written_but_get_no_chat_vms(monkeypatch):
    """sync_provider on a media provider writes the provider entry (GoModel's
    allowlist needs it) and creates no virtual model for it."""
    entry = {
        "base_url": "https://console.example/api",
        "api_key_env": "DEMO_KEY",
        "media": True,
        "expires": "2099-01-01",
        "models": [{"id": "img-1", "description": "text to image",
                    "input_modalities": ["text", "image"],
                    "metadata": {"modes": ["image_generation"]}}],
    }
    monkeypatch.setattr("providers.PROVIDERS", {"demo-image": entry})
    config, cache = {}, {}
    args = SimpleNamespace(dry_run=False, api_key=None)
    prov = resolve_provider("demo-image", entry, {})

    _tested, working, _cached, multimodal = sync_provider(
        "demo-image", prov, config, cache, args)

    assert working == 1
    # The model must be declared, or allowlist mode rejects it outright.
    written = config["providers"]["demo-image"]
    assert written["base_url"] == "https://console.example/api"
    assert written["api_key"] == "${DEMO_KEY}"
    assert [m["id"] for m in written["models"]] == ["img-1"]
    # GoModel's metadata layer is passed through, so /v1/models advertises the
    # model as an image model instead of a chat one. The modality hints are
    # sync-time only and must not leak into config.yaml.
    model = written["models"][0]
    assert model["metadata"] == {"modes": ["image_generation"]}
    assert "input_modalities" not in model
    # ...but it is not a chat model: no VM anywhere claims it.
    sources = {vm["source"] for vm in config.get("virtual_models", [])}
    assert "demo-image" not in sources
    assert "free" not in sources
    # A generation model is not a chat-vision model either.
    assert multimodal == []


# --------------------------------------------------------------------------- #
# A System One provider: declared, priced, and never a chat model
# --------------------------------------------------------------------------- #

# Jev is absent from GoModel's catalog, and price resolution goes operator override →
# config.yaml model metadata → catalog. Per INPUT token only: a System One answer's
# output tokens are free.
_PRICING = {"currency": "USD", "input_per_mtok": 0.042, "output_per_mtok": 0}


def test_a_jev_provider_is_declared_without_ever_being_probed_or_pooled(monkeypatch):
    """A `jev`-typed entry, end to end through the normal sync path.

    Two halves that pull opposite ways: the provider MUST be in config.yaml (allowlist
    mode checks the `model` of every System One request) and it must NOT be reachable as
    chat (/v1/chat/completions with a jev model answers 400). "media": True is exactly
    that pair, and a `models` key keeps the whole thing offline.

    The entry is written out here rather than read from sync_config.py, because this
    account has no OpenRouter subscription and modelfisher's Jev key goes straight to
    api.typesafe.ai — that route needs no gateway provider at all. What a GoModel v0.1.98+
    operator adds is exactly this shape, with TypeSafe's own `ts-…` key in the gateway's
    environment under the name the entry picks.
    """
    entry = {"type": "jev", "base_url": "https://api.typesafe.ai",
             "api_key_env": "JEV_API_KEY", "media": True,
             "models": [{"id": "jev-1.13.0",
                         "description": "TypeSafe Jev: pinned build",
                         "metadata": {"pricing": _PRICING}},
                        {"id": "jev-latest",
                         "description": "TypeSafe Jev: alias, moves with each release",
                         "metadata": {"pricing": _PRICING}}]}
    monkeypatch.setattr("providers.PROVIDERS", {"jev": entry})
    config, cache = {}, {}
    prov = resolve_provider("jev", entry, {})

    assert prov["gomodel_type"] == "jev"
    assert prov["is_media"] is True

    _tested, working, _cached, multimodal = sync_provider(
        "jev", prov, config, cache, SimpleNamespace(dry_run=False, api_key=None))

    written = config["providers"]["jev"]
    assert working == len(written["models"]) == len(entry["models"])
    assert written["type"] == "jev"
    assert written["api_key"] == "${JEV_API_KEY}"
    assert written["base_url"] == "https://api.typesafe.ai"
    assert [m["id"] for m in written["models"]] == ["jev-1.13.0", "jev-latest"]
    # Priced per INPUT token only, and on every declared id: usage is recorded
    # under the model that answered, and Jev is absent from GoModel's catalog.
    for model in written["models"]:
        assert model["metadata"]["pricing"] == _PRICING
    # No chat pool, and no chat-capability guess either.
    sources = {vm["source"] for vm in config.get("virtual_models", [])}
    assert "free" not in sources and "jev" not in sources
    assert multimodal == []


# --------------------------------------------------------------------------- #
# Client configs never offer a model they cannot call
# --------------------------------------------------------------------------- #

def _client_config():
    """A config.yaml holding one chat, one client-only, one media and one
    System One provider."""
    return {
        "providers": {
            "groq": {"models": [{"id": "llama-3.3-70b"}]},
            "opencode": {"models": [{"id": "glm-4.7-air-free"}]},
            "demo-image": {"models": [{"id": "img-1"}]},
            # A System One provider: declared, never chat-callable.
            "jev": {"models": [{"id": "jev-1.13.0"}, {"id": "jev-latest"}]},
        },
        "virtual_models": [
            {"source": "free", "targets": [{"model": "groq/llama-3.3-70b"}]},
            {"source": "opencode", "targets": [{"model": "opencode/x"}]},
        ],
    }


def test_media_and_client_only_models_are_left_out_of_agent_configs(monkeypatch):
    """Both agent builders (opencode's provider block, goose's model list) exclude
    the same models, because a chat client cannot call them.

    `is_media` reads the sync_config.py registry, not config.yaml — which is why
    the registry is monkeypatched here too. In a real run the media provider is
    only ever in config.yaml while its campaign lasts, so this is the belt: a
    leftover entry from an older run still cannot reach a client's model list.
    """
    from agents import build_gomodel_provider, collect_model_ids

    monkeypatch.setattr("providers.PROVIDERS", {
        "groq": {}, "opencode": {"client_only": True},
        "demo-image": {"media": True},
        "jev": {"type": "jev", "media": True}})
    cfg = _client_config()
    for flat in (sorted(build_gomodel_provider(cfg)["models"]),
                 sorted(collect_model_ids(cfg))):
        joined = " ".join(flat)
        assert "img-1" not in joined          # media: not a chat model
        # System One: no chat route at all, and neither declared id is callable
        # by a chat client — the pinned build and the moving alias alike.
        assert "jev-1.13.0" not in joined
        assert "jev-latest" not in joined
        assert "glm-4.7-air" not in joined    # client-only: own client only
        assert "llama-3.3-70b" in joined
        assert "free" in joined
        assert "opencode" not in joined       # its VM is excluded too


# --------------------------------------------------------------------------- #
# The image CLI builds GMI's native request shape
# --------------------------------------------------------------------------- #

def test_image_cli_wraps_arguments_in_payload():
    from images import build_request

    bare = build_request("hy-image-v3.5-preview", "a fox")
    assert bare == {"model": "hy-image-v3.5-preview", "payload": {"prompt": "a fox"}}

    sized = build_request("m", "p", size="1920x1080", seed=7)
    assert sized["payload"] == {"prompt": "p", "size": "1920x1080", "seed": 7}

    # One reference is a bare string, several an array: GMI accepts exactly those.
    one = build_request("m", "p", references=["https://x/1.png"])
    assert one["payload"]["image"] == "https://x/1.png"
    two = build_request("m", "p", references=["https://x/1.png", "https://x/2.png"])
    assert two["payload"]["image"] == ["https://x/1.png", "https://x/2.png"]


def test_image_cli_reads_the_gateway_reply():
    from images import TERMINAL_OK, outcome_url

    reply = {"status": TERMINAL_OK,
             "outcome": {"media_urls": [{"url": "https://storage/x.png"}]}}
    assert outcome_url(reply) == "https://storage/x.png"
    assert outcome_url({"status": TERMINAL_OK}) is None
    assert outcome_url({"outcome": {"media_urls": []}}) is None


def test_image_cli_uses_the_passthrough_route():
    """GoModel appends everything after /p/<provider>/ onto that base_url."""
    from images import endpoint_for

    prov = {"name": "demo-image",
            "probe_url": "https://console.example/api/v1/ie/requestqueue/apikey"}
    assert endpoint_for(prov, "http://localhost:8080", False, "requests") == \
        "http://localhost:8080/p/demo-image/requests"
    assert endpoint_for(prov, "http://localhost:8080/", False, "requests/abc") == \
        "http://localhost:8080/p/demo-image/requests/abc"
    # --direct skips the gateway and talks to the provider itself.
    assert endpoint_for(prov, None, True, "requests") == \
        "https://console.example/api/v1/ie/requestqueue/apikey/requests"


# --------------------------------------------------------------------------- #
# The real campaign in sync_config.py
# --------------------------------------------------------------------------- #

def test_gmi_image_campaign_is_configured():
    entry = PROVIDERS.get("gmi-image")
    assert entry, "gmi-image campaign entry is missing from sync_config.py"
    assert entry["media"] is True
    assert entry["api_key_env"] == "GMI_API_KEY"
    assert "console.gmicloud.ai" in entry["base_url"]
    assert any(m["id"] == "hy-image-v3.5-preview" for m in entry["models"])
    # Hy-Image is free only during the campaign window; an open-ended entry
    # would leave a paid media model in the gateway forever.
    assert entry["expires"]


def test_gmi_image_description_states_the_expiry_the_sync_enforces():
    """The description is what a dashboard and every client show; "expires" is
    what resolve_all_providers() acts on. When GMI extended the week by 7 days
    only one of the two was obvious to edit, so this pins them together."""
    entry = PROVIDERS["gmi-image"]
    assert entry["expires"] in entry["models"][0]["description"]


def test_a_hyphenated_provider_name_gets_an_underscored_key_env():
    """The convention, in one assertion: "ollama-cloud" → OLLAMA_CLOUD_API_KEY."""
    from providers import _key_env
    assert _key_env("ollama-cloud", None) == "OLLAMA_CLOUD_API_KEY"
    assert _key_env("ollama-cloud", "SOMETHING_ELSE") == "SOMETHING_ELSE"


def test_ollama_cloud_asks_for_the_key_env_the_convention_gives():
    """An `api_key_env` naming a variable nobody sets is not a cosmetic slip:
    sync_provider prints "… not set, skipping" and writes nothing, and the
    no-working-models path then purges the provider's existing entry out of
    config.yaml — so the provider disappears from the gateway and stays gone.
    Measured live: ollama-cloud was declared with OLLAMA_API_KEY while .env
    defines OLLAMA_CLOUD_API_KEY, and its block vanished from config.yaml."""
    from providers import resolve_provider
    entry = PROVIDERS["ollama-cloud"]
    assert "api_key_env" not in entry, \
        "let the {NAME_UPPER}_API_KEY convention name this one"
    resolved = resolve_provider("ollama-cloud", entry, {})
    assert resolved["key_env"] == "OLLAMA_CLOUD_API_KEY"
    assert resolved["gomodel_type"] == "openai"


def test_ollama_cloud_is_declared_openai_not_ollama():
    """`type: ollama` makes GoModel enrich the provider with its NATIVE
    /api/show, once per model, sequentially, inside one hardcoded 30 s
    deadline (deployed commit 0866628: ollama.go:206/:211 +
    registry_init.go:687/:728). Measured on this account: two bursts of
    `context deadline exceeded` WARN lines in the gateway log at
    09:30:13Z and 09:30:45Z, re-paid on every reload. `type: openai` costs
    the gateway one /v1/models list and one /v1/chat/completions forward —
    which is all modelfisher ever used from this provider anyway (our own
    fetch_models/probe path is identical for the two types). So this is a
    cost decision pinned as data, not a label preference."""
    assert PROVIDERS["ollama-cloud"]["type"] == "openai"
    assert PROVIDERS["ollama-cloud"]["base_url"] == "https://ollama.com/v1"


def test_gmi_image_resolves_only_while_the_campaign_runs(monkeypatch):
    """Both dates are written relative to today, because a test that asserts
    *today* sits inside the vendor's free week is a time bomb: GMI's Hy-Image
    week ended 2026-10-01, and this test started failing by itself afterwards."""
    real = dict(PROVIDERS)
    assert "gmi-image" in real

    def expiring(iso):
        return {k: (dict(v, expires=iso) if isinstance(v, dict) else v)
                for k, v in real.items()}

    today = dt.datetime.now(dt.timezone.utc).date()
    monkeypatch.setattr("providers.PROVIDERS",
                        expiring((today + dt.timedelta(days=1)).isoformat()))
    assert "gmi-image" in resolve_all_providers()

    monkeypatch.setattr("providers.PROVIDERS",
                        expiring((today - dt.timedelta(days=1)).isoformat()))
    assert "gmi-image" not in resolve_all_providers()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
