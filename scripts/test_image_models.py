#!/usr/bin/env python3
"""Tests for image-generation model detection and the `-image` model pools.

Until this feature modelfisher only ever caught *chat* models, and a generation
model was reachable solely by hand-declaring a whole media provider (`gmi-image`)
and calling it through GoModel's passthrough. Providers now report generation
models in their ordinary listings — Gemini's `gemini-3-pro-image`, Cloudflare's
`@cf/.../flux-1-schnell`, a proxy's `gpt-image-2` — so the sync has to see them.

Three rules, all of them the user's, hold this together:

1. **Detection reads output capability, not input.** A model that *accepts*
   images is a vision chat model and belongs in the `multimodal` VM; a model that
   *emits* images is a generation model and belongs to the image endpoint. The
   two are one substring apart, so every test here keeps both shapes in play.
2. **A generation model never joins a VM whose name does not end in `-image`.**
   GoModel does not enforce this for us — its docs are explicit that "modes and
   categories drive dashboard grouping only — routing never blocks on them", so
   `/v1/chat/completions` will happily forward an image model. The only guard is
   the one modelfisher builds.
3. **Free means free for the image too.** This is a free-tier fisher; a model
   with a non-zero image price must not be caught, or one draw through a VM
   would bill the account.

Run with: uv run python -m pytest scripts/test_image_models.py -v
"""

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import providers as p  # noqa: E402
from providers import is_image_model  # noqa: E402


class FakeResponse:
    """The smallest thing the fetchers need: a status and a JSON body."""

    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.text = ""

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise p.requests.exceptions.HTTPError(f"HTTP {self.status_code}",
                                                  response=self)


def patch_get(monkeypatch, payload):
    """Point `providers.requests.get` at one canned response, and say how often
    it was called so a test can prove a model was never probed over chat."""
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        return FakeResponse(payload)

    monkeypatch.setattr(p.requests, "get", fake_get)
    return calls


# --------------------------------------------------------------------------- #
# The predicate: one question, asked by every pool
# --------------------------------------------------------------------------- #

def test_a_model_that_emits_images_is_an_image_model():
    assert is_image_model({"id": "gemini-3-pro-image",
                           "output_modalities": ["text", "image"]}) is True


def test_a_model_that_only_accepts_images_is_a_chat_model():
    """The distinction the whole feature turns on: vision input is chat."""
    assert is_image_model({"id": "glm-4.6v-flash",
                           "input_modalities": ["text", "image"],
                           "output_modalities": ["text"]}) is False


def test_a_model_with_no_output_field_at_all_is_chat():
    """Every fetcher fills `output_modalities`, so an absent field means the
    caller did not normalize this dict — never guess it into a VM."""
    assert is_image_model({"id": "llama-3.1-8b"}) is False


def test_a_declared_mode_is_honoured_for_hardcoded_models():
    """sync_config.py is the one file a user edits, so a declared
    `metadata.modes` must classify without any listing to ask."""
    assert is_image_model({"id": "cogview-3-flash",
                           "metadata": {"modes": ["image_generation"]}}) is True


def test_the_mode_name_gomodel_documents_is_the_one_we_write():
    """`IMAGE_MODE` is what reaches config.yaml, and GoModel's metadata layer
    reads it; a typo would silently leave the model grouped as chat."""
    assert p.IMAGE_MODE == "image_generation"
    assert is_image_model({"id": "x", "metadata": {"modes": [p.IMAGE_MODE]}}) is True


def test_declared_text_output_does_not_get_overridden_by_a_name():
    """A provider that states its output modalities wins: a model called
    `image-captioner` that emits text is a chat model, and the ID heuristic
    must never say otherwise (GoModel's own last resort "claims nothing"
    when unsure — the same discipline applies when the provider is sure)."""
    assert is_image_model({"id": "image-captioner",
                            "output_modalities": ["text"]}) is False


# --------------------------------------------------------------------------- #
# Normalizing each provider's own shape into `output_modalities`
# --------------------------------------------------------------------------- #

def test_openrouter_reports_output_modalities_under_architecture(monkeypatch):
    calls = patch_get(monkeypatch, {"data": [{
        "id": "google/gemini-3-pro-image",
        "description": "Gemini 3 Pro Image",
        "architecture": {"input_modalities": ["text", "image"],
                         "output_modalities": ["image"]},
        "pricing": {"prompt": "0", "completion": "0"},
    }]})
    models = p._fetch_openai_compat("openai", "https://openrouter.ai/api/v1", "k", 5)
    assert is_image_model(models[0]) is True
    assert calls == ["https://openrouter.ai/api/v1/models"]


def test_a_proxy_reports_output_modalities_at_the_top_level(monkeypatch):
    patch_get(monkeypatch, {"data": [{
        "id": "gemini-3.1-flash-image",
        "input_modalities": ["text", "image"],
        "output_modalities": ["text", "image"],
    }]})
    models = p._fetch_openai_compat("openai", "https://api.navy/v1", "k", 5)
    got = models[0]
    assert is_image_model(got) is True
    # Input stays input: this model is also a vision chat model by its own words.
    assert got["input_modalities"] == ["text", "image"]


def test_supported_endpoint_types_name_the_image_endpoint(monkeypatch):
    """Some hosts (b.ai) declare capability as an endpoint list rather than as
    modalities — `image-generation` is the OpenAI endpoint's own name."""
    patch_get(monkeypatch, {"data": [{
        "id": "gpt-image-2",
        "object": "model",
        "supported_endpoint_types": ["image-generation", "openai", "anthropic"],
    }]})
    models = p._fetch_openai_compat("openai", "https://api.b.ai/v1", "k", 5)
    assert is_image_model(models[0]) is True


def test_a_text_only_endpoint_list_stays_chat(monkeypatch):
    patch_get(monkeypatch, {"data": [{
        "id": "deepseek-v3",
        "supported_endpoint_types": ["openai", "anthropic"],
    }]})
    assert is_image_model(p._fetch_openai_compat("openai", "https://x/v1", "k", 5)[0]) is False


def test_cloudflare_task_direction_is_read_not_matched(monkeypatch):
    """Cloudflare's `task` field names the direction: `Text-to-Image` generates,
    `Image-to-Text` is a vision chat model. A substring test on "image" would
    put both in the image pool — so the right-hand side is what counts."""
    def fake_get(url, headers=None, params=None, timeout=None):
        return FakeResponse({"success": True, "result": [
            {"name": "@cf/black-forest-labs/flux-1-schnell", "description": "fast",
             "task": {"name": "Text-to-Image"}, "tags": ["image"], "properties": []},
            {"name": "@cf/llava-hf/llava-1.5-7b-hf", "description": "describes",
             "task": {"name": "Image-to-Text"}, "tags": ["image"], "properties": []},
        ], "result_info": {"total_count": 2, "page": 1, "per_page": 100, "total_pages": 1}})

    monkeypatch.setattr(p.requests, "get", fake_get)
    models = p._fetch_cloudflare("https://api.cloudflare.com/client/v4/accounts/acc/ai/v1",
                                "k", 5)
    by_id = {m["id"]: m for m in models}
    assert is_image_model(by_id["@cf/black-forest-labs/flux-1-schnell"]) is True
    assert is_image_model(by_id["@cf/llava-hf/llava-1.5-7b-hf"]) is False


def test_gemini_names_its_image_models_with_no_modality_field(monkeypatch):
    """The native Gemini listing carries no output modality at all, so a name
    read is the only evidence — and it must not widen to `gemini-2.5-flash`."""
    patch_get(monkeypatch, {"models": [
        {"name": "models/gemini-3-pro-image", "description": "", "displayName": "",
         "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-2.5-flash", "description": "", "displayName": "",
         "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/imagen-3.0-generate-002", "description": "", "displayName": "",
         "supportedGenerationMethods": ["predict"]},
    ]})
    models = p._fetch_gemini("https://generativelanguage.googleapis.com/v1beta", "k", 5)
    by_id = {m["id"]: m for m in models}
    assert is_image_model(by_id["gemini-3-pro-image"]) is True
    assert is_image_model(by_id["imagen-3.0-generate-002"]) is True
    assert is_image_model(by_id["gemini-2.5-flash"]) is False


# --------------------------------------------------------------------------- #
# The name last resort, and where it must stop
# --------------------------------------------------------------------------- #

def test_a_name_is_read_for_a_listing_that_reports_nothing(monkeypatch):
    """A bare proxy serving `gpt-image-2` states no capability field, so the
    name is the only evidence available."""
    patch_get(monkeypatch, {"data": [{"id": "gpt-image-2"}]})
    models = p._fetch_openai_compat("openai", "https://api.proxy.test/v1", "k", 5)
    assert is_image_model(models[0]) is True


def test_a_plain_chat_id_is_not_read_as_a_generator(monkeypatch):
    patch_get(monkeypatch, {"data": [{"id": "deepseek-v3.2"}, {"id": "llama-3.2-11b-vision"}]})
    models = p._fetch_openai_compat("openai", "https://api.proxy.test/v1", "k", 5)
    assert [is_image_model(m) for m in models] == [False, False]


@pytest.mark.parametrize("model_id,expected", [
    # A family word anywhere in the id: these are only ever generators.
    ("google/imagen-3.0-generate-002", True),
    ("openai/dall-e-3", True),
    ("@cf/black-forest-labs/flux-1-schnell", True),
    ("stabilityai/stable-diffusion-3.5-large", True),
    # An image word that ENDS the name, version or preview qualifier after it.
    ("google/gemini-3-pro-image", True),
    ("google/gemini-2.0-flash-preview-image-generation", True),
    ("gpt-image-2:free", True),
    # A word that only says what the model talks ABOUT, or sits mid-name.
    ("image-captioner", False),
    ("gemini-2.5-flash", False),
    ("meta/llama-3.2-11b-vision-instruct", False),
    ("qwen2.5-vl-7b-instruct", False),
    ("openrouter/auto", False),
])
def test_the_name_last_resort_catches_generators_and_nothing_else(model_id, expected):
    assert p.name_says_image_generation(model_id) is expected


# --------------------------------------------------------------------------- #
# Keeping generators out of the chat pools
# --------------------------------------------------------------------------- #

CHAT_SHAPES = [
    {"id": "grok-4-fast", "input_modalities": ["text"], "output_modalities": ["text"],
     "pricing": {"prompt": "0", "completion": "0"}},
    {"id": "gemini-3-pro-image", "input_modalities": ["text", "image"],
     "output_modalities": ["text", "image"],
     "pricing": {"prompt": "0", "completion": "0"}},
    {"id": "glm-4.6v-flash", "input_modalities": ["text", "image"],
     "output_modalities": ["text"],
     "pricing": {"prompt": "0", "completion": "0"}},
]


@pytest.mark.parametrize("provider", ["openai", "gemini", "cloudflare", "groq",
                                      "openrouter", "navy", "zai"])
def test_filter_chat_drops_a_generator_whatever_the_provider(provider):
    """`filter_chat` is the one gate every flow passes through, so the rule
    lives there: an id with "image" in it is dropped even for a provider with
    no exclusion list of its own."""
    kept = [m["id"] for m in p.filter_chat(provider, CHAT_SHAPES)]
    assert kept == ["grok-4-fast", "glm-4.6v-flash"]


def test_a_model_that_chats_and_draws_still_leaves_the_chat_pools():
    """Gemini's image model answers text as well as pictures, and a vision chat
    model is kept — so the deciding fact is the OUTPUT, and it moves the model
    out of `free` and into `free-image` even when it could have stayed."""
    chat, images = p.split_models("navy", CHAT_SHAPES)
    assert [m["id"] for m in chat] == ["grok-4-fast", "glm-4.6v-flash"]
    assert [m["id"] for m in images] == ["gemini-3-pro-image"]


def test_split_models_hands_the_two_pools_over_without_overlap():
    """One cut, made in one function: a flow cannot probe for chat a model that
    the other half already claimed, and nothing is lost between the two."""
    chat, images = p.split_models("proxy", CHAT_SHAPES)
    ids = [m["id"] for m in chat] + [m["id"] for m in images]
    assert len(ids) == len(set(ids)) == len(CHAT_SHAPES)


# --------------------------------------------------------------------------- #
# Free means free for the image too
# --------------------------------------------------------------------------- #

def test_openrouter_priced_every_image_model_so_none_is_caught(monkeypatch):
    """Measured on a live listing: `google/gemini-3.1-flash-image` reports
    prompt 0.0000005, completion 0.000003, image_output 0.00006 — so OpenRouter
    contributes no free generator today, and the zero-price test that guards the
    account's credits must keep it that way."""
    patch_get(monkeypatch, {"data": [{
        "id": "google/gemini-3.1-flash-image",
        "architecture": {"input_modalities": ["text", "image"],
                         "output_modalities": ["image"]},
        "pricing": {"prompt": "0.0000005", "completion": "0.000003",
                    "image_output": "0.00006"},
    }]})
    listing = p._fetch_openai_compat("openai", "https://openrouter.ai/api/v1", "k", 5)
    chat, images = p.split_models("openrouter", listing)
    assert chat == [] and images == []


def test_an_openrouter_generator_is_caught_only_when_every_price_is_zero():
    free = {"id": "x/foo-image", "output_modalities": ["image"],
            "pricing": {"prompt": "0", "completion": "0", "image": "0",
                        "image_output": "0"}}
    billed = {"id": "x/bar-image", "output_modalities": ["image"],
              "pricing": {"prompt": "0", "completion": "0", "image_output": "0.00006"}}
    suffix = {"id": "x/baz-image:free", "output_modalities": ["image"]}
    kept = [m["id"] for m in p.filter_image_models("openrouter", [free, billed, suffix])]
    assert kept == ["x/foo-image"]
    # `suffix` states no price block at all: OpenRouter bills images, so
    # silence about a price is not evidence of a free one.


def test_a_price_of_minus_one_is_unknown_not_free():
    """OpenRouter reports "-1" for a price it does not publish (measured on its
    routers), and an unknown price on a metered endpoint is a reason to skip."""
    unknown = {"id": "openrouter/auto", "output_modalities": ["image"],
               "pricing": {"prompt": "-1", "completion": "-1", "image_output": "-1"}}
    assert p.filter_image_models("openrouter", [unknown]) == []


def test_a_pricing_block_that_names_no_image_price_says_nothing_about_a_draw():
    """All-zero prompt/completion is the *chat* free test. A draw is billed under
    `image` / `image_output`, and a block that states neither is silent about it —
    which this file's own rule already answers: silence about a price is not
    evidence of a free one."""
    chat_only = {"id": "x/qux-image", "output_modalities": ["image"],
                 "pricing": {"prompt": "0", "completion": "0"}}
    assert p.filter_image_models("openrouter", [chat_only]) == []
    named = dict(chat_only, pricing={**chat_only["pricing"], "image": "0"})
    assert [m["id"] for m in p.filter_image_models("openrouter", [named])] == ["x/qux-image"]


def test_a_malformed_pricing_block_cannot_abort_the_sync():
    """This predicate runs inside `split_models`, on the sync's main path, and
    sync.py catches nothing but KeyboardInterrupt: a provider that answers
    `"pricing": "0"` instead of an object used to raise AttributeError and end the
    whole run with no config written. Bad data is not free, and it is not fatal."""
    for bad in ("0", [], 0, None, "free"):
        model = {"id": "x/bad-image", "output_modalities": ["image"], "pricing": bad}
        assert p.filter_image_models("openrouter", [model]) == []
    chat, images = p.split_models("openrouter", [
        {"id": "x/bad-image", "output_modalities": ["image"], "pricing": "0"}])
    assert (chat, images) == ([], [])


def test_a_provider_that_publishes_no_pricing_is_trusted_like_the_no_probe_flow():
    """Splitting off the price test must not invent one: a proxy that states no
    pricing is caught exactly as its chat models already are."""
    bare = {"id": "gpt-image-2", "output_modalities": ["image"]}
    assert p.filter_image_models("navy", [bare]) == [bare]


# --------------------------------------------------------------------------- #
# Declaring a generator in config.yaml
# --------------------------------------------------------------------------- #

def test_a_caught_generator_is_declared_with_its_mode():
    """GoModel's allowlist checks the `model` field of an image request against
    the declared models, and its metadata layer reads `modes` to group the
    model — so the entry needs the mode, not just the id."""
    entry = p.model_config_entry({"id": "gpt-image-2", "description": "draws",
                                  "output_modalities": ["text", "image"]})
    assert entry["id"] == "gpt-image-2"
    assert entry["metadata"]["modes"] == [p.IMAGE_MODE]


def test_a_chat_entry_keeps_no_modes_block():
    assert "metadata" not in p.model_config_entry(
        {"id": "grok-4-fast", "output_modalities": ["text"]})


def test_a_declared_metadata_block_survives_the_stamp():
    """A user who already wrote a `pricing` block (or the mode itself) in
    sync_config.py must not lose it to our stamp."""
    entry = p.model_config_entry({
        "id": "hy-image-v3.5-preview",
        "metadata": {"modes": ["image_generation"],
                     "pricing": {"per_image": {"size:1024x1024": 0.0}}}})
    assert entry["metadata"]["pricing"] == {"per_image": {"size:1024x1024": 0.0}}
    assert entry["metadata"]["modes"] == [p.IMAGE_MODE]




# --------------------------------------------------------------------------- #
# The `-image` pools
# --------------------------------------------------------------------------- #

def drawn_config():
    """A config.yaml in the shape the sync writes: chat models bare, generators
    carrying the mode. Two providers serve the same generator (`nano-banana`) so
    the cross-provider rule has something to match, and one (`gmi-image`) is a
    passthrough media provider that must never be pooled."""
    return {
        "providers": {
            "gemini": {"type": "gemini", "models": [
                {"id": "gemini-2.5-flash", "description": "chat"},
                {"id": "gemini-3-pro-image", "description": "draws",
                 "metadata": {"modes": ["image_generation"]}},
                {"id": "nano-banana", "description": "draws",
                 "metadata": {"modes": ["image_generation"]}}]},
            "cloudflare": {"type": "openai", "api_key": "${X}", "models": [
                {"id": "@cf/meta/llama-3.1-8b-instruct", "description": "chat"},
                {"id": "@cf/black-forest-labs/nano-banana", "description": "draws",
                 "metadata": {"modes": ["image_generation"]}},
                {"id": "@cf/black-forest-labs/flux-1-schnell", "description": "draws",
                 "metadata": {"modes": ["image_generation"]}}]},
            "groq": {"type": "groq", "models": [
                {"id": "gpt-oss-120b", "description": "chat"}]},
            "gmi-image": {"type": "openai", "base_url": "https://console.gmicloud.ai/x",
                          "models": [{"id": "hy-image-v3.5-preview", "description": "draws",
                                      "metadata": {"modes": ["image_generation"]}}]},
        },
        "virtual_models": [
            {"source": "free", "description": "All free chat models from all providers",
             "strategy": "failover", "targets": [
                 {"model": "gemini/gemini-2.5-flash"},
                 {"model": "cloudflare/@cf/meta/llama-3.1-8b-instruct"}]},
            {"source": "gemini", "description": "All working gemini models",
             "strategy": "round_robin", "targets": [{"model": "gemini/gemini-2.5-flash"}]},
            {"source": "cloudflare", "description": "All working cloudflare models",
             "strategy": "round_robin",
             "targets": [{"model": "cloudflare/@cf/meta/llama-3.1-8b-instruct"}]},
            {"source": "gpt-oss-120b", "description": "[cross-provider] gpt-oss-120b across groq",
             "strategy": "round_robin", "targets": [{"model": "groq/gpt-oss-120b"}]},
        ],
    }


def sources(config):
    return [vm["source"] for vm in config["virtual_models"]]


def targets(config, source):
    for vm in config["virtual_models"]:
        if vm["source"] == source:
            return [t["model"] for t in vm["targets"]]
    return None


def test_every_pool_with_generators_gets_an_image_sibling():
    config = drawn_config()
    made = p.build_image_vms(config, verified_cache(config))
    assert "gemini-image" in sources(config)
    assert "cloudflare-image" in sources(config)
    assert "free-image" in sources(config)
    assert made >= 3


def test_a_sibling_holds_only_generators_of_its_own_pool():
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    assert targets(config, "gemini-image") == ["gemini/gemini-3-pro-image",
                                               "gemini/nano-banana"]
    assert targets(config, "cloudflare-image") == [
        "cloudflare/@cf/black-forest-labs/nano-banana",
        "cloudflare/@cf/black-forest-labs/flux-1-schnell"]


def test_the_free_image_pool_catches_every_provider():
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    # Providers in name order, so the list is the same whichever order the
    # registry happened to be written in.
    assert targets(config, "free-image") == [
        "cloudflare/@cf/black-forest-labs/nano-banana",
        "cloudflare/@cf/black-forest-labs/flux-1-schnell",
        "gemini/gemini-3-pro-image", "gemini/nano-banana"]


def test_a_provider_that_only_chats_gets_no_empty_sibling():
    """An empty virtual model is failover noise: `groq` has no generator, so
    `groq-image` must not exist at all."""
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    assert "groq-image" not in sources(config)


def test_a_passthrough_media_provider_is_never_pooled():
    """`gmi-image` is declared with `"media": True`: GoModel reaches it through
    /p/gmi-image/…, not /v1/images/generations, so naming it in an image VM
    would put a route the endpoint cannot serve next to ones it can."""
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    assert "gmi-image-image" not in sources(config)
    assert not any("gmi-image/" in m for vm in config["virtual_models"]
                   for m in [t["model"] for t in vm.get("targets") or []])


def test_a_pool_never_takes_a_declared_providers_own_name():
    """The collision `sync_config.py` actually ships: a provider `gmi` serving a
    generator wants the sibling `gmi-image`, and `gmi-image` is already a
    declared media provider — the name a person types for the passthrough
    (`modelfisher image --target gmi-image`). The images endpoint cannot reach that
    provider at all (its base_url is its own job queue), so a pool wearing the
    name would be a route that always fails. The provider wins; the generators
    stay reachable inside `free-image`, and the skip is printed."""
    config = drawn_config()
    config["providers"]["gmi"] = {
        "type": "openai", "base_url": "https://api.gmicloud.ai/v1", "models": [
            {"id": "gmi-chat", "description": "chat"},
            {"id": "hy-image-v3.5", "description": "draws",
             "metadata": {"modes": ["image_generation"]}}]}
    config["virtual_models"].append(
        {"source": "gmi", "description": "All working gmi models",
         "strategy": "round_robin", "targets": [{"model": "gmi/gmi-chat"}]})
    p.build_image_vms(config, verified_cache(config))
    assert "gmi-image" not in sources(config)
    assert "gmi/hy-image-v3.5" in targets(config, "free-image")
    assert p.image_pool_violations(config) == ([], [])


def test_the_provider_name_collision_is_reported_not_silent(capsys):
    """A pool that was refused is the one thing a user cannot see in
    config.yaml, so it has to be said: which name, whose it is, and where the
    generators went instead."""
    config = drawn_config()
    config["providers"]["gmi"] = {
        "type": "openai", "base_url": "https://api.gmicloud.ai/v1",
        "models": [{"id": "hy-image-v3.5", "description": "draws",
                    "metadata": {"modes": ["image_generation"]}}]}
    p.build_image_vms(config, verified_cache(config))
    out = capsys.readouterr().out
    assert "gmi-image" in out and "declared provider" in out


def test_a_provider_whose_name_ends_in_the_suffix_keeps_its_chat_vm():
    """`flux-image` is a provider, not a pool: the suffix is a naming rule for
    virtual models, and a real provider can carry it by accident. So three things
    follow, all from one rule (a declared provider's name is authoritative):
    `build_image_vms` writes no pool over it and its own chat VM survives the
    prune, `image_pool_violations` does not judge that VM as an image pool (a chat
    model in it is right, not an offender) — yet still reports a generator in it,
    because that name promises nothing the endpoint serves unless it is a pool."""
    config = drawn_config()
    config["providers"]["flux-image"] = {
        "type": "openai", "base_url": "https://flux.example/v1", "models": [
            {"id": "flux-chat", "description": "chat"}]}
    config["virtual_models"].append(
        {"source": "flux-image", "description": "All working flux-image models",
         "strategy": "round_robin",
         "targets": [{"model": "flux-image/flux-chat"}]})
    p.build_image_vms(config, verified_cache(config))
    assert "flux-image" in sources(config)          # not pruned as a stale pool
    assert "flux-image-image" not in sources(config)
    assert p.image_pool_violations(config) == ([], [])
    # The same VM, now holding a generator, is an offender in the other direction.
    config["providers"]["flux-image"]["models"].append(
        {"id": "flux-dev", "description": "draws",
         "metadata": {"modes": ["image_generation"]}})
    vm = next(v for v in config["virtual_models"] if v["source"] == "flux-image")
    vm["targets"].append({"model": "flux-image/flux-dev"})
    in_chat, _ = p.image_pool_violations(config)
    assert ("flux-image", "flux-image/flux-dev") in in_chat


def test_a_generator_shared_by_two_providers_gets_a_cross_image_pool():
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    assert targets(config, "nano-banana-image") == [
        "cloudflare/@cf/black-forest-labs/nano-banana", "gemini/nano-banana"]


def test_a_cross_chat_pool_with_no_generator_twin_gets_none():
    """`gpt-oss-120b` is a chat family: its sibling would be a pool of unrelated
    generators wearing its name."""
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    assert "gpt-oss-120b-image" not in sources(config)


def test_siblings_are_round_robin_because_the_images_endpoint_has_no_failover():
    """Docs, advanced/images-api: no failover, guardrails or caching on this
    route — so a strategy of `failover` would promise a retry that never
    happens, while round_robin at least spreads the draws across providers."""
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    for vm in config["virtual_models"]:
        if vm["source"].endswith("-image"):
            assert vm["strategy"] == "round_robin", vm["source"]


def test_a_sibling_is_pruned_when_the_generator_disappears():
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    assert "gemini-image" in sources(config)
    config["providers"]["gemini"]["models"] = [
        {"id": "gemini-2.5-flash", "description": "chat"}]
    p.build_image_vms(config, verified_cache(config))
    assert "gemini-image" not in sources(config)
    assert "nano-banana-image" not in sources(config)   # now one provider only
    assert "cloudflare-image" in sources(config)


def test_the_invariant_holds_on_a_finished_build():
    """The user's rule, stated as a check: a finished build violates neither
    direction — no generator sits in a VM whose name does not end in `-image`,
    and no `-image` VM holds a model that cannot draw."""
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    assert p.image_pool_violations(config) == ([], [])


def test_the_invariant_names_an_offender_it_find_one():
    config = drawn_config()
    config["virtual_models"].append({
        "source": "free", "description": "x", "strategy": "round_robin",
        "targets": [{"model": "gemini/gemini-3-pro-image"}]})
    in_chat, _ = p.image_pool_violations(config)
    assert ("free", "gemini/gemini-3-pro-image") in in_chat


def test_cross_provider_pools_leave_generators_out():
    """`build_cross_provider_vms` reads the same declared models, so it must ask
    the same question — or a generator that two providers serve would land in a
    chat VM named after its own id."""
    config = drawn_config()
    config["virtual_models"] = []
    p.build_cross_provider_vms(config)
    for vm in config["virtual_models"]:
        if not vm["source"].endswith("-image"):
            for t in vm["targets"]:
                assert "nano-banana" not in t["model"] and "flux" not in t["model"], vm["source"]


# --------------------------------------------------------------------------- #
# The other direction: an `-image` pool may hold nothing but generators
# --------------------------------------------------------------------------- #

def test_the_invariant_reads_both_directions():
    """`build_image_vms` is not the only writer of a VM's targets, so the rule
    needs checking from both sides: a generator out of an image pool, and a
    chat model inside one — the second reaches /v1/images/generations and fails
    there just as surely as the first reaches chat and fails there."""
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    assert p.image_pool_violations(config)[1] == []
    targets = next(vm for vm in config["virtual_models"]
                   if vm["source"] == "gemini-image")
    targets["targets"].append({"model": "gemini/gemini-2.5-flash"})
    assert p.image_pool_violations(config)[1] == [
        ("gemini-image", "gemini/gemini-2.5-flash")]


def test_a_benchmark_widening_pass_never_pours_chat_into_an_image_pool():
    """The bug this regression was written for, found by reading the live
    config: `aa-intelligence-image` *parses* as a benchmark ranking
    ("aa", "intelligence-image"), so a pass that asks only "is this a benchmark
    VM?" appends the whole `free` chat list to a pool meant for the images
    endpoint. `VM_FALLBACK_APPEND` is exactly that pass."""
    import benchmarks as b
    config = drawn_config()
    config["virtual_models"].append({
        "source": "aa-intelligence", "description": "aa intelligence",
        "strategy": "failover",
        "targets": [{"model": "gemini/gemini-2.5-flash"},
                    {"model": "gemini/gemini-3-pro-image"}]})
    p.build_image_vms(config, verified_cache(config))
    pool = next(vm for vm in config["virtual_models"]
                if vm["source"] == "aa-intelligence-image")
    before = [t["model"] for t in pool["targets"]]
    assert before == targets(config, "gemini-image")   # same provider, same set
    with patch("benchmarks.VM_FALLBACK_APPEND", ["free"]), \
         patch("benchmarks.BENCHMARKS", {"aa": {}}):
        results = b.append_fallback_vms(config)
    assert "aa-intelligence" in results
    assert "aa-intelligence-image" not in results, results
    assert [t["model"] for t in pool["targets"]] == before


def test_a_benchmark_target_map_offers_neither_a_generator_nor_an_image_pool():
    """`build_target_map` is where a benchmark finds what to rank, so it is where
    a generator must be invisible: a match puts its value into an `aa-*` chat VM.
    Two shapes reach it — the declared model, and the cross-provider `-image`
    pool, whose description carries the very marker this function selects on."""
    import benchmarks as b
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    assert "nano-banana-image" in sources(config)      # the marker-carrying pool
    tm = b.build_target_map(config)
    assert "gemini/gemini-2.5-flash" in tm.values()    # the chat half is intact
    generators = {f"{name}/{mid}"
                  for name, models in p.declared_image_models(config).items()
                  for mid in models}
    assert not set(tm.values()) & generators, tm
    assert not [t for t in tm.values() if t.endswith(p.IMAGE_SUFFIX)], tm


def test_an_image_pool_is_never_reranked_or_switched_to_failover():
    """A pool named after a benchmark is skipped by `_is_benchmark_vm`, but
    `free-image` and `gemini-image` are ordinary list VMs — and the images
    endpoint documents no failover, so `VM_STRATEGY_DEFAULT` there would write a
    promise the route cannot keep."""
    import benchmarks as b
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    ranked = {"aa-coding": ["gemini/gemini-3-pro-image", "gemini/gemini-2.5-flash",
                            "gemini/nano-banana"]}
    with patch("benchmarks.VM_BENCHMARK_RANKING", {}), \
         patch("benchmarks.VM_RANKING_DEFAULT", "aa-coding"), \
         patch.dict(os.environ, {"AA_API_KEY": "k"}):
        applied = b.apply_vm_rankings(config, ranked)
    assert not [name for name in applied if str(name).endswith(p.IMAGE_SUFFIX)], applied
    for vm in config["virtual_models"]:
        if str(vm.get("source", "")).endswith(p.IMAGE_SUFFIX):
            assert vm["strategy"] == "round_robin", vm["source"]


# --------------------------------------------------------------------------- #
# Chat clients are never offered a generator
# --------------------------------------------------------------------------- #

def test_goose_never_gets_an_image_model_or_an_image_pool():
    """Goose sends chat requests, so `gemini-image` in its list is a provider
    entry whose very first call fails — the same reason media and client-only
    providers were already kept out."""
    import agents
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    ids = agents.collect_model_ids(config)
    assert "gemini/gemini-2.5-flash" in ids
    assert "gemini" in ids and "free" in ids
    assert not any(mid.endswith(p.IMAGE_SUFFIX) for mid in ids), ids
    assert "gemini/gemini-3-pro-image" not in ids
    assert "cloudflare/@cf/black-forest-labs/flux-1-schnell" not in ids


def test_opencode_never_gets_an_image_model_or_an_image_pool():
    import agents
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    provider = agents.build_gomodel_provider(config)
    listed = set(provider["models"])
    assert "groq/gpt-oss-120b" in listed or "cloudflare/@cf/meta/llama-3.1-8b-instruct" in listed
    assert not any(mid.endswith(p.IMAGE_SUFFIX) for mid in listed), listed
    assert not any(p.name_says_image_generation(mid.split("/", 1)[-1])
                   for mid in listed), listed


# --------------------------------------------------------------------------- #
# Drawing through the gateway's image endpoint
# --------------------------------------------------------------------------- #

import base64

import images as img_mod  # noqa: E402


def gateway_config():
    """The written config.yaml of a sync that caught generators: `free-image` and
    one pool per serving provider, plus the declared models themselves."""
    config = drawn_config()
    p.build_image_vms(config, verified_cache(config))
    return config


def verified_pair():
    """(config, cache) exactly as `images.py main()` hands them over: the config a
    sync wrote, plus the draws that earned those pools a place in it."""
    config = gateway_config()
    return config, verified_cache(config)


def choose_args(media=None):
    """(config, media, cache) for `choose_target`: a config whose generators all
    have a proven draw on record, and no media providers unless the test names
    some. `images.py main()` loads the cache and passes it down; a test that
    omitted it would be reading this machine's real probe_cache.json."""
    config = gateway_config()
    return config, media or {}, verified_cache(config)


def test_a_gateway_target_is_a_name_the_cli_can_be_typed_to():
    targets = img_mod.gateway_targets(*verified_pair())
    assert set(targets) >= {"free-image", "gemini-image", "cloudflare-image",
                            "nano-banana-image", "gemini/gemini-3-pro-image",
                            "cloudflare/@cf/black-forest-labs/flux-1-schnell"}


def test_a_media_provider_is_never_offered_on_the_image_endpoint():
    """`gmi-image`'s base_url is its own job queue: /v1/images/generations would
    forward an OpenAI-shaped body to an API that does not speak it."""
    targets = img_mod.gateway_targets(*verified_pair())
    assert not any("gmi-image" in name for name in targets)


def test_the_gateway_request_is_openai_shaped():
    """Docs, advanced/images-api: `model` and `prompt` are required and every
    other field is forwarded to the provider verbatim."""
    body = img_mod.build_gateway_request("free-image", "a fox in snow",
                                        size="1024x1536", seed=7)
    assert body == {"model": "free-image", "prompt": "a fox in snow",
                    "size": "1024x1536", "seed": 7}


def test_an_absent_option_is_not_sent_as_null():
    body = img_mod.build_gateway_request("free-image", "a fox")
    assert body == {"model": "free-image", "prompt": "a fox"}


def test_the_image_endpoint_url_is_the_documented_route():
    assert img_mod.generations_url("http://localhost:8080") == \
        "http://localhost:8080/v1/images/generations"


def test_an_openai_reply_urls_and_base64_are_both_read():
    assert img_mod.reply_image_url({"data": [{"url": "https://x/1.png"}]}) == \
        ("https://x/1.png", None)
    url, b64 = img_mod.reply_image_url({"data": [{"b64_json": "aGVsbG8="}]})
    assert url is None and b64 == "aGVsbG8="


def test_a_gmi_reply_is_still_read_by_the_same_function():
    """One function, two shapes: the passthrough answer is the provider's own
    JSON, and the CLI must save a picture from either route."""
    reply = {"status": "success", "outcome": {"media_urls": [{"url": "https://g/1.png"}]}}
    assert img_mod.reply_image_url(reply) == ("https://g/1.png", None)


def test_a_stream_is_refused_before_it_is_sent():
    """Docs: `stream: true` on the images endpoints answers 400 — so the CLI does
    not offer it."""
    assert "stream" not in img_mod.build_gateway_request("free-image", "a fox")


def test_a_local_reference_needs_the_edits_route_not_this_one():
    """/v1/images/generations is JSON: it can name a reference by URL, which the
    provider then fetches. A file on this disk is the multipart
    /v1/images/edits idea, and quietly dropping it would draw a different
    picture than the one asked for — so this refuses instead."""
    with pytest.raises(SystemExit) as excinfo:
        img_mod.draw_through_gateway("free-image", "a fox", references=["/tmp/r.png"],
                                     gateway="http://localhost:8080", timeout=5,
                                     key="master", post=lambda *a, **k: {})
    assert "edits" in str(excinfo.value)


def test_a_reference_is_sent_as_an_openai_input_reference(tmp_path, monkeypatch):
    """An image model that takes pictures in (measured: `gemini-3-pro-image`
    reports text+image INPUT as well) is still reached on this endpoint, so a
    http(s) reference goes out as OpenAI's `image` field. A local file path
    cannot: that is the edits endpoint's multipart job."""
    sent = {}

    def fake_post(url, headers, body, timeout):
        sent.update(url=url, headers=headers, body=body)
        return {"data": [{"b64_json": base64.b64encode(b"fakepng").decode()}]}

    path = img_mod.draw_through_gateway(
        "gemini/gemini-3-pro-image", "a fox", references=["https://in/r.png"],
        gateway="http://localhost:8080", timeout=5, post=fake_post,
        out=str(tmp_path / "fox.png"), key="master")
    assert sent["body"]["image"] == "https://in/r.png"
    assert sent["body"]["model"] == "gemini/gemini-3-pro-image"
    assert sent["url"].endswith("/v1/images/generations")
    assert sent["headers"]["Authorization"] == "Bearer master"
    assert path.endswith("fox.png")
    # An inline reply is written straight out: no second fetch to a URL that may
    # expire before a slow client gets to it.
    assert (tmp_path / "fox.png").read_bytes() == b"fakepng"


def test_the_default_target_prefers_an_image_pool_over_a_media_provider():
    """The point of the feature: with detected generators configured, a bare
    `modelfisher image "…"` uses the real endpoint, not the beta passthrough."""
    kind, name = img_mod.choose_target(SimpleNamespace(target=None, provider=None,
                                                      model=None),
                                       *choose_args())
    assert (kind, name) == ("pool", "free-image")


def test_a_named_provider_target_resolves_to_its_image_pool():
    kind, name = img_mod.choose_target(SimpleNamespace(target="gemini", provider=None,
                                                       model=None),
                                       *choose_args())
    assert (kind, name) == ("pool", "gemini-image")


def test_a_media_provider_wins_its_own_name_even_against_a_stale_pool():
    """`build_image_vms` refuses to name a pool after a provider, but a
    config.yaml written before that guard can still hold a `gmi-image` pool — and
    the name a person types must keep meaning the route that actually works. The
    passthrough answers for gmi-image; /v1/images/generations cannot reach it."""
    config = gateway_config()
    config["virtual_models"].append(
        {"source": "gmi-image", "description": "stale pool", "strategy": "round_robin",
         "targets": [{"model": "gemini/gemini-3-pro-image"}]})
    assert "gmi-image" in img_mod.gateway_targets(config, verified_cache(config))      # the trap is really set
    kind, name = img_mod.choose_target(SimpleNamespace(target="gmi-image", provider=None,
                                                        model=None),
                                       config, {"gmi-image": {"base_url": "https://x"}}, verified_cache(config))
    assert (kind, name) == ("media", "gmi-image")


def test_an_unknown_target_is_named_back_with_what_exists():
    with pytest.raises(SystemExit) as excinfo:
        img_mod.choose_target(SimpleNamespace(target="nope", provider=None, model=None),
                              *choose_args())
    message = str(excinfo.value)
    assert "nope" in message and "free-image" in message


# --------------------------------------------------------------------------- #
# Every typed option means what it says; every failure is a named one
# --------------------------------------------------------------------------- #

class CliResponse:
    """The sliver of `requests.Response` these tests need."""

    def __init__(self, status_code=200, payload=None, text="", url="https://x/1"):
        self.status_code, self._payload, self.text, self.url = status_code, payload, text, url

    def json(self):
        if self._payload is None:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return self._payload


MEDIA_PROV = {"name": "gmi-image", "probe_url": "https://api.x/api/v1",
              "key_env": "GMI_API_KEY"}


def test_a_seed_of_zero_is_a_seed():
    """0 is a value a person types to pin a run. `if seed:` threw it away, so the
    draw was unseeded while the command reported success — and the gateway route
    already got it right (`if seed is not None`), so the two routes disagreed."""
    assert img_mod.build_request("hy-image-v3.5", "a fox", seed=0)["payload"]["seed"] == 0
    assert "seed" not in img_mod.build_request("hy-image-v3.5", "a fox")["payload"]
    assert img_mod.build_gateway_request("free-image", "a fox", seed=0)["seed"] == 0


def test_a_non_json_answer_is_reported_not_raised(monkeypatch):
    """A gateway behind a proxy that answers 200 with an HTML splash (a captive
    login, a soft error page) used to surface as a JSONDecodeError traceback out
    of the CLI."""
    monkeypatch.setattr(img_mod, "requests", SimpleNamespace(
        post=lambda url, **kw: CliResponse(200, text="<html>sign in</html>")))
    with pytest.raises(SystemExit) as excinfo:
        img_mod.post_json("https://x/requests", {}, {}, 5)
    assert "not JSON" in str(excinfo.value) and "sign in" in str(excinfo.value)


def test_a_failed_poll_is_reported_with_its_status(monkeypatch):
    """The poll ignored the GET's status and called `pr.json()` raw, so a 401 from
    the provider became a traceback instead of the answer it was."""
    seen = []

    def fake_post(url, **kw):
        seen.append(("POST", url))
        return CliResponse(200, {"status": "queued", "request_id": "r1"})

    def fake_get(url, **kw):
        seen.append(("GET", url))
        return CliResponse(401, text="invalid key")

    monkeypatch.setattr(img_mod, "requests", SimpleNamespace(post=fake_post, get=fake_get))
    monkeypatch.setenv("GOMODEL_MASTER_KEY", "master")
    with pytest.raises(SystemExit) as excinfo:
        img_mod.generate(MEDIA_PROV, "hy-image-v3.5", "a fox", size=None, seed=None,
                         references=[], gateway="http://localhost:8080",
                         direct=False, timeout=5, poll_interval=0)
    assert "401" in str(excinfo.value)
    assert ("GET", "http://localhost:8080/p/gmi-image/requests/r1") in seen


def test_the_wait_line_says_what_it_actually_waited_for(monkeypatch):
    """"still queued after 180s" blamed the polling for time the submit itself
    spent, because the budget was printed rather than the elapsed wait."""
    monkeypatch.setattr(img_mod, "requests", SimpleNamespace(
        post=lambda url, **kw: CliResponse(200, {"status": "queued", "request_id": "r1"}),
        get=lambda url, **kw: CliResponse(200, {"status": "queued", "request_id": "r1"})))
    monkeypatch.setenv("GOMODEL_MASTER_KEY", "master")
    with pytest.raises(SystemExit) as excinfo:
        img_mod.generate(MEDIA_PROV, "hy-image-v3.5", "a fox", size=None, seed=None,
                         references=[], gateway="http://localhost:8080",
                         direct=False, timeout=1, poll_interval=0)
    assert "of the 1s --timeout budget" in str(excinfo.value)


def test_a_local_reference_is_refused_on_the_passthrough_too():
    """The gateway route checked that a reference is a URL and this one did not,
    so `--reference fox.png --target gmi-image` sent a path GMI cannot read and
    answered later with its own opaque error."""
    with pytest.raises(SystemExit) as excinfo:
        img_mod.generate(MEDIA_PROV, "hy-image-v3.5", "a fox", size=None, seed=None,
                         references=["/tmp/r.png"], gateway="http://localhost:8080",
                         direct=False, timeout=5)
    assert "edits" in str(excinfo.value)


def test_out_naming_a_directory_is_refused(tmp_path):
    with pytest.raises(SystemExit) as excinfo:
        img_mod.target_path(str(tmp_path))
    assert "is a directory" in str(excinfo.value)


def test_out_under_a_path_that_is_a_file_is_refused(tmp_path):
    (tmp_path / "fox").write_text("a file, not a folder")
    with pytest.raises(SystemExit) as excinfo:
        img_mod.target_path(str(tmp_path / "fox" / "out.png"))
    assert "not a directory" in str(excinfo.value)


def test_out_makes_a_missing_parent_dir(tmp_path):
    dest = img_mod.target_path(str(tmp_path / "sub" / "dirs" / "fox.png"))
    assert os.path.isdir(os.path.dirname(dest))


def test_a_ragged_provider_reply_is_read_without_an_attribute_error():
    """`outcome` is the provider's own field: a queued answer states it as a
    string, and the reader used to crash on `.get` instead of reporting no image."""
    assert img_mod.reply_image_url({"outcome": "queued"}) == (None, None)
    assert img_mod.reply_image_url({"outcome": {"media_urls": [5]}}) == (None, None)
    assert img_mod.reply_image_url(
        {"outcome": {"media_urls": ["https://g/2.png"]}}) == ("https://g/2.png", None)


def test_json_prints_the_reply_on_the_gateway_route_too(tmp_path, capsys):
    """`--json` was honoured on the passthrough branch only, so the flag silently
    did nothing for the route the feature is about."""
    reply = {"data": [{"b64_json": base64.b64encode(b"png").decode()}],
             "provider": "gemini"}
    img_mod.draw_through_gateway("free-image", "a fox", gateway="http://localhost:8080",
                                 timeout=5, key="k", out=str(tmp_path / "f.png"),
                                 show_reply=True, post=lambda *a, **kw: reply)
    printed = capsys.readouterr().out
    assert '"provider": "gemini"' in printed


def test_model_without_a_target_is_refused_rather_than_defaulted():
    """A bare model id names no provider, so the command used to answer by
    drawing from `free-image` while the user believed they had pinned one model."""
    with pytest.raises(SystemExit) as excinfo:
        img_mod.choose_target(SimpleNamespace(target=None, provider=None,
                                             model="gemini-3-pro-image"),
                              *choose_args())
    assert "--target" in str(excinfo.value)


def test_a_provider_plus_a_model_names_that_model_not_the_pool():
    """`--target gemini` alone means the pool, but with a `--model` it means one
    model — and the pool reading came first, so the option was dropped quietly."""
    kind, name = img_mod.choose_target(SimpleNamespace(target="gemini", provider=None,
                                                       model="gemini-3-pro-image"),
                                       *choose_args())
    assert (kind, name) == ("model", "gemini/gemini-3-pro-image")


def test_a_model_that_was_never_caught_is_named_as_uncaught():
    with pytest.raises(SystemExit) as excinfo:
        img_mod.choose_target(SimpleNamespace(target="gemini", provider=None,
                                             model="nope"),
                              *choose_args())
    message = str(excinfo.value)
    assert "gemini/nope" in message and "gemini/gemini-3-pro-image" in message


def test_a_refused_connection_is_reported_as_one_line(monkeypatch):
    """The most common live failure of all: `--gateway http://localhost:8080` from
    inside `docker compose run`, where the gateway answers to `gomodel`. That came
    back as a requests traceback with the fix inside it, and no hint of the flag
    that was wrong."""
    import requests

    def boom(url, **kw):
        raise requests.exceptions.ConnectionError(
            "HTTPConnectionPool(host='localhost', port=8080): Max retries exceeded")

    monkeypatch.setattr(img_mod.requests, "post", boom)
    with pytest.raises(SystemExit) as excinfo:
        img_mod.send("post", "http://localhost:8080/v1/images/generations")
    message = str(excinfo.value)
    assert "ConnectionError" in message and "/v1/images/generations" in message


def test_a_failed_download_hands_the_hosted_url_back(tmp_path, monkeypatch):
    """A draw costs quota and takes a minute: losing it to a broken write, in a
    traceback that names nothing, is the worst outcome this CLI can produce."""
    import requests

    class TornStream:
        status_code = 200

        def iter_content(self, size):
            raise requests.exceptions.ChunkedEncodingError("peer closed connection")

    monkeypatch.setattr(img_mod, "send", lambda method, url, **kw: TornStream())
    with pytest.raises(SystemExit) as excinfo:
        img_mod.save("https://hosted/1.png", str(tmp_path / "fox.png"))
    assert "https://hosted/1.png" in str(excinfo.value)


def test_a_download_that_answers_404_is_named(tmp_path, monkeypatch):
    class Gone:
        status_code = 404
        text = "no such request"

    monkeypatch.setattr(img_mod, "send", lambda method, url, **kw: Gone())
    with pytest.raises(SystemExit) as excinfo:
        img_mod.save("https://hosted/gone.png", str(tmp_path / "fox.png"))
    assert "404" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# Verification: a generator joins a pool only when it has actually drawn.
#
# Measured 2026-10-09 against this account's own gateway, on the 19 generators the
# pools held: every one of them refused.
#
#   gemini/gemini-2.5-flash-image  429 "generate_content_free_tier_requests,
#                                    limit: 0 … check your plan and billing details"
#   bai/gpt-image-2                400 "credit insufficient balance: balance=0
#                                    required=107056"
#   cloudflare/@cf/…flux-1-schnell 400 "{"code":7000,"message":"No route for that URI"}"
#
# and `probe_cache.json` carried **zero** image verdicts, so none had ever been
# tested. Two defects made that possible, and each has a test below:
#
#   - the verdict was an HTTP status. A Google 400/503 counted as "free" (the chat
#     quirk), and a 200 from a route that returns text would have passed too,
#     because nothing read the body for a picture.
#   - the probe went to the provider's own API, not to the gateway route the
#     config actually uses — so "the upstream can draw" pooled a generator GoModel
#     cannot serve at all (that is exactly what Cloudflare is).
# --------------------------------------------------------------------------- #

GEMINI_PAYWALL = ("You exceeded your current quota, please check your plan and "
                  "billing details. Quota exceeded for metric: "
                  "generativelanguage.googleapis.com/generate_content_free_tier_requests, "
                  "limit: 0, model: gemini-2.5-flash-preview-image")
BAI_PAYWALL = ('{"error":{"code":"insufficient_user_quota","message":"credit '
               'insufficient balance: balance=0 required=107056","provider":"bai",'
               '"type":"invalid_request_error"}}')
CF_NO_ROUTE = ('{"error":{"code":null,"message":"{\\"success\\":false,\\"errors\\":'
               '[{\\"code\\":7000,\\"message\\":\\"No route for that URI\\"}],'
               '\\"result\\":null}","provider":"cloudflare"}}')


def verified_cache(config):
    """A probe cache holding a fresh passing draw for every declared generator.

    The pooling tests above are about *which* pools a generator lands in, so they
    run with the evidence already in hand. TestImageVerificationGate is about the
    evidence itself, and passes an empty cache instead.
    """
    cache = {"version": 1, "entries": {}}
    for name, prov in config["providers"].items():
        for m in prov.get("models") or []:
            if p.is_image_model(m):
                p.record_image_verdict(cache, name, m["id"], drew=True, status=200)
    return cache


def empty_cache():
    return {"version": 1, "entries": {}}


class Post:
    """A canned `requests.post` answer that also records what was sent.

    `json()` parses `text` when no object was handed over, because that is what
    `requests` does — and the measured refusal bodies are JSON, so a fixture that
    answered `{}` for them would hide whatever the reader does with the body.
    """

    def __init__(self, payload=None, status=200, text=""):
        self._payload = payload
        self.status_code = status
        self.text = text or (json.dumps(payload) if payload is not None else "")

    def json(self):
        if self._payload is not None:
            return self._payload
        return json.loads(self.text)


def patch_post(monkeypatch, responses):
    """Answer draws from a list (the last one repeats) and record the calls."""
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None, **kw):
        calls.append({"url": url, "headers": headers or {}, "json": json or {},
                      "timeout": timeout})
        return responses[min(len(calls) - 1, len(responses) - 1)]

    monkeypatch.setattr(p.requests, "post", fake_post)
    return calls


class TestImageVerificationGate:

    def test_a_drawn_picture_is_the_only_pass(self, monkeypatch):
        """200 with a URL in `data[]` — the one answer that means "it draws"."""
        answers = Post({"created": 1, "data": [{"url": "https://hosted/1.png"}]})
        calls = patch_post(monkeypatch, [answers])
        result = p.draw_once("gemini", "gemini-3-pro-image", gateway="http://g:8080",
                             key="k", timeout=30)
        assert result.status == p.ProbeResult.OK
        assert calls[0]["json"]["model"] == "gemini/gemini-3-pro-image"

    def test_a_200_that_carries_no_picture_is_not_a_pass(self, monkeypatch):
        """A route that answers 200 with an empty reply is not evidence of a
        generator — the old status-only verdict called that a working image model."""
        for payload in ({"data": []}, {"data": [{"url": None}]}, {}, {"outcome": "queued"}):
            calls = patch_post(monkeypatch, [Post(payload)])
            result = p.draw_once("gemini", "x-image", gateway="http://g:8080",
                                 key="k", timeout=30)
            assert result.status != p.ProbeResult.OK, payload
            assert "no image" in str(result.reason)
        assert len(calls) == 1, "a reply with no picture must not be retried into a bill"

    def test_the_gemini_zero_quota_answer_is_not_free(self, monkeypatch):
        """The bug the user named: `limit: 0` is a paywall, and the chat 429 rule
        ("free but quota spent, keep it") read it as a spent allowance."""
        answers = Post(status=429, text=GEMINI_PAYWALL)
        patch_post(monkeypatch, [answers])
        result = p.draw_once("gemini", "gemini-2.5-flash-image",
                             gateway="http://g:8080", key="k", timeout=30)
        assert not result.is_free
        assert result.status == p.ProbeResult.FAILED

    def test_an_insufficient_balance_refusal_is_not_a_pass(self, monkeypatch):
        answers = Post(status=400, text=BAI_PAYWALL)
        patch_post(monkeypatch, [answers])
        result = p.draw_once("bai", "gpt-image-2", gateway="http://g:8080",
                             key="k", timeout=30)
        assert result.status == p.ProbeResult.FAILED
        assert "balance" in str(result.reason)

    def test_a_gateway_with_no_route_for_the_provider_is_not_a_pass(self, monkeypatch):
        """Cloudflare's generators may draw on Cloudflare; the gateway cannot reach
        them, and the pool is a list of calls the gateway will make."""
        answers = Post(status=400, text=CF_NO_ROUTE)
        patch_post(monkeypatch, [answers])
        result = p.draw_once("cloudflare", "@cf/black-forest-labs/flux-1-schnell",
                             gateway="http://g:8080", key="k", timeout=30)
        assert result.status == p.ProbeResult.FAILED

    def test_a_refusal_is_recorded_as_the_sentence_not_the_wrapper(self, monkeypatch):
        """What the cache stores is what a person later reads, so it has to be the
        host's own words.

        Measured 2026-10-09: GoModel forwards a provider's error as the `message`
        *string* of its own error object, so the sentence is two layers down. A
        single read lands on the wrapper, which is why `modelfisher image --list`
        first printed 10 lines of escaped JSON where it should have said
        "No route for that URI". A body with no message to find is kept whole
        rather than turned into "{}".
        """
        patch_post(monkeypatch, [Post(status=400, text=CF_NO_ROUTE)])
        result = p.draw_once("cloudflare", "@cf/leonardo/phoenix-1.0",
                             gateway="http://g:8080", key="k", timeout=30)
        assert result.reason == "No route for that URI"

        patch_post(monkeypatch, [Post(status=400, text=BAI_PAYWALL)])
        result = p.draw_once("bai", "gpt-image-2", gateway="http://g:8080",
                             key="k", timeout=30)
        assert result.reason == ("credit insufficient balance: balance=0 "
                                 "required=107056")

        # A 500 from a proxy that answered HTML, not JSON: nothing to extract, so
        # the bytes are the evidence and stay.
        patch_post(monkeypatch, [Post(status=500, text="<html>Bad Gateway</html>")])
        result = p.draw_once("bai", "gpt-image-2", gateway="http://g:8080",
                             key="k", timeout=30)
        assert result.reason == "<html>Bad Gateway</html>"

    def test_verdict_message_reads_a_body_recorded_whole(self):
        """Old caches hold the raw body (`record_image_verdict` truncated it at 500
        chars, which could cut the JSON in half). Reading them must not need a
        re-draw of every model."""
        assert p.verdict_message(CF_NO_ROUTE) == "No route for that URI"
        assert p.verdict_message(GEMINI_PAYWALL).startswith("You exceeded your current quota")
        assert p.verdict_message("<html>Bad Gateway</html>") == "<html>Bad Gateway</html>"

    def test_a_long_refusal_is_cut_at_a_word_and_says_so(self):
        """A 500-char quota sentence cut at 200 would end mid-word, which reads like
        the answer stopped rather than the report being short."""
        long_reason = "quota " * 60 + "TAIL"
        got = p.verdict_message(long_reason)
        assert got.endswith(" …") and not got.endswith("TAIL")
        assert len(got) <= 202
        assert p.verdict_message("a red square") == "a red square"

    def test_the_probe_asks_the_gateway_image_route_with_the_master_key(self, monkeypatch):
        """Not the provider's own API: the config's product is the gateway route,
        so a model the gateway cannot serve must never be pooled."""
        calls = patch_post(monkeypatch, [Post({"data": [{"url": "u"}]})])
        p.draw_once("gemini", "nano-banana", gateway="http://g:8080/", key="master-key",
                    timeout=31)
        assert calls[0]["url"] == "http://g:8080/v1/images/generations"
        assert calls[0]["headers"]["Authorization"] == "Bearer master-key"
        assert calls[0]["json"]["model"] == "gemini/nano-banana"
        assert calls[0]["json"]["n"] == 1

    def test_a_declared_generator_with_no_verdict_is_not_pooled(self):
        """The stale-residue case, and the one that bit: a resumed run re-pools
        whatever config.yaml declares, so the 19 refusal-prone generators of an
        older run stayed in every `-image` pool forever."""
        config = drawn_config()
        p.build_image_vms(config, empty_cache())
        assert "free-image" not in sources(config)
        assert "gemini-image" not in sources(config)

    def test_a_declared_generator_with_no_verdict_stays_declared(self):
        """Declaration is not pooling: allowlist mode needs the model present for a
        person who names `gemini/gemini-3-pro-image` deliberately, and refusing a
        pool is not the same as deleting the route."""
        config = drawn_config()
        p.build_image_vms(config, empty_cache())
        ids = [m["id"] for m in config["providers"]["gemini"]["models"]]
        assert "gemini-3-pro-image" in ids

    def test_a_fresh_pass_is_pooled(self):
        config = drawn_config()
        p.build_image_vms(config, verified_cache(config))
        assert sorted(targets(config, "gemini-image")) == sorted([
            "gemini/gemini-3-pro-image", "gemini/nano-banana"])
        assert len(targets(config, "free-image")) == 4

    def test_a_stale_pass_is_not_evidence(self):
        """A free image model can go paid, so an old draw says what it drew then.
        The TTL is what turns "verified" back into "unverified" without a rebuild."""
        config = drawn_config()
        cache = verified_cache(config)
        old = (datetime.now(timezone.utc)
               - timedelta(hours=p.IMAGE_VERDICT_TTL_HOURS + 1)).isoformat()
        for prov in cache["images"].values():
            for entry in prov.values():
                entry["timestamp"] = old
        p.build_image_vms(config, cache)
        assert "free-image" not in sources(config)

    def test_a_failed_verdict_does_not_pool_even_next_to_a_pass(self):
        config = drawn_config()
        cache = verified_cache(config)
        p.record_image_verdict(cache, "gemini", "nano-banana", drew=False,
                               status=429, reason=GEMINI_PAYWALL)
        p.build_image_vms(config, cache)
        assert targets(config, "gemini-image") == ["gemini/gemini-3-pro-image"]

    def test_the_default_run_draws_nothing(self, monkeypatch):
        """A draw is the only proof, and a draw can cost a picture. So the default
        sync spends nothing: without `--probe-images` not one request leaves."""
        def explode(*a, **kw):
            raise AssertionError("the default sync must not draw")
        monkeypatch.setattr(p.requests, "post", explode)
        monkeypatch.setattr(p.requests, "get", explode)
        config = drawn_config()
        args = SimpleNamespace(probe_images=False, delay=0, dry_run=False,
                               image_gateway="http://g:8080", image_key="k",
                               timeout=30, cache_file=Path("/tmp/no-cache.json"))
        assert p.verify_image_models(config, empty_cache(), args) == (0, 0)

    def test_no_master_key_is_a_named_refusal_not_a_silence(self, monkeypatch):
        calls = patch_post(monkeypatch, [Post({"data": [{"url": "u"}]})])
        args = SimpleNamespace(probe_images=True, delay=0, dry_run=False,
                               image_gateway="http://g:8080", image_key="",
                               timeout=30, cache_file=Path("/tmp/no-cache.json"))
        attempted, passed = p.verify_image_models(drawn_config(), empty_cache(), args)
        assert (attempted, passed) == (0, 0)
        assert not calls

    def test_the_phase_records_both_verdicts_and_reports_the_passes(self, monkeypatch):
        """Four generators are declared in the fixture; two answer with a picture
        and two refuse, and the cache has to remember all four so the next run
        neither re-draws the winners nor re-pools the losers."""
        answers = [Post({"data": [{"url": "https://hosted/1.png"}]}),
                   Post(status=429, text=GEMINI_PAYWALL),
                   Post({"data": [{"b64_json": "cG5n"}]}),
                   Post(status=400, text=CF_NO_ROUTE)]
        calls = patch_post(monkeypatch, answers)
        config = drawn_config()
        cache = empty_cache()
        args = SimpleNamespace(probe_images=True, delay=0, dry_run=False,
                               image_gateway="http://g:8080", image_key="k",
                               timeout=30, cache_file=Path("/tmp/verify-cache.json"))
        attempted, passed = p.verify_image_models(config, cache, args)
        assert attempted == 4
        assert passed == 2
        assert len(calls) == 4
        p.build_image_vms(config, cache)
        assert sorted(targets(config, "free-image")) == sorted([
            "gemini/gemini-3-pro-image",
            "cloudflare/@cf/black-forest-labs/nano-banana"])

    def test_a_loopback_gateway_is_resolved_for_the_environment_that_runs(self, monkeypatch):
        """The measured mistake, in the phase that spent real quota because of it:
        `--image-gateway http://localhost:8080` inside `docker compose run` refuses
        the connection, so every draw "fails" without any model being asked."""
        calls = patch_post(monkeypatch, [Post({"data": [{"url": "u"}]})])
        monkeypatch.setattr("sync.in_container", lambda: True)
        args = SimpleNamespace(probe_images=True, delay=0, dry_run=False,
                               image_gateway="http://localhost:8080", image_key="k",
                               timeout=30, cache_file=Path("/tmp/no-cache.json"))
        attempted, _ = p.verify_image_models(drawn_config(), empty_cache(), args)
        assert attempted and all(c["url"].startswith("http://gomodel:8080")
                                 for c in calls)

    def test_a_provider_excluded_from_every_pool_is_never_drawn(self, monkeypatch):
        """A media provider (gmi-image) lives on the passthrough; drawing it here
        would test the wrong route and cost a real generation for nothing."""
        calls = patch_post(monkeypatch, [Post({"data": [{"url": "u"}]})])
        args = SimpleNamespace(probe_images=True, delay=0, dry_run=False,
                               image_gateway="http://g:8080", image_key="k",
                               timeout=30, cache_file=Path("/tmp/no-cache.json"))
        p.verify_image_models(drawn_config(), empty_cache(), args)
        assert not any(c["json"]["model"].startswith("gmi-image/") for c in calls)

    def test_the_upstream_image_probes_are_gone(self):
        """Probing a provider's own API is what let "works upstream" stand in for
        "the gateway can serve it". It must not come back quietly."""
        for name in ("probe_image_model", "_probe_gemini_image",
                     "_probe_cloudflare_image", "_probe_openai_compat_image"):
            assert not hasattr(p, name), name


# --------------------------------------------------------------------------- #
# The wiring: when the probe runs, and what the CLI says about what it did not
# --------------------------------------------------------------------------- #

def test_the_probe_phase_runs_after_the_reload_and_repools(monkeypatch, tmp_path):
    """`image_probe_phase` is called after `reload_after_write`, and writes + reloads
    a second time when a new proof moved the pools. The order is the claim: allowlist
    mode checks the `model` field of an image body against what the gateway has
    *read*, so a probe sent before the reload files a working generator as broken."""
    import sync as sync_mod
    events = []

    def fake_verify(config, cache, args):
        events.append("probe")
        return 1, 1

    def fake_build(config, cache):
        events.append("build")
        return 22

    monkeypatch.setattr(p, "verify_image_models", fake_verify)
    monkeypatch.setattr(p, "build_image_vms", fake_build)
    monkeypatch.setattr(sync_mod, "save_config", lambda *a, **k: events.append("save"))
    monkeypatch.setattr(sync_mod, "reload_after_write", lambda args: events.append("reload"))
    args = SimpleNamespace(dry_run=False, config=tmp_path / "config.yaml")
    assert sync_mod.image_probe_phase({}, {}, args, 19) == 22
    assert events == ["probe", "build", "save", "reload"]


def test_the_phase_without_a_probe_writes_nothing(monkeypatch, tmp_path):
    """The default sync spends nothing: `verify_image_models` draws zero, so the
    pools are not even rebuilt, let alone saved and reloaded a second time."""
    import sync as sync_mod
    events = []
    monkeypatch.setattr(p, "verify_image_models", lambda c, k, a: (events.append("probe") or (0, 0)))
    monkeypatch.setattr(p, "build_image_vms", lambda c, k: events.append("build") or 0)
    monkeypatch.setattr(sync_mod, "save_config", lambda *a, **k: events.append("save"))
    args = SimpleNamespace(dry_run=False, config=tmp_path / "config.yaml")
    assert sync_mod.image_probe_phase({}, {}, args, 0) == 0
    assert events == ["probe"]


def test_list_names_the_generators_that_have_never_drawn(monkeypatch, capsys):
    """`--list` is a menu, and the honest part of a menu is what is *not* on it: a
    generator a provider declares and this gateway has never drawn is printed, with
    the one command that would prove it. Otherwise a user reads an empty `free-image`
    and concludes the tool cannot find image models."""
    config = gateway_config()
    monkeypatch.setattr(img_mod, "gateway_config", lambda: config)
    monkeypatch.setattr(img_mod, "load_cache", lambda path: empty_cache())
    monkeypatch.setattr(img_mod, "media_providers", lambda: {})
    img_mod.main(["--list"])
    out = capsys.readouterr().out
    assert "never drawn" in out and "--probe-images" in out
    assert "gemini/gemini-3-pro-image" in out


# --------------------------------------------------------------------------- #
# Which gateway a CLI run points at — the same localhost/gomodel split measured
# 2026-10-18: inside `docker compose run` the gateway answers to the service
# name, and `localhost:8080` (the value every client config correctly uses) is
# refused. AGENTS.md used to tell the reader to pass `--gateway` by hand.
# --------------------------------------------------------------------------- #

class TestImageCLIGateway:

    def test_a_container_run_needs_no_gateway_flag(self, monkeypatch):
        monkeypatch.setattr("sync.in_container", lambda: True)
        monkeypatch.delenv("GOMODEL_BASE_URL", raising=False)
        assert img_mod.parse_args(["--list"]).gateway == "http://gomodel:8080"

    def test_a_hand_typed_loopback_gateway_is_made_reachable_too(self, monkeypatch):
        monkeypatch.setattr("sync.in_container", lambda: True)
        args = img_mod.parse_args(["--gateway", "http://localhost:8080", "--list"])
        assert args.gateway == "http://gomodel:8080"

    def test_on_the_host_the_default_stays_localhost(self, monkeypatch):
        """The swap is a container fact, not a preference: a host run must keep the
        address its own gateway listens on."""
        monkeypatch.setattr("sync.in_container", lambda: False)
        monkeypatch.delenv("GOMODEL_BASE_URL", raising=False)
        assert img_mod.parse_args(["--list"]).gateway == "http://localhost:8080"

    def test_an_explicit_base_url_env_is_respected_in_both_directions(self, monkeypatch):
        monkeypatch.setattr("sync.in_container", lambda: False)
        monkeypatch.setenv("GOMODEL_BASE_URL", "https://gw.enterpilot.io")
        assert img_mod.parse_args(["--list"]).gateway == "https://gw.enterpilot.io"
