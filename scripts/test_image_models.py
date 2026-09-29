#!/usr/bin/env python3
"""Tests for image-generation model detection and the `-image` model pools.

Until this feature llmfisher only ever caught *chat* models, and a generation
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
   the one llmfisher builds.
3. **Free means free for the image too.** This is a free-tier fisher; a model
   with a non-zero image price must not be caught, or one draw through a VM
   would bill the account.

Run with: uv run python -m pytest scripts/test_image_models.py -v
"""

import os
import sys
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
    made = p.build_image_vms(config)
    assert "gemini-image" in sources(config)
    assert "cloudflare-image" in sources(config)
    assert "free-image" in sources(config)
    assert made >= 3


def test_a_sibling_holds_only_generators_of_its_own_pool():
    config = drawn_config()
    p.build_image_vms(config)
    assert targets(config, "gemini-image") == ["gemini/gemini-3-pro-image",
                                               "gemini/nano-banana"]
    assert targets(config, "cloudflare-image") == [
        "cloudflare/@cf/black-forest-labs/nano-banana",
        "cloudflare/@cf/black-forest-labs/flux-1-schnell"]


def test_the_free_image_pool_catches_every_provider():
    config = drawn_config()
    p.build_image_vms(config)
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
    p.build_image_vms(config)
    assert "groq-image" not in sources(config)


def test_a_passthrough_media_provider_is_never_pooled():
    """`gmi-image` is declared with `"media": True`: GoModel reaches it through
    /p/gmi-image/…, not /v1/images/generations, so naming it in an image VM
    would put a route the endpoint cannot serve next to ones it can."""
    config = drawn_config()
    p.build_image_vms(config)
    assert "gmi-image-image" not in sources(config)
    assert not any("gmi-image/" in m for vm in config["virtual_models"]
                   for m in [t["model"] for t in vm.get("targets") or []])


def test_a_generator_shared_by_two_providers_gets_a_cross_image_pool():
    config = drawn_config()
    p.build_image_vms(config)
    assert targets(config, "nano-banana-image") == [
        "cloudflare/@cf/black-forest-labs/nano-banana", "gemini/nano-banana"]


def test_a_cross_chat_pool_with_no_generator_twin_gets_none():
    """`gpt-oss-120b` is a chat family: its sibling would be a pool of unrelated
    generators wearing its name."""
    config = drawn_config()
    p.build_image_vms(config)
    assert "gpt-oss-120b-image" not in sources(config)


def test_siblings_are_round_robin_because_the_images_endpoint_has_no_failover():
    """Docs, advanced/images-api: no failover, guardrails or caching on this
    route — so a strategy of `failover` would promise a retry that never
    happens, while round_robin at least spreads the draws across providers."""
    config = drawn_config()
    p.build_image_vms(config)
    for vm in config["virtual_models"]:
        if vm["source"].endswith("-image"):
            assert vm["strategy"] == "round_robin", vm["source"]


def test_a_sibling_is_pruned_when_the_generator_disappears():
    config = drawn_config()
    p.build_image_vms(config)
    assert "gemini-image" in sources(config)
    config["providers"]["gemini"]["models"] = [
        {"id": "gemini-2.5-flash", "description": "chat"}]
    p.build_image_vms(config)
    assert "gemini-image" not in sources(config)
    assert "nano-banana-image" not in sources(config)   # now one provider only
    assert "cloudflare-image" in sources(config)


def test_the_invariant_holds_on_a_finished_build():
    """The user's rule, stated as a check: a finished build violates neither
    direction — no generator sits in a VM whose name does not end in `-image`,
    and no `-image` VM holds a model that cannot draw."""
    config = drawn_config()
    p.build_image_vms(config)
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
    p.build_image_vms(config)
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
    p.build_image_vms(config)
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
    p.build_image_vms(config)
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
    p.build_image_vms(config)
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
    p.build_image_vms(config)
    ids = agents.collect_model_ids(config)
    assert "gemini/gemini-2.5-flash" in ids
    assert "gemini" in ids and "free" in ids
    assert not any(mid.endswith(p.IMAGE_SUFFIX) for mid in ids), ids
    assert "gemini/gemini-3-pro-image" not in ids
    assert "cloudflare/@cf/black-forest-labs/flux-1-schnell" not in ids


def test_opencode_never_gets_an_image_model_or_an_image_pool():
    import agents
    config = drawn_config()
    p.build_image_vms(config)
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
    p.build_image_vms(config)
    return config


def test_a_gateway_target_is_a_name_the_cli_can_be_typed_to():
    targets = img_mod.gateway_targets(gateway_config())
    assert set(targets) >= {"free-image", "gemini-image", "cloudflare-image",
                            "nano-banana-image", "gemini/gemini-3-pro-image",
                            "cloudflare/@cf/black-forest-labs/flux-1-schnell"}


def test_a_media_provider_is_never_offered_on_the_image_endpoint():
    """`gmi-image`'s base_url is its own job queue: /v1/images/generations would
    forward an OpenAI-shaped body to an API that does not speak it."""
    targets = img_mod.gateway_targets(gateway_config())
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
    `llmfisher image "…"` uses the real endpoint, not the beta passthrough."""
    kind, name = img_mod.choose_target(SimpleNamespace(target=None, provider=None,
                                                      model=None),
                                       gateway_config(), {})
    assert (kind, name) == ("pool", "free-image")


def test_a_named_provider_target_resolves_to_its_image_pool():
    kind, name = img_mod.choose_target(SimpleNamespace(target="gemini", provider=None,
                                                       model=None),
                                       gateway_config(), {})
    assert (kind, name) == ("pool", "gemini-image")


def test_an_unknown_target_is_named_back_with_what_exists():
    with pytest.raises(SystemExit) as excinfo:
        img_mod.choose_target(SimpleNamespace(target="nope", provider=None, model=None),
                              gateway_config(), {})
    message = str(excinfo.value)
    assert "nope" in message and "free-image" in message
