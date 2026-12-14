#!/usr/bin/env python3
"""Tests for ModelFisher sync scripts.

Run with: uv run python -m pytest scripts/test_sync.py -v
"""

import json
import os
import sys
import argparse
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

# Add scripts dir to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from providers import (
    _extract_message,
    get_or_create_vm,
    remove_vms_by_prefix,
    remove_vms_by_marker,
    update_provider_targets_in_vm,
    load_cache,
    is_cached_failure,
    cache_failure,
    cache_success,
    build_cross_provider_vms,
    purge_provider_references,
    plan_resume,
    PERMANENT_4XX,
    bulk_retry_http0,
    add_recovered_model,
    remove_empty_providers,
    ProbeResult,
    filter_chat,
    resolve_provider,
    _key_env,
    get_no_probe_filter,
    is_vm_excluded,
    is_openrouter_stealth,
)
from benchmarks import (
    build_target_map,
    match_and_rank,
    apply_vm_rankings,
    parse_ranking_spec,
    benchmark_match_key,
    BENCHMARK_FIELDS,
)
from providers import (
    ensure_providers,
)
from sync import (
    normalize_model_id,
    ensure_virtual_models,
    load_config,
    save_config,
    sanitize,
)
from agents import (
    # opencode
    build_gomodel_provider,
    build_zen_provider,
    load_json,
    save_json,
    sync_opencode,
    _strip_jsonc,
    # goose
    collect_model_ids,
    build_custom_provider,
    pick_default_model,
    set_default_model,
    sync_goose,
    resolve_secret,
    store_secret,
    # qoder
    sync_qoder,
    QODER_PROVIDER_ID,
    # minimax code
    sync_minimax,
    MINIMAX_PROVIDER_ID,
    build_minimax_entry,
    # cline
    sync_cline,
    CLINE_PROVIDER_ID,
    build_cline_entry,
    # kilo code
    sync_kilocode,
    KILOCODE_PROVIDER_ID,
    build_kilocode_entry,
    # devin
    sync_devin,
    build_devin_models,
    DEVIN_MODELS_FILE_ENV,
    # registry
    run_agents,
)


# --------------------------------------------------------------------------- #
# _extract_message
# --------------------------------------------------------------------------- #

class TestExtractMessage:
    def test_string_input(self):
        assert _extract_message("hello") == "hello"

    def test_openai_error_dict(self):
        data = {"error": {"message": "Invalid key"}}
        assert _extract_message(data) == "Invalid key"

    def test_openai_error_string(self):
        data = {"error": "Invalid key"}
        assert _extract_message(data) == "Invalid key"

    def test_cloudflare_errors_list(self):
        data = {"errors": [{"message": "Account suspended"}]}
        assert _extract_message(data) == "Account suspended"

    def test_generic_message(self):
        data = {"message": "Something went wrong"}
        assert _extract_message(data) == "Something went wrong"

    def test_fallback_to_json(self):
        data = {"code": 500, "detail": "internal"}
        result = _extract_message(data)
        assert "500" in result
        assert "internal" in result

    def test_non_dict_non_string(self):
        assert _extract_message(42) == "42"
        assert _extract_message(None) == "None"

    def test_empty_dict(self):
        result = _extract_message({})
        assert result == "{}"

    def test_nested_error_without_message(self):
        data = {"error": {"code": 403}}
        result = _extract_message(data)
        assert "403" in result


# --------------------------------------------------------------------------- #
# normalize_model_id
# --------------------------------------------------------------------------- #

class TestNormalizeModelId:
    def test_basic(self):
        assert normalize_model_id("gpt-4o") == "gpt-4o"

    def test_free_suffix_colon(self):
        assert normalize_model_id("model:free") == "model"

    def test_free_suffix_dash(self):
        assert normalize_model_id("model-free") == "model"

    def test_provider_prefix(self):
        assert normalize_model_id("openrouter/model-name") == "model-name"

    def test_at_prefix(self):
        assert normalize_model_id("@cf/org/model") == "model"

    def test_double_dash_collapse(self):
        assert normalize_model_id("model--name") == "model-name"

    def test_empty_result(self):
        assert normalize_model_id("") == ""

    def test_only_special_chars(self):
        assert normalize_model_id("---") == ""

    def test_ollama_tag(self):
        assert normalize_model_id("llama3:8b") == "llama3-8b"

    def test_mixed_case(self):
        assert normalize_model_id("GPT-4o-Mini") == "gpt-4o-mini"


# --------------------------------------------------------------------------- #
# normalize_name (benchmarks.py)
# --------------------------------------------------------------------------- #

class TestNormalizeName:
    """normalize_name is now an alias for normalize_model_id — test unified behavior."""
    def test_basic(self):
        assert normalize_model_id("gpt-4o") == "gpt-4o"

    def test_free_suffix_colon(self):
        assert normalize_model_id("model:free") == "model"

    def test_free_suffix_dash(self):
        assert normalize_model_id("model-free") == "model"

    def test_provider_prefix(self):
        assert normalize_model_id("openrouter/model-name") == "model-name"

    def test_keeps_hyphens(self):
        assert normalize_model_id("gpt-4o-mini") == "gpt-4o-mini"

    def test_lowercase(self):
        assert normalize_model_id("GPT-4O") == "gpt-4o"

    def test_cross_provider_description(self):
        # Brackets/spaces are preserved — this is a display name, not a model ID
        assert normalize_model_id("[cross-provider] qwen3 across providers") == "[cross-provider] qwen3 across providers"

    def test_empty(self):
        assert normalize_model_id("") == ""

    def test_only_special_chars(self):
        assert normalize_model_id("---") == ""

    def test_dots_preserved(self):
        assert normalize_model_id("qwen3.8-27b") == "qwen3.8-27b"

    def test_at_prefix_stripped(self):
        assert normalize_model_id("@cf/org/model") == "model"

    def test_openrouter_free_router(self):
        # "free" as a model name should not be stripped
        assert normalize_model_id("openrouter/free") == "free"

    def test_model_free_extra(self):
        # Only the trailing free suffix is stripped
        assert normalize_model_id("model:free:extra") == "model-free-extra"


# --------------------------------------------------------------------------- #
# ProbeResult
# --------------------------------------------------------------------------- #

class TestProbeResult:
    def test_ok_is_free(self):
        r = ProbeResult(ProbeResult.OK, 200)
        assert r.is_free is True

    def test_rate_limited_is_free(self):
        r = ProbeResult(ProbeResult.RATE_LIMITED_BUT_FREE, 429)
        assert r.is_free is True

    def test_paid_is_not_free(self):
        r = ProbeResult(ProbeResult.PAID, 429)
        assert r.is_free is False

    def test_failed_is_not_free(self):
        r = ProbeResult(ProbeResult.FAILED, 500)
        assert r.is_free is False


# --------------------------------------------------------------------------- #
# Free but quota-exhausted (the 429 that is not a throttle)
# --------------------------------------------------------------------------- #

class TestQuotaExhaustedIsFree:
    """A model that answers 429 "you have reached your monthly usage limit" is
    FREE — the account's allowance for the period is spent. Before this rule the
    probe treated every 429 as transient, backed off over it, and reported it as
    a failure, so a provider whose models were all exhausted had its whole
    config.yaml entry deleted (nothing worked ⇒ purge). The user's wording for
    what is wanted: "Even if I reach monthly limits, config should include free
    models." A 402 is the opposite answer — "not included in your free usage" —
    and stays a rejection."""

    MONTHLY = ('{"error":{"message":"you (khalidrafi) have reached your monthly '
               'usage limit. Upgrade to ollama pro to continue."}}')
    NOT_FREE = ('{"error":{"message":"this model is not included in your free '
                'usage. Upgrade to continue."}}')
    THROTTLE = '{"error":{"message":"Too Many Requests"}}'

    def _resp(self, status, text):
        return MagicMock(status_code=status, text=text)

    def _post(self, monkeypatch, *responses):
        """providers.requests.post → the canned replies, one per call (the last
        one repeats), and returns the list the fake fills in."""
        import providers as p
        calls = []

        def fake_post(url, **kwargs):
            calls.append(url)
            return responses[min(len(calls) - 1, len(responses) - 1)]

        monkeypatch.setattr(p.requests, "post", fake_post)
        return calls

    def _probe(self, monkeypatch, resp, retries=3):
        import providers as p
        calls = self._post(monkeypatch, resp)
        result = p._probe_openai_compat("ollama", "https://ollama.com/v1", "k",
                                        "gpt-oss:20b", timeout=5,
                                        max_retries=retries, retry_sleep=0)
        return result, calls

    def test_a_monthly_limit_429_is_free(self, monkeypatch):
        result, _ = self._probe(monkeypatch, self._resp(429, self.MONTHLY))
        assert result.status == ProbeResult.RATE_LIMITED_BUT_FREE
        assert result.is_free is True
        assert result.http_code == 429

    def test_a_spent_quota_costs_no_retries(self, monkeypatch):
        """The message says the month is over. Backing off three times cannot
        change that, so the whole retry loop is wasted wall clock."""
        _, calls = self._probe(monkeypatch, self._resp(429, self.MONTHLY))
        assert len(calls) == 1

    def test_a_bare_429_is_still_a_throttle_and_is_retried(self, monkeypatch):
        """No period allowance named in the body ⇒ the old behaviour stands:
        rate-limited per minute, worth another attempt, and a failure once the
        retries run out (it is not evidence the model is free)."""
        result, calls = self._probe(monkeypatch, self._resp(429, self.THROTTLE),
                                    retries=2)
        assert result.status == ProbeResult.FAILED
        assert result.is_free is False
        assert len(calls) == 3

    def test_a_402_payment_refusal_is_not_free(self, monkeypatch):
        result, calls = self._probe(monkeypatch, self._resp(402, self.NOT_FREE))
        assert result.is_free is False
        assert result.status != ProbeResult.RATE_LIMITED_BUT_FREE
        assert len(calls) == 1

    @pytest.mark.parametrize("body", [
        "you have reached your monthly usage limit",
        "Weekly limit reached for this model",
        "daily limit exceeded",
        "Free quota exhausted; resets on the 1st",
        "you are out of quota for today",
        # StepFun's TPM cap, verbatim from the gateway log 2026-10-10.
        'request limited TPM reached, current: 278994335, limit: 250000000. '
        'Please top up at https://platform.stepfun.ai/top-up.',
    ])
    def test_wordings_that_name_a_period_allowance(self, body):
        from providers import is_period_quota_exhausted
        assert is_period_quota_exhausted(body) is True

    def test_a_spent_tpm_minute_429_is_free(self, monkeypatch):
        """The live wording, through the real probe. StepFun's cap is a minute's
        token allowance, so it names neither month nor week — and it is still an
        allowance that ran out, not "this model costs money". Before this the
        kilo/stepfun leg's spent minute was a plain 429: retried, then failed."""
        result, calls = self._probe(monkeypatch, self._resp(
            429,
            '{"error":{"message":"request limited TPM reached, current: '
            '278994335, limit: 250000000. Please top up at '
            'https://platform.stepfun.ai/top-up."}}'))
        assert result.status == ProbeResult.RATE_LIMITED_BUT_FREE
        assert result.is_free is True
        assert len(calls) == 1

    @pytest.mark.parametrize("body", [
        "this model is not included in your free usage",
        "Too Many Requests",
        "insufficient credits",          # a paid balance, not a free allowance
        "invalid API key",
        "",
    ])
    def test_wordings_that_do_not(self, body):
        from providers import is_period_quota_exhausted
        assert is_period_quota_exhausted(body) is False

    def test_a_quota_spent_provider_stays_in_config(self, monkeypatch, tmp_path):
        """The end-to-end claim: every model answers the monthly-limit 429, and
        the provider is still written — its entry, its own VM, and the free VM."""
        import argparse
        import providers as p
        from providers import ProbeResult as PR

        models = [{"id": "gpt-oss:20b", "description": ""},
                  {"id": "gemma4:31b", "description": ""}]
        monkeypatch.setattr(p, "fetch_models", lambda *a, **k: models)
        monkeypatch.setattr(p, "get_hardcoded_models", lambda n: None)
        monkeypatch.setattr(p, "probe_model",
                            lambda *a, **k: PR(PR.RATE_LIMITED_BUT_FREE, 429,
                                               self.MONTHLY))
        monkeypatch.setenv("OLLAMA_CLOUD_API_KEY", "k")
        args = argparse.Namespace(
            dry_run=False, api_key=None, timeout=5, retries=0, retry_sleep=0,
            delay=0, cache_ttl=0, ignore_cache=False, cache_file=tmp_path / "c.json")
        prov = {"gomodel_type": "ollama", "is_builtin": False,
                "probe_url": "https://ollama.com/v1", "write_url": True,
                "key_env": "OLLAMA_CLOUD_API_KEY"}
        config = {"providers": {}, "virtual_models": []}

        tested, working, cached, _ = p.sync_provider(
            "ollama-cloud", prov, config, {"entries": {}}, args)

        assert (tested, working, cached) == (2, 2, 0)
        assert [m["id"] for m in config["providers"]["ollama-cloud"]["models"]] == \
            ["gpt-oss:20b", "gemma4:31b"]
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        assert vms["ollama-cloud"]["targets"] == [
            {"model": "ollama-cloud/gpt-oss:20b"}, {"model": "ollama-cloud/gemma4:31b"}]
        assert {"model": "ollama-cloud/gemma4:31b"} in vms["free"]["targets"]



# --------------------------------------------------------------------------- #
# Keyless providers: a free endpoint that needs no credential at all
# --------------------------------------------------------------------------- #

class TestKeylessProvider:
    """Some free endpoints answer with NO credential: measured 2026-10-04, Kilo's
    gateway served 16 of its 17 `free`-suffixed ids, vlm.run 3 of 24, uncloseai 1,
    and llm7.io keyless *per id* — all of them with the Authorization header
    absent entirely.

    modelfisher could not catch any of them, for two separate reasons, and both are
    the point of these tests:

      1. an empty key env made `sync_provider` print "<ENV> not set, skipping" and
         write nothing — so a host that needs no signup was deleted for having no
         key (the no-working-models path purges the entry);
      2. `_headers()` built `{"Authorization": "Bearer "}` from the empty string.
         That is worse than sending nothing: an endpoint that ignores auth answers,
         an endpoint that *checks* for a token 401s. This is the exact mistake that
         made an earlier audit of these hosts report them as not-keyless.

    A keyless provider therefore skips the *credential*, never the *probe* —
    llm7.io proves a keyless host still mixes callable and auth-required ids in one
    listing, so the probe is what sorts them."""

    KILO = {"type": "vllm", "base_url": "https://api.kilo.ai/api/gateway",
            "free_suffix": "free", "keyless": True}

    def _listing(self):
        # Shaped off the real thing: 401 ids listed, the free lane marked by a
        # suffix, everything else a paid id that answers 401 to an anonymous call.
        return [
            {"id": "nvidia/nemotron-3-ultra-550b-a55b:free", "description": ""},
            {"id": "qwen/qwen3.8-27b:free", "description": ""},
            {"id": "kilo-auto/free", "description": ""},
            {"id": "kilo-auto/efficient", "description": ""},
        ]

    def _args(self, tmp_path):
        import argparse
        return argparse.Namespace(
            dry_run=False, api_key=None, timeout=5, retries=0,
            retry_sleep=0, delay=0, cache_ttl=0, ignore_cache=True,
            cache_file=tmp_path / "cache.json",
        )

    def _run(self, monkeypatch, tmp_path, entry, env_unset="KILO_API_KEY"):
        import providers as sync_mod
        monkeypatch.setattr(sync_mod, "fetch_models", lambda *a, **k: self._listing())
        monkeypatch.setattr(sync_mod, "probe_model",
                            lambda *a, **k: (_ for _ in ()).throw(
                                AssertionError("probe_model must not be called for no-probe providers")))
        monkeypatch.setattr(sync_mod, "get_hardcoded_models", lambda n: None)
        monkeypatch.delenv(env_unset, raising=False)
        monkeypatch.setattr(sync_mod, "PROVIDERS", {"kilo": entry})
        config = {
            "providers": {},
            "virtual_models": [
                {"source": "free", "description": "all free", "strategy": "round_robin",
                 "targets": [{"model": "groq/m1"}]},
            ],
        }
        prov = sync_mod.resolve_provider("kilo", entry, {})
        out = sync_mod.sync_provider("kilo", prov, config, {"entries": {}}, self._args(tmp_path))
        return out, config

    # --- the header is the whole bug -------------------------------------- #

    def test_an_empty_credential_sends_no_authorization_header(self):
        """Absent, not empty. `Bearer ` is a token, and a host that validates it
        answers 401 — which is how a keyless endpoint gets mis-filed as paid."""
        from providers import _headers
        assert "Authorization" not in _headers("vllm", "")
        assert _headers("vllm", "") == {"Content-Type": "application/json"}

    def test_an_empty_credential_sends_no_goog_header_either(self):
        from providers import _headers
        assert "x-goog-api-key" not in _headers("gemini", "")

    def test_a_real_key_still_sends_the_bearer_header(self):
        """The keyless path must not weaken every other provider."""
        from providers import _headers
        assert _headers("groq", "gsk_x")["Authorization"] == "Bearer gsk_x"
        assert _headers("gemini", "AIz")["x-goog-api-key"] == "AIz"

    def test_the_probe_carries_no_header_for_a_keyless_provider(self):
        from providers import _probe_openai_compat
        seen = {}

        def fake_post(url, **kwargs):
            seen["url"] = url
            seen["headers"] = kwargs.get("headers")
            return MagicMock(status_code=200, text="{}")

        import providers as p
        with patch.object(p.requests, "post", fake_post):
            res = _probe_openai_compat("vllm", "https://api.kilo.ai/api/gateway", "",
                                       "qwen/qwen3.8-27b:free", 5, 0, 0)
        assert res.status == p.ProbeResult.OK
        assert "Authorization" not in seen["headers"]

    # --- resolution and the registry -------------------------------------- #

    def test_a_keyless_entry_resolves_keyless_with_its_own_type(self):
        from providers import resolve_provider
        prov = resolve_provider("kilo", self.KILO, {})
        assert prov["keyless"] is True
        assert prov["gomodel_type"] == "vllm"
        assert prov["write_url"] is True
        assert prov["probe_url"] == "https://api.kilo.ai/api/gateway"
        assert prov["key_env"] == "KILO_API_KEY"

    def test_the_declared_type_is_one_gomodel_registers_without_a_credential(self):
        """The type is not cosmetics: GoModel drops a provider whose credentials do
        not resolve, and a keyless entry has none. Measured 2026-10-04 — declaring
        kilo's *native* type `kilo` produced
        `configured providers skipped: credentials or base_url did not resolve
        providers:["kilo"]`, 0 models on `/v1/models` and `400 unsupported model`,
        while the same base_url declared as `vllm` registered and answered 200.
        GoModel documents vllm, ollama, SGLang, llama.cpp and llm-d as needing no
        API key; a `kilo`-typed block only opens when `KILO_API_KEY` is set."""
        from sync_config import PROVIDERS
        keyless_types = {"vllm", "ollama", "sglang", "llama.cpp", "llm-d"}
        for name, entry in PROVIDERS.items():
            if isinstance(entry, dict) and entry.get("keyless"):
                assert entry.get("type") in keyless_types, (
                    f"{name} is keyless but typed {entry.get('type')!r} — the "
                    "gateway will skip it")

    def test_the_registry_declares_kilo_keyless_and_free_by_suffix(self):
        from sync_config import PROVIDERS
        entry = PROVIDERS["kilo"]
        assert entry["keyless"] is True
        assert entry["free_suffix"] == "free"
        assert entry["type"] == "vllm"
        assert entry["base_url"] == "https://api.kilo.ai/api/gateway"
        assert "api_key_env" not in entry, "the convention already names it KILO_API_KEY"

    # --- the sync must not skip, and must not invent a key ---------------- #

    def test_a_keyless_provider_syncs_with_no_key_in_the_environment(
            self, monkeypatch, tmp_path):
        (tested, working, cached, _), config = self._run(
            monkeypatch, tmp_path, dict(self.KILO))
        assert working == 3, "the three `free`-suffixed ids, the paid one cut"
        entry = config["providers"]["kilo"]
        assert [m["id"] for m in entry["models"]] == [
            "nvidia/nemotron-3-ultra-550b-a55b:free", "qwen/qwen3.8-27b:free",
            "kilo-auto/free"]

    def test_its_config_block_omits_api_key_rather_than_naming_an_empty_one(
            self, monkeypatch, tmp_path):
        """Writing `${KILO_API_KEY}` for a variable nobody sets would hand the
        gateway an empty credential — the same `Bearer ` mistake, one layer up."""
        (_, working, _, _), config = self._run(monkeypatch, tmp_path, dict(self.KILO))
        entry = config["providers"]["kilo"]
        assert "api_key" not in entry
        assert entry["type"] == "vllm"
        assert entry["base_url"] == "https://api.kilo.ai/api/gateway"

    def test_its_models_reach_the_free_pool_and_its_own_vm(self, monkeypatch, tmp_path):
        """Keyless is not client-only and not aggregate-excluded: the gateway can
        call these, so they belong in the shared pools like any other catch."""
        (_, _, _, _), config = self._run(monkeypatch, tmp_path, dict(self.KILO))
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        assert [t["model"] for t in vms["kilo"]["targets"]] == [
            "kilo/nvidia/nemotron-3-ultra-550b-a55b:free",
            "kilo/qwen/qwen3.8-27b:free", "kilo/kilo-auto/free"]
        assert any(t["model"].startswith("kilo/") for t in vms["free"]["targets"])

    def test_a_keyed_provider_still_refuses_without_its_key(self, monkeypatch, tmp_path):
        """The gate is `keyless`, not "a key is now optional everywhere" — an
        entry that needs a credential and lacks one must write nothing."""
        entry = {k: v for k, v in self.KILO.items() if k != "keyless"}
        (tested, working, cached, _), config = self._run(monkeypatch, tmp_path, entry)
        assert working == 0
        assert "kilo" not in config["providers"]


# --------------------------------------------------------------------------- #
# A no-probe listing states its own free ids — for the generators too
# --------------------------------------------------------------------------- #

class TestNoProbeSuffixCutsGenerators:
    """`free_suffix` is a claim about *price*, not about modality: it says "every
    id of mine ending in this string is free". So it must cut the generator half
    of the listing exactly as it cuts the chat half.

    Measured 2026-10-04 on the first kilo sync: its 401-id listing holds paid
    generators (`google/gemini-3-pro-image`, …) and `split_models` runs before the
    suffix cut, which was applied only to `chat_models`. All 11 of kilo's
    generators were therefore declared for /v1/images/generations as if they were
    free — and a paid generator on that route bills the user for the picture.
    OpenRouter is the one provider this could not bite: its generator test is a
    price check (`openrouter_image_is_free`), not a suffix."""

    ENTRY = {"type": "vllm", "base_url": "https://api.kilo.ai/api/gateway",
             "free_suffix": "free", "keyless": True}

    LISTING = [
        {"id": "qwen/qwen3.8-27b:free", "description": "chat",
         "output_modalities": ["text"]},
        {"id": "kilo-auto/free", "description": "Auto Free router",
         "output_modalities": ["text"]},
        {"id": "meta-llama/llama-4-maverick", "description": "paid chat",
         "output_modalities": ["text"]},
        # The generator rows carry the field kilo's own /models listing carries —
        # `is_image_model` reads the provider's words, never a name.
        {"id": "google/gemini-3-pro-image", "description": "Gemini 3 Pro Image",
         "output_modalities": ["image", "text"]},
        {"id": "bytedance/hy-image-preview-free", "description": "Hy Image preview",
         "output_modalities": ["image", "text"]},
    ]

    def _sync(self, monkeypatch, tmp_path):
        import argparse
        import providers as p
        monkeypatch.setattr(p, "fetch_models", lambda *a, **k: list(self.LISTING))
        monkeypatch.setattr(p, "get_hardcoded_models", lambda n: None)
        monkeypatch.delenv("KILO_API_KEY", raising=False)
        monkeypatch.setattr(p, "PROVIDERS", {"kilo": dict(self.ENTRY)})
        prov = p.resolve_provider("kilo", self.ENTRY, {})
        config = {"providers": {}, "virtual_models": []}
        args = argparse.Namespace(dry_run=False, api_key=None, timeout=5, retries=0,
                                  retry_sleep=0, delay=0, cache_ttl=0,
                                  ignore_cache=True, cache_file=tmp_path / "c.json")
        p.sync_provider("kilo", prov, config, {"entries": {}}, args)
        return config

    def test_a_paid_generator_is_not_declared(self, monkeypatch, tmp_path):
        config = self._sync(monkeypatch, tmp_path)
        ids = [m["id"] for m in config["providers"]["kilo"]["models"]]
        assert "google/gemini-3-pro-image" not in ids
        assert "meta-llama/llama-4-maverick" not in ids

    def test_a_free_generator_still_is(self, monkeypatch, tmp_path):
        """The suffix is the listing's own word about the price, so a generator it
        marks free keeps its place — that is what the `-image` pools are built of."""
        config = self._sync(monkeypatch, tmp_path)
        entry = config["providers"]["kilo"]
        gen = [m for m in entry["models"] if m["id"] == "bytedance/hy-image-preview-free"]
        assert gen, "the suffix marks it free, so it is declared"
        assert gen[0]["metadata"]["modes"] == ["image_generation"]

    def test_no_chat_target_is_a_generator(self, monkeypatch, tmp_path):
        config = self._sync(monkeypatch, tmp_path)
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        models = [t["model"] for t in vms["kilo"]["targets"]]
        assert models == ["kilo/qwen/qwen3.8-27b:free", "kilo/kilo-auto/free"]


# --------------------------------------------------------------------------- #
# Reserved VM names: a family pool never takes over another builder's VM
# --------------------------------------------------------------------------- #

class TestCrossProviderNeverNamesAReservedVm:
    """A cross-provider pool is named after a *normalized model id*, and an id can
    normalize to a name another builder already owns. Measured 2026-10-04: kilo
    serves `kilo-auto/free` and OpenRouter serves `openrouter/free`, both of which
    `normalize_model_id` turns into `free` — two providers, so the family `free`
    existed, and `build_cross_provider_vms` took over the aggregate `free` VM,
    replacing its 68 free chat targets with 3 router targets and stamping
    `[cross-provider]` on its description. A client pointed at `free` lost the pool.

    The same shape collides with any provider VM (`foo/kilo` + `bar/kilo` → the
    family `kilo` would replace provider kilo's own VM), so the rule is by role,
    not by string: a VM another builder owns is never a family pool."""

    def _config(self):
        return {
            "providers": {
                "openrouter": {"type": "openai", "models": [
                    {"id": "openrouter/free"}, {"id": "qwen/qwen3.8-27b:free"}]},
                "kilo": {"type": "vllm", "models": [
                    {"id": "kilo-auto/free"}, {"id": "qwen/qwen3.8-27b:free"}]},
            },
            "virtual_models": [
                {"source": "free", "description": "All free chat models from all providers",
                 "strategy": "round_robin", "targets": [{"model": "groq/m1"}]},
                {"source": "kilo", "description": "All kilo models",
                 "strategy": "failover", "targets": [{"model": "kilo/kilo-auto/free"}]},
            ],
        }

    def _vms(self, config):
        return {vm["source"]: vm for vm in config["virtual_models"]}

    def test_a_family_named_free_leaves_the_free_vm_alone(self):
        config = self._config()
        build_cross_provider_vms(config)
        vms = self._vms(config)
        assert vms["free"]["targets"] == [{"model": "groq/m1"}]
        assert not vms["free"]["description"].startswith("[cross-provider]")

    def test_a_real_family_still_gets_its_pool(self):
        """The fix is a name rule, not a ban: `qwen3.8-27b` is a genuine family
        served by two providers and must still be pooled."""
        config = self._config()
        build_cross_provider_vms(config)
        vms = self._vms(config)
        assert set(t["model"] for t in vms["qwen3.8-27b"]["targets"]) == {
            "openrouter/qwen/qwen3.8-27b:free", "kilo/qwen/qwen3.8-27b:free"}

    def test_a_family_named_like_a_provider_leaves_its_vm_alone(self, monkeypatch):
        monkeypatch.setattr("providers.PROVIDERS", {
            "openrouter": {"base_url": "https://openrouter.ai/api/v1"},
            "kilo": {"base_url": "https://api.kilo.ai/api/gateway"},
        })
        config = self._config()
        config["providers"]["openrouter"]["models"].append({"id": "foo/kilo"})
        build_cross_provider_vms(config)
        vms = self._vms(config)
        assert vms["kilo"]["targets"] == [{"model": "kilo/kilo-auto/free"}]
        assert not vms["kilo"]["description"].startswith("[cross-provider]")

    def test_a_stale_hijack_survives_until_its_owner_rewrites_it(self, monkeypatch):
        """`--cross-only` runs this builder with no provider sync, so a `free` VM
        still wearing a marker from the old bug must not be *deleted* — the whole
        aggregate pool would vanish until the next full sync."""
        monkeypatch.setattr("providers.PROVIDERS", {
            "openrouter": {"base_url": "https://openrouter.ai/api/v1"},
            "kilo": {"base_url": "https://api.kilo.ai/api/gateway"},
        })
        config = self._config()
        config["virtual_models"][0]["description"] = "[cross-provider] free across kilo, openrouter"
        build_cross_provider_vms(config)
        vms = self._vms(config)
        assert vms["free"]["targets"] == [{"model": "groq/m1"}]

    def test_the_free_vms_own_writer_reclaims_its_description(self):
        """The repair lives with the owner, not with the hijacker: `put_in_free_vm`
        is the one helper that writes `free` (all three sync flows call it), so the
        aggregate description comes back on the first provider that syncs."""
        from providers import put_in_free_vm
        vm = {"source": "free", "strategy": "round_robin",
              "description": "[cross-provider] free across kilo, openrouter",
              "targets": [{"model": "groq/m1"}]}
        put_in_free_vm("kilo", vm, [{"id": "kilo-auto/free"}])
        assert vm["description"] == "All free chat models from all providers"
        assert {"model": "kilo/kilo-auto/free"} in vm["targets"]


# --------------------------------------------------------------------------- #
# VM helpers
# --------------------------------------------------------------------------- #

class TestGetOrCreateVm:
    def test_creates_new(self):
        vms = []
        vm = get_or_create_vm(vms, "free", "All free models")
        assert vm["source"] == "free"
        assert vm["targets"] == []
        assert len(vms) == 1

    def test_returns_existing(self):
        existing = {"source": "free", "targets": [{"model": "a/b"}]}
        vms = [existing]
        vm = get_or_create_vm(vms, "free", "desc")
        assert vm is existing
        assert len(vms) == 1

    def test_fixes_missing_targets(self):
        vm = {"source": "free"}
        vms = [vm]
        result = get_or_create_vm(vms, "free", "desc")
        assert result["targets"] == []


class TestRemoveVmsByPrefix:
    def test_removes_matching(self):
        vms = [
            {"source": "groq/model-a"},
            {"source": "groq/model-b"},
            {"source": "free"},
        ]
        result = remove_vms_by_prefix(vms, "groq/")
        assert len(result) == 1
        assert result[0]["source"] == "free"

    def test_keeps_all_when_no_match(self):
        vms = [{"source": "free"}, {"source": "groq"}]
        result = remove_vms_by_prefix(vms, "groq/")
        assert len(result) == 2

    def test_empty_list(self):
        assert remove_vms_by_prefix([], "groq/") == []


class TestRemoveVmsByMarker:
    def test_removes_obsolete(self):
        vms = [
            {"source": "llama", "description": "[cross-provider] llama across a, b"},
            {"source": "qwen", "description": "[cross-provider] qwen across a, b"},
        ]
        valid = {"llama"}
        result = remove_vms_by_marker(vms, "[cross-provider]", valid)
        assert len(result) == 1
        assert result[0]["source"] == "llama"

    def test_keeps_non_matching_description(self):
        vms = [
            {"source": "free", "description": "All free models"},
            {"source": "llama", "description": "[cross-provider] llama"},
        ]
        result = remove_vms_by_marker(vms, "[cross-provider]", {"llama"})
        assert len(result) == 2


class TestUpdateProviderTargetsInVm:
    def test_replaces_provider_targets(self):
        vm = {"targets": [
            {"model": "groq/model-a"},
            {"model": "groq/model-b"},
            {"model": "gemini/model-c"},
        ]}
        update_provider_targets_in_vm(vm, "groq/", [{"model": "groq/model-x"}])
        models = [t["model"] for t in vm["targets"]]
        assert "groq/model-x" in models
        assert "groq/model-a" not in models
        assert "groq/model-b" not in models
        assert "gemini/model-c" in models

    def test_extends_empty_targets(self):
        vm = {}
        update_provider_targets_in_vm(vm, "groq/", [{"model": "groq/new"}])
        assert len(vm["targets"]) == 1


# --------------------------------------------------------------------------- #
# ensure_providers / ensure_virtual_models
# --------------------------------------------------------------------------- #

class TestEnsureProviders:
    def test_creates_missing(self):
        config = {}
        result = ensure_providers(config)
        assert result == {}
        assert "providers" in config

    def test_preserves_existing(self):
        config = {"providers": {"groq": {}}}
        result = ensure_providers(config)
        assert "groq" in result

    def test_replaces_non_dict(self):
        config = {"providers": "invalid"}
        result = ensure_providers(config)
        assert result == {}


class TestEnsureVirtualModels:
    def test_creates_missing(self):
        config = {}
        result = ensure_virtual_models(config)
        assert result == []
        assert "virtual_models" in config

    def test_preserves_existing(self):
        config = {"virtual_models": [{"source": "free"}]}
        result = ensure_virtual_models(config)
        assert len(result) == 1


# --------------------------------------------------------------------------- #
# Cache operations
# --------------------------------------------------------------------------- #

class TestCacheOperations:
    def test_load_cache_missing_file(self, tmp_path):
        cache = load_cache(tmp_path / "nonexistent.json")
        assert cache == {"version": 1, "entries": {}}

    def test_load_cache_valid(self, tmp_path):
        path = tmp_path / "cache.json"
        path.write_text(json.dumps({"version": 1, "entries": {"groq": {"m1": {"status": 403}}}}))
        cache = load_cache(path)
        assert cache["entries"]["groq"]["m1"]["status"] == 403

    def test_load_cache_invalid_json(self, tmp_path):
        path = tmp_path / "cache.json"
        path.write_text("not json")
        cache = load_cache(path)
        assert cache == {"version": 1, "entries": {}}

    def test_is_cached_failure_no_entry(self):
        cache = {"entries": {}}
        assert is_cached_failure(cache, "groq", "model-a") is False

    def test_is_cached_failure_with_entry(self):
        cache = {"entries": {"groq": {"model-a": {"status": 403}}}}
        assert is_cached_failure(cache, "groq", "model-a") is True

    def test_is_cached_failure_expired_ttl(self):
        from datetime import datetime, timedelta, timezone
        ts = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
        cache = {"entries": {"groq": {"model-a": {"status": 403, "timestamp": ts}}}}
        assert is_cached_failure(cache, "groq", "model-a", ttl_hours=1) is False

    def test_is_cached_failure_not_expired_ttl(self):
        from datetime import datetime, timedelta, timezone
        ts = (datetime.now(timezone.utc) - timedelta(minutes=30)).isoformat()
        cache = {"entries": {"groq": {"model-a": {"status": 403, "timestamp": ts}}}}
        assert is_cached_failure(cache, "groq", "model-a", ttl_hours=1) is True

    def test_cache_failure(self):
        cache = {"entries": {}}
        cache_failure(cache, "groq", "model-a", 403, "forbidden")
        assert cache["entries"]["groq"]["model-a"]["status"] == 403
        assert cache["entries"]["groq"]["model-a"]["reason"] == "forbidden"
        assert "timestamp" in cache["entries"]["groq"]["model-a"]

    def test_cache_failure_truncates_reason(self):
        cache = {"entries": {}}
        long_reason = "x" * 1000
        cache_failure(cache, "groq", "m", 403, long_reason)
        assert len(cache["entries"]["groq"]["m"]["reason"]) == 500

    def test_cache_success(self):
        cache = {"entries": {"groq": {"model-a": {"status": 403}}}}
        cache_success(cache, "groq", "model-a")
        assert "model-a" not in cache["entries"]["groq"]

    def test_cache_success_no_entry(self):
        cache = {"entries": {}}
        cache_success(cache, "groq", "model-a")
        assert "groq" not in cache["entries"]


# --------------------------------------------------------------------------- #
# sanitize
# --------------------------------------------------------------------------- #

class TestSanitize:
    def test_dict(self):
        obj = {"a": 1, "b": {"c": 2}}
        result = sanitize(obj)
        assert result == {"a": 1, "b": {"c": 2}}
        assert result is not obj

    def test_list(self):
        obj = [1, [2, 3]]
        result = sanitize(obj)
        assert result == [1, [2, 3]]
        assert result is not obj

    def test_primitives(self):
        assert sanitize("hello") == "hello"
        assert sanitize(42) == 42
        assert sanitize(None) is None


# --------------------------------------------------------------------------- #
# resolve_provider
# --------------------------------------------------------------------------- #

class TestResolveProvider:
    def test_builtin(self):
        builtin_dict = {"groq": "https://api.groq.com/openai/v1"}
        result = resolve_provider("groq", {}, builtin_dict)
        assert result["gomodel_type"] == "groq"
        assert result["is_builtin"] is True
        assert result["write_url"] is False

    def test_custom_type(self):
        # A synthetic self-hosted ollama server: this fixture proves the
        # "type" key passthrough only. The real registry entry is
        # "ollama-cloud", which is deliberately declared "openai" — see
        # test_campaign.py::test_ollama_cloud_is_declared_openai_not_ollama.
        cfg = {"type": "ollama", "base_url": "http://localhost:11434/v1"}
        result = resolve_provider("ollama-selfhost", cfg, {})
        assert result["gomodel_type"] == "ollama"
        assert result["is_builtin"] is True
        assert result["write_url"] is True

    def test_default_openai(self):
        cfg = {"base_url": "https://api.example.com/v1"}
        result = resolve_provider("example", cfg, {})
        assert result["gomodel_type"] == "openai"
        assert result["is_builtin"] is False
        assert result["write_url"] is True

    def test_key_env_override(self):
        cfg = {"api_key_env": "MY_CUSTOM_KEY"}
        result = resolve_provider("example", cfg, {})
        assert result["key_env"] == "MY_CUSTOM_KEY"

    def test_key_env_default(self):
        result = resolve_provider("my-provider", {}, {})
        assert result["key_env"] == "MY_PROVIDER_API_KEY"


class TestKeyEnv:
    def test_basic(self):
        assert _key_env("groq", None) == "GROQ_API_KEY"

    def test_override(self):
        assert _key_env("groq", "CUSTOM_KEY") == "CUSTOM_KEY"

    def test_hyphenated_name(self):
        assert _key_env("my-provider", None) == "MY_PROVIDER_API_KEY"


# --------------------------------------------------------------------------- #
# filter_chat
# --------------------------------------------------------------------------- #

class TestFilterChat:
    def test_gemini_excludes_embedding(self):
        models = [
            {"id": "gemini-2.0-flash", "description": "chat"},
            {"id": "text-embedding-004", "description": "embed"},
        ]
        result = filter_chat("gemini", models)
        assert len(result) == 1
        assert result[0]["id"] == "gemini-2.0-flash"

    def test_gemini_excludes_tts(self):
        models = [{"id": "gemini-tts-alpha", "description": "tts"}]
        result = filter_chat("gemini", models)
        assert len(result) == 0

    def test_groq_excludes_whisper(self):
        models = [
            {"id": "llama-3.1-8b", "description": "chat"},
            {"id": "whisper-large-v3", "description": "transcribe"},
        ]
        result = filter_chat("groq", models)
        assert len(result) == 1

    def test_openrouter_keeps_free_suffix(self):
        models = [
            {"id": "model-a:free", "description": "free"},
            {"id": "model-b", "description": "paid", "pricing": {"prompt": "0.01"}},
        ]
        result = filter_chat("openrouter", models)
        assert len(result) == 1
        assert result[0]["id"] == "model-a:free"

    def test_openrouter_keeps_zero_pricing(self):
        models = [
            {"id": "model-a", "description": "free", "pricing": {"prompt": "0", "completion": "0"}},
        ]
        result = filter_chat("openrouter", models)
        assert len(result) == 1

    def test_openrouter_excludes_tts(self):
        models = [{"id": "openai-tts-1", "description": "tts"}]
        result = filter_chat("openrouter", models)
        assert len(result) == 0

    def test_unknown_provider_passes_all(self):
        models = [{"id": "any-model", "description": ""}]
        result = filter_chat("unknown", models)
        assert len(result) == 1

    def test_cloudflare_excludes_flux(self):
        models = [
            {"id": "@cf/meta/llama-3.1-8b", "description": "chat"},
            {"id": "@cf/stabilityai/stable-diffusion-xl", "description": "image"},
        ]
        result = filter_chat("cloudflare", models)
        assert len(result) == 1

    def test_systemone_is_not_a_chat_model(self):
        """Zen lists `jev-*-free`, which answers /v1/systemone and never a chat
        completion. Declaring it under a chat provider would put a decision API in
        every client's model list, so it is cut at the same gate as a generator."""
        models = [{"id": "mimo-v2.5-free", "description": "chat"},
                  {"id": "jev-1.13-free", "description": "Jev 1.13 Free"}]
        assert [m["id"] for m in filter_chat("opencode", models)] == ["mimo-v2.5-free"]


# --------------------------------------------------------------------------- #
# build_cross_provider_vms
# --------------------------------------------------------------------------- #

class TestBuildCrossProviderVms:
    def test_creates_cross_provider_vm(self):
        config = {
            "providers": {
                "groq": {"models": [{"id": "llama-3.1-8b"}]},
                "gemini": {"models": [{"id": "llama-3.1-8b"}]},
            },
            "virtual_models": [],
        }
        count = build_cross_provider_vms(config)
        assert count == 1
        vms = config["virtual_models"]
        assert any(vm.get("source") == "llama-3.1-8b" for vm in vms)

    def test_no_cross_provider(self):
        config = {
            "providers": {
                "groq": {"models": [{"id": "llama-3.1-8b"}]},
                "gemini": {"models": [{"id": "gemma-2-9b"}]},
            },
            "virtual_models": [],
        }
        count = build_cross_provider_vms(config)
        assert count == 0

    def test_removes_obsolete_cross_provider(self):
        config = {
            "providers": {
                "groq": {"models": [{"id": "llama-3.1-8b"}]},
            },
            "virtual_models": [
                {"source": "llama-3.1-8b", "description": "[cross-provider] llama across groq, gemini"},
            ],
        }
        count = build_cross_provider_vms(config)
        assert count == 0
        assert len(config["virtual_models"]) == 0

    def test_an_aggregate_excluded_provider_never_shares_a_pool(self, monkeypatch):
        """The isolation has to hold where a model name matches across providers:
        an excluded provider's id may not drag a cross-provider pool onto a route
        the user kept separate. `build_target_map` asks `is_vm_excluded`, so the
        provider contributes no target at all."""
        monkeypatch.setattr("providers.PROVIDERS",
                            {"opencode": {"aggregate_vm_excluded": True}})
        config = {
            "providers": {
                "groq": {"models": [{"id": "llama-3.1-8b"}]},
                "opencode": {"models": [{"id": "llama-3.1-8b"}]},
            },
            "virtual_models": [],
        }
        assert build_cross_provider_vms(config) == 0
        assert config["virtual_models"] == []

    def test_multiple_providers(self):
        config = {
            "providers": {
                "groq": {"models": [{"id": "qwen-2.5-72b"}]},
                "openrouter": {"models": [{"id": "qwen-2.5-72b"}]},
                "gemini": {"models": [{"id": "qwen-2.5-72b"}]},
            },
            "virtual_models": [],
        }
        count = build_cross_provider_vms(config)
        assert count == 1
        vm = [v for v in config["virtual_models"] if v.get("source") == "qwen-2.5-72b"][0]
        assert len(vm["targets"]) == 3

    def test_empty_providers(self):
        config = {"providers": {}, "virtual_models": []}
        count = build_cross_provider_vms(config)
        assert count == 0


# --------------------------------------------------------------------------- #
# benchmarks: build_target_map
# --------------------------------------------------------------------------- #

class TestBuildTargetMap:
    def test_basic(self):
        config = {
            "providers": {
                "groq": {"models": [{"id": "llama-3.1-8b"}]},
            },
        }
        tm = build_target_map(config)
        assert "llama-3-1-8b" in tm
        assert tm["llama-3-1-8b"] == "groq/llama-3.1-8b"

    def test_cross_provider_vm(self):
        config = {
            "providers": {},
            "virtual_models": [
                {"source": "llama", "description": "[cross-provider] llama across a, b"},
            ],
        }
        tm = build_target_map(config)
        assert "llama" in tm
        assert tm["llama"] == "llama"

    def test_empty_config(self):
        tm = build_target_map({})
        assert tm == {}


# --------------------------------------------------------------------------- #
# benchmarks: match_and_rank
# --------------------------------------------------------------------------- #

class TestMatchAndRank:
    def test_basic_ranking(self):
        items = [
            {"name": "Model A", "slug": "model-a", "evaluations": {"score_a": 90}},
            {"name": "Model B", "slug": "model-b", "evaluations": {"score_a": 80}},
            {"name": "Model C", "slug": "model-c", "evaluations": {"score_a": 70}},
        ]
        target_map = {
            "model-a": "groq/model-a",
            "model-b": "groq/model-b",
            "model-c": "groq/model-c",
        }
        with patch("benchmarks.BENCHMARK_FIELDS", {"test": {"ranking1": "score_a"}}):
            ranked = match_and_rank(items, "test", ["ranking1"], target_map)
        assert ranked["test-ranking1"] == [
            "groq/model-a",
            "groq/model-b",
            "groq/model-c",
        ]

    def test_missing_field(self):
        items = [{"name": "Model A", "slug": "model-a", "evaluations": {}}]
        target_map = {"model-a": "groq/model-a"}
        with patch("benchmarks.BENCHMARK_FIELDS", {"test": {"ranking1": "score_a"}}):
            ranked = match_and_rank(items, "test", ["ranking1"], target_map)
        assert ranked["test-ranking1"] == []

    def test_no_matches(self):
        items = [{"name": "Unknown", "slug": "unknown", "evaluations": {"score_a": 90}}]
        target_map = {"model-a": "groq/model-a"}
        with patch("benchmarks.BENCHMARK_FIELDS", {"test": {"ranking1": "score_a"}}):
            ranked = match_and_rank(items, "test", ["ranking1"], target_map)
        assert ranked["test-ranking1"] == []

    def test_unknown_field_mapping(self):
        items = [{"name": "Model A", "slug": "model-a", "evaluations": {"score_a": 90}}]
        target_map = {"model-a": "groq/model-a"}
        with patch("benchmarks.BENCHMARK_FIELDS", {"test": {}}):
            ranked = match_and_rank(items, "test", ["ranking1"], target_map)
        assert "test-ranking1" not in ranked


# --------------------------------------------------------------------------- #
# benchmarks: a public source — keyless HTTP JSON (arena's CC-BY leaderboard)
# --------------------------------------------------------------------------- #

def arena_dataset(rows):
    """Wrap leaderboard rows in the shape HuggingFace's datasets-server answers.

    `lmarena-ai/leaderboard-dataset` (CC-BY-4.0) publishes arena's own numbers.
    Its `webdev` config, `latest` split holds one row per (model, category) —
    measured: 300 rows, of which 137 are `category: "overall"`, which is exactly
    the 137-row table arena.ai renders at /leaderboard/code/webdev.
    """
    return {"features": [{"name": k} for k in
                         ("model_name", "rating", "rank", "category")],
            "rows": [{"row_idx": i, "row": row, "truncated_cells": []}
                     for i, row in enumerate(rows)]}


ARENA_ROWS = [
    {"model_name": "claude-opus-5.5-max", "rating": 1817.84, "rank": 1,
     "category": "overall", "license": "Proprietary"},
    {"model_name": "qwen3.8-27b", "rating": 1420.10, "rank": 2,
     "category": "overall", "license": "Apache 2.0"},
    {"model_name": "gpt-6-astra-max", "rating": 1789.10, "rank": 3,
     "category": "overall", "license": "Proprietary"},
    # the same model's row for another category: a second table, not a second
    # entry in this one, and reading it as one would rank a model twice.
    {"model_name": "gpt-6-astra-max", "rating": 1700.00, "rank": 1,
     "category": "image_to_webdev", "license": "Proprietary"},
]


def arena_response(rows, status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = arena_dataset(rows)
    resp.text = "leaderboard rows"
    return resp


class TestArenaWebdevSource:
    def test_the_registry_declares_a_public_source_with_a_field_per_ranking(self):
        """`kind: "public"` is how the registry says "no credential, plain JSON";
        which field carries the score stays a benchmarks.py detail."""
        from sync_config import BENCHMARKS
        cfg = BENCHMARKS["arena"]
        assert cfg["kind"] == "public"
        assert cfg["url"] == "https://datasets-server.huggingface.co/rows"
        assert cfg["params"] == {
            "dataset": "lmarena-ai/leaderboard-dataset",
            "config": "webdev", "split": "latest"}
        assert cfg["rankings"] == ["webdev"]
        for ranking in cfg["rankings"]:
            assert ranking in BENCHMARK_FIELDS["arena"]
        assert "api_key_env" not in cfg

    def test_rows_become_the_item_shape_match_and_rank_already_reads(self):
        """No new matching code: a dataset row is stamped into
        name/slug/evaluations, so `arena-webdev` comes out of the same path
        `aa-coding` does."""
        from benchmarks import parse_arena_rows
        items = parse_arena_rows(arena_dataset(ARENA_ROWS))
        assert items == [
            {"name": "claude-opus-5.5-max", "slug": "claude-opus-5.5-max",
             "evaluations": {"rating": 1817.84}},
            {"name": "qwen3.8-27b", "slug": "qwen3.8-27b",
             "evaluations": {"rating": 1420.10}},
            {"name": "gpt-6-astra-max", "slug": "gpt-6-astra-max",
             "evaluations": {"rating": 1789.10}},
        ]

    def test_only_the_overall_category_is_the_leaderboard(self):
        """The split carries several tables. Counted live: 300 rows, 137 of them
        `overall` — the other categories re-rank the same models against a
        narrower task, so taking them all would rank one model twice."""
        from benchmarks import parse_arena_rows
        items = parse_arena_rows(arena_dataset(ARENA_ROWS))
        assert [i["name"] for i in items].count("gpt-6-astra-max") == 1

    def test_the_ranking_creates_arena_webdev_in_best_first_order(self):
        from benchmarks import parse_arena_rows
        target_map = {"qwen3-8-27b": "qwen3.8-27b",
                      "claude-opus-5-5-max": "anthropic/claude-opus-5.5-max"}
        ranked = match_and_rank(parse_arena_rows(arena_dataset(ARENA_ROWS)),
                                "arena", ["webdev"], target_map)
        assert ranked["arena-webdev"] == ["anthropic/claude-opus-5.5-max",
                                          "qwen3.8-27b"]

    def test_a_row_without_a_name_or_a_rating_is_not_a_leaderboard_row(self):
        from benchmarks import parse_arena_rows
        assert parse_arena_rows(arena_dataset([{"category": "overall"}])) == []
        assert parse_arena_rows(arena_dataset([
            {"model_name": "x", "category": "overall"}])) == []

    def test_the_source_is_read_in_pages_of_the_endpoint_cap(self):
        """Measured: /rows answers 422 "Parameter 'length' must not be greater
        than 100", and this reply carries no total, so the walk is offset by
        page_size until a page comes back short."""
        from benchmarks import fetch_benchmark_data
        full = [{"model_name": f"m{i}", "rating": 1000 - i, "category": "overall"}
                for i in range(100)]
        tail = [{"model_name": "m100", "rating": 900, "category": "overall"}]
        get = MagicMock(side_effect=[arena_response(full), arena_response(tail)])
        cfg = {"url": "http://x", "kind": "public", "rankings": ["webdev"],
               "params": {"dataset": "d", "config": "webdev", "split": "latest"}}
        with patch("benchmarks.requests.get", get):
            items = fetch_benchmark_data("arena", cfg)
        assert len(items) == 101
        offsets = [c.kwargs["params"]["offset"] for c in get.call_args_list]
        assert offsets == [0, 100]
        assert get.call_args_list[0].kwargs["params"]["length"] == 100

    def test_a_short_page_ends_the_walk_without_an_extra_request(self):
        from benchmarks import fetch_benchmark_data
        get = MagicMock(return_value=arena_response(ARENA_ROWS))
        cfg = {"url": "http://x", "kind": "public", "rankings": ["webdev"],
               "params": {}}
        with patch("benchmarks.requests.get", get):
            items = fetch_benchmark_data("arena", cfg)
        assert len(items) == 3
        assert get.call_count == 1

    def test_a_page_the_parser_rejects_whole_is_still_a_full_page(self):
        """The walk counts RAW rows, not filtered ones. A page of 100
        `image_to_webdev` rows yields zero items, and stopping there because the
        result was short would silently drop every leaderboard row after it."""
        from benchmarks import fetch_benchmark_data
        noise = [{"model_name": f"n{i}", "rating": 100,
                  "category": "image_to_webdev"} for i in range(2)]
        get = MagicMock(side_effect=[arena_response(noise),
                                     arena_response(ARENA_ROWS[:1])])
        cfg = {"url": "http://x", "kind": "public", "rankings": ["webdev"],
               "params": {}, "page_size": 2}
        with patch("benchmarks.requests.get", get):
            items = fetch_benchmark_data("arena", cfg)
        assert get.call_count == 2
        assert [i["name"] for i in items] == ["claude-opus-5.5-max"]

    def test_the_authorized_fetch_sends_no_credential_and_no_browser_costume(self):
        """The whole reason for this route: arena's dataset is CC-BY-4.0, so the
        numbers are read where they are licensed, as themselves — no key, and no
        user agent that is not what this program is."""
        from benchmarks import fetch_benchmark_data
        get = MagicMock(return_value=arena_response(ARENA_ROWS))
        with patch("benchmarks.requests.get", get) as get:
            fetch_benchmark_data("arena", {"url": "http://x", "kind": "public",
                                           "rankings": ["webdev"], "params": {}})
        # No header overrides at all: requests' own identity goes out, and the
        # endpoint is one that answers it.
        assert "headers" not in get.call_args.kwargs

    def test_the_html_scraper_is_gone(self):
        """Regression, not tidiness: the page route needed a browser user agent to
        get past a filter the vendor put up, and its terms forbid the fetch. Those
        names coming back would undo that decision silently."""
        import benchmarks
        for gone in ("BROWSER_USER_AGENT", "parse_arena_page", "PAGE_PARSERS",
                     "_flight_payload", "_FLIGHT_CHUNK"):
            assert not hasattr(benchmarks, gone), gone

    def test_an_api_source_without_its_key_still_refuses_to_run(self):
        """The no-key path belongs to `kind: "public"` and to nothing else."""
        from benchmarks import fetch_benchmark_data
        with patch.dict(os.environ, {}, clear=True), \
             patch("benchmarks.requests.get", MagicMock()) as get:
            assert fetch_benchmark_data(
                "aa", {"url": "http://x", "paginated": False,
                       "rankings": ["coding"]}) == []
        assert not get.called

    def test_a_public_source_is_available_to_the_ranking_chain_without_a_key(self):
        """Otherwise VM_RANKING_DEFAULT could never name `arena-webdev`, and the
        chain would silently skip a source that has no key to set."""
        from benchmarks import _benchmark_key_available
        with patch.dict(os.environ, {}, clear=True):
            assert _benchmark_key_available("arena-webdev") is True
            assert _benchmark_key_available("aa-coding") is False

    def test_a_public_source_without_a_parser_is_refused_by_name(self):
        """`kind: "public"` is a promise benchmarks.py keeps per source: an unknown
        one says which parsers exist rather than raising KeyError mid-sync."""
        from benchmarks import fetch_benchmark_data
        with patch.dict(os.environ, {"SOMEONELSE_API_KEY": "k"}), \
             patch("benchmarks.requests.get", MagicMock()) as get:
            assert fetch_benchmark_data(
                "someonelse", {"url": "http://x", "kind": "public",
                               "rankings": ["webdev"], "params": {}}) == []
        assert not get.called

    def test_a_body_that_is_not_json_costs_a_skipped_source_not_a_crash(self):
        """A mirror that answers an HTML error page must never abort a sync."""
        from benchmarks import fetch_benchmark_data
        resp = MagicMock()
        resp.status_code = 200
        resp.json.side_effect = ValueError("Expecting value")
        resp.text = "<html>502 bad gateway</html>"
        with patch("benchmarks.requests.get", MagicMock(return_value=resp)):
            assert fetch_benchmark_data(
                "arena", {"url": "http://x", "kind": "public",
                          "rankings": ["webdev"], "params": {}}) == []

    def test_a_later_page_failing_keeps_the_pages_already_read(self):
        """The ranking is best-first, so a head this long still orders the VM;
        dropping it because the tail failed would be the worse answer."""
        from benchmarks import fetch_benchmark_data
        get = MagicMock(side_effect=[arena_response(ARENA_ROWS),
                                     arena_response([], status=500)])
        cfg = {"url": "http://x", "kind": "public", "rankings": ["webdev"],
               "params": {}, "page_size": 3}
        with patch("benchmarks.requests.get", get):
            items = fetch_benchmark_data("arena", cfg)
        assert len(items) == 3

    def test_run_benchmarks_writes_the_arena_webdev_vm(self, tmp_path):
        from benchmarks import run_benchmarks
        config = {
            "providers": {"groq": {"models": [{"id": "qwen3.8-27b"}]}},
            "virtual_models": [],
        }
        with patch("benchmarks.fetch_benchmark_data",
                   return_value=[{"name": "qwen3.8-27b", "slug": "qwen3.8-27b",
                                  "evaluations": {"rating": 1420.1}}]), \
             patch("benchmarks.BENCHMARKS",
                   {"arena": {"url": "http://x", "kind": "public",
                              "rankings": ["webdev"], "params": {}}}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            results = run_benchmarks(config, tmp_path / "config.yaml")
        vm = [v for v in config["virtual_models"] if v["source"] == "arena-webdev"][0]
        assert vm["targets"] == [{"model": "groq/qwen3.8-27b"}]
        assert vm["strategy"] == "failover"
        assert results["arena-webdev"] == 1

    def test_list_sources_does_not_promise_a_key_env_for_a_public(self, capsys):
        """A printed `ARENA_API_KEY` for a source that needs no key is a lie
        someone will go looking for a variable to set."""
        from benchmarks import list_sources_line
        assert "ARENA_API_KEY" not in list_sources_line(
            "arena", {"url": "http://x", "kind": "public", "rankings": ["webdev"]})
        assert "AA_API_KEY" in list_sources_line(
            "aa", {"url": "http://x", "rankings": ["coding"]})


# --------------------------------------------------------------------------- #
# load_config
# --------------------------------------------------------------------------- #

class TestLoadConfig:
    def test_missing_file(self):
        result = load_config(Path("/nonexistent/config.yaml"))
        assert result == {}

    def test_valid_yaml(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text("providers:\n  groq:\n    type: groq\n")
        result = load_config(path)
        assert "providers" in result
        assert "groq" in result["providers"]

    def test_empty_file(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text("")
        result = load_config(path)
        assert result == {}


# --------------------------------------------------------------------------- #
# opencode_config_sync: build_gomodel_provider
# --------------------------------------------------------------------------- #

class TestBuildGoModelProvider:
    def test_collects_real_models(self):
        config = {
            "providers": {
                "groq": {"models": [{"id": "llama-3.1-8b"}]},
                "gemini": {"models": [{"id": "gemini-2.0-flash"}]},
            },
        }
        result = build_gomodel_provider(config)
        assert result["name"] == "GoModel"
        assert "groq/llama-3.1-8b" in result["models"]
        assert "gemini/gemini-2.0-flash" in result["models"]

    def test_collects_virtual_models(self):
        config = {
            "providers": {},
            "virtual_models": [
                {"source": "free", "description": "All free models"},
                {"source": "llama-31-8b", "description": "[cross-provider]"},
            ],
        }
        result = build_gomodel_provider(config)
        assert "free" in result["models"]
        assert "llama-31-8b" in result["models"]

    def test_avoids_double_prefix(self):
        config = {
            "providers": {
                "openrouter": {"models": [{"id": "openrouter/free"}]},
            },
        }
        result = build_gomodel_provider(config)
        assert "openrouter/free" in result["models"]
        assert "openrouter/openrouter/free" not in result["models"]

    def test_empty_config(self):
        result = build_gomodel_provider({})
        assert result["models"] == {}

    def test_skips_non_dict_providers(self):
        config = {"providers": {"bad": "not-a-dict"}}
        result = build_gomodel_provider(config)
        assert result["models"] == {}

    def test_skips_models_without_id(self):
        config = {"providers": {"groq": {"models": [{"description": "no id"}]}}}
        result = build_gomodel_provider(config)
        assert result["models"] == {}

    def test_carries_the_v2_provider_shape(self) -> None:
        """OpenCode 2.0.27 is not backward-compatible with the v1 block.

        Measured 2026-10-20 by the client's own author (dotfiles 7768754): v2
        requires `npm`, treats provider-level `id`/`api`/`_generated_by` as
        "unsupported legacy setting" (dropped, then `TypeError: Invalid URL`
        at LLM.compile), and does not expand `{env:...}` inside `options`, so
        `apiKey` reached the gateway literally and was answered `invalid master
        key`. The working shape is this one — npm + env + baseURL + models.
        """
        result = build_gomodel_provider({})
        assert result["npm"] == "@ai-sdk/openai-compatible"
        assert result["env"] == ["GOMODEL_MASTER_KEY"]
        assert result["options"] == {"baseURL": "http://localhost:8080/v1"}
        assert "id" not in result
        assert "api" not in result
        assert "_generated_by" not in result


# --------------------------------------------------------------------------- #
# opencode v2: a declared `limit` is what keeps max_completion_tokens legal
# --------------------------------------------------------------------------- #

class TestOpenCodeModelLimits:
    """v2 sends the model's `limit.output` as `max_completion_tokens`.

    With no `limit` in the block it picked a value above Groq's ceiling, and the
    user's prompt died with Groq's own sentence — reproduced through the gateway
    on 2026-10-20 against groq/qwen/qwen3.8-27b:

      400 `max_completion_tokens` must be less than or equal to `16384`,
      the maximum value for `max_completion_tokens` is less than the
      `context_window` for this model

    with `max_completion_tokens=32000`; 16384 answered PONG. The numbers are the
    ones Goose and mcode already use for this same gateway: Groq's 16384 ceiling
    and an output cap of 4096, the measured minimum across the gateway's legs
    (groq/allam caps there — see build_minimax_entry). Both keys are required by
    v2's schema (models.<id>.limit: {context, output}).
    """

    def test_a_groq_model_carries_groqs_own_ceiling(self):
        config = {"providers": {"groq": {"models": [{"id": "qwen/qwen3.8-27b"}]}}}
        m = build_gomodel_provider(config)["models"]["groq/qwen/qwen3.8-27b"]
        assert m["limit"] == {"context": 16384, "output": 4096}

    def test_a_non_groq_model_carries_the_gateway_default(self):
        config = {"providers": {"gemini": {"models": [{"id": "gemini-3.8-flash"}]}}}
        m = build_gomodel_provider(config)["models"]["gemini/gemini-3.8-flash"]
        assert m["limit"] == {"context": 128000, "output": 4096}

    def test_a_pool_carries_the_safe_output_cap(self):
        """A pool is heterogeneous — `aa-coding` routes through Groq legs — and
        the client's cap is the one every leg has to accept."""
        config = {"providers": {}, "virtual_models": [{"source": "aa-coding"}]}
        m = build_gomodel_provider(config)["models"]["aa-coding"]
        assert m["limit"] == {"context": 128000, "output": 4096}

    def test_the_bare_groq_pool_is_a_groq_pool(self):
        config = {
            "providers": {"groq": {"models": [{"id": "a"}]}},
            "virtual_models": [{"source": "groq"}],
        }
        m = build_gomodel_provider(config)["models"]["groq"]
        assert m["limit"] == {"context": 16384, "output": 4096}

    def test_every_model_has_both_limit_keys(self):
        config = {
            "providers": {
                "groq": {"models": [{"id": "a"}]},
                "gemini": {"models": [{"id": "b"}]},
            },
            "virtual_models": [{"source": "free"}],
        }
        models = build_gomodel_provider(config)["models"]
        assert models
        for mid, entry in models.items():
            assert set(entry["limit"]) == {"context", "output"}, mid


# --------------------------------------------------------------------------- #
# opencode_config_sync: load_json (JSONC)
# --------------------------------------------------------------------------- #

class TestLoadJson:
    def test_missing_file(self, tmp_path):
        assert load_json(tmp_path / "nope.jsonc") == {}

    def test_valid_json(self, tmp_path):
        path = tmp_path / "test.jsonc"
        path.write_text('{"key": "value"}')
        assert load_json(path) == {"key": "value"}

    def test_strips_comments(self, tmp_path):
        path = tmp_path / "test.jsonc"
        path.write_text('{"key": "value" // comment\n}')
        assert load_json(path) == {"key": "value"}

    def test_strips_trailing_commas(self, tmp_path):
        path = tmp_path / "test.jsonc"
        path.write_text('{"key": "value",}')
        assert load_json(path) == {"key": "value"}

    def test_invalid_json(self, tmp_path):
        path = tmp_path / "test.jsonc"
        path.write_text("not json at all")
        assert load_json(path) is None

    def test_url_in_string_preserved(self, tmp_path):
        """Regression: '//' inside strings (URLs) must not be treated as comments."""
        path = tmp_path / "test.jsonc"
        path.write_text('{"baseURL": "http://localhost:8080/v1"}')
        result = load_json(path)
        assert result == {"baseURL": "http://localhost:8080/v1"}

    def test_block_comments(self, tmp_path):
        path = tmp_path / "test.jsonc"
        path.write_text('{\n  /* block\n     comment */\n  "key": "value"\n}')
        assert load_json(path) == {"key": "value"}

    def test_escaped_quote_with_slashes(self, tmp_path):
        path = tmp_path / "test.jsonc"
        path.write_text('{"s": "quote \\" then http://x // not comment"}')
        result = load_json(path)
        assert result["s"] == 'quote " then http://x // not comment'

    def test_trailing_comma_nested(self, tmp_path):
        path = tmp_path / "test.jsonc"
        path.write_text('{"a": {"b": 1,}, "c": [1, 2,]}')
        assert load_json(path) == {"a": {"b": 1}, "c": [1, 2]}

    def test_empty_file(self, tmp_path):
        path = tmp_path / "test.jsonc"
        path.write_text("")
        assert load_json(path) is None

    def test_string_as_last_array_item(self, tmp_path):
        """Regression: the closer after a STRING must not eat that string's quote.

        The trailing-comma strip used to decide "was the previous token a comma"
        from a counter that strings never updated, so `[1, "x"]` looked like
        `[1, "x",]`. The deleted quote makes the file unparseable, and load_json's
        contract then says "back it up and rebuild" — which silently discards every
        setting the user made by hand. Real clients hit this constantly: the args
        arrays of an MCP server, a model list, a provider's `models`.
        """
        path = tmp_path / "test.jsonc"
        path.write_text('{"args": ["npx", "-y", "--isolated"],\n "n": [1, "x"]}')
        assert load_json(path) == {"args": ["npx", "-y", "--isolated"], "n": [1, "x"]}

    def test_string_as_last_object_member(self, tmp_path):
        path = tmp_path / "test.jsonc"
        path.write_text('{"a": {"k": 1, "s": "v"}}')
        assert load_json(path) == {"a": {"k": 1, "s": "v"}}

    def test_real_trailing_comma_after_a_string_is_still_stripped(self, tmp_path):
        """The fix must not disable the thing the strip was written for."""
        path = tmp_path / "test.jsonc"
        path.write_text('{"n": [1, "x",], "s": "v",}')
        assert load_json(path) == {"n": [1, "x"], "s": "v"}


# --------------------------------------------------------------------------- #
# opencode_config_sync: end-to-end sync (data-loss regressions)
# --------------------------------------------------------------------------- #

class TestSyncOpencodeConfig:
    @pytest.fixture
    def gomodel_config(self, tmp_path):
        import yaml
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({
            "providers": {"groq": {"models": [{"id": "llama-3.1-8b"}]}},
            "virtual_models": [{"source": "free", "description": "all free"}],
        }))
        return yaml.safe_load(path.read_text())

    def test_user_settings_survive_resync(self, gomodel_config, tmp_path):
        """Regression: re-running sync must not wipe user settings.

        The old load_json corrupted URLs like http://localhost:8080/v1
        (treated as // comments), failed to parse, returned {}, and the
        subsequent write destroyed the user's entire OpenCode config.
        """
        oc_path = tmp_path / "opencode.jsonc"

        sync_opencode(gomodel_config, oc_path)
        # Simulate user customizing their config after first sync
        data = json.loads(oc_path.read_text())
        data["theme"] = "solarized"
        data["keybinds"] = {"leader": "ctrl+a"}
        oc_path.write_text(json.dumps(data, indent=2))

        sync_opencode(gomodel_config, oc_path)
        result = json.loads(oc_path.read_text())
        assert result["theme"] == "solarized"
        assert result["keybinds"] == {"leader": "ctrl+a"}
        assert "gomodel" in result["provider"]

    def test_user_providers_preserved(self, gomodel_config, tmp_path):
        oc_path = tmp_path / "opencode.jsonc"
        oc_path.write_text(json.dumps({
            "provider": {
                "anthropic": {"id": "anthropic", "models": {}},
            },
        }))
        sync_opencode(gomodel_config, oc_path)
        result = json.loads(oc_path.read_text())
        assert "anthropic" in result["provider"]
        assert "gomodel" in result["provider"]

    def test_stale_autogen_providers_removed(self, gomodel_config, tmp_path):
        """Entries generated by modelfisher (legacy localhost or new tag) are removed."""
        oc_path = tmp_path / "opencode.jsonc"
        oc_path.write_text(json.dumps({
            "provider": {
                # Legacy autogen (localhost baseURL) — should be removed
                "bai": {"id": "bai", "api": "openai",
                        "options": {"apiKey": "x",
                                    "baseURL": "http://localhost:8080/v1"}},
                # New-style tagged — should be removed
                "anthropic": {"id": "anthropic", "api": "openai",
                              "_generated_by": "modelfisher",
                              "options": {"apiKey": "x",
                                          "baseURL": "http://localhost:8080/v1"}},
                # User provider (non-localhost, no tag) — must be preserved
                "openai": {"id": "openai", "api": "openai",
                           "options": {"apiKey": "x",
                                       "baseURL": "https://api.openai.com/v1"}},
                # Non-openai entry — always preserved
                "gemini": {"id": "gemini"},
            },
        }))
        sync_opencode(gomodel_config, oc_path)
        result = json.loads(oc_path.read_text())
        assert "bai" not in result["provider"]
        assert "anthropic" not in result["provider"]
        assert "openai" in result["provider"]
        assert "gemini" in result["provider"]

    def test_unparseable_config_is_backed_up_and_refused(self, gomodel_config, tmp_path):
        """A file we cannot read is not an empty file. Rebuilding it from scratch
        writes only the keys we own — which is how a hand-edited OpenCode config
        lost `model`, `small_model`, `instructions`, `enabled_providers` and the
        rest, measured live. So: back up, then stop."""
        oc_path = tmp_path / "opencode.jsonc"
        original = "{ completely broken content"
        oc_path.write_text(original)
        with pytest.raises(RuntimeError, match="does not parse"):
            sync_opencode(gomodel_config, oc_path)
        backups = list(tmp_path.glob("opencode.jsonc.bak.*"))
        assert len(backups) == 1
        assert backups[0].read_text() == original
        assert oc_path.read_text() == original  # untouched, still fixable in place

    def test_empty_config_is_not_a_refusal(self, gomodel_config, tmp_path):
        """No bytes = nothing to lose, so a 0-byte file is written through.
        The refusal is only for content that might be a person's settings."""
        oc_path = tmp_path / "opencode.jsonc"
        oc_path.write_text("")
        sync_opencode(gomodel_config, oc_path)
        assert json.loads(oc_path.read_text())["provider"]["gomodel"]
        assert not list(tmp_path.glob("opencode.jsonc.bak.*"))

    def test_schema_added(self, gomodel_config, tmp_path):
        oc_path = tmp_path / "opencode.jsonc"
        sync_opencode(gomodel_config, oc_path)
        result = json.loads(oc_path.read_text())
        assert result["$schema"] == "https://opencode.ai/config.json"

    def test_dry_run_does_not_write(self, gomodel_config, tmp_path):
        oc_path = tmp_path / "opencode.jsonc"
        sync_opencode(gomodel_config, oc_path, dry_run=True)
        assert not oc_path.exists()


# --------------------------------------------------------------------------- #
# OpenCode Zen declared client-only: the catch belongs in the client that can call it
# --------------------------------------------------------------------------- #

class TestSyncOpencodeZen:
    """`"client_only": True` in sync_config.py routes Zen's `-free` ids here.

    The live registry declares that flag (2026-10-11): Zen's free tier is
    session-bound — OpenCode's `/connect` stores the key in
    ~/.local/share/opencode/auth.json and upstream answers a gateway forward
    with 403 "OpenCode's free tier can only be used from within OpenCode" (6 of
    7 caught ids, measured). The tests still state the declaration they are
    testing through the autouse fixture rather than reading the live registry,
    because the branch is the user's call to make in sync_config.py and not
    something this code should hard-code.

    The reason the branch exists is read off the docs, not inferred from a failure:
    opencode.ai/docs/zen serves each model on its own endpoint with its own AI SDK
    package (/v1/responses, /v1/messages, /v1/models/<id>, /v1/chat/completions), so
    one generic OpenAI forward may fail on it — while OpenCode's built-in `opencode`
    provider, which knows that table, cannot.
    """

    @pytest.fixture(autouse=True)
    def declared_client_only(self, monkeypatch):
        monkeypatch.setattr("providers.PROVIDERS", {
            "opencode": {"base_url": "https://opencode.ai/zen/v1",
                         "free_suffix": "-free", "client_only": True}})

    @pytest.fixture
    def zen_config(self):
        return {
            "providers": {
                "groq": {"models": [{"id": "llama-3.1-8b"}]},
                "opencode": {"models": [
                    {"id": "mimo-v2.5-free"},
                    {"id": "nemotron-3-ultra-free"},
                    # Zen's listing states no modality for any model, so the name is
                    # the only evidence that this one answers /v1/systemone and never
                    # a chat completion.
                    {"id": "jev-1.13-free"},
                    {"id": "hidden-generator",
                     "metadata": {"modes": ["image_generation"]}},
                ]},
            },
            "virtual_models": [{"source": "free", "description": "all free"}],
        }

    def test_names_the_chat_free_ids_and_nothing_else(self, zen_config):
        zen = build_zen_provider(zen_config)
        assert sorted(zen["models"]) == ["mimo-v2.5-free", "nemotron-3-ultra-free"]
        assert zen["_generated_by"] == "modelfisher"

    def test_it_names_ids_only_because_zen_has_no_single_endpoint(self, zen_config):
        """No npm, no baseURL: overriding Zen's per-model routing is the bug."""
        zen = build_zen_provider(zen_config)
        assert "options" not in zen and "npm" not in zen and "baseURL" not in str(zen)

    def test_no_zen_block_without_the_client_only_flag(self, zen_config, monkeypatch):
        """An ordinary provider's ids go to the gateway block, not here — the flag
        is what decides, not the provider's name."""
        monkeypatch.setattr("providers.PROVIDERS", {"opencode": {"base_url": "x"}})
        assert build_zen_provider(zen_config) is None

    def test_no_block_when_nothing_was_caught(self):
        for cfg in ({"providers": {}}, {"providers": {"opencode": {"models": []}}},
                    {"providers": {"opencode": {"models": [{"id": "jev-1.13-free"}]}}}):
            assert build_zen_provider(cfg) is None

    def test_the_gateway_block_never_holds_a_client_only_id(self, zen_config):
        """One catch, two routes: gomodel lists groq, Zen lists its own."""
        assert not any(m.startswith("opencode/")
                       for m in build_gomodel_provider(zen_config)["models"])

    def test_sync_writes_both_blocks_and_counts_them_apart(self, zen_config, tmp_path):
        oc_path = tmp_path / "opencode.jsonc"
        note = sync_opencode(zen_config, oc_path)
        result = json.loads(oc_path.read_text())
        assert sorted(result["provider"]) == ["gomodel", "opencode"]
        # gomodel holds groq/llama-3.1-8b plus the `free` VM; Zen holds its own two.
        assert "2 models, 2 Zen" in note

    def test_an_enabled_providers_allowlist_learns_our_id_and_keeps_the_rest(
            self, zen_config, tmp_path):
        """opencode.ai/docs/config: "When set, only the specified providers will be
        enabled and all others will be ignored" — so a block for a provider the
        allowlist omits is a block that does nothing."""
        oc_path = tmp_path / "opencode.jsonc"
        oc_path.write_text(json.dumps({"enabled_providers": ["gomodel", "anthropic"]}))
        sync_opencode(zen_config, oc_path)
        assert json.loads(oc_path.read_text())["enabled_providers"] == [
            "gomodel", "anthropic", "opencode"]

    def test_no_allowlist_is_invented_when_the_user_set_none(self, zen_config, tmp_path):
        """Absent means every provider is enabled, so writing the key would narrow
        the user's config rather than extend it."""
        oc_path = tmp_path / "opencode.jsonc"
        sync_opencode(zen_config, oc_path)
        assert "enabled_providers" not in json.loads(oc_path.read_text())

    def test_the_block_survives_its_own_stale_prune(self, zen_config, tmp_path):
        """The prune deletes any entry carrying our marker except the ones just
        written, so a second run must not delete the first one's Zen block."""
        oc_path = tmp_path / "opencode.jsonc"
        sync_opencode(zen_config, oc_path)
        sync_opencode(zen_config, oc_path)
        assert "opencode" in json.loads(oc_path.read_text())["provider"]

    def test_a_stale_block_goes_when_the_catch_does(self, zen_config, tmp_path):
        oc_path = tmp_path / "opencode.jsonc"
        sync_opencode(zen_config, oc_path)
        del zen_config["providers"]["opencode"]
        sync_opencode(zen_config, oc_path)
        assert "opencode" not in json.loads(oc_path.read_text())["provider"]

    def test_a_systemone_id_is_named_by_the_name_only(self):
        """Documented in Zen's own table; the listing carries no modality."""
        from providers import is_systemone_model
        assert is_systemone_model("jev-1.13-free") is True
        assert is_systemone_model("JEV-1.13") is True
        for chat in ("mimo-v2.5-free", "nemotron-3.5-lightning-free",
                     "deepseek-v4-flash-free", "space-bunny-free", "longcat-2.5"):
            assert is_systemone_model(chat) is False


# --------------------------------------------------------------------------- #
# OpenCode Zen: gateway-routed is the shape a user may still choose
# --------------------------------------------------------------------------- #

class TestOpencodeGatewayRouted:
    """The live registry declares `"client_only": True` today (see
    TestClientAgentScope), so Zen reaches OpenCode through its own provider
    block. Declaring no flags at all — an ordinary provider — is the other legal
    shape, and this class holds its behaviour with the live registry out of the
    way, so editing one flag cannot quietly change what the other shape does.

    Both exclusions are non-negotiable either way: `is_vm_excluded()` is True
    because the `-free` ids must never join a shared pool (they are free only
    inside OpenCode), and `is_client_excluded()` is True under `client_only`
    because a chat client offered a gateway route gets a 403 on the first call.
    """

    FAKE = {"opencode": {"base_url": "https://opencode.ai/zen/v1",
                         "free_suffix": "-free"}}

    def test_a_plain_provider_is_neither_client_excluded_nor_pool_excluded(
            self, monkeypatch):
        """No flags: reachable by a client through the gateway, and pooled like
        any other catch — the shape this repo shipped first, kept honest."""
        import providers
        monkeypatch.setattr(providers, "PROVIDERS", dict(self.FAKE))
        from providers import is_client_excluded, is_vm_excluded
        assert is_client_excluded("opencode") is False
        assert is_vm_excluded("opencode") is False

    def test_the_gateway_block_names_them_when_not_client_only(self, monkeypatch,
                                                               tmp_path):
        """Without the flag the ids are an ordinary provider's, so OpenCode's
        block for the gateway carries them — the failure the user reported was
        that this was true WITH the flag."""
        import providers
        monkeypatch.setattr(providers, "PROVIDERS", dict(self.FAKE))
        config = {
            "providers": {"groq": {"models": [{"id": "llama-3.1-8b"}]},
                          "opencode": {"models": [{"id": "mimo-v2.5-free"}]}},
            "virtual_models": [
                {"source": "free", "targets": [{"model": "groq/llama-3.1-8b"}]},
                {"source": "opencode", "targets": [{"model": "opencode/mimo-v2.5-free"}]},
            ],
        }
        oc_path = tmp_path / "opencode.jsonc"
        note = sync_opencode(config, oc_path)
        providers_block = json.loads(oc_path.read_text())["provider"]
        assert list(providers_block) == ["gomodel"]
        models = providers_block["gomodel"]["models"]
        assert "opencode" in models and "opencode/mimo-v2.5-free" in models
        assert "Zen" not in note


# --------------------------------------------------------------------------- #
# Per-client scope: which agent configs may name a provider's models
# --------------------------------------------------------------------------- #

class TestClientAgentScope:
    """An `aggregate_vm_excluded` provider is isolated from the *pools*, and a
    `client_only` one is isolated from the clients too — Zen is the second
    today. Zen's free tier is session-bound: OpenCode's `/connect` stores the
    key in ~/.local/share/opencode/auth.json, and a gateway forward answers 403
    "OpenCode's free tier can only be used from within OpenCode" on 6 of the 7
    caught ids (measured 2026-10-04). So goose's gomodel.json and qoder's
    settings.json each carried 9 `opencode` entries — 7 models plus the VM and
    a router id — that failed on the first call in a client that is not
    OpenCode, while opencode.jsonc's own gomodel block offered the same nine
    through a route that cannot serve them.

    The two confinements answer two different questions and `client_only` is
    the stronger one: `is_vm_excluded()` keeps an id out of a shared pool,
    `is_client_excluded()` keeps it out of every client's list — and then
    `build_zen_provider()` writes the ids into OpenCode's own `provider.opencode`
    block, which is the only route that works. The models are not lost, they
    move.

    `"client_agents": ["opencode"]` is a third, weaker question — which client
    may name a *gateway-reachable* provider — and it stays in the registry
    beside `client_only` because it is what decides for a provider that keeps
    its VM. It fails closed: a list builder that names no client gets a
    restricted provider's models dropped, never offered to everything.
    """

    CONFIG = {
        "providers": {
            "groq": {"models": [{"id": "llama-3.1-8b"}]},
            "opencode": {"models": [{"id": "mimo-v2.5-free"},
                                    {"id": "space-bunny-free"}]},
        },
        "virtual_models": [
            {"source": "free", "targets": [{"model": "groq/llama-3.1-8b"}]},
            {"source": "opencode", "targets": [{"model": "opencode/mimo-v2.5-free"}]},
        ],
    }

    def _names_opencode(self, names) -> bool:
        return any(str(n).split("/")[0] == "opencode" for n in names)

    # --- the predicate ----------------------------------------------------- #

    def test_an_unrestricted_provider_is_offered_to_every_client(self):
        from providers import client_may_offer
        assert client_may_offer("groq", "goose") is True
        assert client_may_offer("groq", "qoder") is True
        assert client_may_offer("groq", None) is True

    def test_a_scoped_provider_is_offered_only_to_the_clients_named(self):
        from providers import client_may_offer
        assert client_may_offer("opencode", "opencode") is True
        assert client_may_offer("opencode", "goose") is False
        assert client_may_offer("opencode", "qoder") is False

    def test_no_client_named_means_a_scoped_provider_is_not_offered(self):
        """Forgets to pass `agent` must mean *fewer* models, never more — the bug
        this whole class exists for was a list builder that never asked."""
        from providers import client_may_offer
        assert client_may_offer("opencode", None) is False

    def test_the_registry_declares_opencode_client_only(self):
        """The live registry, read as it will sync. `client_only` implies the
        other three gates, so the four predicates are asserted together — that
        is what stops a half-edited flag from shipping a leak."""
        from providers import (is_aggregate_excluded, is_client_only,
                               is_vm_excluded, is_client_excluded)
        assert is_client_only("opencode") is True
        assert is_vm_excluded("opencode") is True       # no shared pool
        assert is_client_excluded("opencode") is True   # no client's gateway list
        # The per-client scope stays declared beside it: it is what decides for
        # a provider that keeps its VM, and a reader should see both answers.
        from sync_config import PROVIDERS
        assert PROVIDERS["opencode"]["client_agents"] == ["opencode"]
        assert is_aggregate_excluded("opencode") is True

    # --- the two list builders, per client --------------------------------- #

    def test_goose_and_qoder_lists_hold_no_opencode_model_or_vm(self):
        for agent in ("goose", "qoder", None):
            models = collect_model_ids(self.CONFIG, agent=agent)
            assert not self._names_opencode(models), (agent, models)
        assert any(m.startswith("groq/") for m in collect_model_ids(self.CONFIG, agent="goose"))
        assert "free" in collect_model_ids(self.CONFIG, agent="goose")

    def test_no_client_gets_a_client_only_id_through_the_gateway(self):
        """Every client, including OpenCode itself: the gateway route answers 403
        on 6 of 7 caught ids, so no list may name one — not even the list of the
        client the ids belong to. `None` (no client named) is included because a
        builder that forgets to ask must still fail closed."""
        for agent in ("opencode", "goose", "qoder", None):
            models = collect_model_ids(self.CONFIG, agent=agent)
            assert not self._names_opencode(models), (agent, models)
        # The rest of the gateway is unaffected.
        for agent in ("opencode", "goose", "qoder"):
            assert "groq/llama-3.1-8b" in collect_model_ids(self.CONFIG, agent=agent)

    def test_the_opencode_provider_block_holds_no_opencode_name(self):
        """`build_gomodel_provider` is the one caller that writes OpenCode's own
        file, and it obeys the same rule when asked for OpenCode itself — the
        leak the user reported was exactly this file naming `opencode/*`."""
        provider = build_gomodel_provider(self.CONFIG, agent="opencode")
        assert not self._names_opencode(provider["models"])
        assert "groq/llama-3.1-8b" in provider["models"]
        other = build_gomodel_provider(self.CONFIG, agent="qoder")
        assert not self._names_opencode(other["models"])

    # --- through the real syncers ----------------------------------------- #

    def test_goose_writes_no_opencode_name(self, tmp_path):
        out = tmp_path / "gomodel.json"
        sync_goose(self.CONFIG, out, {"store_secret": False},
                   goose_config_path=tmp_path / "config.yml",
                   secrets_path=tmp_path / "secrets.yaml")
        assert not self._names_opencode(json.loads(out.read_text())["models"])

    def test_qoder_writes_no_opencode_name(self, tmp_path):
        out = tmp_path / "settings.json"
        out.write_text("{}")
        sync_qoder(self.CONFIG, out)
        assert not self._names_opencode(
            json.loads(out.read_text())["providers"][QODER_PROVIDER_ID]["model"])

    def test_opencodes_own_file_keeps_them_in_zens_own_block(self, tmp_path):
        """The ids do not vanish, they move: the gomodel block loses them and
        `provider.opencode` gains them — ids only, because OpenCode's built-in
        provider already knows each Zen model's own endpoint. This is the
        measured fix for the live file, which had the nine gateway names and no
        Zen block at all."""
        oc_path = tmp_path / "opencode.jsonc"
        note = sync_opencode(self.CONFIG, oc_path)
        providers_block = json.loads(oc_path.read_text())["provider"]
        assert sorted(providers_block) == ["gomodel", "opencode"]
        assert not self._names_opencode(providers_block["gomodel"]["models"])
        zen_models = providers_block["opencode"]["models"]
        assert sorted(zen_models) == ["mimo-v2.5-free", "space-bunny-free"]
        # ids only: no npm, no baseURL overriding Zen's per-model routing
        assert set(zen_models["mimo-v2.5-free"]) == {"name"}
        assert "2 Zen" in note

    def test_the_live_registry_routes_the_live_ids_into_zens_block(self):
        """The registry as it syncs today, through the real builders: no list
        names `opencode/*` through the gateway — not goose's, not qoder's, not
        OpenCode's own gateway block — and Zen's block carries the ids. The
        caught ids are the live ones a sync measured, added to a copy of the
        registry entry because `build_zen_provider` reads what the sync wrote."""
        from sync_config import PROVIDERS
        config = {
            "providers": {
                "groq": {"models": [{"id": "llama-3.1-8b"}]},
                "opencode": dict(PROVIDERS["opencode"], **{"models": [
                    {"id": "space-bunny-free"},   # the one id the gateway served
                    {"id": "mimo-v2.5-free"},     # 403 through the gateway
                ]}),
            },
        }
        for agent in ("goose", "qoder", "opencode"):
            assert not self._names_opencode(collect_model_ids(config, agent=agent))
        zen = build_zen_provider(config)
        assert zen is not None, "client_only must route the ids into Zen's block"
        assert sorted(zen["models"]) == ["mimo-v2.5-free", "space-bunny-free"]
        assert all(set(v) == {"name"} for v in zen["models"].values())


# --------------------------------------------------------------------------- #
# benchmarks: VM ranking (VM_BENCHMARK_RANKING)
# --------------------------------------------------------------------------- #

class TestParseRankingSpec:
    def test_simple(self):
        assert parse_ranking_spec("aa-coding") == ("aa", "coding")

    def test_ranking_with_hyphen(self):
        # benchmark "aa" is matched first, remainder is the ranking name
        assert parse_ranking_spec("aa-web-dev") == ("aa", "web-dev")

    def test_unknown_benchmark(self):
        assert parse_ranking_spec("nope-coding") is None

    def test_non_string(self):
        assert parse_ranking_spec(None) is None
        assert parse_ranking_spec(42) is None


class TestBenchmarkRankingAccumulatesAcrossSources:
    """`run_benchmarks` must rank ONCE, with every source's results merged.

    It used to call `apply_vm_rankings` INSIDE the per-source loop, so each pass
    only knew its own `<benchmark>-<ranking>` keys. Measured on the real sync:
    AA's pass ranked all 33 list-based VMs ("free: re-ranked by aa-coding →
    aa-intelligence"), then ARENA's pass ran the same function with only
    `arena-webdev` in hand and printed two warnings per VM:

        ⚠️  free: ranking 'aa-coding' was not computed this run, skipping.

    Today that is only noise — with no usable spec, `apply_vm_rankings` leaves
    each VM alone — but it is a trap the moment arena-webdev reaches the chain.
    A 6-model arena ranking would then be applied on its own in the second pass
    and CLOBBER the 690-model AA ordering, which is exactly what the
    sync_config.py comment warns against ("a 5-model ranking must not displace
    aa-coding as the order of every list VM").
    """

    def _config(self):
        return {
            "providers": {
                "groq": {"models": [{"id": "m1"}, {"id": "m3"}]},
                "gemini": {"models": [{"id": "m2"}]},
            },
            "virtual_models": [
                {"source": "free", "description": "All free chat models",
                 "strategy": "round_robin",
                 "targets": [{"model": "groq/m1"}, {"model": "gemini/m2"},
                             {"model": "groq/m3"}]},
            ],
        }

    def _sources(self):
        return {
            "aa": {"url": "https://x/aa", "rankings": ["coding"]},
            "arena": {"url": "https://x/arena", "kind": "public",
                      "rankings": ["webdev"]},
        }

    @staticmethod
    def _rows(models, field):
        """Benchmark rows shaped the way match_and_rank reads them: a `name`
        that matches a config model, and an `evaluations` score to sort on."""
        return [{"name": m, "evaluations": {field: 100 - i}}
                for i, m in enumerate(models)]

    def _run(self, tmp_path, aa_order, arena_order, monkeypatch):
        from benchmarks import run_benchmarks
        import benchmarks as B
        # Pin the chain to the two sources under test, and give aa the key its
        # availability check wants — otherwise `_resolve_vm_specs` returns [] and
        # no ranking happens at all, which would make every assertion vacuous.
        monkeypatch.setattr(B, "VM_RANKING_DEFAULT", ["aa-coding", "arena-webdev"])
        monkeypatch.setenv("AA_API_KEY", "k")
        rows = {
            "aa": self._rows(aa_order, "artificial_analysis_coding_index"),
            "arena": self._rows(arena_order, "rating"),
        }
        real_fetch = B.fetch_benchmark_data
        B.fetch_benchmark_data = lambda name, cfg: rows[name]
        try:
            config = self._config()
            run_benchmarks(config, tmp_path / "config.yaml")
            return config
        finally:
            B.fetch_benchmark_data = real_fetch

    def test_second_source_does_not_clobber_the_first(self, tmp_path, monkeypatch):
        # The chain is aa-coding then arena-webdev, so AA orders first and
        # arena-webdev only orders what AA left over. Before the fix the arena
        # pass ran alone and produced groq/m3 first — a 2-model ranking
        # displacing the whole AA order.
        config = self._run(tmp_path, ["gemini/m2", "groq/m1"],
                           ["groq/m3", "gemini/m2"], monkeypatch)
        vm = next(v for v in config["virtual_models"] if v["source"] == "free")
        assert [t["model"] for t in vm["targets"]] == ["gemini/m2", "groq/m1", "groq/m3"]

    def test_no_not_computed_warnings_for_a_chain_member(self, tmp_path,
                                                         monkeypatch, capsys):
        self._run(tmp_path, ["gemini/m2", "groq/m1"], ["groq/m3"], monkeypatch)
        out = capsys.readouterr().out
        # aa-coding IS computed this run, so no VM may claim otherwise — that
        # warning is the visible symptom of the per-source call.
        assert "was not computed this run" not in out, out

    def test_ranking_is_applied_once_with_merged_keys(self, tmp_path, monkeypatch):
        """Every source's rankings reach a single apply_vm_rankings call."""
        import benchmarks as B
        from benchmarks import run_benchmarks
        monkeypatch.setattr(B, "VM_RANKING_DEFAULT", ["aa-coding", "arena-webdev"])
        monkeypatch.setenv("AA_API_KEY", "k")
        seen = []
        real_apply = B.apply_vm_rankings

        def spy(config, ranked, dry_run=False):
            seen.append(dict(ranked))
            return real_apply(config, ranked, dry_run=dry_run)
        B.apply_vm_rankings = spy
        real_fetch = B.fetch_benchmark_data
        rows = {"aa": self._rows(["gemini/m2"], "artificial_analysis_coding_index"),
                "arena": self._rows(["groq/m3"], "rating")}
        B.fetch_benchmark_data = lambda name, cfg: rows[name]
        try:
            run_benchmarks(self._config(), tmp_path / "config.yaml")
        finally:
            B.apply_vm_rankings = real_apply
            B.fetch_benchmark_data = real_fetch
        # One call, carrying both sources' rankings (aa also yields
        # aa-intelligence, which the real BENCHMARKS entry declares).
        assert len(seen) == 1, seen
        assert {"aa-coding", "arena-webdev"} <= set(seen[0]), seen


class TestApplyVmRankings:
    def _config(self):
        return {
            "virtual_models": [
                {"source": "free", "description": "All free chat models",
                 "strategy": "round_robin",
                 "targets": [{"model": "groq/m1"}, {"model": "gemini/m2"},
                             {"model": "groq/m3"}]},
                {"source": "other", "strategy": "round_robin",
                 "targets": [{"model": "x/y"}]},
            ],
        }

    def _ranked(self):
        return {"aa-coding": ["gemini/m2", "groq/m1"]}

    def test_reorders_by_rank_and_sets_failover(self):
        config = self._config()
        with patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "aa-coding"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            applied = apply_vm_rankings(config, self._ranked())
        assert applied == {"free": 3}
        vm = config["virtual_models"][0]
        assert vm["strategy"] == "failover"
        assert [t["model"] for t in vm["targets"]] == ["gemini/m2", "groq/m1", "groq/m3"]

    def test_default_ranks_all_list_vms_when_api_key_set(self):
        config = self._config()
        with patch("benchmarks.VM_BENCHMARK_RANKING", {}), \
             patch("benchmarks.VM_RANKING_DEFAULT", "aa-coding"), \
             patch.dict(os.environ, {"AA_API_KEY": "k"}):
            applied = apply_vm_rankings(config, self._ranked())
        assert set(applied) == {"free", "other"}
        assert config["virtual_models"][0]["strategy"] == "failover"

    def test_default_skips_when_api_key_missing(self):
        config = self._config()
        with patch("benchmarks.VM_BENCHMARK_RANKING", {}), \
             patch("benchmarks.VM_RANKING_DEFAULT", "aa-coding"), \
             patch.dict(os.environ, {}, clear=True):
            applied = apply_vm_rankings(config, self._ranked())
        assert applied == {}
        assert config["virtual_models"][0]["strategy"] == "round_robin"

    def test_opt_out_via_none_override(self):
        config = self._config()
        with patch("benchmarks.VM_BENCHMARK_RANKING", {"free": None}), \
             patch("benchmarks.VM_RANKING_DEFAULT", "aa-coding"), \
             patch.dict(os.environ, {"AA_API_KEY": "k"}):
            applied = apply_vm_rankings(config, self._ranked())
        assert applied == {"other": 1}
        assert config["virtual_models"][0]["strategy"] == "round_robin"

    def test_override_changes_spec(self):
        config = self._config()
        with patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "aa-intelligence"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", "aa-coding"), \
             patch.dict(os.environ, {"AA_API_KEY": "k"}):
            applied = apply_vm_rankings(
                config, {"aa-intelligence": ["groq/m3"], "aa-coding": ["gemini/m2"]})
        vm = config["virtual_models"][0]
        assert [t["model"] for t in vm["targets"]] == ["groq/m3", "groq/m1", "gemini/m2"]

    def test_benchmark_vms_never_re_ranked(self):
        config = {"virtual_models": [
            {"source": "aa-coding", "strategy": "round_robin",
             "targets": [{"model": "a/1"}, {"model": "b/2"}]},
            {"source": "aa-intelligence", "strategy": "round_robin",
             "targets": [{"model": "a/1"}]},
        ]}
        with patch("benchmarks.VM_BENCHMARK_RANKING", {}), \
             patch("benchmarks.VM_RANKING_DEFAULT", "aa-coding"), \
             patch.dict(os.environ, {"AA_API_KEY": "k"}):
            applied = apply_vm_rankings(config, {"aa-coding": ["b/2", "a/1"]})
        assert applied == {}
        assert config["virtual_models"][0]["strategy"] == "round_robin"

    def test_default_ignores_unknown_benchmark(self):
        config = self._config()
        with patch("benchmarks.VM_BENCHMARK_RANKING", {}), \
             patch("benchmarks.VM_RANKING_DEFAULT", "bogus-coding"), \
             patch.dict(os.environ, {"AA_API_KEY": "k"}):
            assert apply_vm_rankings(config, self._ranked()) == {}

    def test_unranked_targets_keep_original_order_at_end(self):
        config = self._config()
        with patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "aa-coding"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            apply_vm_rankings(config, {"aa-coding": ["gemini/m2"]})
        vm = config["virtual_models"][0]
        models = [t["model"] for t in vm["targets"]]
        assert models == ["gemini/m2", "groq/m1", "groq/m3"]

    def test_ranked_targets_not_in_vm_ignored(self):
        config = self._config()
        with patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "aa-coding"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            applied = apply_vm_rankings(config, {"aa-coding": ["zzz/not-here", "gemini/m2"]})
        vm = config["virtual_models"][0]
        assert applied == {"free": 3}
        assert [t["model"] for t in vm["targets"]][0] == "gemini/m2"

    def test_dry_run_does_not_modify(self):
        config = self._config()
        with patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "aa-coding"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            applied = apply_vm_rankings(config, self._ranked(), dry_run=True)
        assert applied == {}
        vm = config["virtual_models"][0]
        assert vm["strategy"] == "round_robin"
        assert [t["model"] for t in vm["targets"]] == ["groq/m1", "gemini/m2", "groq/m3"]

    def test_no_matching_vm(self):
        config = {"virtual_models": [{"source": "other", "targets": [{"model": "x/y"}]}]}
        with patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "aa-coding"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            assert apply_vm_rankings(config, self._ranked()) == {}

    def test_ranking_not_computed_skips(self):
        config = self._config()
        with patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "aa-coding"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            assert apply_vm_rankings(config, {"aa-intelligence": ["x"]}) == {}
        assert config["virtual_models"][0]["strategy"] == "round_robin"

    def test_unknown_spec_skips(self):
        config = self._config()
        with patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "bogus-coding"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            assert apply_vm_rankings(config, self._ranked()) == {}
        assert config["virtual_models"][0]["strategy"] == "round_robin"

    def test_empty_config_no_crash(self):
        with patch("benchmarks.VM_BENCHMARK_RANKING", {}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            assert apply_vm_rankings({}, self._ranked()) == {}

    def test_vm_with_no_targets_skips(self):
        config = {"virtual_models": [{"source": "free", "targets": []}]}
        with patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "aa-coding"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            assert apply_vm_rankings(config, self._ranked()) == {}

    def test_normalized_matching_maps_provider_targets(self):
        """Regression: openrouter/minimax/minimax-m3:free must match ranked 'minimax-m3'."""
        config = {"virtual_models": [
            {"source": "free", "strategy": "round_robin",
             "targets": [{"model": "bai/glm-5.3-flash"},
                         {"model": "openrouter/cohere/north-mini-code:free"},
                         {"model": "openrouter/minimax/minimax-m3:free"},
                         {"model": "ollama-cloud/gpt-oss:20b"}]},
        ]}
        ranked = {"aa-coding": ["bai/glm-5.3-flash", "minimax-m3",
                                "openrouter/cohere/north-mini-code:free"]}
        with patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "aa-coding"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            apply_vm_rankings(config, ranked)
        vm = config["virtual_models"][0]
        models = [t["model"] for t in vm["targets"]]
        # minimax (58.6) must rank above north-mini-code (36.5)
        assert models.index("openrouter/minimax/minimax-m3:free") < \
               models.index("openrouter/cohere/north-mini-code:free")
        # unranked target stays at the end
        assert models[-1] == "ollama-cloud/gpt-oss:20b"
        assert vm["strategy"] == "failover"


class TestEmptyProviderCleanup:
    def test_remove_empty_providers(self):
        config = {
            "providers": {
                "groq": {"models": [{"id": "m1"}]},
                "opencode": {"type": "openai", "models": []},
                "navyai": {"type": "openai", "models": []},
            },
        }
        removed = remove_empty_providers(config)
        assert removed == ["opencode", "navyai"]
        assert set(config["providers"]) == {"groq"}

    def test_keeps_providers_with_models(self):
        config = {"providers": {"groq": {"models": [{"id": "m1"}]}}}
        assert remove_empty_providers(config) == []

    def test_purge_provider_references(self):
        config = {"virtual_models": [
            {"source": "free", "targets": [{"model": "groq/m1"},
                                           {"model": "opencode/m1"}]},
            {"source": "opencode", "targets": [{"model": "opencode/m1"}]},
            {"source": "groq", "targets": [{"model": "groq/m1"}]},
        ]}
        purge_provider_references(config, ["opencode"])
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        assert "opencode" not in vms
        assert vms["free"]["targets"] == [{"model": "groq/m1"}]
        assert vms["groq"]["targets"] == [{"model": "groq/m1"}]

    def test_purge_noop_when_nothing_removed(self):
        config = {"virtual_models": [{"source": "free", "targets": [{"model": "groq/m1"}]}]}
        purge_provider_references(config, [])
        assert config["virtual_models"][0]["targets"] == [{"model": "groq/m1"}]

    def test_no_providers_key(self):
        assert remove_empty_providers({}) == []


# --------------------------------------------------------------------------- #
# Resume planning
# --------------------------------------------------------------------------- #

class TestPlanResume:
    ALL = ["bai", "cloudflare", "gemini", "groq", "gmi", "opencode", "openrouter", "zai"]

    def test_start_over_always_resets(self):
        state = {"target_providers": self.ALL, "completed": self.ALL}
        names, reset = plan_resume(self.ALL, state, start_over=True)
        assert names == self.ALL
        assert reset is True

    def test_exact_match_resumes(self):
        state = {"target_providers": self.ALL,
                 "completed": ["bai", "cloudflare", "gemini"]}
        names, reset = plan_resume(self.ALL, state, start_over=False)
        assert names == ["groq", "gmi", "opencode", "openrouter", "zai"]
        assert reset is False

    def test_all_completed_skips_to_end(self):
        state = {"target_providers": self.ALL, "completed": self.ALL}
        names, reset = plan_resume(self.ALL, state, start_over=False)
        assert names == []
        assert reset is False

    def test_stale_target_list_still_resumes(self):
        """Regression: state from an older provider set must not hard-reset."""
        state = {"target_providers": ["bai", "cloudflare", "groq"],
                 "completed": ["bai", "cloudflare"]}
        names, reset = plan_resume(self.ALL, state, start_over=False)
        assert "bai" not in names and "cloudflare" not in names
        assert "groq" in names
        assert reset is False

    def test_empty_completed_resets(self):
        state = {"target_providers": self.ALL, "completed": []}
        names, reset = plan_resume(self.ALL, state, start_over=False)
        assert names == self.ALL
        assert reset is True

    def test_no_intersection_resets(self):
        state = {"target_providers": ["opencode"], "completed": ["opencode"]}
        names, reset = plan_resume(["groq"], state, start_over=False)
        assert names == ["groq"]
        assert reset is True

    def test_partial_intersection_resumes(self):
        state = {"target_providers": ["opencode"], "completed": ["opencode"]}
        names, reset = plan_resume(self.ALL, state, start_over=False)
        assert "opencode" not in names
        assert "groq" in names
        assert reset is False

    def test_completed_extra_entries_ignored(self):
        state = {"target_providers": ["a", "b"],
                 "completed": ["removed-provider", "groq"]}
        names, reset = plan_resume(["groq", "zai"], state, start_over=False)
        assert names == ["zai"]
        assert reset is False


class TestPermanent400:
    def test_400_is_cached(self):
        """400s (invalid request for that model) are permanent — but only the
        ones that survive provider-specific quirks (gemini/cloudflare handle
        their 400 semantics inside probe_model before this set is consulted)."""
        assert 400 in PERMANENT_4XX


# --------------------------------------------------------------------------- #
# Bulk retry of HTTP-0 (connection) failures
# --------------------------------------------------------------------------- #

class TestBulkRetryHttp0:
    def _args(self, tmp_path, dry_run=False):
        import argparse
        return argparse.Namespace(
            dry_run=dry_run, api_key=None, timeout=5, retries=0, retry_sleep=0,
            delay=0, cache_ttl=0, ignore_cache=False, cache_file=tmp_path / "c.json",
        )

    def _prov(self):
        return {"gomodel_type": "openai", "is_builtin": False,
                "probe_url": "https://x/v1", "write_url": True,
                "key_env": "X_API_KEY"}

    def _cache_with_http0(self):
        return {"entries": {"groq": {
            "m1": {"status": 0, "reason": "conn refused",
                   "model": {"id": "m1", "description": "M1"},
                   "timestamp": "2026-01-01T00:00:00+00:00"},
            "m2": {"status": 0, "reason": "timeout",
                   "model": {"id": "m2", "description": ""},
                   "timestamp": "2026-01-01T00:00:00+00:00"},
            "m3": {"status": 403, "reason": "forbidden",
                   "timestamp": "2026-01-01T00:00:00+00:00"},
        }}}

    def test_recovers_and_updates_config(self, monkeypatch, tmp_path):
        import providers as sync_mod

        def fake_probe(name, gtype, url, key, mid, **kw):
            return ProbeResult(ProbeResult.OK, 200) if mid == "m1" \
                else ProbeResult(ProbeResult.FAILED, 0, "still down")
        monkeypatch.setattr(sync_mod, "probe_model", fake_probe)
        monkeypatch.setenv("X_API_KEY", "k")

        cache = self._cache_with_http0()
        config = {"providers": {}, "virtual_models": []}
        all_providers = {"groq": self._prov()}
        recovered = sync_mod.bulk_retry_http0(all_providers, config, cache,
                                              self._args(tmp_path))
        assert recovered == 1
        # m1 recovered: added to config + VMs, removed from cache
        entry = config["providers"]["groq"]
        assert {"id": "m1", "description": "M1"} in entry["models"]
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        assert {"model": "groq/m1"} in vms["free"]["targets"]
        assert {"model": "groq/m1"} in vms["groq"]["targets"]
        assert "m1" not in cache["entries"]["groq"]
        # m2 still failing: cached with refreshed timestamp
        assert cache["entries"]["groq"]["m2"]["status"] == 0
        # m3 (403) untouched by bulk pass
        assert cache["entries"]["groq"]["m3"]["status"] == 403

    def test_dry_run_does_not_touch_config(self, monkeypatch, tmp_path):
        import providers as sync_mod
        monkeypatch.setattr(sync_mod, "probe_model",
                            lambda *a, **k: ProbeResult(ProbeResult.OK, 200))
        monkeypatch.setenv("X_API_KEY", "k")
        cache = self._cache_with_http0()
        config = {"providers": {}, "virtual_models": []}
        recovered = sync_mod.bulk_retry_http0({"groq": self._prov()}, config, cache,
                                              self._args(tmp_path, dry_run=True))
        assert recovered == 0
        assert config["providers"] == {}
        assert "m1" in cache["entries"]["groq"]  # cache untouched in dry-run

    def test_skips_when_key_missing(self, monkeypatch, tmp_path):
        import providers as sync_mod
        monkeypatch.delenv("X_API_KEY", raising=False)
        cache = self._cache_with_http0()
        config = {"providers": {}, "virtual_models": []}
        recovered = sync_mod.bulk_retry_http0({"groq": self._prov()}, config, cache,
                                              self._args(tmp_path))
        assert recovered == 0
        assert "m1" in cache["entries"]["groq"]

    def test_skips_excluded_and_hardcoded_providers(self, monkeypatch, tmp_path):
        import providers as sync_mod
        monkeypatch.setenv("OPENCODE_API_KEY", "k")
        monkeypatch.setenv("ZAI_API_KEY", "k")
        cache = {"entries": {
            "opencode": {"f": {"status": 0, "reason": "x",
                               "model": {"id": "f", "description": ""}}},
            "zai": {"g": {"status": 0, "reason": "x",
                          "model": {"id": "g", "description": ""}}},
        }}
        config = {"providers": {}, "virtual_models": []}
        all_providers = {
            "opencode": {"gomodel_type": "openai", "is_builtin": False,
                         "probe_url": "https://oc/v1", "write_url": True,
                         "key_env": "OPENCODE_API_KEY"},
            "zai": {"gomodel_type": "zai", "is_builtin": True,
                    "probe_url": "https://z/v4", "write_url": False,
                    "key_env": "ZAI_API_KEY"},
        }
        recovered = sync_mod.bulk_retry_http0(all_providers, config, cache,
                                              self._args(tmp_path))
        assert recovered == 0
        assert "f" in cache["entries"]["opencode"]
        assert "g" in cache["entries"]["zai"]

    def test_no_pending_does_nothing(self, tmp_path):
        cache = {"entries": {"groq": {"m": {"status": 403, "reason": "x"}}}}
        config = {"providers": {}, "virtual_models": []}
        assert bulk_retry_http0({"groq": self._prov()}, config, cache,
                                self._args(tmp_path)) == 0

    def test_add_recovered_model_creates_entry(self, tmp_path):
        config = {"providers": {}, "virtual_models": []}
        add_recovered_model(config, "groq", self._prov(),
                            {"id": "m9", "description": "D9"})
        entry = config["providers"]["groq"]
        assert entry["models"] == [{"id": "m9", "description": "D9"}]
        assert entry["base_url"] == "https://x/v1"
        assert entry["api_key"] == "${X_API_KEY}"
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        assert {"model": "groq/m9"} in vms["free"]["targets"]
        assert {"model": "groq/m9"} in vms["groq"]["targets"]

    def test_add_recovered_model_no_duplicates(self, tmp_path):
        config = {"providers": {"groq": {"models": [{"id": "m9", "description": "old"}]}},
                  "virtual_models": [
                      {"source": "free", "targets": [{"model": "groq/m9"}]}]}
        add_recovered_model(config, "groq", self._prov(),
                            {"id": "m9", "description": "D9"})
        assert config["providers"]["groq"]["models"] == [{"id": "m9", "description": "old"}]
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        assert vms["free"]["targets"].count({"model": "groq/m9"}) == 1

    def test_sync_provider_caches_http0(self, monkeypatch, tmp_path):
        import providers as sync_mod
        monkeypatch.setattr(sync_mod, "fetch_models",
                            lambda *a, **k: [{"id": "m1", "description": ""}])
        monkeypatch.setattr(sync_mod, "probe_model",
                            lambda *a, **k: ProbeResult(ProbeResult.FAILED, 0, "conn reset"))
        monkeypatch.setattr(sync_mod, "get_hardcoded_models", lambda n: None)
        monkeypatch.setenv("GROQ_API_KEY", "k")

        import argparse
        args = argparse.Namespace(
            dry_run=False, api_key=None, timeout=5, retries=0, retry_sleep=0,
            delay=0, cache_ttl=0, ignore_cache=False, cache_file=tmp_path / "c.json",
        )
        prov = {"gomodel_type": "openai", "is_builtin": False,
                "probe_url": "https://x/v1", "write_url": True, "key_env": "GROQ_API_KEY"}
        cache = {"entries": {}}
        sync_mod.sync_provider("groq", prov, {"providers": {}, "virtual_models": []},
                               cache, args)
        entry = cache["entries"]["groq"]["m1"]
        assert entry["status"] == 0
        assert entry["model"] == {"id": "m1", "description": ""}


def test_probed_models_written_once_on_resync(monkeypatch, tmp_path):
    """A successful probe contributes once to provider and aggregate model lists."""
    import argparse
    import providers as sync_mod
    from sync import load_config, save_config

    models = [{"id": "m1", "description": "First"},
              {"id": "m2", "description": "Second"}]
    monkeypatch.setattr(sync_mod, "fetch_models", lambda *a, **k: models)
    monkeypatch.setattr(sync_mod, "get_hardcoded_models", lambda n: None)
    probe = MagicMock(return_value=ProbeResult(ProbeResult.OK, 200, ""))
    monkeypatch.setattr(sync_mod, "probe_model", probe)
    args = argparse.Namespace(
        dry_run=False, api_key="test-key", timeout=5, retries=0, retry_sleep=0,
        delay=0, cache_ttl=0, ignore_cache=False, cache_file=tmp_path / "cache.json",
    )
    prov = {"gomodel_type": "openai", "is_builtin": False,
            "probe_url": "https://example.invalid/v1", "write_url": True,
            "key_env": "GROQ_API_KEY"}
    targets = [{"model": "groq/m1"}, {"model": "groq/m2"}]
    config = {"providers": {"groq": {"models": models * 2}},
              "virtual_models": [
                  {"source": "free", "targets": [{"model": "other/keep"}] + targets * 2},
                  {"source": "groq", "targets": targets * 2},
              ]}
    path = tmp_path / "config.yaml"
    for _ in range(2):
        probe.reset_mock()
        tested, working, cached, _ = sync_mod.sync_provider(
            "groq", prov, config, {"entries": {}}, args)
        save_config(config, path)
        config = load_config(path)
        assert (tested, working, cached) == (2, 2, 0)
        assert config["providers"]["groq"]["models"] == models
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        assert vms["free"]["targets"] == [{"model": "other/keep"}] + targets
        assert vms["groq"]["targets"] == targets
        assert [call.args[4] for call in probe.call_args_list] == ["m1", "m2"]


# --------------------------------------------------------------------------- #
# OpenRouter stealth + free VMs
# --------------------------------------------------------------------------- #

class TestOpenRouterStealth:
    def test_routers_not_stealth(self):
        for router in ("openrouter/auto", "openrouter/free", "openrouter/fusion",
                       "openrouter/auto-beta", "openrouter/pareto-code",
                       "openrouter/bodybuilder"):
            assert is_openrouter_stealth(router) is False

    def test_unknown_openrouter_models_are_stealth(self):
        assert is_openrouter_stealth("openrouter/horizon-beta") is True
        assert is_openrouter_stealth("openrouter/quasar-alpha") is True
        assert is_openrouter_stealth("openrouter/sonoma-sky-alpha") is True

    def test_other_authors_not_stealth(self):
        assert is_openrouter_stealth("anthropic/claude-5") is False
        assert is_openrouter_stealth("openrouter/free") is False

    def test_filter_chat_keeps_stealth_regardless_of_pricing(self):
        models = [
            {"id": "openrouter/horizon-beta", "pricing": {"prompt": "0", "completion": "0"}},
            {"id": "openrouter/quasar-alpha", "pricing": {"prompt": "0.001", "completion": "0.002"}},
            {"id": "openrouter/auto", "pricing": {"prompt": "-1", "completion": "-1"}},
            {"id": "anthropic/claude-5", "pricing": {"prompt": "0.001"}},
        ]
        result = filter_chat("openrouter", models)
        ids = [m["id"] for m in result]
        assert ids == ["openrouter/horizon-beta", "openrouter/quasar-alpha"]

    def test_sync_creates_free_and_stealth_vms(self, monkeypatch, tmp_path):
        import providers as sync_mod
        models = [
            {"id": "deepseek/deepseek-v4:free", "description": "", "pricing": {}},
            {"id": "openrouter/horizon-beta", "description": "", "pricing": {"prompt": "0"}},
            {"id": "minimax/minimax-m3:free", "description": "", "pricing": {}},
        ]
        monkeypatch.setattr(sync_mod, "fetch_models", lambda *a, **k: models)

        class _Ok:
            status = ProbeResult.OK
            http_code = 200
            reason = ""
            is_free = True
        monkeypatch.setattr(sync_mod, "probe_model", lambda *a, **k: _Ok())
        monkeypatch.setattr(sync_mod, "get_hardcoded_models", lambda n: None)
        monkeypatch.setenv("OPENROUTER_API_KEY", "k")

        import argparse
        args = argparse.Namespace(
            dry_run=False, api_key=None, timeout=5, retries=0, retry_sleep=0,
            delay=0, cache_ttl=0, ignore_cache=False, cache_file=tmp_path / "c.json",
        )
        prov = {"gomodel_type": "openrouter", "is_builtin": True,
                "probe_url": "https://openrouter.ai/api/v1", "write_url": False,
                "key_env": "OPENROUTER_API_KEY"}
        config = {"providers": {}, "virtual_models": []}
        tested, working, cached, _multimodal = sync_mod.sync_provider(
            "openrouter", prov, config, {"entries": {}}, args)

        assert working == 3
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        # VM targets are {provider}/{api-id}; stealth ids already carry the
        # openrouter/ author prefix, hence the double segment.
        assert [t["model"] for t in vms["openrouter"]["targets"]] == [
            "openrouter/deepseek/deepseek-v4:free",
            "openrouter/openrouter/horizon-beta",
            "openrouter/minimax/minimax-m3:free",
        ]
        assert [t["model"] for t in vms["openrouter-stealth"]["targets"]] == [
            "openrouter/openrouter/horizon-beta",
        ]
        # free router injected into provider entry only
        ids = [m["id"] for m in config["providers"]["openrouter"]["models"]]
        assert "openrouter/free" in ids

    def test_stealth_vm_removed_when_no_stealth_models(self, monkeypatch, tmp_path):
        import providers as sync_mod
        models = [{"id": "deepseek/deepseek-v4:free", "description": "", "pricing": {}}]
        monkeypatch.setattr(sync_mod, "fetch_models", lambda *a, **k: models)

        class _Ok:
            status = ProbeResult.OK
            http_code = 200
            reason = ""
            is_free = True
        monkeypatch.setattr(sync_mod, "probe_model", lambda *a, **k: _Ok())
        monkeypatch.setattr(sync_mod, "get_hardcoded_models", lambda n: None)
        monkeypatch.setenv("OPENROUTER_API_KEY", "k")

        import argparse
        args = argparse.Namespace(
            dry_run=False, api_key=None, timeout=5, retries=0, retry_sleep=0,
            delay=0, cache_ttl=0, ignore_cache=False, cache_file=tmp_path / "c.json",
        )
        prov = {"gomodel_type": "openrouter", "is_builtin": True,
                "probe_url": "https://openrouter.ai/api/v1", "write_url": False,
                "key_env": "OPENROUTER_API_KEY"}
        config = {"providers": {}, "virtual_models": [
            {"source": "openrouter-stealth", "description": "old", "targets": []},
        ]}
        sync_mod.sync_provider("openrouter", prov, config, {"entries": {}}, args)
        vms = {vm["source"] for vm in config["virtual_models"]}
        assert "openrouter-stealth" not in vms
        assert "openrouter" in vms

    def test_openrouter_provider_vm_created(self, monkeypatch, tmp_path):
        """openrouter provider VM is created during openrouter re-syncs."""
        import providers as sync_mod
        models = [{"id": "deepseek/deepseek-v4:free", "description": "", "pricing": {}}]
        monkeypatch.setattr(sync_mod, "fetch_models", lambda *a, **k: models)

        class _Ok:
            status = ProbeResult.OK
            http_code = 200
            reason = ""
            is_free = True
        monkeypatch.setattr(sync_mod, "probe_model", lambda *a, **k: _Ok())
        monkeypatch.setattr(sync_mod, "get_hardcoded_models", lambda n: None)
        monkeypatch.setenv("OPENROUTER_API_KEY", "k")

        import argparse
        args = argparse.Namespace(
            dry_run=False, api_key=None, timeout=5, retries=0, retry_sleep=0,
            delay=0, cache_ttl=0, ignore_cache=False, cache_file=tmp_path / "c.json",
        )
        prov = {"gomodel_type": "openrouter", "is_builtin": True,
                "probe_url": "https://openrouter.ai/api/v1", "write_url": False,
                "key_env": "OPENROUTER_API_KEY"}
        config = {"providers": {}, "virtual_models": []}
        sync_mod.sync_provider("openrouter", prov, config, {"entries": {}}, args)
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        assert "openrouter" in vms
        assert len(vms["openrouter"]["targets"]) == 1


# --------------------------------------------------------------------------- #
# goose_config_sync
# --------------------------------------------------------------------------- #

class TestCollectModelIds:
    def _config(self):
        return {
            "providers": {
                "groq": {"models": [{"id": "m1"}, {"id": "m2"}]},
                "openrouter": {"models": [{"id": "openrouter/free"}]},
                "opencode": {"models": [{"id": "mimo-v2.5-free"}]},
            },
            "virtual_models": [
                {"source": "free", "description": "all free"},
                {"source": "opencode", "description": "client-only VM"},
                {"source": "minimax-m3", "description": "[cross-provider] minimax-m3"},
            ],
        }

    def test_collects_real_and_virtual(self):
        models = collect_model_ids(self._config())
        assert "groq/m1" in models
        assert "groq/m2" in models
        assert "openrouter/free" in models  # no double prefix
        assert "free" in models
        assert "minimax-m3" in models

    def test_excludes_client_only_provider_and_vm(self, monkeypatch):
        monkeypatch.setattr("providers.PROVIDERS",
                            {"opencode": {"client_only": True}})
        models = collect_model_ids(self._config())
        assert not any(m.startswith("opencode/") for m in models)
        assert "opencode" not in models

    def test_an_aggregate_excluded_provider_is_still_offered_to_clients(
            self, monkeypatch):
        """Keeping a provider out of `free` is not the same question as whether a
        client can call it: its own VM is written precisely so a client — OpenCode,
        for Zen — can be pointed at the gateway."""
        monkeypatch.setattr("providers.PROVIDERS",
                            {"opencode": {"aggregate_vm_excluded": True}})
        models = collect_model_ids(self._config())
        assert "opencode/mimo-v2.5-free" in models
        assert "opencode" in models

    def test_no_duplicates(self):
        config = {"providers": {"groq": {"models": [{"id": "m1"}, {"id": "m1"}]}}}
        assert collect_model_ids(config) == ["groq/m1"]

    def test_empty_config(self):
        assert collect_model_ids({}) == []


class TestGooseProvider:
    def test_shape(self):
        p = build_custom_provider(["free", "groq/m1"])
        assert p["name"] == "gomodel"
        assert p["engine"] == "openai"
        assert p["api_key_env"] == "GOMODEL_MASTER_KEY"
        assert p["base_url"] == "http://localhost:8080/v1/chat/completions"
        # goose 1.28 requires context_limit on every model entry; a groq/* id
        # gets Groq's real ceiling (max_tokens must be <= 16384) instead of the
        # blanket default, or every failover leg to Groq is rejected upstream.
        assert p["models"] == [{"name": "free", "context_limit": 128000},
                               {"name": "groq/m1", "context_limit": 16384}]
        assert p["supports_streaming"] is True

    def test_pick_default_prefers_free_vm(self):
        assert pick_default_model(["groq/m1", "free", "aa-coding"]) == "free"

    def test_pick_default_fallback(self):
        assert pick_default_model(["groq/m1"]) == "groq/m1"
        assert pick_default_model([]) == "gpt-4o"


@pytest.fixture
def gomodel_config(tmp_path):
    """Shared: minimal GoModel config dict for agent-sync tests."""
    return {
        "providers": {"groq": {"models": [{"id": "m1"}]}},
        "virtual_models": [{"source": "free", "description": "all free"}],
    }


class TestGooseSync:
    def test_writes_provider_json(self, gomodel_config, tmp_path, monkeypatch):
        # GOOSE_CONFIG must be redirected too: sync_goose also prunes goose's own
        # config.yaml, and unpatched it expanduser()s to the REAL ~/.config.
        monkeypatch.setattr("agents.GOOSE_CONFIG", tmp_path / "goose_config.yaml")
        out = tmp_path / "custom_providers" / "gomodel.json"
        sync_goose(gomodel_config, out, {"store_secret": False})
        data = json.loads(out.read_text())
        assert data["name"] == "gomodel"
        assert [m["name"] for m in data["models"]] == ["groq/m1", "free"]

    def test_set_default_updates_goose_config(self, gomodel_config, tmp_path):
        out = tmp_path / "gomodel.json"
        goose_cfg = tmp_path / "goose_config.yaml"
        goose_cfg.write_text(yaml.safe_dump({
            "GOOSE_PROVIDER": "google",
            "GOOSE_MODEL": "gemini-flash-latest",
            "GOOSE_TELEMETRY_ENABLED": False,
            "extensions": {"developer": {"enabled": True}},
        }))
        sync_goose(gomodel_config, out,
                   {"set_default": True, "store_secret": False},
                   goose_config_path=goose_cfg)
        result = yaml.safe_load(goose_cfg.read_text())
        assert result["GOOSE_PROVIDER"] == "gomodel"
        assert result["GOOSE_MODEL"] == "free"
        # everything else preserved
        assert result["GOOSE_TELEMETRY_ENABLED"] is False
        assert result["extensions"]["developer"]["enabled"] is True

    def test_set_default_explicit_model(self, gomodel_config, tmp_path):
        out = tmp_path / "gomodel.json"
        goose_cfg = tmp_path / "goose_config.yaml"
        goose_cfg.write_text(yaml.safe_dump({"GOOSE_PROVIDER": "google"}))
        sync_goose(gomodel_config, out,
                   {"set_default": True, "default_model": "groq/m1",
                    "store_secret": False},
                   goose_config_path=goose_cfg)
        result = yaml.safe_load(goose_cfg.read_text())
        assert result["GOOSE_MODEL"] == "groq/m1"

    def test_set_default_refuses_unreadable_yaml(self, tmp_path):
        """`loaded or {}` would turn a YAML error into a silent rewrite that
        drops every other key in goose's config — same class of loss, one file
        over."""
        goose_cfg = tmp_path / "goose_config.yaml"
        original = "GOOSE_PROVIDER: [unclosed\n"
        goose_cfg.write_text(original)
        with pytest.raises(RuntimeError, match="not readable YAML"):
            set_default_model(goose_cfg, "free")
        assert goose_cfg.read_text() == original

    def test_set_default_refuses_a_non_mapping(self, tmp_path):
        """A scalar or list where a mapping belongs cannot hold keys, so writing
        one means replacing the user's file, not editing it."""
        goose_cfg = tmp_path / "goose_config.yaml"
        goose_cfg.write_text("- just\n- a\n- list\n")
        with pytest.raises(RuntimeError, match="does not hold a mapping"):
            set_default_model(goose_cfg, "free")
        assert goose_cfg.read_text() == "- just\n- a\n- list\n"

    def test_set_default_accepts_an_empty_file(self, tmp_path):
        """An empty file parses to None, which is a config with nothing in it yet
        — not a refusal."""
        goose_cfg = tmp_path / "goose_config.yaml"
        goose_cfg.write_text("")
        set_default_model(goose_cfg, "free")
        assert yaml.safe_load(goose_cfg.read_text())["GOOSE_MODEL"] == "free"

    def test_dry_run_writes_nothing(self, gomodel_config, tmp_path):
        out = tmp_path / "gomodel.json"
        goose_cfg = tmp_path / "goose_config.yaml"
        goose_cfg.write_text(yaml.safe_dump({"GOOSE_PROVIDER": "google"}))
        sync_goose(gomodel_config, out,
                   {"set_default": True, "store_secret": False},
                   goose_config_path=goose_cfg, dry_run=True)
        assert not out.exists()
        assert yaml.safe_load(goose_cfg.read_text())["GOOSE_PROVIDER"] == "google"

    def test_options_pass_via_config_dict(self, gomodel_config, tmp_path, monkeypatch):
        """AGENTS['goose'] options flow into sync_goose via run_agents."""
        out = tmp_path / "gomodel.json"
        goose_cfg = tmp_path / "goose_config.yaml"
        goose_cfg.write_text(yaml.safe_dump({"GOOSE_PROVIDER": "google"}))
        monkeypatch.setattr("agents.GOOSE_CONFIG", goose_cfg)
        monkeypatch.setattr("agents.GOOSE_OUTPUT", out)
        monkeypatch.setattr("agents.GOOSE_CONFIG", tmp_path / "goose_config.yaml")
        monkeypatch.setattr("agents.AGENTS",
                            {"goose": {"set_default": True, "store_secret": False}})
        results = run_agents(gomodel_config)
        assert "goose" in results
        result = yaml.safe_load(goose_cfg.read_text())
        assert result["GOOSE_PROVIDER"] == "gomodel"
        assert result["GOOSE_MODEL"] == "free"

    def test_output_option_redirects_write(self, gomodel_config, tmp_path, monkeypatch):
        """'output' in the AGENTS entry overrides the default path."""
        monkeypatch.setattr("agents.DOTFILES_DIR", "")  # no dotfiles redirect
        monkeypatch.setattr("agents.GOOSE_CONFIG", tmp_path / "goose_config.yaml")
        monkeypatch.setattr("agents.AGENTS",
                            {"goose": {"output": str(tmp_path / "redirected.json"),
                                       "store_secret": False}})
        results = run_agents(gomodel_config)
        assert (tmp_path / "redirected.json").exists()
        assert "redirected" in results["goose"]

    def test_readonly_output_does_not_crash_run(self, gomodel_config, tmp_path, monkeypatch):
        """A read-only output path is reported and skipped — other agents still run."""
        monkeypatch.setattr("agents.DOTFILES_DIR", "")  # no dotfiles redirect
        monkeypatch.setattr("agents.GOOSE_CONFIG", tmp_path / "goose_config.yaml")
        readonly_dir = tmp_path / "ro"
        readonly_dir.mkdir()
        readonly_dir.chmod(0o555)
        monkeypatch.setattr("agents.AGENTS", {
            "opencode": {"output": str(readonly_dir / "opencode.jsonc")},
            "goose": {"output": str(tmp_path / "gomodel.json"), "store_secret": False},
        })
        results = run_agents(gomodel_config)
        assert "opencode" not in results   # failed, reported
        assert "goose" in results          # unaffected
        readonly_dir.chmod(0o755)


class TestQoderSync:
    """Qoder keeps custom providers INSIDE its settings.json, next to the user's
    own settings — so the syncer owns one key and nothing else."""

    def _existing(self, path):
        """A settings.json shaped like the real one: a provider the user added by
        hand, plus MCP servers whose string arrays are exactly what used to break
        _strip_jsonc."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "permissions": {"trustDirectories": ["/home/me/a", "/home/me/b"]},
            "mcpServers": {"playwright": {"command": "npx",
                                          "args": ["-y", "--isolated", "--headless"]}},
            "model": {"name": "qfmodel"},
            "providers": {"qoder-custom-aaaa": {
                "baseUrl": "https://tokenharbor.ai/v1", "apiKey": "th-secret",
                "models": [{"model": "qwen:free"}]}},
        }, indent=2))
        return path

    def test_merges_without_touching_anything_else(self, gomodel_config, tmp_path,
                                                   monkeypatch):
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        out = self._existing(tmp_path / ".qoder" / "settings.json")
        sync_qoder(gomodel_config, out, {})

        after = json.loads(out.read_text())
        assert after["permissions"]["trustDirectories"] == ["/home/me/a", "/home/me/b"]
        assert after["model"] == {"name": "qfmodel"}      # active model untouched
        assert after["mcpServers"]["playwright"]["args"] == ["-y", "--isolated", "--headless"]
        # The user's own provider survives: only OUR stale entries get dropped.
        assert after["providers"]["qoder-custom-aaaa"]["baseUrl"] == "https://tokenharbor.ai/v1"

        entry = after["providers"][QODER_PROVIDER_ID]
        assert entry["baseUrl"] == "http://localhost:8080/v1"
        assert entry["type"] == "openai-compatible" and entry["authType"] == "bearer"
        assert entry["model"] == "free"                    # the free VM by default
        assert [m["model"] for m in entry["models"]] == ["groq/m1", "free"]

    def test_a_previous_gomodel_entry_is_replaced_not_duplicated(
            self, gomodel_config, tmp_path, monkeypatch):
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        out = self._existing(tmp_path / ".qoder" / "settings.json")
        settings = json.loads(out.read_text())
        settings["providers"]["qoder-custom-old"] = {
            "baseUrl": "http://localhost:8080/v1", "models": []}
        out.write_text(json.dumps(settings))

        sync_qoder(gomodel_config, out, {})
        providers = json.loads(out.read_text())["providers"]
        assert list(providers) == ["qoder-custom-aaaa", QODER_PROVIDER_ID]

    def test_unparseable_settings_is_backed_up_and_refused(
            self, gomodel_config, tmp_path, monkeypatch):
        """Qoder's settings.json holds permissions, mcpServers, the active model
        and the user's own providers, so a rebuild there writes ONE key over a
        file that had many — worse than in OpenCode. Refuse instead."""
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        out = self._existing(tmp_path / ".qoder" / "settings.json")
        original = '{"permissions": {"trustDirectories": ["/home/me"]}'  # no close
        out.write_text(original)
        with pytest.raises(RuntimeError, match="does not parse"):
            sync_qoder(gomodel_config, out, {})
        assert out.read_text() == original
        assert len(list((tmp_path / ".qoder").glob("settings.json.bak.*"))) == 1

    def test_dotfiles_opt_out_writes_only_the_real_path(
            self, gomodel_config, tmp_path, monkeypatch):
        """"dotfiles": False is the whole reason the key stays out of the repo.

        Qoder has no {env:VAR} indirection for apiKey, so a redirected copy would
        commit a live gateway key into the dotfiles git repo.
        """
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        real = self._existing(tmp_path / "home" / ".qoder" / "settings.json")
        monkeypatch.setenv("MY_DOTFILES", str(tmp_path / "dotfiles"))
        monkeypatch.setattr("agents.DOTFILES_DIR", "$MY_DOTFILES")
        monkeypatch.setattr("agents.QODER_OUTPUT", real)
        monkeypatch.setattr("agents.AGENTS", {"qoder": {"dotfiles": False}})

        run_agents(gomodel_config)
        assert QODER_PROVIDER_ID in json.loads(real.read_text())["providers"]
        assert not (tmp_path / "dotfiles" / ".qoder" / "settings.json").exists()


class TestClineSync:
    """Cline uses a Cline-schema providers.json; we own one key, keep the rest."""

    def _existing(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "version": 1,
            "lastUsedProvider": "cline",
            "modes": {},
            "providers": {"cline": {"settings": {
                "provider": "cline", "auth": {"accessToken": "workos:xxx"},
                "model": "some-cline-model"}}},
        }, indent=2))
        return path

    def test_merges_and_preserves_user_provider(self, gomodel_config, tmp_path,
                                                monkeypatch):
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        out = self._existing(tmp_path / ".cline" / "data" / "settings" / "providers.json")
        sync_cline(gomodel_config, out, {})

        data = json.loads(out.read_text())
        assert "cline" in data["providers"]            # user's OAuth entry survives
        assert data["lastUsedProvider"] == "cline"     # their choice survives
        entry = data["providers"][CLINE_PROVIDER_ID]["settings"]
        assert entry["provider"] == "gomodel"
        assert entry["baseUrl"] == "http://localhost:8080/v1"
        assert entry["apiKey"] == "gm-key"
        assert entry["model"] == "free"
        assert entry["protocol"] == "openai-chat"
        assert entry["client"] == "openai-compatible"
        assert entry["modelCatalog"]["url"] == "http://localhost:8080/v1/models"
        assert data["providers"][CLINE_PROVIDER_ID]["tokenSource"] == "manual"

    def test_stale_gateway_entry_replaced_not_duplicated(self, gomodel_config,
                                                         tmp_path, monkeypatch):
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        out = self._existing(tmp_path / "providers.json")
        data = json.loads(out.read_text())
        data["providers"]["old"] = {"settings": {"baseUrl": "http://localhost:8080/v1"}}
        out.write_text(json.dumps(data))
        sync_cline(gomodel_config, out, {})
        providers = json.loads(out.read_text())["providers"]
        assert "old" not in providers
        assert CLINE_PROVIDER_ID in providers

    def test_unparseable_is_backed_up_and_refused(self, gomodel_config, tmp_path,
                                                  monkeypatch):
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        out = self._existing(tmp_path / "providers.json")
        original = '{"providers": {'
        out.write_text(original)
        with pytest.raises(RuntimeError, match="does not parse"):
            sync_cline(gomodel_config, out, {})
        assert out.read_text() == original
        assert len(list(tmp_path.glob("providers.json.bak.*"))) == 1

    def test_dry_run_writes_nothing(self, gomodel_config, tmp_path, monkeypatch):
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        out = self._existing(tmp_path / "providers.json")
        before = out.read_text()
        result = sync_cline(gomodel_config, out, {}, dry_run=True)
        assert "[DRY RUN]" in result
        assert out.read_text() == before


class TestKilocodeSync:
    """Kilo Code uses an OpenCode-style provider map in kilo.json."""

    def _existing(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "$schema": "https://app.kilo.ai/config.json",
            "model": "my-provider/my-model",
            "provider": {"my-provider": {"options": {"baseURL": "https://x/v1"},
                                         "models": {"my-model": {"name": "M"}}}},
        }, indent=2))
        return path

    def test_merges_and_preserves_user_settings(self, gomodel_config, tmp_path,
                                                monkeypatch):
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        out = self._existing(tmp_path / ".config" / "kilo" / "kilo.json")
        sync_kilocode(gomodel_config, out, {})

        data = json.loads(out.read_text())
        assert "my-provider" in data["provider"]        # user's provider survives
        assert data["model"] == "my-provider/my-model"  # their choice survives
        entry = data["provider"][KILOCODE_PROVIDER_ID]
        assert entry["options"]["baseURL"] == "http://localhost:8080/v1"
        assert entry["options"]["apiKey"] == "gm-key"
        assert set(entry["models"]) == {"groq/m1", "free"}
        assert entry["models"]["groq/m1"]["limit"] == {"context": 16384, "output": 4096}
        assert entry["models"]["free"]["limit"] == {"context": 128000, "output": 16384}

    def test_default_model_only_when_absent(self, gomodel_config, tmp_path,
                                            monkeypatch):
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        out = tmp_path / "kilo.json"                    # no existing file
        sync_kilocode(gomodel_config, out, {})
        assert json.loads(out.read_text())["model"] == "gomodel/free"

    def test_stale_gateway_entry_replaced_not_duplicated(self, gomodel_config,
                                                         tmp_path, monkeypatch):
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        out = self._existing(tmp_path / "kilo.json")
        data = json.loads(out.read_text())
        data["provider"]["old"] = {"options": {"baseURL": "http://localhost:8080/v1"}}
        out.write_text(json.dumps(data))
        sync_kilocode(gomodel_config, out, {})
        providers = json.loads(out.read_text())["provider"]
        assert "old" not in providers
        assert KILOCODE_PROVIDER_ID in providers

    def test_unparseable_is_backed_up_and_refused(self, gomodel_config, tmp_path,
                                                  monkeypatch):
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "gm-key")
        out = self._existing(tmp_path / "kilo.json")
        original = '{"provider": {'
        out.write_text(original)
        with pytest.raises(RuntimeError, match="does not parse"):
            sync_kilocode(gomodel_config, out, {})
        assert out.read_text() == original
        assert len(list(tmp_path.glob("kilo.json.bak.*"))) == 1


class TestDevinSync:
    """Devin air-gapped models.json (schema v0) — key by env NAME, never literal."""

    def test_build_shape_matches_strict_v0_schema(self, gomodel_config):
        data = build_devin_models(gomodel_config, ["groq/m1", "free", "multimodal"])
        assert data["schema_version"] == 0
        assert len(data["models"]) == 3
        first = data["models"][0]
        assert first["name"] == "groq/m1"
        assert first["base_url"] == "http://localhost:8080/v1"
        assert first["api_key"] == {"env": "GOMODEL_MASTER_KEY"}
        assert first["api"] == "chat_completions"
        assert first["max_context_tokens"] == 16384      # groq cap
        assert first["default"] is True
        assert "api_key_value" not in first               # no inline key
        assert all("env" in m["api_key"] for m in data["models"])
        assert sum(1 for m in data["models"] if m.get("default")) == 1
        free = data["models"][1]
        assert free["max_context_tokens"] == 128000
        mm = data["models"][2]
        assert "vision" in mm["capabilities"]

    def test_writes_file_with_no_literal_key(self, gomodel_config, tmp_path):
        out = tmp_path / ".config" / "devin" / "models.json"
        result = sync_devin(gomodel_config, out, {})
        assert out.exists() and "(2 models" in result
        raw = out.read_text()
        assert "GOMODEL_MASTER_KEY" in raw          # env name present
        assert "gm-key" not in raw                  # no literal key anywhere
        assert json.loads(raw)["schema_version"] == 0

    def test_dry_run_writes_nothing(self, gomodel_config, tmp_path):
        out = tmp_path / "models.json"
        result = sync_devin(gomodel_config, out, {}, dry_run=True)
        assert "[DRY RUN]" in result and not out.exists()


class TestDotfilesRedirect:
    def test_global_redirect_by_default(self, gomodel_config, tmp_path, monkeypatch):
        """DOTFILES_DIR set → agents write DOTFILES_DIR/.config/<rel> (plus the
        original ~/.config copy while WRITE_ORIGINAL_DIRS is on)."""
        monkeypatch.setenv("MY_DOTFILES", str(tmp_path / "dotfiles"))
        monkeypatch.setattr("agents.DOTFILES_DIR", "$MY_DOTFILES")
        monkeypatch.setattr("agents.OPENCODE_OUTPUT",
                            tmp_path / "home" / ".config" / "opencode" / "opencode.jsonc")
        monkeypatch.setattr("agents.GOOSE_OUTPUT",
                            tmp_path / "home" / ".config" / "goose" / "gomodel.json")
        monkeypatch.setattr("agents.GOOSE_CONFIG",
                            tmp_path / "home" / ".config" / "goose" / "config.yaml")
        monkeypatch.setattr("agents.AGENTS",
                            {"opencode": {}, "goose": {"store_secret": False}})
        results = run_agents(gomodel_config)
        assert (tmp_path / "dotfiles" / ".config" / "opencode" / "opencode.jsonc").exists()
        assert (tmp_path / "dotfiles" / ".config" / "goose" / "gomodel.json").exists()
        assert "opencode.jsonc" in results["opencode"]
        assert "gomodel.json" in results["goose"]
        # Dual-write is on: the live ~/.config copy is kept in step, so a client
        # works without waiting for `guix home reconfigure`.
        assert (tmp_path / "home" / ".config" / "opencode" / "opencode.jsonc").exists()

    def test_no_dual_write_keeps_redirect_exclusive(self, gomodel_config, tmp_path,
                                                    monkeypatch):
        """WRITE_ORIGINAL_DIRS off → the dotfiles tree is the only destination."""
        monkeypatch.setenv("MY_DOTFILES", str(tmp_path / "dotfiles"))
        monkeypatch.setattr("agents.DOTFILES_DIR", "$MY_DOTFILES")
        monkeypatch.setattr("agents.WRITE_ORIGINAL_DIRS", False)
        monkeypatch.setattr("agents.OPENCODE_OUTPUT",
                            tmp_path / "home" / ".config" / "opencode" / "opencode.jsonc")
        monkeypatch.setattr("agents.AGENTS", {"opencode": {}})
        run_agents(gomodel_config)
        assert (tmp_path / "dotfiles" / ".config" / "opencode" / "opencode.jsonc").exists()
        assert not (tmp_path / "home" / ".config" / "opencode" / "opencode.jsonc").exists()

    def test_a_container_run_warns_that_a_leg_dies_with_rm(self, gomodel_config,
                                                           tmp_path, monkeypatch,
                                                           capsys):
        """Two ✅ lines are not one claim: inside a container one path evaporates.

        Measured 2026-10-07: this is how the live goose config fell a whole
        generation behind its dotfiles twin (10 model names no longer served) while
        every run in between reported success for /root/.config/..., which `--rm`
        takes away. So a container run has to say so and name the host-side command
        that writes the leg it could not reach.
        """
        from agents import run_agents
        monkeypatch.setenv("MY_DOTFILES", str(tmp_path / "dotfiles"))
        monkeypatch.setattr("agents.DOTFILES_DIR", "$MY_DOTFILES")
        monkeypatch.setattr("agents.WRITE_ORIGINAL_DIRS", True)
        monkeypatch.setattr("agents.in_container", lambda: True)
        container_home = (tmp_path / "containerhome" / ".config" / "goose"
                          / "custom_providers" / "gomodel.json")
        monkeypatch.setattr("agents.GOOSE_OUTPUT", container_home)
        monkeypatch.setattr("agents.GOOSE_CONFIG",
                            tmp_path / "containerhome" / ".config" / "goose" / "config.yaml")
        monkeypatch.setattr("agents.AGENTS", {"goose": {"store_secret": False}})
        run_agents(gomodel_config, selected=["goose"])
        out = capsys.readouterr().out
        assert "container-local" in out
        assert "uv run modelfisher agents" in out
        assert str(container_home) in out  # names the leg that did not arrive
        # Both legs are still written — the warning is about who can read them.
        assert (tmp_path / "dotfiles" / ".config" / "goose"
                / "custom_providers" / "gomodel.json").exists()

    def test_a_host_run_never_warns_about_where_a_leg_lands(self, monkeypatch,
                                                           tmp_path):
        """No /.dockerenv → both legs are real files on the machine in use."""
        from agents import leg_reaches_the_host
        monkeypatch.setattr("agents.in_container", lambda: False)
        assert leg_reaches_the_host(tmp_path / ".config" / "gomodel.json") is True

    def test_a_container_leg_on_a_mounted_path_does_reach_the_host(self, monkeypatch):
        """/dotfiles and /app/config are compose binds of host dirs."""
        from agents import leg_reaches_the_host
        from pathlib import Path
        monkeypatch.setattr("agents.in_container", lambda: True)
        assert leg_reaches_the_host(Path("/dotfiles/.config/goose/gomodel.json")) is True
        assert leg_reaches_the_host(Path("/app/config/config.yaml")) is True

    def test_a_baked_image_path_is_not_a_host_path(self, monkeypatch):
        """`/app` is COPY'd into the image, only /app/config is bound.

        The same trap that made discovery_report.org unopenable: a printed path
        inside the container that no person can ever read on the host.
        """
        from agents import leg_reaches_the_host
        from pathlib import Path
        monkeypatch.setattr("agents.in_container", lambda: True)
        assert leg_reaches_the_host(Path("/app/discovery_report.org")) is False

    def test_the_mount_list_comes_from_the_registry(self, monkeypatch):
        """One place to tell the code about a new bind: HOST_VISIBLE_PREFIXES."""
        from agents import leg_reaches_the_host
        from pathlib import Path
        monkeypatch.setattr("agents.in_container", lambda: True)
        monkeypatch.setattr("agents.HOST_VISIBLE_PREFIXES", ("/dotfiles",))
        assert leg_reaches_the_host(Path("/app/config/config.yaml")) is False
        assert leg_reaches_the_host(Path("/dotfiles/.config/x.json")) is True

    def test_a_container_leg_in_the_container_home_does_not_reach_it(self, monkeypatch):
        """HOME is /root inside `docker compose run`; --rm takes the file with it."""
        from agents import leg_reaches_the_host
        from pathlib import Path
        monkeypatch.setattr("agents.in_container", lambda: True)
        assert leg_reaches_the_host(Path("/root/.config/goose/gomodel.json")) is False

    def test_a_single_leg_agent_warns_too(self, gomodel_config, tmp_path, monkeypatch,
                                         capsys):
        """The same trap without a dual-write: qoder opts out of the redirect.

        One destination means no second leg to compare against, so a pair-based
        test would stay silent while the host's real ~/.qoder/settings.json goes
        stale one container run at a time.
        """
        from agents import run_agents
        monkeypatch.setattr("agents.in_container", lambda: True)
        monkeypatch.setattr("agents.QODER_OUTPUT", tmp_path / "settings.json")
        monkeypatch.setattr("agents.AGENTS", {"qoder": {"dotfiles": False}})
        # The writer itself is another test's subject; here only the routing of the
        # warning matters, so stub it rather than touch a real settings.json.
        monkeypatch.setattr("agents.sync_qoder",
                            lambda *a, **k: str(tmp_path / "settings.json")
                            + " (1 models)")
        run_agents(gomodel_config, selected=["qoder"])
        out = capsys.readouterr().out
        assert "container-local" in out and "uv run modelfisher agents" in out

    def test_per_agent_opt_out(self, gomodel_config, tmp_path, monkeypatch):
        """'dotfiles': False opts an agent out of the global redirect."""
        monkeypatch.setenv("MY_DOTFILES", str(tmp_path / "dotfiles"))
        monkeypatch.setattr("agents.DOTFILES_DIR", "$MY_DOTFILES")
        monkeypatch.setattr("agents.OPENCODE_OUTPUT",
                            tmp_path / "home" / ".config" / "opencode" / "opencode.jsonc")
        monkeypatch.setattr("agents.GOOSE_OUTPUT",
                            tmp_path / "home" / ".config" / "goose" / "gomodel.json")
        monkeypatch.setattr("agents.AGENTS",
                            {"opencode": {},                     # redirected
                             "goose": {"dotfiles": False, "store_secret": False}})
        results = run_agents(gomodel_config)
        # goose: opted out → direct ~/.config write
        assert (tmp_path / "home" / ".config" / "goose" / "gomodel.json").exists()
        assert not (tmp_path / "dotfiles" / ".config" / "goose" / "gomodel.json").exists()
        # opencode: still redirected (preserves opencode/ subdirectory)
        assert (tmp_path / "dotfiles" / ".config" / "opencode" / "opencode.jsonc").exists()

    def test_unset_env_falls_back_to_home(self, gomodel_config, tmp_path, monkeypatch):
        """Unresolvable env var → write directly to the ~/.config path."""
        monkeypatch.delenv("UNSET_DOTFILES_VAR", raising=False)
        monkeypatch.setattr("agents.DOTFILES_DIR", "$UNSET_DOTFILES_VAR")
        monkeypatch.setattr("agents.AGENTS", {"goose": {"store_secret": False}})
        out = tmp_path / "home" / ".config" / "goose" / "gomodel.json"
        monkeypatch.setattr("agents.GOOSE_OUTPUT", out)
        run_agents(gomodel_config)
        assert out.exists()

    def test_resolve_output_mapping(self, tmp_path, monkeypatch):
        from agents import resolve_output
        monkeypatch.setenv("MY_DOTFILES", str(tmp_path))
        monkeypatch.setattr("agents.DOTFILES_DIR", "$MY_DOTFILES")
        result = resolve_output(Path("~/.config/opencode/opencode.jsonc").expanduser())
        assert result == tmp_path / ".config" / "opencode" / "opencode.jsonc"

    def test_resolve_output_goose_mapping(self, tmp_path, monkeypatch):
        from agents import resolve_output
        monkeypatch.setenv("MY_DOTFILES", str(tmp_path))
        monkeypatch.setattr("agents.DOTFILES_DIR", "$MY_DOTFILES")
        result = resolve_output(
            Path("~/.config/goose/custom_providers/gomodel.json").expanduser())
        assert result == (tmp_path / ".config" / "goose" /
                          "custom_providers" / "gomodel.json")

    def test_resolve_output_keeps_a_home_dotdir(self, tmp_path, monkeypatch):
        """A client storing config in ~/.qoder maps to $DOTFILES/.qoder, NOT to
        $DOTFILES/.config/settings.json.

        The dotfiles service links `dotfiles/<rel>` to `$HOME/<rel>`, so the
        mapping has to mirror the real path exactly. Flattening a non-.config client
        into .config/ would write a file nothing links back — silently unmanaged.
        """
        from agents import resolve_output
        monkeypatch.setenv("MY_DOTFILES", str(tmp_path))
        monkeypatch.setattr("agents.DOTFILES_DIR", "$MY_DOTFILES")
        assert (resolve_output(Path("~/.qoder/settings.json").expanduser())
                == tmp_path / ".qoder" / "settings.json")

    def test_resolve_output_leaves_a_path_outside_home(self, tmp_path, monkeypatch):
        from agents import resolve_output
        monkeypatch.setenv("MY_DOTFILES", str(tmp_path))
        monkeypatch.setattr("agents.DOTFILES_DIR", "$MY_DOTFILES")
        elsewhere = tmp_path.parent / "elsewhere" / "settings.json"
        assert resolve_output(elsewhere) == elsewhere


class TestStoreSymlinkWrites:
    """Guix Home materialises agent configs as read-only GNU-store symlinks.

    Writing through one raises OSError errno 30 (EROFS) / EACCES, which is what
    broke Goose. save_json must unlink such a link and write a real file.
    """

    def _read_only_target(self, tmp_path, content="{\"old\": true}\n"):
        store = tmp_path / "store"
        store.mkdir()
        target = store / "gomodel.json"
        target.write_text(content)
        target.chmod(0o444)
        link = tmp_path / "config" / "gomodel.json"
        link.parent.mkdir()
        link.symlink_to(target)
        return link, target

    def test_save_json_replaces_read_only_store_link(self, tmp_path):
        link, target = self._read_only_target(tmp_path)
        save_json({"name": "gomodel", "models": [{"name": "free"}]}, link)
        assert not link.is_symlink(), "store symlink must be unlinked, not written through"
        assert link.is_file()
        assert json.loads(link.read_text())["models"][0]["name"] == "free"
        assert json.loads(target.read_text()) == {"old": True}, "store copy untouched"

    def test_writable_symlink_is_preserved(self, tmp_path):
        """A user-owned link to a writable file keeps pointing where it did."""
        real = tmp_path / "real.json"
        real.write_text("{}\n")
        link = tmp_path / "link.json"
        link.symlink_to(real)
        save_json({"kept": True}, link)
        assert link.is_symlink()
        assert json.loads(real.read_text()) == {"kept": True}

    def test_dangling_symlink_is_replaced(self, tmp_path):
        link = tmp_path / "gone.json"
        link.symlink_to(tmp_path / "nowhere.json")
        save_json({"fresh": True}, link)
        assert not link.is_symlink()
        assert json.loads(link.read_text()) == {"fresh": True}


class TestGooseSecretStorage:
    def _env_file(self, tmp_path, content):
        env = tmp_path / ".env"
        env.write_text(content)
        return env

    def test_read_env_export_quoted(self, tmp_path, monkeypatch):
        monkeypatch.delenv("GOMODEL_MASTER_KEY", raising=False)
        env = self._env_file(tmp_path, 'export GOMODEL_MASTER_KEY="s3cret\\N"\n')
        assert resolve_secret("GOMODEL_MASTER_KEY", env) == "s3cret\\N"

    def test_read_env_unquoted(self, tmp_path, monkeypatch):
        monkeypatch.delenv("GOMODEL_MASTER_KEY", raising=False)
        env = self._env_file(tmp_path, "GOMODEL_MASTER_KEY=plain\n")
        assert resolve_secret("GOMODEL_MASTER_KEY", env) == "plain"

    def test_read_env_missing(self, tmp_path, monkeypatch):
        monkeypatch.delenv("GOMODEL_MASTER_KEY", raising=False)
        env = self._env_file(tmp_path, "OTHER=x\n")
        assert resolve_secret("GOMODEL_MASTER_KEY", env) == ""

    def test_env_takes_priority(self, tmp_path, monkeypatch):
        env = self._env_file(tmp_path, "GOMODEL_MASTER_KEY=from-file\n")
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "from-env")
        assert resolve_secret("GOMODEL_MASTER_KEY", env) == "from-env"

    def test_store_secret_merges(self, tmp_path):
        secrets = tmp_path / "secrets.yaml"
        secrets.write_text(yaml.safe_dump({"GROQ_API_KEY": "gsk_x"}))
        store_secret(secrets, "GOMODEL_MASTER_KEY", "s3cret")
        data = yaml.safe_load(secrets.read_text())
        assert data == {"GROQ_API_KEY": "gsk_x", "GOMODEL_MASTER_KEY": "s3cret"}

    def test_store_secret_idempotent(self, tmp_path):
        secrets = tmp_path / "secrets.yaml"
        store_secret(secrets, "GOMODEL_MASTER_KEY", "s3cret")
        store_secret(secrets, "GOMODEL_MASTER_KEY", "s3cret")
        assert yaml.safe_load(secrets.read_text()) == {"GOMODEL_MASTER_KEY": "s3cret"}

    def test_store_secret_updates_value(self, tmp_path):
        secrets = tmp_path / "secrets.yaml"
        store_secret(secrets, "GOMODEL_MASTER_KEY", "old")
        store_secret(secrets, "GOMODEL_MASTER_KEY", "new")
        assert yaml.safe_load(secrets.read_text()) == {"GOMODEL_MASTER_KEY": "new"}

    def test_store_secret_dry_run(self, tmp_path):
        secrets = tmp_path / "secrets.yaml"
        store_secret(secrets, "GOMODEL_MASTER_KEY", "s3cret", dry_run=True)
        assert not secrets.exists()

    def test_store_secret_skips_invalid_yaml(self, tmp_path):
        secrets = tmp_path / "secrets.yaml"
        secrets.write_text("{ invalid yaml [")
        assert store_secret(secrets, "GOMODEL_MASTER_KEY", "s3cret") is False

    def test_sync_stores_secret_from_env_file(self, gomodel_config, tmp_path, monkeypatch):
        monkeypatch.delenv("GOMODEL_MASTER_KEY", raising=False)
        env = self._env_file(tmp_path, 'export GOMODEL_MASTER_KEY="sk-test"\n')
        out = tmp_path / "gomodel.json"
        secrets = tmp_path / "secrets.yaml"
        monkeypatch.setattr("agents.GOOSE_CONFIG", tmp_path / "goose_config.yaml")
        sync_goose(gomodel_config, out, {}, secrets_path=secrets, env_file=env)
        assert yaml.safe_load(secrets.read_text()) == {"GOMODEL_MASTER_KEY": "sk-test"}

    def test_sync_no_store_secret_flag(self, gomodel_config, tmp_path, monkeypatch):
        monkeypatch.delenv("GOMODEL_MASTER_KEY", raising=False)
        env = self._env_file(tmp_path, 'export GOMODEL_MASTER_KEY="sk-test"\n')
        out = tmp_path / "gomodel.json"
        secrets = tmp_path / "secrets.yaml"
        monkeypatch.setattr("agents.GOOSE_CONFIG", tmp_path / "goose_config.yaml")
        sync_goose(gomodel_config, out, {"store_secret": False},
                   secrets_path=secrets, env_file=env)
        assert not secrets.exists()


# --------------------------------------------------------------------------- #
# benchmark_match_key
# --------------------------------------------------------------------------- #

class TestBenchmarkMatchKey:
    def test_dots_to_dashes(self):
        assert benchmark_match_key("mimo-v2.5-free") == "mimo-v2-5"

    def test_free_suffix_stripped(self):
        assert benchmark_match_key("deepseek-v4-flash-free") == "deepseek-v4-flash"

    def test_contributor_tier_dropped(self):
        assert benchmark_match_key("muse-spark-1.3-contributor-free") == "muse-spark-1-3"

    def test_version_dashes(self):
        assert benchmark_match_key("nemotron-3.5-lightning-free") == "nemotron-3-5-lightning"

    def test_plain_name_unchanged(self):
        assert benchmark_match_key("minimax-m3") == "minimax-m3"

    def test_provider_prefix_stripped(self):
        assert benchmark_match_key("openrouter/minimax/minimax-m3:free") == "minimax-m3"

    def test_spaces_to_dashes(self):
        assert benchmark_match_key("Muse Spark 1.3") == "muse-spark-1-3"

    def test_real_aa_slugs_match_opencode_models(self):
        """The real-world pairs that motivated benchmark_match_key."""
        assert benchmark_match_key("mimo-v2.5-free") == benchmark_match_key("mimo-v2-5-0424") or \
               benchmark_match_key("mimo-v2.5-free") == benchmark_match_key("MiMo-V2.5")
        assert benchmark_match_key("nemotron-3.5-lightning-free") == \
               benchmark_match_key("nemotron-3-5-lightning")


# --------------------------------------------------------------------------- #
# build_target_map: no-probe providers fully excluded
# --------------------------------------------------------------------------- #

class TestBuildTargetMapFallback:
    def test_no_probe_provider_excluded_entirely(self):
        """opencode models only live in the opencode VM — never in aa-* VMs."""
        config = {
            "providers": {
                "groq": {"models": [{"id": "mimo-v2.5"}]},
                "opencode": {"models": [{"id": "mimo-v2.5-free"},
                                        {"id": "muse-spark-1.3-contributor-free"}]},
            },
        }
        tm = build_target_map(config)
        assert tm["mimo-v2-5"] == "groq/mimo-v2.5"
        assert not any("opencode" in t for t in tm.values())
        assert "muse-spark-1-3" not in tm

    def test_cross_provider_vm_overrides_providers(self):
        config = {
            "providers": {"groq": {"models": [{"id": "x-1"}]}},
            "virtual_models": [
                {"source": "x-1", "description": "[cross-provider] x-1 across a, b"},
            ],
        }
        tm = build_target_map(config)
        assert tm["x-1"] == "x-1"


# --------------------------------------------------------------------------- #
# No-probe providers (opencode -free)
# --------------------------------------------------------------------------- #

class TestNoProbeFilters:
    def test_opencode_has_filter(self):
        f = get_no_probe_filter("opencode")
        assert f is not None
        assert f("deepseek-v4-flash-free") is True
        assert f("claude-opus-5") is False
        assert f("muse-spark-1.2-contributor-free") is True

    def test_unknown_provider_no_filter(self):
        assert get_no_probe_filter("groq") is None

    def test_vm_exclusion(self):
        assert is_vm_excluded("opencode") is True
        assert is_vm_excluded("groq") is False

    def test_cross_provider_vms_exclude_no_probe_providers(self):
        config = {
            "providers": {
                "groq": {"models": [{"id": "minimax-m3"}]},
                "opencode": {"models": [{"id": "minimax-m3-free"}]},
            },
            "virtual_models": [],
        }
        count = build_cross_provider_vms(config)
        assert count == 0
        assert config["virtual_models"] == []

    def test_build_target_map_no_probe_providers_excluded(self):
        from benchmarks import build_target_map
        config = {
            "providers": {
                "groq": {"models": [{"id": "m1"}]},
                "opencode": {"models": [{"id": "deepseek-v4-flash-free"}]},
            },
        }
        tm = build_target_map(config)
        assert tm["m1"] == "groq/m1"
        assert not any("opencode" in t for t in tm.values())


class TestSyncProviderNoProbe:
    def _args(self, tmp_path, dry_run=False):
        import argparse
        return argparse.Namespace(
            dry_run=dry_run, api_key=None, timeout=5, retries=0,
            retry_sleep=0, delay=0, cache_ttl=0, ignore_cache=False,
            cache_file=tmp_path / "cache.json",
        )

    def _prov(self):
        return {"gomodel_type": "openai", "is_builtin": False,
                "probe_url": "https://opencode.ai/zen/v1", "write_url": True,
                "key_env": "OPENCODE_API_KEY"}

    def test_a_fetch_failure_prints_the_providers_own_reason(self, monkeypatch, tmp_path,
                                                              capsys):
        """A 401 must say WHY, because "expired" and "missing" need opposite fixes.

        Measured 2026-10-19: Zen answered this body, and the sync printed only
        `Auth failed: HTTP 401`, so a dead key read as an absent one and the
        reader went looking in .env instead of at the console.
        """
        import providers as sync_mod
        import requests

        class Resp:
            status_code = 401
            text = '{"error":{"message":"expired"}}'

            def json(self):
                return {"error": {"code": "api_key_expired",
                                  "message": "This API key has expired. "
                                             "Create a new API key in OpenCode Console"}}

        resp = Resp()
        boom = requests.exceptions.HTTPError("Auth failed: HTTP 401", response=resp)
        monkeypatch.setattr(sync_mod, "fetch_models", lambda *a, **k: (_ for _ in ()).throw(boom))
        monkeypatch.setattr(sync_mod, "get_hardcoded_models", lambda n: None)
        monkeypatch.setattr(sync_mod, "PROVIDERS", {"opencode": {"free_suffix": "-free"}})
        monkeypatch.setenv("OPENCODE_API_KEY", "a-real-looking-key")

        sync_mod.sync_provider("opencode", self._prov(),
                               {"providers": {}, "virtual_models": []},
                               {"entries": {}}, self._args(tmp_path))
        out = capsys.readouterr().out
        assert "This API key has expired" in out

    def test_the_reason_helper_invents_nothing_when_there_is_no_body(self):
        """An empty string, not a guess: a transport error has no vendor sentence."""
        import providers as sync_mod
        import requests

        assert sync_mod.fetch_failure_reason(ValueError("connection reset")) == ""

        class Bare:
            status_code = 503

            def json(self):
                raise ValueError("not json")
            text = "Service Unavailable"

        assert sync_mod.fetch_failure_reason(
            requests.exceptions.HTTPError("x", response=Bare())) == "Service Unavailable"


    def _run(self, monkeypatch, tmp_path, dry_run=False, entry=None):
        import providers as sync_mod
        models = [
            {"id": "deepseek-v4-flash-free", "description": ""},
            {"id": "claude-opus-5", "description": ""},
            {"id": "mimo-v2.5-free", "description": ""},
        ]
        monkeypatch.setattr(sync_mod, "fetch_models", lambda *a, **k: models)

        def _no_probe(*a, **k):
            raise AssertionError("probe_model must not be called for no-probe providers")
        monkeypatch.setattr(sync_mod, "probe_model", _no_probe)
        monkeypatch.setattr(sync_mod, "get_hardcoded_models", lambda n: None)
        monkeypatch.setenv("OPENCODE_API_KEY", "k")
        # The flow decides `client_only` / `aggregate_vm_excluded` from the registry,
        # so the test states which shape it is testing instead of inheriting whatever
        # sync_config.py happens to declare today.
        monkeypatch.setattr(sync_mod, "PROVIDERS", {
            "opencode": {"free_suffix": "-free"} if entry is None else entry})

        config = {
            "providers": {},
            "virtual_models": [
                {"source": "free", "description": "all free", "strategy": "failover",
                 "targets": [{"model": "opencode/stale-free"},
                             {"model": "groq/m1"}]},
                # A VM an older modelfisher wrote for this provider. Whether a sync
                # keeps it or prunes it is exactly what the two flags decide.
                {"source": "opencode", "description": "All opencode models",
                 "strategy": "round_robin",
                 "targets": [{"model": "opencode/stale-free"}]},
            ],
        }
        result = sync_mod.sync_provider("opencode", self._prov(), config,
                                        {"entries": {}}, self._args(tmp_path, dry_run))
        return result, config

    def test_takes_free_models_without_probing(self, monkeypatch, tmp_path):
        (tested, working, cached, _), config = self._run(monkeypatch, tmp_path)
        assert working == 2
        entry = config["providers"]["opencode"]
        ids = [m["id"] for m in entry["models"]]
        assert ids == ["deepseek-v4-flash-free", "mimo-v2.5-free"]
        assert entry["type"] == "openai"
        assert entry["api_key"] == "${OPENCODE_API_KEY}"
        assert entry["base_url"] == "https://opencode.ai/zen/v1"

    def test_creates_no_vm_and_prunes_a_stale_one(self, monkeypatch, tmp_path):
        """"Client-only" means no VM at all, not even a per-provider one.

        The models answer only inside their own client, so a pool naming them is a
        list whose first call fails. The ids stay in providers.opencode.models,
        which is where agents.py reads the OpenCode block it writes.
        """
        entry = {"free_suffix": "-free", "client_only": True}
        (tested, working, cached, _), config = self._run(monkeypatch, tmp_path,
                                                        entry=entry)
        vms = {vm["source"] for vm in config["virtual_models"]}
        assert "opencode" not in vms
        assert not any(v.startswith("opencode") for v in vms)

    def test_an_aggregate_excluded_provider_keeps_its_own_vm(self, monkeypatch, tmp_path):
        """The other half of the two flags: reachable through the gateway, kept out
        of the shared pools. Its VM is rebuilt from this run's catch, so the stale
        target the older run left behind is replaced rather than pruned away."""
        entry = {"free_suffix": "-free", "aggregate_vm_excluded": True}
        (tested, working, cached, _), config = self._run(monkeypatch, tmp_path,
                                                        entry=entry)
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        assert [t["model"] for t in vms["opencode"]["targets"]] == [
            "opencode/deepseek-v4-flash-free", "opencode/mimo-v2.5-free"]
        assert vms["opencode"]["strategy"] == "round_robin"

    def test_free_vm_has_no_opencode_targets(self, monkeypatch, tmp_path):
        """Both flags clear `free`: the shared pool never names these models."""
        for entry in ({"free_suffix": "-free", "client_only": True},
                      {"free_suffix": "-free", "aggregate_vm_excluded": True}):
            (tested, working, cached, _), config = self._run(monkeypatch, tmp_path,
                                                            entry=entry)
            vms = {vm["source"]: vm for vm in config["virtual_models"]}
            free_models = [t["model"] for t in vms["free"]["targets"]]
            assert free_models == ["groq/m1"]
            assert not any(m.startswith("opencode/") for m in free_models)

    def test_dry_run_writes_nothing(self, monkeypatch, tmp_path):
        (tested, working, cached, _), config = self._run(monkeypatch, tmp_path, dry_run=True)
        assert working == 2
        assert "providers" not in config or "opencode" not in config.get("providers", {})
        vms = {vm["source"]: vm for vm in config["virtual_models"]}
        # A dry run touches nothing — not even the stale VM it would prune.
        assert "opencode" in vms
        # stale target still present in dry-run
        assert {"model": "opencode/stale-free"} in vms["free"]["targets"]

    def test_no_api_key_skips(self, monkeypatch, tmp_path):
        import providers as sync_mod
        monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
        monkeypatch.setattr(sync_mod, "get_hardcoded_models", lambda n: None)
        result, config = self._run_no_key(monkeypatch, tmp_path)
        assert result == (0, 0, 0, [])
        assert config.get("providers", {}) == {}

    def _run_no_key(self, monkeypatch, tmp_path):
        import providers as sync_mod
        config = {"providers": {}, "virtual_models": []}
        result = sync_mod.sync_provider("opencode", self._prov(), config,
                                        {"entries": {}}, self._args(tmp_path))
        return result, config


class TestApplyVmRankingsTail:
    """Tests that belong to TestApplyVmRankings but live here for clarity."""

    def test_empty_ranking_config_noop_when_no_default(self):
        config = {
            "virtual_models": [
                {"source": "free", "strategy": "round_robin",
                 "targets": [{"model": "groq/m1"}]},
            ],
        }
        with patch("benchmarks.VM_BENCHMARK_RANKING", {}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            assert apply_vm_rankings(config, {"aa-coding": ["x"]}) == {}
        assert config["virtual_models"][0]["strategy"] == "round_robin"


class TestRunBenchmarksAppliesVmRanking:
    def test_end_to_end(self, tmp_path):
        from benchmarks import run_benchmarks
        config = {
            "providers": {
                "groq": {"models": [{"id": "m1"}, {"id": "m2"}, {"id": "m3"}]},
            },
            "virtual_models": [
                {"source": "free", "description": "All free chat models",
                 "strategy": "round_robin",
                 "targets": [{"model": "groq/m1"}, {"model": "groq/m2"},
                             {"model": "groq/m3"}]},
            ],
        }
        items = [
            {"name": "m2", "slug": "m2", "evaluations": {"score_a": 99}},
            {"name": "m1", "slug": "m1", "evaluations": {"score_a": 50}},
        ]
        with patch("benchmarks.fetch_benchmark_data", return_value=items), \
             patch("benchmarks.BENCHMARKS", {"aa": {"url": "http://x", "rankings": ["coding"]}}), \
             patch("benchmarks.BENCHMARK_FIELDS", {"aa": {"coding": "score_a"}}), \
             patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "aa-coding"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            results = run_benchmarks(config, tmp_path / "config.yaml")
        vm = config["virtual_models"][0]
        assert [t["model"] for t in vm["targets"]] == ["groq/m2", "groq/m1", "groq/m3"]
        assert vm["strategy"] == "failover"
        assert results["free"] == 3

    def test_dry_run_leaves_vm_unranked(self, tmp_path):
        from benchmarks import run_benchmarks
        config = {
            "providers": {"groq": {"models": [{"id": "m1"}]}},
            "virtual_models": [
                {"source": "free", "strategy": "round_robin",
                 "targets": [{"model": "groq/m1"}]},
            ],
        }
        items = [{"name": "m1", "slug": "m1", "evaluations": {"score_a": 99}}]
        with patch("benchmarks.fetch_benchmark_data", return_value=items), \
             patch("benchmarks.BENCHMARKS", {"aa": {"url": "http://x", "rankings": ["coding"]}}), \
             patch("benchmarks.BENCHMARK_FIELDS", {"aa": {"coding": "score_a"}}), \
             patch("benchmarks.VM_BENCHMARK_RANKING", {"free": "aa-coding"}), \
             patch("benchmarks.VM_RANKING_DEFAULT", None):
            run_benchmarks(config, tmp_path / "config.yaml", dry_run=True)
        assert config["virtual_models"][0]["strategy"] == "round_robin"


# --------------------------------------------------------------------------- #
# utils: save_config key ordering
# --------------------------------------------------------------------------- #

class TestSaveConfigKeyOrder:
    def test_virtual_models_after_providers(self, tmp_path):
        config = {
            "virtual_models": [{"source": "free", "targets": []}],
            "providers": {"groq": {"type": "groq"}},
        }
        path = tmp_path / "config.yaml"
        save_config(config, path)
        keys = list(yaml.safe_load(path.read_text()).keys())
        assert keys.index("providers") < keys.index("virtual_models")

    def test_providers_already_first_stays(self, tmp_path):
        config = {
            "providers": {"groq": {"type": "groq"}},
            "virtual_models": [{"source": "free", "targets": []}],
            "extra_key": 1,
        }
        path = tmp_path / "config.yaml"
        save_config(config, path)
        keys = list(yaml.safe_load(path.read_text()).keys())
        assert keys[0] == "providers"
        assert keys[1] == "virtual_models"
        assert keys[2] == "extra_key"


# --------------------------------------------------------------------------- #
# utils: normalize_model_id (comprehensive)
# --------------------------------------------------------------------------- #

class TestNormalizeModelIdComprehensive:
    def test_real_world_groq(self):
        assert normalize_model_id("llama-3.3-70b-versatile") == "llama-3.3-70b-versatile"

    def test_real_world_openrouter(self):
        # "openrouter/" prefix stripped, "free" is a model name not a suffix
        assert normalize_model_id("openrouter/free") == "free"

    def test_real_world_gemini(self):
        assert normalize_model_id("gemini-2.0-flash") == "gemini-2.0-flash"

    def test_real_world_cloudflare(self):
        assert normalize_model_id("@cf/meta/llama-3.1-8b-instruct") == "llama-3.1-8b-instruct"

    def test_real_world_ollama_tag(self):
        assert normalize_model_id("llama3:8b") == "llama3-8b"

    def test_colon_to_hyphen(self):
        assert normalize_model_id("model:v1") == "model-v1"

    def test_free_suffix_colon(self):
        assert normalize_model_id("claude-3.5-sonnet:free") == "claude-3.5-sonnet"

    def test_free_suffix_dash(self):
        assert normalize_model_id("deepseek-r1-free") == "deepseek-r1"


# --------------------------------------------------------------------------- #
# cli dispatcher
# --------------------------------------------------------------------------- #

class TestCliDispatcher:
    def test_unknown_command_exits(self, capsys):
        import cli
        with patch.object(sys, "argv", ["modelfisher", "bogus"]):
            with pytest.raises(SystemExit):
                cli.main()
        assert "Unknown command: bogus" in capsys.readouterr().out

    def test_help_prints_usage(self, capsys):
        import cli
        with patch.object(sys, "argv", ["modelfisher", "--help"]):
            cli.main()
        assert "usage: modelfisher" in capsys.readouterr().out

    def test_dispatches_to_module_main(self, monkeypatch, capsys):
        import cli
        called = {}
        monkeypatch.setattr(sys, "argv", ["modelfisher", "agents", "--dry-run"])

        import agents
        def fake_main():
            called["argv"] = list(sys.argv)
            called["module"] = "agents"
        monkeypatch.setattr(agents, "main", fake_main)
        cli.main()
        assert called == {"argv": ["modelfisher agents", "--dry-run"], "module": "agents"}

    def test_sync_alias_runs_sync_main(self, monkeypatch):
        import cli
        called = []
        monkeypatch.setattr(sys, "argv", ["sync"])

        import sync
        monkeypatch.setattr(sync, "main", lambda: called.append("sync"))
        cli.sync_main()
        assert called == ["sync"]


    def test_explicit_providers_bypasses_completed_state(self, monkeypatch, tmp_path):
        """Explicit --providers must not skip if provider is in _sync_state.completed."""
        import sync
        from unittest.mock import MagicMock
        from pathlib import Path
        
        test_args = MagicMock()
        test_args.config = Path("fake.yaml")
        # A path of its own, so this test can never read or write the real
        # probe_cache.json in the project root (that made the whole suite
        # order-dependent).
        test_args.cache_file = tmp_path / "cache.json"
        test_args.cross_only = False
        test_args.benchmarks = False
        test_args.agents = False
        test_args.list_providers = False
        # Every listing flag needs an explicit False: a MagicMock attribute is
        # truthy, and an accidental truthy one would run the live TypeSafe check.
        test_args.list_typesafe = False
        test_args.providers = "groq"
        test_args.all = False
        test_args.start_over = False
        test_args.fresh = False
        test_args.no_benchmarks = True
        test_args.no_agents = True
        test_args.dry_run = True
        # MagicMock attributes are truthy: without this the test would launch the
        # optional AI discovery phase (live HTTP + Jev calls).
        test_args.discover = False
        test_args.discover_apply = False
        test_args.discover_verify = False
        test_args.discover_limit = 0
        
        monkeypatch.setattr(sync, "parse_args", lambda: test_args)
        monkeypatch.setattr(sync, "load_config", lambda p: {})
        
        called_providers = []
        import providers
        monkeypatch.setattr(providers, "resolve_all_providers", lambda extra=None: {"groq": {"gomodel_type": "groq", "is_builtin": True, "probe_url": "u", "write_url": False, "key_env": "K"}})
        monkeypatch.setattr(providers, "load_cache", lambda p: {"_sync_state": {"target_providers": ["groq"], "completed": ["groq"]}})
        monkeypatch.setattr(providers, "sync_provider", lambda name, prov, cfg, cache, args: (called_providers.append(name) or (1, 1, 0, [])))
        monkeypatch.setattr(providers, "bulk_retry_http0", lambda *a: None)
        monkeypatch.setattr(providers, "build_cross_provider_vms", lambda *a: 0)
        monkeypatch.setattr(providers, "purge_provider_references", lambda *a: None)
        monkeypatch.setattr(providers, "remove_empty_providers", lambda *a: [])
        
        sync.main()
        assert called_providers == ["groq"]


@pytest.fixture(autouse=True)
def _no_docker_in_this_offline_suite(monkeypatch):
    """Module-wide: an unstubbed reload attempt is a bug, not a side effect.

    This host has a real /var/run/docker.sock and a running gateway, so a test
    that reached the code un-stubbed would `--reload` the live gateway mid-run.
    Tests that mean to exercise the reload replace `sync.reload_gateway`
    themselves — a test's own monkeypatch lands after this fixture, so it wins.
    """
    import sync

    def guarded(*a, **kw):
        raise AssertionError("an offline test tried to reload a real gateway")

    monkeypatch.setattr(sync, "reload_gateway", guarded)


# Bound at import time, before the guard above replaces the module attribute: this
# is how the tests that *drive* the reload reach the real code. They always pass
# `api=`, so the real function runs against a table of replies and no socket opens.
import sync as _sync_module
REAL_RELOAD = _sync_module.reload_gateway


# --------------------------------------------------------------------------- #
# Gateway auto-reload (scripts/sync.py → reload_gateway)
#
# All offline: the Docker API is a table of replies, so no socket is opened and
# no container is touched. What the tests hold the code to is the *sequence*
# (find the container → create the exec → start it → read its exit code) and the
# rule that a reload that cannot run must cost the sync nothing but a line.
# --------------------------------------------------------------------------- #

def frame(stream: int, text: str) -> bytes:
    """One Docker exec-stream frame: 1 byte stream type, 3 padding bytes, then a
    4-byte big-endian length. A real gateway reply comes back like this."""
    raw = text.encode()
    return bytes([stream, 0, 0, 0]) + len(raw).to_bytes(4, "big") + raw


GATEWAY_CONTAINER = [{"Id": "abc123def", "Names": ["/modelfisher-gomodel-1"],
                      "State": "running"}]


def docker_api(replies):
    """A stand-in for the Docker socket API.

    `replies` maps (method, path prefix) to a status or a (status, body) pair, in
    the order given, so a test spells out exactly the conversation it expects.
    Every call is recorded — the record is what proves an exec was created *and*
    started, not merely requested.
    """
    calls = []

    def call(method, path, body=None):
        calls.append((method, path, body))
        for (m, prefix), reply in replies:
            if method == m and path.startswith(prefix):
                return reply if isinstance(reply, tuple) else (200, reply)
        return 404, {"message": f"nothing staged for {method} {path}"}

    return call, calls


class TestGatewayReload:
    def test_the_running_gateway_is_asked_to_reload_its_own_config(self, capsys):
        """The whole documented sequence, and the gateway's own log line reaches
        the user: `providers=7` is the observable proof that the file it just
        read is the file the sync wrote."""
        reload_gateway = REAL_RELOAD      # the guard stubs the module attribute

        api, calls = docker_api([
            (("GET", "/containers/json"), GATEWAY_CONTAINER),
            (("POST", "/containers/abc123def/exec"), (201, {"Id": "exec1"})),
            (("POST", "/exec/exec1/start"),
             (200, frame(1, "config file loaded path=config/config.yaml providers=7\n")
                   + frame(2, "reload requested (pid 1)\n"))),
            (("GET", "/exec/exec1/json"), {"ExitCode": 0}),
        ])
        assert reload_gateway(api=api) is True
        assert [(m, p) for m, p, _ in calls] == [
            ("GET", "/containers/json"),
            ("POST", "/containers/abc123def/exec"),
            ("POST", "/exec/exec1/start"),
            ("GET", "/exec/exec1/json"),
        ]
        # The command is the one from the docs, run inside the container — and no
        # working directory is sent, because `--reload` resolves the pid file
        # relative to CWD and Docker starts an exec in the container's own
        # (which for this image is /app, where ./data/gomodel.pid lives).
        exec_body = calls[1][2]
        assert exec_body["Cmd"] == ["/gomodel", "--reload"]
        assert "WorkingDir" not in exec_body
        assert exec_body["AttachStderr"] is True
        out = capsys.readouterr().out
        assert "providers=7" in out          # stdout frame
        assert "reload requested" in out     # stderr frame, both kept

    def test_a_nonzero_exit_says_the_gateway_kept_the_config_it_was_running(self, capsys):
        """`--reload` validates the file first and fails the command rather than
        swapping in a bad config (docs), so a non-zero exit is a statement about
        *this* config.yaml — and the sync still succeeded."""
        reload_gateway = REAL_RELOAD      # the guard stubs the module attribute

        api, _ = docker_api([
            (("GET", "/containers/json"), GATEWAY_CONTAINER),
            (("POST", "/containers/abc123def/exec"), (201, {"Id": "exec2"})),
            (("POST", "/exec/exec2/start"), (200, frame(2, "parse error: line 12\n"))),
            (("GET", "/exec/exec2/json"), {"ExitCode": 1}),
        ])
        assert reload_gateway(api=api) is False
        out = capsys.readouterr().out
        assert "kept" in out and "parse error" in out

    def test_a_container_that_is_not_the_gateway_is_left_alone(self, capsys):
        """Name matching is the only way to find the container from inside
        another one, so a wrong match must never exec into a stranger."""
        reload_gateway = REAL_RELOAD      # the guard stubs the module attribute

        api, calls = docker_api([
            (("GET", "/containers/json"),
             [{"Id": "zzz", "Names": ["/modelfisher-modelfisher-run-1"], "State": "running"}]),
        ])
        assert reload_gateway(api=api) is False
        assert len(calls) == 1                     # no exec was ever attempted
        assert "docker exec" in capsys.readouterr().out   # names the manual command

    def test_a_transport_failure_costs_one_line_and_nothing_else(self, capsys):
        """The socket can be there and still refuse us (permissions, a daemon
        restart mid-sync). A sync that wrote a good config.yaml must not turn
        into a failure because the reload could not be delivered."""
        reload_gateway = REAL_RELOAD      # the guard stubs the module attribute

        def boom(method, path, body=None):
            raise OSError("connection refused")

        assert reload_gateway(api=boom) is False
        assert "not reloaded" in capsys.readouterr().out

    def test_a_http_error_from_the_api_is_named_not_dumped(self, capsys):
        reload_gateway = REAL_RELOAD      # the guard stubs the module attribute

        api, _ = docker_api([
            (("GET", "/containers/json"), GATEWAY_CONTAINER),
            (("POST", "/containers/abc123def/exec"),
             (404, {"message": "No such container: abc123def"})),
        ])
        assert reload_gateway(api=api) is False
        assert "No such container" in capsys.readouterr().out

    def test_a_socket_that_is_not_there_says_so_and_names_the_command(self, capsys, tmp_path):
        """The host-shell case: no socket in reach, so the only honest output is
        the command to type where Docker does live."""
        reload_gateway = REAL_RELOAD      # the guard stubs the module attribute

        settings = {"socket": str(tmp_path / "nope.sock"), "container": "gomodel",
                    "command": ["/gomodel", "--reload"], "timeout": 5}
        assert reload_gateway(settings=settings) is False
        out = capsys.readouterr().out
        assert "nope.sock" in out and "docker exec" in out

    def test_the_frames_are_unwrapped_and_an_unframed_stream_survives(self):
        from sync import _demux

        assert _demux(frame(1, "hello") + frame(2, "!")) == "hello!"
        # A Tty/plain stream carries no header. Guessing "no frames" and handing
        # back the text is what keeps a log line from turning into binary noise.
        assert _demux(frame(1, "ok") + b"tail") == "ok"
        assert _demux(b"plain text with no header") == "plain text with no header"
        assert _demux(b"") == ""

    def test_the_reload_settings_are_registry_data_read_at_call_time(self, monkeypatch):
        """`GATEWAY_RELOAD` in sync_config.py overrides only what it names — the
        same convention as TYPESAFE/DISCOVERY — and an older sync_config.py
        without the block still gets working defaults."""
        import sync_config
        from sync import DEFAULT_RELOAD, reload_settings

        shipped = reload_settings()
        assert shipped["command"] == ["/gomodel", "--reload"]
        assert shipped["container"] == "gomodel"

        monkeypatch.setattr(sync_config, "GATEWAY_RELOAD",
                            {"container": "other-gateway"}, raising=False)
        merged = reload_settings()
        assert merged["container"] == "other-gateway"
        assert merged["socket"] == DEFAULT_RELOAD["socket"]

        monkeypatch.setattr(sync_config, "GATEWAY_RELOAD", None, raising=False)
        assert reload_settings() == DEFAULT_RELOAD

    def test_a_dry_run_writes_nothing_so_it_reloads_nothing(self, monkeypatch):
        from types import SimpleNamespace
        import sync

        hits = []
        monkeypatch.setattr(sync, "reload_gateway", lambda **kw: hits.append(kw))
        sync.reload_after_write(SimpleNamespace(dry_run=True, no_reload=False))
        sync.reload_after_write(SimpleNamespace(dry_run=False, no_reload=True))
        assert len(hits) == 0        # neither path may touch the socket

    def test_every_write_path_is_followed_by_a_reload(self, monkeypatch, tmp_path):
        """The invariant is per-write-path, not per-flag: `--cross-only` and
        `--benchmarks` both rewrite config.yaml and both `return` before the main
        summary, so each carries its own reload. The order matters — a reload
        that ran before the write would re-read the file it is meant to notice."""
        import sync

        events = []
        monkeypatch.setattr(sync, "save_config",
                            lambda cfg, path, header_lines=None: events.append("write"))
        monkeypatch.setattr(sync, "reload_gateway",
                            lambda **kw: events.append("reload") or True)
        # The two paths' domain calls, stubbed: this test is about the write
        # sequence, not about VMs or benchmarks.
        import providers, benchmarks
        monkeypatch.setattr(providers, "remove_empty_providers", lambda cfg: [])
        monkeypatch.setattr(providers, "build_cross_provider_vms", lambda cfg: 2)
        monkeypatch.setattr(benchmarks, "run_benchmarks",
                            lambda cfg, path, dry_run=False: {"aa-coding": 3})
        monkeypatch.setattr(sync, "load_config", lambda p: {})

        real_parse_args = sync.parse_args       # the loop replaces it each round
        for flag in ("cross_only", "benchmarks"):
            events.clear()
            argv = [f"--{flag.replace('_', '-')}",
                    "--cache-file", str(tmp_path / "cache.json"),
                    "--config", str(tmp_path / "config.yaml")]
            args = real_parse_args(argv)
            monkeypatch.setattr(sync, "parse_args", lambda: args)
            sync.main()
            assert events == ["write", "reload"], flag


# --------------------------------------------------------------------------- #
# goose: the gateway is the only provider goose is allowed to talk to
# --------------------------------------------------------------------------- #

class TestGooseGatewayOnly:
    """goose's config.yaml carried a `providers:` map that NO code owned.

    Measured on the real file: `gomodel` (the gateway) plus cloudflare, gemini,
    groq, opencode, zai, openrouter and tokenharbor — seven entries that bypass
    GoModel entirely and hand the user's raw vendor key to goose. It drifted until
    it was plainly wrong: `tokenharbor` no longer exists anywhere in the gateway
    (its own 404 enumerates every model it serves and tokenharbor is in none of
    them), `opencode` is a client-only provider this repo deliberately keeps out
    of goose, and the two providers modelfisher catches now (kilo, ollama-cloud)
    were missing entirely.

    So the map was stale in both directions at once, and "fix it in both
    $DOTFILES and the live path" only ever patched the copy. These tests pin the
    rule that stops it drifting again: goose reaches models through the gateway,
    and the gateway's model list is the one modelfisher writes."""

    CONFIG = {
        "providers": {
            "groq": {"models": [{"id": "llama-3.1-8b"}]},
            "kilo": {"models": [{"id": "kilo-auto/free"}]},
        },
        "virtual_models": [
            {"source": "free", "targets": [{"model": "groq/llama-3.1-8b"}]},
        ],
    }

    STALE = {
        "active_provider": "gomodel",
        "providers": {
            "gomodel": {"enabled": True, "type": "openai", "model": "free",
                        "api_key_env": "GOMODEL_MASTER_KEY",
                        "base_url": "http://localhost:8080/v1/chat/completions"},
            "cloudflare": {"enabled": True, "model": "@cf/x"},
            "gemini": {"enabled": True, "model": "antigravity-preview"},
            "groq": {"enabled": True, "model": "allam-2-7b"},
            "opencode": {"enabled": True, "model": "jev-1.13-free",
                         "api_key_env": "OPENCODE_API_KEY",
                         "base_url": "https://opencode.ai/zen/v1"},
            "zai": {"enabled": True, "model": "glm-4.7-flash"},
            "openrouter": {"enabled": True, "model": "cohere/north-mini-code:free"},
            "tokenharbor": {"enabled": True, "model": "deepseek-v4-flash:free"},
        },
    }

    def _write(self, tmp_path):
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(self.STALE, sort_keys=False))
        return cfg_path

    def _sync(self, tmp_path, **opts):
        cfg_path = self._write(tmp_path)
        options = {"store_secret": False, "set_default": True,
                   "default_model": "free"}
        options.update(opts)
        sync_goose(self.CONFIG, tmp_path / "gomodel.json", options,
                   goose_config_path=cfg_path,
                   secrets_path=tmp_path / "secrets.yaml")
        return yaml.safe_load(cfg_path.read_text())

    # --- the prune --------------------------------------------------------- #

    def test_every_bypassing_provider_is_removed(self, tmp_path):
        cfg = self._sync(tmp_path)
        assert set(cfg["providers"]) == {"gomodel"}

    def test_the_gateway_block_survives_untouched(self, tmp_path):
        cfg = self._sync(tmp_path)
        # Not rebuilt from nothing: the gateway's own base_url/api_key_env are
        # what goose resolves `free` against, so they must survive verbatim.
        assert cfg["providers"]["gomodel"]["base_url"] == \
            "http://localhost:8080/v1/chat/completions"
        assert cfg["providers"]["gomodel"]["api_key_env"] == "GOMODEL_MASTER_KEY"

    def test_active_provider_stays_on_the_gateway(self, tmp_path):
        assert self._sync(tmp_path)["active_provider"] == "gomodel"

    def test_no_vendor_api_key_is_left_in_goose_config(self, tmp_path):
        # The failure this whole class exists for: goose reading a raw vendor key
        # out of this file is the one way the gateway gets bypassed silently.
        self._sync(tmp_path)
        blob = (tmp_path / "config.yaml").read_text()
        for env in ("OPENCODE_API_KEY", "CLOUDFLARE_API_KEY", "GROQ_API_KEY",
                    "TOKENHARBOR_API_KEY", "ZAI_API_KEY", "OPENROUTER_API_KEY"):
            assert env not in blob

    def test_unrelated_top_level_keys_are_preserved(self, tmp_path):
        path = self._write(tmp_path)
        doc = yaml.safe_load(path.read_text())
        doc["extensions"] = {"developer": {"enabled": True}}
        doc["GOOSE_MODE"] = "auto"
        path.write_text(yaml.safe_dump(doc, sort_keys=False))
        sync_goose(self.CONFIG, tmp_path / "gomodel.json",
                   {"store_secret": False, "set_default": True},
                   goose_config_path=path,
                   secrets_path=tmp_path / "secrets.yaml")
        cfg = yaml.safe_load(path.read_text())
        assert cfg["extensions"] == {"developer": {"enabled": True}}
        assert cfg["GOOSE_MODE"] == "auto"

    def test_default_model_is_written_so_goose_needs_no_provider_block(self, tmp_path):
        cfg = self._sync(tmp_path)
        # `goose info -v` derives GOOSE_MODEL from the active provider's block;
        # once the block is the only entry, this pair is what pins the default.
        assert cfg["GOOSE_PROVIDER"] == "gomodel"
        assert cfg["GOOSE_MODEL"] == "free"

    def test_a_file_that_is_not_a_mapping_is_left_alone(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text("- just\n- a\n- list\n")
        with pytest.raises(RuntimeError):
            sync_goose(self.CONFIG, tmp_path / "gomodel.json",
                       {"store_secret": False},
                       goose_config_path=path,
                       secrets_path=tmp_path / "secrets.yaml")
        assert yaml.safe_load(path.read_text()) == ["just", "a", "list"]

    def test_dry_run_writes_nothing(self, tmp_path):
        cfg_path = self._write(tmp_path)
        before = cfg_path.read_text()
        sync_goose(self.CONFIG, tmp_path / "gomodel.json",
                   {"store_secret": False, "set_default": True}, dry_run=True,
                   goose_config_path=cfg_path,
                   secrets_path=tmp_path / "secrets.yaml")
        assert cfg_path.read_text() == before

    def test_a_read_only_regular_file_is_still_pruned(self, tmp_path):
        """The live file is mode 0444, not a Guix store symlink.

        prepare_writable() used to return early for anything that was not a
        symlink, so this file could never be rewritten: the sync printed
        "Permission denied" and left the dead providers exactly where they were,
        which is how "messed up again" survived a run that claimed to fix it.
        """
        cfg_path = self._write(tmp_path)
        cfg_path.chmod(0o444)
        # Called directly, not via _sync(): that helper rewrites the file first,
        # which a 0444 file correctly refuses to allow.
        sync_goose(self.CONFIG, tmp_path / "gomodel.json",
                   {"store_secret": False, "set_default": True},
                   goose_config_path=cfg_path,
                   secrets_path=tmp_path / "secrets.yaml")
        cfg = yaml.safe_load(cfg_path.read_text())
        assert set(cfg["providers"]) == {"gomodel"}
        # The mode is only ever loosened by owner-write, nothing else touched.
        assert cfg_path.stat().st_mode & 0o444 == 0o444

    def test_both_the_live_file_and_the_dotfiles_source_are_pruned(self, tmp_path,
                                                                  monkeypatch):
        """The reason this bug kept coming back, so pin it directly.

        run_agents dual-writes the model list to $DOTFILES and to ~/.config, but
        goose's own config.yaml was passed through untouched. Pruning one copy
        left the other rotting, and whichever one Guix Home had materialised is
        the one goose reads — so the fix evaporated on the next reconfigure.
        """
        monkeypatch.setenv("MY_DOTFILES", str(tmp_path / "dotfiles"))
        monkeypatch.setattr("agents.DOTFILES_DIR", "$MY_DOTFILES")
        home_cfg = tmp_path / "home" / ".config" / "goose" / "config.yaml"
        home_cfg.parent.mkdir(parents=True)
        home_cfg.write_text(yaml.safe_dump(self.STALE, sort_keys=False))
        dotfiles_cfg = tmp_path / "dotfiles" / ".config" / "goose" / "config.yaml"
        dotfiles_cfg.parent.mkdir(parents=True)
        dotfiles_cfg.write_text(yaml.safe_dump(self.STALE, sort_keys=False))

        sync_goose(self.CONFIG, tmp_path / "gomodel.json",
                   {"store_secret": False, "set_default": True},
                   goose_config_path=home_cfg,
                   secrets_path=tmp_path / "secrets.yaml")

        for path in (home_cfg, dotfiles_cfg):
            cfg = yaml.safe_load(path.read_text())
            assert set(cfg["providers"]) == {"gomodel"}, path
            assert cfg["GOOSE_MODEL"] == "free", path


# --------------------------------------------------------------------------- #
# MiniMax Code (mcode) — the gateway as a custom provider
# --------------------------------------------------------------------------- #

class TestSyncMinimaxCode:
    """`mcode` keeps its providers in ~/.minimax/config.yaml under `provider:`.

    The shape is not a guess: it was read off the live file and then proved by
    running the real CLI against a candidate config —

        mcode exec --config <file> --model gomodel/free --max-steps 1 \\
                   --permission off "Reply with exactly: PONG"
        -> PONG

    `mcode provider add --help` independently confirms the same three fields
    (`--base-url`, `--api-format openai-completions`, `--model`, repeatable),
    and that the gateway must be spoken to as OpenAI chat-completions rather
    than as the Anthropic messages API the built-in MiniMax provider uses."""

    CONFIG = {
        "providers": {
            "groq": {"models": [{"id": "llama-3.1-8b"}]},
            "gemini": {"models": [{"id": "gemini-3.8-flash",
                                   "metadata": {"modes": ["image_generation"]}}]},
        },
        "virtual_models": [
            {"source": "free", "targets": [{"model": "groq/llama-3.1-8b"}]},
            {"source": "free-image", "targets": []},
        ],
    }

    def test_entry_is_an_openai_compatible_provider(self):
        entry = build_minimax_entry(["free"], "secret-key")
        assert entry["npm"] == "@ai-sdk/openai-compatible"
        assert entry["options"]["baseURL"] == "http://localhost:8080/v1"
        assert entry["options"]["apiKey"] == "secret-key"

    def test_models_are_a_map_keyed_by_id(self):
        entry = build_minimax_entry(["free", "kilo/kilo-auto/free"], "k")
        assert list(entry["models"]) == ["free", "kilo/kilo-auto/free"]
        # The picker reads `name`; mcode needs it per model.
        assert entry["models"]["free"]["name"] == "free"

    def test_model_order_matches_the_model_list(self):
        entry = build_minimax_entry(["free", "groq/m1"], "k")
        assert entry["model_order"] == ["free", "groq/m1"]

    def test_output_limit_fits_the_tightest_upstream_in_the_pool(self):
        """mcode derives max_tokens from `limit.output`.

        The gateway round-robins across providers with different ceilings, and
        Groq caps this model at 4096 — with a roomier limit, every call drawn
        from groq/allam-2-7b was rejected outright:
            `max_tokens` must be less than or equal to `4096`
        so the client's default has to be the pool's *minimum*, not a middle
        guess, or the default model breaks on an unlucky draw.
        """
        entry = build_minimax_entry(["free"], "k")
        assert entry["models"]["free"]["limit"]["output"] <= 4096

    def test_image_models_and_image_pools_are_excluded(self, tmp_path):
        # Same rule as every other chat client: a generator answers on
        # /v1/images/generations, so naming one here is a list whose first call
        # fails.
        out = tmp_path / "config.yaml"
        out.write_text("{}\n")
        sync_minimax(self.CONFIG, out)
        cfg = yaml.safe_load(out.read_text())
        ids = list(cfg["provider"][MINIMAX_PROVIDER_ID]["models"])
        assert "gemini/gemini-3.8-flash" not in ids
        assert "free-image" not in ids
        assert "free" in ids and "groq/llama-3.1-8b" in ids

    def test_default_model_is_namespaced_by_provider(self, tmp_path, monkeypatch):
        out = tmp_path / "config.yaml"
        out.write_text("{}\n")
        monkeypatch.setenv("GOMODEL_MASTER_KEY", "k")
        monkeypatch.setattr("agents.resolve_secret", lambda *a, **k: "k")
        sync_minimax(self.CONFIG, out)
        cfg = yaml.safe_load(out.read_text())
        assert cfg["defaultModel"] == f"{MINIMAX_PROVIDER_ID}/free"

    def test_the_users_own_minimax_provider_is_never_touched(self, tmp_path):
        out = tmp_path / "config.yaml"
        out.write_text(yaml.safe_dump({
            "logLevel": "debug",
            "permissionMode": "bypassPermissions",
            "defaultModel": "minimax/MiniMax-M3",
            "provider": {"minimax": {"name": "MiniMax",
                                     "npm": "@ai-sdk/anthropic",
                                     "models": {"MiniMax-M3": {"name": "M3"}},
                                     "options": {"apiKey": "keep-me"}}},
        }, sort_keys=False))
        sync_minimax(self.CONFIG, out)
        cfg = yaml.safe_load(out.read_text())
        # Every user setting survives; only our own provider key is added.
        assert cfg["logLevel"] == "debug"
        assert cfg["permissionMode"] == "bypassPermissions"
        assert cfg["provider"]["minimax"]["options"]["apiKey"] == "keep-me"
        assert cfg["provider"]["minimax"]["models"]["MiniMax-M3"]["name"] == "M3"
        # ... and the user's own default model choice is NOT overwritten.
        assert cfg["defaultModel"] == "minimax/MiniMax-M3"

    def test_a_stale_gateway_entry_is_replaced_not_duplicated(self, tmp_path):
        out = tmp_path / "config.yaml"
        out.write_text(yaml.safe_dump({
            "provider": {MINIMAX_PROVIDER_ID: {
                "name": "stale", "models": {"gone": {"name": "gone"}},
                "options": {"baseURL": "http://old", "apiKey": "old"}}}}))
        sync_minimax(self.CONFIG, out)
        cfg = yaml.safe_load(out.read_text())
        assert list(cfg["provider"]) == [MINIMAX_PROVIDER_ID]
        assert "gone" not in cfg["provider"][MINIMAX_PROVIDER_ID]["models"]
        assert cfg["provider"][MINIMAX_PROVIDER_ID]["options"]["baseURL"] == \
            "http://localhost:8080/v1"

    def test_unparseable_config_is_never_overwritten(self, tmp_path):
        out = tmp_path / "config.yaml"
        out.write_text("provider: [this\n  is: broken\n")
        with pytest.raises(RuntimeError):
            sync_minimax(self.CONFIG, out)
        assert "broken" in out.read_text()

    def test_dry_run_writes_nothing(self, tmp_path):
        out = tmp_path / "config.yaml"
        out.write_text("{}\n")
        sync_minimax(self.CONFIG, out, dry_run=True)
        assert yaml.safe_load(out.read_text()) == {}

    def test_it_is_registered_as_an_agent(self):
        from agents import AGENT_SYNCERS, agent_default_output
        assert "minimax" in AGENT_SYNCERS
        assert str(agent_default_output("minimax")).endswith(".minimax/config.yaml")

    def test_the_key_never_reaches_the_dotfiles_copy(self):
        # ~/.minimax/config.yaml stores `options.apiKey` LITERALLY, and $DOTFILES
        # is a git repo — so this agent must opt out of the dual-write exactly
        # like qoder does. A gateway key committed to git is the whole risk.
        from sync_config import AGENTS
        assert AGENTS["minimax"].get("dotfiles") is False


class TestClineAndKilocodeRegistration:
    """Both new agents are registered and keep their literal keys out of git."""

    def test_both_registered_with_default_outputs(self):
        from agents import AGENT_SYNCERS, agent_default_output
        assert "cline" in AGENT_SYNCERS
        assert "kilocode" in AGENT_SYNCERS
        assert str(agent_default_output("cline")).endswith(
            ".cline/data/settings/providers.json")
        assert str(agent_default_output("kilocode")).endswith(".config/kilo/kilo.json")

    def test_both_opt_out_of_dotfiles(self):
        from sync_config import AGENTS
        assert AGENTS["cline"].get("dotfiles") is False
        assert AGENTS["kilocode"].get("dotfiles") is False

    def test_both_build_entries_point_at_the_gateway(self):
        entry_c = build_cline_entry(["free"], "gm-key")
        entry_k = build_kilocode_entry(["free"], "gm-key")
        assert entry_c["baseUrl"] == "http://localhost:8080/v1"
        assert entry_c["modelCatalog"]["url"] == "http://localhost:8080/v1/models"
        assert entry_k["options"]["apiKey"] == "gm-key"
        assert entry_k["options"]["baseURL"] == "http://localhost:8080/v1"

    def test_devin_registered_uses_env_name_so_dotfiles_is_safe(self):
        from agents import AGENT_SYNCERS, agent_default_output
        from sync_config import AGENTS
        assert "devin" in AGENT_SYNCERS
        assert str(agent_default_output("devin")).endswith(".config/devin/models.json")
        # No literal key is written, so the dotfiles copy carries no secret.
        assert DEVIN_MODELS_FILE_ENV == "DEVIN_MODELS_FILE"
        assert AGENTS["devin"].get("dotfiles") is not False


class TestGooseModelNamesOnly:
    """`"model_names_only": True` — the answer to "Goose shows provider names,
    not models" (33 of its 126 entries were pools named like models).

    The rule is about the NAME, not the kind: a per-provider VM (`kilo`) and a
    `[cross-provider]` family pool (`nemotron-3-ultra-550b-a55b`) cannot be told
    from a real model by a person reading a picker, while `free`, `multimodal`
    and `aa-coding` cannot be mistaken for one either — and the client's default
    model is one of those, so dropping them all would break the config it wrote.
    """

    @pytest.fixture
    def pool_config(self):
        return {
            "providers": {"kilo": {"models": [{"id": "poolside/laguna-xs-2.1:free"}]},
                          "groq": {"models": [{"id": "llama-3.1-8b"}]}},
            "virtual_models": [
                {"source": "free", "description": "all free chat models",
                 "targets": [{"model": "groq/llama-3.1-8b"}]},
                {"source": "multimodal", "description": "image input",
                 "targets": [{"model": "groq/llama-3.1-8b"}]},
                {"source": "aa-coding", "description": "AA coding index",
                 "targets": [{"model": "groq/llama-3.1-8b"}]},
                {"source": "kilo", "description": "kilo models",
                 "targets": [{"model": "kilo/poolside/laguna-xs-2.1:free"}]},
                {"source": "nemotron-3-ultra-550b-a55b",
                 "description": "[cross-provider] nemotron-3-ultra-550b-a55b across kilo, openrouter",
                 "targets": [{"model": "kilo/nvidia/nemotron-3-ultra-550b-a55b:free"}]},
                {"source": "free-image", "description": "free — image-generation models",
                 "targets": [{"model": "kilo/x"}]},
            ],
        }

    def test_the_registry_opts_goose_in_and_nobody_else(self):
        from sync_config import AGENTS
        assert AGENTS["goose"].get("model_names_only") is True
        for other in ("opencode", "qoder", "minimax"):
            assert not AGENTS.get(other, {}).get("model_names_only")

    def test_a_pool_named_like_a_model_is_dropped_for_goose(self, pool_config,
                                                             monkeypatch):
        from agents import collect_model_ids
        monkeypatch.setattr("agents.AGENTS", {"goose": {"model_names_only": True}})
        ids = collect_model_ids(pool_config, "goose")
        assert "kilo" not in ids
        assert "nemotron-3-ultra-550b-a55b" not in ids
        # ...and its models are still there under their own ids, so nothing is lost
        assert "kilo/poolside/laguna-xs-2.1:free" in ids

    def test_a_pool_named_like_a_pool_survives(self, pool_config, monkeypatch):
        """`free` is Goose's configured default; the flag must not eat it."""
        from agents import collect_model_ids
        monkeypatch.setattr("agents.AGENTS", {"goose": {"model_names_only": True}})
        ids = collect_model_ids(pool_config, "goose")
        assert {"free", "multimodal", "aa-coding"} <= set(ids)

    def test_an_agent_without_the_flag_is_unchanged(self, pool_config, monkeypatch):
        from agents import collect_model_ids
        monkeypatch.setattr("agents.AGENTS", {"qoder": {}})
        ids = collect_model_ids(pool_config, "qoder")
        assert "kilo" in ids and "nemotron-3-ultra-550b-a55b" in ids

    def test_an_absent_agent_never_loses_a_pool(self, pool_config, monkeypatch):
        """No agent named means no registry opt-out, i.e. the older behaviour."""
        from agents import collect_model_ids
        monkeypatch.setattr("agents.AGENTS", {"goose": {"model_names_only": True}})
        ids = collect_model_ids(pool_config, None)
        assert "kilo" in ids

    def test_the_predicate_reads_name_not_kind(self, pool_config):
        from agents import vm_reads_like_a_model
        vms = {v["source"]: v for v in pool_config["virtual_models"]}
        assert vm_reads_like_a_model(vms["kilo"], pool_config) is True
        assert vm_reads_like_a_model(vms["nemotron-3-ultra-550b-a55b"],
                                    pool_config) is True
        assert vm_reads_like_a_model(vms["free"], pool_config) is False
        assert vm_reads_like_a_model(vms["aa-coding"], pool_config) is False

    def test_goose_config_holds_no_bare_provider_name(self, gomodel_config,
                                                      tmp_path, monkeypatch):
        """End to end: what the file Goose reads actually says."""
        from agents import sync_goose
        monkeypatch.setattr("agents.GOOSE_CONFIG", tmp_path / "goose_config.yaml")
        monkeypatch.setattr("agents.AGENTS", {"goose": {"model_names_only": True,
                                                        "store_secret": False}})
        out = tmp_path / "gomodel.json"
        sync_goose(gomodel_config, out, {"store_secret": False})
        names = [m["name"] for m in json.loads(out.read_text())["models"]]
        assert names == ["groq/m1", "free"]


class TestPerModelAgentLimits:
    """Per-model context/output limits for agent configs (preventing Groq 16384 token ceiling failures)."""

    def test_groq_models_get_constrained_limits_in_goose(self):
        from agents import build_custom_provider
        # Provider is detected from model ID prefix (groq/), not from config
        provider = build_custom_provider(["groq/allam-2-7b", "gemini/gemini-3.8-flash"])
        models_map = {m["name"]: m for m in provider["models"]}
        assert models_map["groq/allam-2-7b"]["context_limit"] <= 16384
        assert models_map["gemini/gemini-3.8-flash"]["context_limit"] == 128000

    def test_groq_models_get_constrained_limits_in_minimax(self):
        from agents import build_minimax_entry
        entry = build_minimax_entry(["groq/allam-2-7b", "gemini/gemini-3.8-flash"], "key")
        assert entry["models"]["groq/allam-2-7b"]["limit"]["context"] <= 16384
        assert entry["models"]["groq/allam-2-7b"]["limit"]["output"] <= 4096
        assert entry["models"]["gemini/gemini-3.8-flash"]["limit"]["context"] == 128000



class TestHarnessOnlyModels:
    """Harness-only detection is response-driven, and the ids never enter a chat pool."""

    HARNESS_BODY = ('{"error":{"message":"thinkingmachines/inkling:free is only '
                    'available on agentic harnesses. Try plugging it into a coding agent"}}')

    def test_probe_reason_words_are_the_signal(self):
        from providers import is_harness_reason, is_harness_model
        assert is_harness_reason(self.HARNESS_BODY)
        assert not is_harness_reason("invalid API key")
        assert not is_harness_reason("")
        assert is_harness_model({"id": "x", "_probe_reason": self.HARNESS_BODY})
        assert not is_harness_model({"id": "thinkingmachines/inkling:free",
                                     "description": "a normal description"})

    def test_harness_targets_reads_harness_pools(self):
        from providers import harness_targets
        config = {"virtual_models": [
            {"source": "openrouter-harness",
             "targets": [{"model": "openrouter/thinkingmachines/inkling:free"}]},
            {"source": "free",
             "targets": [{"model": "groq/m1"}]},
        ]}
        assert harness_targets(config) == {"openrouter/thinkingmachines/inkling:free"}

    def test_cross_provider_skips_harness_ids(self):
        from providers import build_cross_provider_vms
        config = {
            "providers": {
                "openrouter": {"models": [{"id": "thinkingmachines/inkling:free"},
                                          {"id": "good/model:free"}]},
                "kilo": {"models": [{"id": "thinkingmachines/inkling:free"},
                                    {"id": "good/model:free"}]},
            },
            "virtual_models": [
                {"source": "openrouter-harness",
                 "targets": [{"model": "openrouter/thinkingmachines/inkling:free"}]},
            ],
        }
        build_cross_provider_vms(config)
        pool_models = [t["model"] for vm in config["virtual_models"]
                       if isinstance(vm, dict) and "[cross-provider]" in vm.get("description", "")
                       for t in vm.get("targets", [])]
        assert not any("inkling" in m for m in pool_models)
        assert any("good/model:free" in m for m in pool_models)

    def test_benchmark_target_map_skips_harness_ids(self):
        from benchmarks import build_target_map
        config = {
            "providers": {"openrouter": {"models": [
                {"id": "thinkingmachines/inkling:free"},
                {"id": "good/model:free"}]}},
            "virtual_models": [
                {"source": "openrouter-harness",
                 "targets": [{"model": "openrouter/thinkingmachines/inkling:free"}]},
            ],
        }
        tm = build_target_map(config)
        values = set(tm.values())
        assert "openrouter/thinkingmachines/inkling:free" not in values
        assert "openrouter/good/model:free" in values

    def test_no_probe_flow_pools_harness_refusals_in_name_harness(self, monkeypatch):
        """End to end on the no-probe branch: a listing that states free ids, a
        probe that answers 'only available on agentic harnesses' for one of them
        → that id gets its own <name>-harness VM and no `free` target."""
        import providers
        config = {"providers": {}, "virtual_models": []}
        monkeypatch.setattr(providers, "is_no_probe", lambda name: True)
        monkeypatch.setattr(providers, "get_no_probe_filter",
                            lambda name: (lambda mid: mid.endswith(":free")))
        monkeypatch.setattr(providers, "fetch_models", lambda *a, **k: [
            {"id": "good/model:free", "description": "d"},
            {"id": "thinkingmachines/inkling:free", "description": "i"},
        ])
        monkeypatch.setattr(providers, "split_models",
                            lambda name, ms: (ms, []))

        def fake_probe(name, gtype, url, key, mid, **k):
            if "inkling" in mid:
                return providers.ProbeResult(providers.ProbeResult.FAILED, 403,
                                             TestHarnessOnlyModels.HARNESS_BODY)
            return providers.ProbeResult(providers.ProbeResult.OK, 200)
        monkeypatch.setattr(providers, "probe_model", fake_probe)

        args = argparse.Namespace(dry_run=False, timeout=10, api_key=None)
        cfg_prov = {"gomodel_type": "openai", "is_builtin": True,
                    "probe_url": "https://openrouter.ai/api/v1",
                    "write_url": False, "key_env": "OPENROUTER_API_KEY"}
        monkeypatch.setenv("OPENROUTER_API_KEY", "k")
        providers.sync_provider("openrouter", cfg_prov, config, {}, args)
        vms = {vm["source"]: vm for vm in config["virtual_models"] if isinstance(vm, dict)}
        assert "openrouter-harness" in vms
        harness_models = [t["model"] for t in vms["openrouter-harness"]["targets"]]
        assert harness_models == ["openrouter/thinkingmachines/inkling:free"]
        free_targets = [t["model"] for vm in vms.values() if vm.get("source") == "free"
                        for t in vm.get("targets", [])]
        assert all("inkling" not in t for t in free_targets)
        # still declared — the harness VM needs it allowlisted
        declared = [m["id"] for m in config["providers"]["openrouter"]["models"]]
        assert "thinkingmachines/inkling:free" in declared


    def test_multimodal_vm_subtracts_harness_ids(self):
        from providers import build_multimodal_vm
        config = {"virtual_models": [
            {"source": "openrouter-harness",
             "targets": [{"model": "openrouter/thinkingmachines/inkling:free"}]},
        ]}
        n = build_multimodal_vm(config, [("openrouter", "thinkingmachines/inkling:free"),
                                         ("gemini", "gemini-3.5-flash-lite")])
        mm = [vm for vm in config["virtual_models"]
              if isinstance(vm, dict) and vm.get("source") == "multimodal"][0]
        models = [t["model"] for t in mm["targets"]]
        assert models == ["gemini/gemini-3.5-flash-lite"]
        assert n == 1


    def test_client_lists_drop_harness_ids_keep_the_pool(self):
        """A chat client may name the `-harness` VM (it is an agentic harness —
        that is the route the pool exists to give) but never the bare id: a
        plain /chat/completions call at `openrouter/thinkingmachines/inkling:free`
        is the 403 the pool was built to route around. Measured 2026-10-10 —
        after the pools were fixed, the live goose/qoder/minimax configs still
        named both ids, i.e. three pickers whose first call failed."""
        from agents import collect_model_ids, build_gomodel_provider
        config = {
            "providers": {"openrouter": {"models": [
                {"id": "thinkingmachines/inkling:free"},
                {"id": "good/model:free"}]}},
            "virtual_models": [
                {"source": "free",
                 "targets": [{"model": "openrouter/good/model:free"}]},
                {"source": "openrouter-harness",
                 "targets": [{"model": "openrouter/thinkingmachines/inkling:free"}]},
            ],
        }
        ids = collect_model_ids(config, agent="goose")
        assert "openrouter/thinkingmachines/inkling:free" not in ids
        assert "openrouter/good/model:free" in ids
        assert "openrouter-harness" in ids
        models = build_gomodel_provider(config, agent="opencode")["models"]
        assert "openrouter/thinkingmachines/inkling:free" not in models
        assert "openrouter/good/model:free" in models
        assert "openrouter-harness" in models


class TestGatewayRoot:
    """Where a run reaches the gateway, as opposed to where a client reaches it.

    Measured 2026-10-18 inside the canonical `docker compose run`: the configured
    `http://localhost:8080` answers `[Errno 111] Connection refused` while
    `http://gomodel:8080` answers 200 — and `/.dockerenv` is what tells the two
    environments apart. Before this, every compose-run pass that needed the
    gateway (`--probe-images`, `--discover-agent`, the Jev judgment through the
    gateway) failed in silence or needed a hand-typed `--image-gateway`.
    """

    def test_the_host_side_default_is_the_loopback_gateway(self, monkeypatch):
        from sync import gateway_root
        monkeypatch.delenv("GOMODEL_BASE_URL", raising=False)
        monkeypatch.setattr("sync.in_container", lambda: False)
        assert gateway_root() == "http://localhost:8080"

    def test_an_explicit_base_url_wins_over_the_default(self, monkeypatch):
        from sync import gateway_root
        monkeypatch.setenv("GOMODEL_BASE_URL", "https://gw.enterpilot.io")
        monkeypatch.setattr("sync.in_container", lambda: False)
        assert gateway_root() == "https://gw.enterpilot.io"

    def test_inside_a_container_a_loopback_url_becomes_the_compose_service(self, monkeypatch):
        from sync import container_aware_gateway_url
        monkeypatch.setattr("sync.in_container", lambda: True)
        for url in ("http://localhost:8080", "http://127.0.0.1:8080"):
            assert container_aware_gateway_url(url) == "http://gomodel:8080"

    def test_the_port_of_a_swapped_loopback_url_is_kept(self, monkeypatch):
        """8080 is this project's port, not a law: a mapped gateway keeps its own."""
        from sync import container_aware_gateway_url
        monkeypatch.setattr("sync.in_container", lambda: True)
        assert container_aware_gateway_url("http://localhost:8081/v1") == \
            "http://gomodel:8081/v1"

    def test_a_host_that_is_not_loopback_is_never_rewritten(self, monkeypatch):
        """The swap is a container-local fact about `localhost`, not a proxy rule —
        rewriting a real hostname would send a remote gateway to a service name
        that does not resolve."""
        from sync import container_aware_gateway_url
        monkeypatch.setattr("sync.in_container", lambda: True)
        for url in ("https://api.typesafe.ai", "https://enterpilot.io",
                    "http://192.168.0.106:8080"):
            assert container_aware_gateway_url(url) == url

    def test_on_the_host_a_loopback_url_is_left_alone(self, monkeypatch):
        from sync import container_aware_gateway_url
        monkeypatch.setattr("sync.in_container", lambda: False)
        assert container_aware_gateway_url("http://localhost:8080") == "http://localhost:8080"

    def test_a_hand_typed_localhost_flag_is_reached_in_the_container(self, monkeypatch):
        """The flag is how a person fixes this today, and the mistake is common
        enough that the code should survive it rather than refuse the draw."""
        from sync import container_aware_gateway_url
        monkeypatch.setattr("sync.in_container", lambda: True)
        assert container_aware_gateway_url("http://localhost:8080") == "http://gomodel:8080"

    def test_empty_and_unparsable_values_pass_through_unchanged(self):
        """A caller that has no URL gets no URL, not a invented one."""
        from sync import container_aware_gateway_url
        assert container_aware_gateway_url("") == ""
        assert container_aware_gateway_url("not a url") == "not a url"

    def test_the_container_marker_is_the_only_thing_that_decides(self):
        """`in_container` reads the well-known marker files and nothing else: no
        env var a person can set wrong, no hostname guessing."""
        import inspect
        from sync import in_container, CONTAINER_MARKERS
        assert CONTAINER_MARKERS == ("/.dockerenv", "/run/.containerenv")
        src = inspect.getsource(in_container)
        assert "CONTAINER_MARKERS" in src and "environ" not in src

    def test_an_agent_config_keeps_the_url_its_client_can_reach(self):
        """agents.py writes a `baseUrl` for a client running on the HOST, where
        `gomodel:8080` is a hostname that does not resolve. So the container-aware
        resolver must not enter that file — the two consumers want opposite values
        from the same setting, which is why the swap is applied at the call sites
        that run inside the container and never at write time."""
        import inspect
        import agents
        assert "gateway_root" not in inspect.getsource(agents)
        assert "container_aware_gateway_url" not in inspect.getsource(agents)

    def test_the_gateway_root_is_resolved_in_one_place(self):
        """Each domain used to invent its own answer to "where is the gateway":
        `DEFAULT_IMAGE_GATEWAY` in providers.py, `DEFAULT_GATEWAY` in images.py,
        `AGENT_BASE_ENV`/`AGENT_BASE_DEFAULT` in discovery.py. Four constants, two
        environments, and only some of them right — the documented workaround was
        for the user to hand-type `--gateway http://gomodel:8080` inside compose.
        A per-domain default coming back quietly is how that split is re-created,
        so the names are asserted absent rather than the behaviour asserted present
        (the tests above cover the behaviour)."""
        import discovery
        import images
        import providers
        for module, gone in ((providers, "DEFAULT_IMAGE_GATEWAY"),
                             (images, "DEFAULT_GATEWAY"),
                             (discovery, "AGENT_BASE_ENV"),
                             (discovery, "AGENT_BASE_DEFAULT")):
            assert not hasattr(module, gone), \
                f"{module.__name__}.{gone} is a second answer to one question"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
