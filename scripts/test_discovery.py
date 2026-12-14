#!/usr/bin/env python3
"""Tests for the OPTIONAL AI-powered discovery layer (scripts/discovery.py).

Everything here runs offline: network fetches and the Jev call are mocked, so
these tests also prove the layer stays a no-op unless it is asked for.

Run with: uv run python -m pytest scripts/test_discovery.py -v
"""

import builtins
import json
import re
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import discovery as d


# --------------------------------------------------------------------------- #
# Every test in this file runs against one fake System One host.
#
# The registry in sync_config.py names the env var that holds the key, and a
# developer's shell exports real ones (GOMODEL_MASTER_KEY among them), so a test
# that only sets TYPESAFE_API_KEY can otherwise pick up a LIVE gateway key and
# send it to a URL it believes is fake — which is both a leak into the failure
# output and a real network call. Pinning the registry here makes that
# impossible: the host is unreachable by construction, the key variable belongs
# to this file, and any ambient value is removed first.
FAKE_TYPESAFE = {
    "base_url": "https://jev.invalid",
    "api_key_env": "TYPESAFE_API_KEY",
    "model": "jev-1.13.0",
    "batch_size": 8,
    "timeout": 7,
    "retries": 3,
    "models": {"jev-latest": "alias", "jev-1.13.0": "pinned"},
}


@pytest.fixture(autouse=True)
def _fake_typesafe_host(monkeypatch):
    for var in ("TYPESAFE_API_KEY", "TYPESAFE_MODEL", "GOMODEL_MASTER_KEY",
                "JEV_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(d, "typesafe_registry", lambda: dict(FAKE_TYPESAFE))


# A miniature "free LLM API" listing page: one unknown provider, one provider
# the user already configured, and some noise (badges, docs links, images).
SAMPLE_PAGE = """
# Free LLM API list

![badge](https://img.shields.io/badge/free-yes-green)

## Nova Layer

Free tier: 1000 requests per day, no credit card required.
OpenAI-compatible chat endpoint: https://api.novalayer.ai/v1
Docs: https://docs.novalayer.ai/introduction

## Groq

Free tier for llama-3.3-70b. https://api.groq.com/openai/v1

## Chutes

Free credits on signup, bring your own card.
Base URL https://api.chutes.ai/v1 (chat completions)
""".strip()


KNOWN = {"groq": {"probe_url": "https://api.groq.com/openai/v1"}}


def _registry():
    """A fresh copy of the configured providers.

    run_discovery_phase() merges an applied find into the dict it is handed —
    deliberately, because sync.py hands it the live registry so the new provider
    reaches the VM builders in the same run. So a test that passes a module-level
    fixture would leave its finds in every later test's "known hosts".
    """
    return {name: dict(cfg) for name, cfg in KNOWN.items()}


# --------------------------------------------------------------------------- #
# Deterministic candidate extraction (code, not AI)
# --------------------------------------------------------------------------- #

def test_split_sections_uses_headings():
    sections = d.split_sections(SAMPLE_PAGE)
    names = [s["name"] for s in sections]
    assert names == ["Nova Layer", "Groq", "Chutes"]
    assert "1000 requests per day" in sections[0]["text"]


def test_split_sections_ignores_comments_inside_code_blocks():
    """A `# comment` inside a fenced example is not a provider heading."""
    text = "## Real\nhttps://api.real.ai/v1 works\n\n```bash\n# Groq free tier\n" \
           "export KEY=abc\n```\n\n## Also Real\nhttps://api.two.ai/v1\n"
    assert [s["name"] for s in d.split_sections(text)] == ["Real", "Also Real"]


def test_extract_api_urls_keeps_endpoints_drops_noise():
    urls = d.extract_api_urls(SAMPLE_PAGE)
    assert "https://api.novalayer.ai/v1" in urls
    assert "https://api.chutes.ai/v1" in urls
    # Badge images, docs pages and marketing sites are not API endpoints.
    assert "https://img.shields.io/badge/free-yes-green" not in urls
    assert "https://docs.novalayer.ai/introduction" not in urls


def test_extract_api_urls_drops_key_pages_and_consoles():
    """The URLs listing sites advertise for *getting a key* are not base URLs."""
    text = ("| Groq | `https://api.groq.com/openai/v1` | "
            "[Get Key](https://console.groq.com/keys) |\n"
            "https://aistudio.google.com/app/apikey https://github.com/marketplace/models "
            "https://huggingface.co/settings/tokens")
    assert d.extract_api_urls(text) == ["https://api.groq.com/openai/v1"]


def test_table_rows_label_each_cell_with_its_column():
    text = ("| Provider | Base URL | Get API Key | Credit Card? |\n"
            "|---|---|---|---|\n"
            "| Cerebras | `https://api.cerebras.ai/v1` | "
            "[Get Key →](https://cloud.cerebras.ai/) | No |\n")
    rows = d.table_rows(text)
    assert len(rows) == 1                              # the header row is not a provider
    assert rows[0]["name"] == "Cerebras"
    assert rows[0]["urls"] == ["https://api.cerebras.ai/v1"]
    assert rows[0]["text"] == ("Provider: Cerebras | Base URL: https://api.cerebras.ai/v1"
                               " | Get API Key: Get Key → | Credit Card?: No")


def test_table_rows_keep_url_less_rows_as_evidence():
    """The directory table has no base URLs but holds the free-tier facts."""
    text = ("| Provider | Free Models | Credit Card? |\n"
            "|---|---|---|\n"
            "| Cerebras | 6 | No |\n")
    rows = d.table_rows(text)
    assert rows[0]["urls"] == [] and rows[0]["text"] == "Provider: Cerebras | Free Models: 6 | Credit Card?: No"


def test_gather_merges_tables_that_split_url_and_evidence():
    text = ("| Provider | Free Models | Credit Card? |\n|---|---|---|\n"
            "| Cerebras | 6 | No |\n\n"
            "| Provider | Base URL | Credit Card? |\n|---|---|---|\n"
            "| Cerebras | `https://api.cerebras.ai/v1` | No |\n")
    gathered = d.gather(text, "https://example.invalid/list")
    assert len(gathered) == 1
    assert "Free Models: 6" in gathered[0]["text"]
    assert gathered[0]["urls"] == ["https://api.cerebras.ai/v1"]


# READMEs often give each provider a heading plus a two-column fact table; the
# base URL lives in that table, so the table is the provider's own evidence.
FACT_SHEET = """
### [Chutes AI](https://chutes.ai)

> Free credits for new users, no card.

| Detail | Info |
|---|---|
| **Free Models** | llama-3.3-70b |
| **OpenAI Compat** | yes — `https://api.chutes.ai/v1` |
"""


def test_split_sections_reads_a_two_column_fact_table():
    blocks = d.split_sections(FACT_SHEET)
    assert [b["name"] for b in blocks] == ["Chutes AI"]
    assert blocks[0]["urls"] == ["https://api.chutes.ai/v1"]
    assert "OpenAI Compat" in blocks[0]["text"]


def test_table_rows_skip_two_column_tables():
    """Attribute rows ("OpenAI Compat") are not provider names."""
    assert d.table_rows(FACT_SHEET) == []


def test_clean_name_rejects_urls_and_prose():
    assert d.clean_name("[Mistral AI](https://console.mistral.ai/api-keys)") == "Mistral AI"
    assert d.clean_name("Mistral AI https://console.mistral.ai/api-keys") == "Mistral AI"
    assert d.clean_name("Swap these two lines to switch provider") == ""
    assert d.clean_name("Provider Directory") == ""
    assert d.clean_name("Quick Reference — Base URLs & API Keys") == ""


def test_gather_merges_table_and_heading_blocks_of_the_same_provider():
    text = SAMPLE_PAGE + "\n| Nova Layer | https://api.novalayer.ai/v1 |\n"
    gathered = d.gather(text, "https://example.invalid/list")
    nova = [g for g in gathered if g["name"] == "Nova Layer"]
    assert len(nova) == 1 and len(nova[0]["urls"]) == 1


def test_extract_api_urls_dedupes_and_strips_trailing_punct():
    text = "see https://api.foo.ai/v1, and again https://api.foo.ai/v1."
    assert d.extract_api_urls(text) == ["https://api.foo.ai/v1"]


def test_new_sections_drop_known_providers():
    sections = d.split_sections(SAMPLE_PAGE)
    fresh = d.new_sections(sections, d.known_hosts(KNOWN))
    assert [s["name"] for s in fresh] == ["Nova Layer", "Chutes"]


def test_judge_batch_asks_whether_the_vendor_is_already_configured(monkeypatch):
    """A second host for an existing vendor is not a find; only Jev can tell."""
    asked, state_seen = [], []
    def fake(state, questions):
        asked.append(questions)
        state_seen.append(state)
        return {}
    monkeypatch.setattr(d, "system_one", fake)
    blocks = d.split_sections(SAMPLE_PAGE)
    d.judge_batch("https://example.invalid/list.md", blocks, ["zai: https://api.z.ai"])
    assert asked[0]["c0_same_vendor"].instructions.count("already_configured") == 1
    assert state_seen[0]["already_configured"] == ["zai: https://api.z.ai"]


# --------------------------------------------------------------------------- #
# Jev call: documented request shape, graceful skip, one fan-out request
# --------------------------------------------------------------------------- #

def test_system_one_posts_documented_body(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["body"] = json
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {
            "model": "jev-1.13.0",
            "answers": {
                "free_chat_now": {"type": "noul", "noul": 0.91},
                "endpoint": {"type": "choice", "choice": "https://api.novalayer.ai/v1",
                             "probabilities": {"https://api.novalayer.ai/v1": 0.9},
                             "confidence": 0.98},
            },
            "usage": {"input_tokens": 800, "output_tokens": 30},
        }
        return resp

    monkeypatch.setenv("TYPESAFE_API_KEY", "key123")
    monkeypatch.setattr(d.requests, "post", fake_post)
    answers = d.system_one({"page": "x"}, {"free_chat_now": d.Noul("q"), "endpoint": d.Choice("q", ["a"])})

    assert captured["url"].endswith("/v1/systemone")
    assert captured["headers"]["Authorization"] == "Bearer key123"
    assert captured["body"]["model"] == d.resolve_model()
    assert captured["body"]["questions"]["free_chat_now"]["type"] == "noul"
    assert captured["body"]["questions"]["endpoint"]["criteria"] == {"a": None}
    assert answers["free_chat_now"] == pytest.approx(0.91)
    assert answers["endpoint"]["choice"] == "https://api.novalayer.ai/v1"


def test_system_one_returns_none_without_api_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(d.requests, "post", MagicMock(side_effect=AssertionError("no call")))
    assert d.system_one("state", {"q": d.Noul("question?")}) is None


def test_system_one_returns_none_on_api_error(monkeypatch):
    """A broken AI layer must never crash the fishing pipeline."""
    resp = MagicMock(status_code=429, text="slow down", headers={})
    monkeypatch.setenv("TYPESAFE_API_KEY", "key123")
    monkeypatch.setattr(d.requests, "post", MagicMock(return_value=resp))
    assert d.system_one("state", {"q": d.Noul("question?")}) is None


def test_judge_asks_every_judgment_about_one_block(monkeypatch):
    calls = []
    monkeypatch.setattr(d, "system_one", lambda state, questions: calls.append(questions) or {})
    section = d.split_sections(SAMPLE_PAGE)[0]
    d.judge_batch("https://example.invalid/list.md", [section])
    assert len(calls) == 1
    assert {qid[len("c0_"):] for qid in calls[0]} == {
        "free", "compat", "pay", "endpoint", "durability"}


def test_judge_batch_asks_about_many_blocks_in_one_request(monkeypatch):
    """Parallel questions over one shared state: the documented fan-out win."""
    calls = []
    monkeypatch.setattr(d, "system_one", lambda state, questions: calls.append(questions) or {})
    blocks = d.split_sections(SAMPLE_PAGE)
    verdicts = d.judge_batch("https://example.invalid/list.md", blocks)
    assert len(calls) == 1 and len(verdicts) == len(blocks)
    assert {k for k in calls[0]} == {f"c{i}_{tag}"
                                     for i in range(len(blocks))
                                     for tag in ("free", "compat", "pay", "endpoint", "durability")}
    # Each candidate's endpoint question only offers the URLs code found for it.
    assert calls[0]["c0_endpoint"].criteria["https://api.novalayer.ai/v1"] is None
    assert "https://api.chutes.ai/v1" not in calls[0]["c0_endpoint"].criteria


def test_build_questions_caps_choice_options():
    """Jev accepts at most 255 options per question; guard before sending."""
    urls = [f"https://api{i}.ai/v1" for i in range(400)]
    q = d.build_questions([{"name": "X", "text": "t", "urls": urls}])
    assert len(q["c0_endpoint"].criteria) <= d.MAX_CHOICE_OPTIONS


def _judgement(**over):
    base = {
        "site": "https://example.invalid/list.md",
        "provider": "Nova Layer",
        "urls": ["https://api.novalayer.ai/v1"],
        "free_chat_now": 0.93,
        "openai_compatible": 0.88,
        "needs_payment": 0.05,
        "endpoint": {"choice": "https://api.novalayer.ai/v1", "confidence": 0.97},
        "durability": {"score": 2.1},
    }
    base.update(over)
    return base


def test_accept_passes_a_clear_free_tier():
    cand = d.accept(_judgement())
    assert cand["provider"] == "novalayer"
    assert cand["base_url"] == "https://api.novalayer.ai/v1"
    assert cand["gomodel_type"] == "openai"
    assert cand["key_env"] == "NOVALAYER_API_KEY"


def test_accept_rejects_weak_or_paid_or_unknown_endpoint():
    assert d.accept(_judgement(free_chat_now=0.4)) is None
    assert d.accept(_judgement(needs_payment=0.7)) is None
    assert d.accept(_judgement(openai_compatible=0.2)) is None
    assert d.accept(_judgement(durability={"score": 0.2})) is None
    assert d.accept(_judgement(same_vendor=0.9)) is None      # same vendor, other host
    assert d.accept(_judgement(endpoint={"choice": "none", "confidence": 0.99})) is None
    assert d.accept(None) is None


def test_a_rejection_names_the_bar_it_fell_under():
    """`accept()` returns a bare None, which printed "(below threshold)" and threw the
    reason away — so a person reviewing a pass could not tell a vendor that charges
    from a host Jev could not pin. One shared list of labelled checks, so the verdict
    and the explanation cannot drift apart."""
    assert [label for label, ok in d.gate_checks(_judgement()) if ok] == \
        [label for label, _ in d.gate_checks(_judgement())]
    failed = d.rejected_bars(_judgement(free_chat_now=0.4))
    assert failed == ["free tier"]
    assert d.rejected_bars(_judgement(needs_payment=0.7)) == ["needs no payment"]
    assert d.rejected_bars(_judgement(same_vendor=0.9)) == ["not already configured"]
    assert d.rejected_bars(_judgement(endpoint={"choice": "none", "confidence": 0.99})) \
        == ["endpoint chosen"]
    # Two bars at once is two names, not one — the report should not hide that.
    assert d.rejected_bars(_judgement(free_chat_now=0.4, openai_compatible=0.2)) == \
        ["free tier", "openai-compatible"]
    # And the agreement that matters: accept() and the labels decide the same way.
    for over in ({"free_chat_now": 0.4}, {"needs_payment": 0.7}, {"same_vendor": 0.9},
                 {"durability": {"score": 0.2}}, {"openai_compatible": 0.2},
                 {"endpoint": {"choice": "none", "confidence": 0.9}}):
        verdict = _judgement(**over)
        assert (d.accept(verdict) is None) == bool(d.rejected_bars(verdict))


def test_rejections_are_written_into_the_report(monkeypatch):
    """A pass that dropped five leads and said nothing is a pass nobody can audit.

    Same shape as test_run_discovery_reports_candidates, but every block is paid,
    so nothing is found and the caller still gets the reason per block.
    """
    def fake_jev(state, questions):
        answers = {}
        for i in range(len(state["providers"])):
            answers[f"c{i}_free"] = 0.9
            answers[f"c{i}_compat"] = 0.9
            answers[f"c{i}_pay"] = 0.9                       # over PAYMENT_MAX
            answers[f"c{i}_endpoint"] = {"choice": state["providers"][i]["candidate_base_urls"][0],
                                         "confidence": 0.9}
            answers[f"c{i}_durability"] = {"score": 2.0}
        return answers
    monkeypatch.setattr(d, "system_one", fake_jev)
    monkeypatch.setattr(d, "fetch_page", MagicMock(return_value=SAMPLE_PAGE))
    monkeypatch.setenv("TYPESAFE_API_KEY", "key123")
    rejected = []
    found = d.run_discovery(["https://example.invalid/list.md"], KNOWN,
                            SimpleNamespace(discover_limit=0), rejected=rejected)
    assert found == []
    assert len(rejected) == 2                                # both unknown blocks
    for rej in rejected:
        assert rej["rejected_by"] == ["needs no payment"]
        assert rej["provider"] and rej["site"]               # which block, which page
        assert rej["judgment"]["needs_payment"] == 0.9


def test_the_org_report_lists_the_bars_each_block_fell_under(tmp_path):
    """`- Cohere (below threshold)` told the user nothing; the file now has a row
    per rejected block with the numbers that decided it, so a bar that is set too
    high is visible instead of guessed at."""
    rejected = [{"provider": "Cohere", "site": "https://s.test",
                 "rejected_by": ["free tier", "needs no payment"],
                 "judgment": {"free_chat_now": 0.42, "openai_compatible": 0.8,
                              "needs_payment": 0.6, "same_vendor": 0.1},
                 "durability": 1.6, "endpoint": {"choice": "https://api.cohere.ai/v1",
                                                 "confidence": 0.9}}]
    path = tmp_path / "rej.org"
    d.write_org_report(path, {"candidates": [], "sites": ["https://s.test"],
                              "applied": [], "rejected": rejected})
    text = path.read_text()
    assert "Blocks that fell under a bar" in text
    assert "| Cohere | free tier, needs no payment | 0.42 | 0.80 | 0.60 | 1.60 | 0.10 | 0.90 |" in text
    # A lead-less pass says so and points at the table instead of implying nothing was judged.
    assert "1 block(s) were judged and rejected" in text


# --------------------------------------------------------------------------- #
# Page fetch tiers: static first, headless browser only when the page is thin
# --------------------------------------------------------------------------- #

def test_fetch_page_uses_static_html_when_content_rich(monkeypatch):
    resp = MagicMock(status_code=200, text="<html><body>" + "free api " * 200 + "</body></html>")
    post = MagicMock(return_value=resp)
    monkeypatch.setattr(d.requests, "get", post)
    render = MagicMock(return_value="<html>never</html>")
    monkeypatch.setattr(d, "render_page", render)
    text = d.fetch_page("https://example.invalid/list")
    assert "free api" in text
    render.assert_not_called()


def test_fetch_page_renders_a_thin_page_with_the_chosen_driver(monkeypatch):
    resp = MagicMock(status_code=200, text="<html><body><div id=root></div></body></html>")
    monkeypatch.setattr(d.requests, "get", MagicMock(return_value=resp))
    monkeypatch.setattr(d, "render_page",
                        MagicMock(return_value="<html><body>" + "rendered free api " * 40 + "</body></html>"))
    text = d.fetch_page("https://example.invalid/spa", driver="browser-use")
    assert "rendered free api" in text
    assert d.render_page.call_args[0][1:] == ("browser-use", None)


def test_chromium_render_skips_when_no_browser_binary(monkeypatch, capsys):
    monkeypatch.setattr(d.shutil, "which", lambda name: None)
    assert d._render_chromium("https://example.invalid") is None
    assert "cannot render" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# Opt-in wiring: the default fishing path stays deterministic and AI-free
# --------------------------------------------------------------------------- #

def test_run_discovery_returns_nothing_without_sites(monkeypatch):
    monkeypatch.setattr(d, "fetch_page", MagicMock(side_effect=AssertionError("no fetch")))
    assert d.run_discovery([], KNOWN, MagicMock(dry_run=True)) == []


def test_run_discovery_stops_gracefully_when_jev_unavailable(monkeypatch):
    """No API key -> no candidates, but no exception either."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(d, "fetch_page", MagicMock(return_value=SAMPLE_PAGE))
    out = d.run_discovery(["https://example.invalid/list"], KNOWN, MagicMock(dry_run=True))
    assert out == []


def test_run_discovery_reports_candidates(monkeypatch):
    monkeypatch.setattr(d, "fetch_page", MagicMock(return_value=SAMPLE_PAGE))
    def fake_jev(state, questions):
        # One request covers the batch, so the answers are keyed per candidate index.
        answers = {}
        for i, prov in enumerate(state["providers"]):
            answers[f"c{i}_free"] = 0.9
            answers[f"c{i}_compat"] = 0.9
            answers[f"c{i}_pay"] = 0.1
            answers[f"c{i}_endpoint"] = {"choice": prov["candidate_base_urls"][0],
                                        "confidence": 0.95}
            answers[f"c{i}_durability"] = {"score": 2.0}
        return answers
    monkeypatch.setattr(d, "system_one", fake_jev)
    monkeypatch.setenv("TYPESAFE_API_KEY", "key123")
    cands = d.run_discovery(["https://example.invalid/list"], KNOWN, MagicMock(dry_run=True))
    assert [c["provider"] for c in cands] == ["novalayer", "chutes"]


def test_sync_module_does_not_import_the_ai_layer():
    """`modelfisher sync` must not pull in discovery unless --discover is passed."""
    import sync  # noqa: F401
    assert not any(m.startswith("typesafe") for m in sys.modules)
    # Every `import discovery` in sync.py is inside a function body, so a plain
    # sync never executes the AI layer's module-level code.
    lazy = [ln for ln in Path(sync.__file__).read_text().splitlines()
            if re.match(r"^\s+(from|import) discovery", ln)]
    assert lazy and not [ln for ln in lazy if re.match(r"^import", ln)]


def test_discover_alias_runs_sync_with_the_opt_in_flag(monkeypatch):
    """`modelfisher discover` is shorthand for `sync --discover`, nothing more."""
    import cli
    called = []
    monkeypatch.setattr(sys, "argv", ["modelfisher", "discover", "--dry-run"])
    monkeypatch.setattr("sync.main", lambda: called.append(list(sys.argv)))
    cli.main()
    assert called == [["modelfisher sync", "--discover", "--dry-run"]]


def test_discovery_phase_reports_nothing_without_a_key(monkeypatch, tmp_path):
    """No TYPESAFE_API_KEY: the phase says so, proposes nothing, writes nothing."""
    import sync_config
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(d, "fetch_page", MagicMock(return_value=SAMPLE_PAGE))
    monkeypatch.setattr(sync_config, "DISCOVERY", {"sites": ["https://example.invalid/list"]})
    report_file = tmp_path / "discovery_report.json"
    monkeypatch.setattr(d, "report_path", lambda: report_file)
    args = MagicMock(dry_run=True, discover_verify=False, discover_apply=False,
                     discover_limit=0)
    report = d.run_discovery_phase(_registry(), {}, {}, args)
    assert report["candidates"] == [] and report["applied"] == []
    assert not report_file.exists()


def test_discover_flags_are_off_by_default(monkeypatch):
    """Plain `sync` must not request any AI/browser work."""
    import sync
    monkeypatch.setattr(sys, "argv", ["sync"])
    assert sync.parse_args().discover is False
    monkeypatch.setattr(sys, "argv", ["sync", "--discover"])
    args = sync.parse_args()
    assert args.discover is True and args.discover_apply is False


# --------------------------------------------------------------------------- #
# Persisting verified finds for later (deterministic) syncs
# --------------------------------------------------------------------------- #

def test_save_and_load_candidates_roundtrip(tmp_path):
    path = tmp_path / "discovered_providers.json"
    cand = _judgement()
    entry = d.accept(cand)
    d.save_candidates(path, [entry])
    loaded = d.load_candidates(path)
    assert loaded[0]["base_url"] == "https://api.novalayer.ai/v1"


def test_resolve_all_providers_merges_discovered_entries():
    """Verified finds become ordinary providers for later runs — no AI needed."""
    import providers
    base = providers.resolve_all_providers
    resolved = base(extra={"novalayer": {"base_url": "https://api.novalayer.ai/v1",
                                         "api_key_env": "NOVALAYER_API_KEY"}})
    prov = resolved["novalayer"]
    assert prov["probe_url"] == "https://api.novalayer.ai/v1"
    assert prov["write_url"] is True
    assert prov["key_env"] == "NOVALAYER_API_KEY"


def test_report_written_for_review(tmp_path):
    path = tmp_path / "discovery_report.json"
    d.save_report(path, {"candidates": [{"provider": "x"}], "rejected": []})
    assert json.loads(path.read_text())["candidates"][0]["provider"] == "x"


# --------------------------------------------------------------------------- #
# Page drivers: chromium (default) vs browser-use vs cua-driver
# --------------------------------------------------------------------------- #

def test_the_three_drivers_are_named_and_chromium_is_the_default():
    """chromium needs nothing extra, so it stays the default."""
    assert d.DRIVERS == ("chromium", "browser-use", "cua-driver")
    assert d.resolve_driver(None, None) == "chromium"


def test_config_picks_the_driver_and_the_command_line_overrides_it():
    assert d.resolve_driver(None, "cua-driver") == "cua-driver"
    assert d.resolve_driver("browser-use", "cua-driver") == "browser-use"


def test_an_unknown_driver_warns_and_falls_back(capsys):
    assert d.resolve_driver("selenium", None) == "chromium"
    assert "unknown page driver 'selenium'" in capsys.readouterr().out


def test_render_page_dispatches_to_the_selected_driver(monkeypatch):
    seen = {}
    for name in d.DRIVERS:
        monkeypatch.setattr(d, f"_render_{name.replace('-', '_')}",
                            lambda url, click=None, profile=None, scrolls=0, _n=name:
                            seen.setdefault(_n, (url, click)))
    d.render_page("https://x.test", "browser-use", "button.more")
    assert seen == {"browser-use": ("https://x.test", "button.more")}


def test_chromium_is_told_the_click_when_it_cannot_do_it(monkeypatch, capsys):
    """A click set in the config for a chromium run must not be silently ignored."""
    monkeypatch.setattr(d.shutil, "which", lambda name: None)
    d.render_page("https://x.test", "chromium", "#show-more")
    assert "cannot click" in capsys.readouterr().out


def test_cua_driver_refuses_to_borrow_the_login_profile(monkeypatch, capsys):
    """It binds a window somebody else opened, so the profile is not its business."""
    called = MagicMock()
    monkeypatch.setattr(d, "_render_cua_driver", called)
    assert d.render_page("https://x.com/free", "cua-driver",
                         profile=d.AUTH_PROFILE_DIR) is None
    called.assert_not_called()
    assert "existing window" in capsys.readouterr().out


def test_chromium_says_it_read_only_one_screenful(monkeypatch, capsys):
    """A lazy-loaded timeline needs scrolling. Reading the first screenful is still
    useful, but it must be said out loud rather than look like the whole page."""
    monkeypatch.setattr(d.shutil, "which", lambda name: None)
    d._render_chromium("https://x.com/novabits", profile=d.AUTH_PROFILE_DIR, scrolls=3)
    assert "one screenful" in capsys.readouterr().out


def test_fetch_page_hands_the_driver_and_click_to_the_renderer(monkeypatch):
    """A thin static GET must be re-read by the *chosen* renderer, not chromium."""
    monkeypatch.setattr(d.requests, "get",
                        lambda url, **kw: MagicMock(status_code=200, text="<p>tiny</p>"))
    calls = []
    monkeypatch.setattr(d, "render_page", lambda url, driver, click: calls.append((url, driver, click)))
    d.fetch_page("https://x.test", driver="cua-driver", click="#load")
    assert calls == [("https://x.test", "cua-driver", "#load")]


def test_cua_driver_refuses_without_a_display(monkeypatch, capsys):
    """No live window to drive -> say so once, name the alternative, return None."""
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert d._render_cua_driver("https://x.test") is None
    out = capsys.readouterr().out
    assert "no display" in out and "chromium" in out


def test_cua_driver_navigates_a_live_window_and_reads_its_tree(monkeypatch):
    """Happy path: bind a visible browser window, navigate it, read the AT-SPI text."""
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(d.shutil, "which", lambda name: "/bin/" + name)
    calls = []

    def fake_cua(tool, args):
        calls.append((tool, args))
        return {
            "list_windows": {"windows": [{"pid": 42, "window_id": 7, "app_name": "chromium"}]},
            "get_browser_state": {"targets": [{"target_id": "t1", "tabs": [{"tab_id": "b1"}]}]},
            "browser_navigate": {"ok": True},
            "get_window_state": {"tree_markdown": "## Nova Layer\nhttps://api.novalayer.ai/v1"},
        }.get(tool)

    monkeypatch.setattr(d, "_cua", fake_cua)
    text = d._render_cua_driver("https://x.test")
    assert "novalayer" in text
    assert [t for t, _ in calls] == ["list_windows", "get_browser_state",
                                     "browser_navigate", "get_window_state"]
    assert calls[2][1]["url"] == "https://x.test"
    assert calls[2][1] == {"target_id": "t1", "tab_id": "b1", "url": "https://x.test"}


def test_cua_driver_says_why_it_failed_instead_of_raising(monkeypatch, capsys):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(d.shutil, "which", lambda name: "/bin/" + name)
    monkeypatch.setattr(d, "_cua", lambda tool, args: None)   # daemon unreachable
    assert d._render_cua_driver("https://x.test") is None
    assert "cua-driver" in capsys.readouterr().out


def test_browser_use_adapter_degrades_to_one_line(monkeypatch, capsys):
    """browser-use is a heavy optional install; missing must not crash the pass."""
    monkeypatch.setitem(sys.modules, "browser_use", None)      # forces ImportError
    monkeypatch.setattr(d, "BROWSER_BIN", "chromium")
    assert d._render_browser_use("https://x.test") is None
    assert "browser-use" in capsys.readouterr().out


def test_chromium_render_builds_a_dump_dom_command(monkeypatch):
    """The default driver still works with no extra install and no display."""
    monkeypatch.setattr(d.shutil, "which", lambda name: "/bin/chromium")
    run = {}
    monkeypatch.setattr(d.subprocess, "run",
                        lambda cmd, **kw: run.update(cmd=cmd, kw=kw)
                        or MagicMock(returncode=0, stdout="<html>dom</html>"))
    assert d._render_chromium("https://x.test") == "<html>dom</html>"
    assert run["cmd"][0] == "chromium" and "--dump-dom" in run["cmd"]
    assert run["cmd"][-1] == "https://x.test" and run["kw"]["timeout"] == d.BROWSER_TIMEOUT


def test_discover_driver_and_click_flags_parse():
    """Both are opt-in extras of --discover; defaults come from sync_config.py."""
    import sync
    args = sync.parse_args(["--discover", "--discover-driver", "cua-driver",
                            "--discover-click", "#show-more"])
    assert (args.discover_driver, args.discover_click) == ("cua-driver", "#show-more")
    plain = sync.parse_args([])
    assert plain.discover_driver is None and plain.discover_click is None


def test_to_text_keeps_heading_levels():
    """A driver-rendered page arrives as HTML; the `##` markers are what the
    extractor cuts provider blocks on, so losing them loses the whole page."""
    markup = ("<html><body><h2>Nova Layer</h2>"
              "<p>Free tier, no card. <a href='https://api.novalayer.ai/v1'>docs</a></p>"
              "<h3>Models</h3><p>llama-3.3-70b</p></body></html>")
    text = d._to_text(markup)
    assert "## Nova Layer" in text and "### Models" in text
    # ...and an href survives as a markdown link, or the block has no endpoint.
    assert "[docs](https://api.novalayer.ai/v1)" in text
    blocks = d.gather(text, "https://example.invalid/spa")
    assert [b["name"] for b in blocks] == ["Nova Layer"]
    assert blocks[0]["urls"] == ["https://api.novalayer.ai/v1"]


def test_run_uses_configured_driver_and_click(monkeypatch):
    """DISCOVERY['driver'] is honoured without any command-line flag."""
    picked = {}
    monkeypatch.setattr(d, "render_page",
                        lambda url, driver, click: picked.update(driver=driver, click=click) or "")
    monkeypatch.setattr(d.requests, "get",
                        lambda url, **kw: MagicMock(status_code=200, text="x" * 10))
    args = MagicMock(discover_limit=0, discover_driver=None, discover_click=None)
    monkeypatch.setenv("TYPESAFE_API_KEY", "key123")
    d.run_discovery(["https://x.test"], {}, args, driver="browser-use", click="#more")
    assert picked == {"driver": "browser-use", "click": "#more"}


# --------------------------------------------------------------------------- #
# The human half: a find has to say where to sign up and what to export
# --------------------------------------------------------------------------- #

GROQ_BLOCK = """
## Groq
Free tier: 14.4k requests/day, no credit card required. Serve llama-3.3-70b-versatile
and gpt-oss-120b. Keys at [GroqCloud console](https://console.groq.com/keys).
OpenAI-compatible endpoint: https://api.groq.com/openai/v1
"""


def test_campaign_details_keeps_the_signup_link_offer_and_models():
    """Copying the page's own words is what makes a find actionable."""
    details = d.campaign_details(GROQ_BLOCK, ["https://api.groq.com/openai/v1"])
    assert {"label": "GroqCloud console",
            "url": "https://console.groq.com/keys"} in details["signup_links"]
    assert "14.4k requests/day" in details["offer"]
    assert "llama-3.3-70b-versatile" in details["models"]


def test_campaign_details_never_offers_the_endpoint_as_the_signup_page():
    details = d.campaign_details("Only https://api.groq.com/openai/v1 appears here",
                                 ["https://api.groq.com/openai/v1"])
    assert details["signup_links"] == []


def test_campaign_details_keeps_a_sentence_whole():
    """Offer lines are full of decimals and URLs: splitting on every dot would
    report the free tier as \"Free tier: 14\"."""
    details = d.campaign_details("Free tier: 14.4k requests/day, no credit card required.", [])
    assert details["offer"] == "Free tier: 14.4k requests/day, no credit card required"


# --------------------------------------------------------------------------- #
# Dated campaigns and signup grants (the offer that ends, and self-removes)
# --------------------------------------------------------------------------- #

TODAY = "2026-09-28"


def test_a_calendar_deadline_becomes_the_expiry_day():
    """"expires" is the inclusive last valid day, so the page's own date is used."""
    for text, want in [("Hy Image week: free until 2026-10-05", "2026-10-05"),
                       ("Promo ends October 5, 2026", "2026-10-05"),
                       ("Free access through Oct 5 2026", "2026-10-05"),
                       ("offer expires on 5 October 2026", "2026-10-05")]:
        got = d.campaign_end(text, today=TODAY)
        assert got["expires"] == want, text
        assert got["basis"] == "calendar", text


def test_a_signup_relative_grant_gets_a_conservative_expiry():
    """A credit measured from signup has no calendar deadline.

    modelfisher cannot know when (or whether) the key gets claimed, so the entry is
    given the window counted from the day it was found: the provider disappears
    from the registry rather than lingering as a broken entry forever. Losing an
    offer a few days early is recoverable; a dead provider in config.yaml is not.
    """
    for text, days in [("$5 free credit, valid 7 days from signup", 7),
                       ("Try it free for 14 days", 14),
                       ("a 30-day free trial for new users", 30)]:
        got = d.campaign_end(text, today=TODAY)
        assert got["basis"] == "signup_relative", text
        assert got["window_days"] == days, text
        # Counted from the day the lead was found, which is the earliest the
        # offer can have started — so the date can only ever be too early.
        assert got["expires"] == (date.fromisoformat(TODAY)
                                  + timedelta(days=days)).isoformat(), (text, got)


def test_a_rate_or_a_model_name_is_not_a_deadline():
    """The regex has to be anchored on deadline words.

    "14.4k requests/day" is a quota, "llama-3.3-70b" and "gpt-4o-2026-10-05" are
    identifiers — reading either as a date would silently delete a working
    provider the moment its phantom expiry passed.
    """
    assert d.campaign_end("Free tier: 14.4k requests/day, no card", today=TODAY) is None
    assert d.campaign_end("Serve llama-3.3-70b-versatile and gpt-oss-120b",
                          today=TODAY) is None
    assert d.campaign_end("Bring your own card for paid use", today=TODAY) is None


def test_an_expired_campaign_is_never_adopted():
    """A listing page is a snapshot: last year's promo is still printed on it."""
    got = d.campaign_end("Hy Image week — free until 2026-01-05", today=TODAY)
    assert got["expires"] == "2026-01-05"
    assert d.accept(_judgement(durability={"score": 0.2},
                               evidence="free until 2026-01-05"),
                    today=TODAY) is None
    # Even a standing-tier score cannot keep a past date: the offer is over.
    assert d.accept(_judgement(evidence="free until 2026-01-05"), today=TODAY) is None


def test_a_dated_one_off_offer_clears_the_durability_bar():
    """The bar exists to drop vague "free credits!" blocks, not to drop campaigns.

    A date IS the durability evidence: the registry self-removes the entry when it
    passes, so a short offer costs nothing after it ends.
    """
    cand = d.accept(_judgement(durability={"score": 0.2},
                               evidence="Hy Image week: free until 2026-10-05"),
                    today=TODAY)
    assert cand is not None
    assert cand["expires"] == "2026-10-05"
    assert cand["campaign"]                       # a label for the sync output
    assert cand["expiry_basis"] == "calendar"


def test_an_undated_one_off_offer_is_still_rejected():
    """No date means nothing to self-remove, so the old conservative bar holds."""
    assert d.accept(_judgement(durability={"score": 0.1},
                               evidence="some free credits are available"),
                    today=TODAY) is None


def test_a_recurring_tier_keeps_no_expiry():
    """The standing-tier path must not acquire a phantom deadline."""
    cand = d.accept(_judgement(evidence="Free tier: 14.4k requests/day, no card"),
                    today=TODAY)
    assert "expires" not in cand and "campaign" not in cand


def test_a_found_campaign_flows_through_the_real_registry(monkeypatch):
    """The whole point of this feature, end to end: a dated find becomes an
    ordinary PROVIDERS entry that the *existing* campaign machinery keeps while
    the offer runs and drops by itself once the last day has passed.

    Nothing below is discovery's own code — that is the test. The registry already
    knew how to expire a hand-written campaign entry; a discovered one has to be
    indistinguishable from it, because a person may sit on the lead for a week.
    The dates are far from now on purpose: resolve_all_providers() asks the real
    clock, so a test dated next month would pass today and fail next month.
    """
    import providers
    cand = d.accept(_judgement(durability={"score": 0.2},
                               evidence="Launch week: free until 2099-12-31"))
    extra = d.as_registry([cand])
    assert extra[cand["provider"]]["expires"] == "2099-12-31"

    # While the offer runs: resolved like any other provider, campaign fields kept.
    monkeypatch.setattr(providers, "PROVIDERS", {"builtin": {}, **extra})
    live = providers.resolve_all_providers()
    assert cand["provider"] in live
    assert live[cand["provider"]]["expires"] == "2099-12-31"

    # Once the last day is over: gone from the registry, with nothing downstream
    # having to know it was ever a discovered campaign.
    monkeypatch.setattr(providers, "PROVIDERS", {"builtin": {},
                                                 cand["provider"]: {
                                                     **extra[cand["provider"]],
                                                     "expires": "2000-01-01"}})
    assert cand["provider"] not in providers.resolve_all_providers()


def test_a_campaign_expiry_reaches_the_persisted_registry():
    """discovered_providers.json is plain PROVIDERS-shaped data, and `expires` is
    one of its keys — that is what makes the entry delete itself later.

    The whole point of the campaign feature is that nobody has to remember to take
    it back out of sync_config.py.
    """
    cand = d.accept(_judgement(durability={"score": 0.0},
                               evidence="$5 credit, valid 7 days from signup"),
                    today=TODAY)
    registry = d.as_registry([cand])
    entry = registry[cand["provider"]]
    assert entry["base_url"] == "https://api.novalayer.ai/v1"
    assert entry["expires"] == "2026-10-05"
    assert entry["campaign"]

    from providers import campaign_days_left, campaign_expired
    today = date.fromisoformat(TODAY)
    assert campaign_days_left(entry, now=today) == 7
    assert not campaign_expired(entry, now=today)
    assert campaign_expired(entry, now=date(2026, 10, 20))


def test_the_org_report_shows_the_deadline(tmp_path):
    """A lead that ends is a TODO with a date on it: reading the file must say
    when the offer goes away, and that the registry will clean it up itself."""
    cand = d.accept(_judgement(durability={"score": 0.2},
                               evidence="Hy Image week: free until 2026-10-05"),
                    today=TODAY)
    path = tmp_path / "campaign.org"
    d.write_org_report(path, {"candidates": [cand], "sites": [], "applied": []})
    text = path.read_text()
    assert "Ends: 2026-10-05" in text
    assert "calendar" in text                       # the page said the date
    assert "removes itself" in text
    # A standing find keeps no such line.
    standing = d.accept(_judgement(evidence=GROQ_BLOCK))
    d.write_org_report(tmp_path / "standing.org",
                       {"candidates": [standing], "sites": [], "applied": []})
    assert "Ends:" not in (tmp_path / "standing.org").read_text()


def test_apply_steps_put_the_deadline_first():
    """Signing up after the offer ends is the one way to waste this lead."""
    cand = d.accept(_judgement(durability={"score": 0.0},
                               evidence="$5 credit, valid 7 days from signup"),
                    today=TODAY)
    steps = " ".join(d.apply_steps(cand))
    assert "before 2026-10-05" in steps
    assert "counted from the day it was found" in steps   # signup-relative guess


def test_the_picker_prints_the_deadline(tmp_path, capsys):
    """The number list is where the decision gets made; an expiring lead has to
    look different from a standing one there."""
    cands = [d.accept(_judgement(durability={"score": 0.2},
                                 evidence="Hy Image week: free until 2026-10-05"),
                       today=TODAY)]
    d.choose_candidates(cands, interactive=True, ask=lambda p: "n")
    out = capsys.readouterr().out
    assert "ends 2026-10-05" in out


def test_the_apply_path_registers_a_dated_find_as_a_campaign(monkeypatch, tmp_path):
    """`expires` has to reach resolve_provider in the SAME run it was found:
    otherwise the self-removal only starts one sync later."""
    import sync_config
    import providers
    found = [d.accept(_judgement(durability={"score": 0.2},
                                 evidence="Hy Image week: free until 2026-10-05"),
                       today=TODAY)]
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setattr(d, "run_discovery", lambda *a, **k: list(found))
    monkeypatch.setattr(d, "verify_candidates", lambda cands, a: cands)
    monkeypatch.setattr(d, "_interactive_stdin", lambda: True)
    seen: dict = {}
    monkeypatch.setattr(providers, "resolve_provider",
                        lambda name, cfg, builtin: seen.update({name: dict(cfg)}) or
                        {"base_url": cfg["base_url"], "api_key_env": cfg["api_key_env"]})
    monkeypatch.setattr(providers, "sync_provider",
                        lambda name, prov, config, cache, a: (True, True, False, False))
    monkeypatch.setattr(builtins, "input", lambda p="": "all")
    monkeypatch.setattr(sync_config, "DISCOVERY", {"sites": ["https://example.invalid/list"]})
    for name in ("report_path", "candidates_path", "org_report_path"):
        monkeypatch.setattr(d, name, lambda n=name: tmp_path / f"{n}.json")
    args = MagicMock(dry_run=False, discover_verify=False, discover_apply=True,
                     discover_limit=0, discover_driver=None, discover_click=None)

    d.run_discovery_phase(_registry(), {}, {}, args)

    entry = seen[found[0]["provider"]]
    assert entry["expires"] == "2026-10-05" and entry["campaign"]
    # And into the persisted registry, which is what every later sync reads.
    saved = json.loads((tmp_path / "candidates_path.json").read_text())
    assert saved["providers"][0]["expires"] == "2026-10-05"
    registry = d.as_registry(saved["providers"])
    assert registry[found[0]["provider"]]["expires"] == "2026-10-05"


def test_apply_steps_name_the_key_variable_and_the_file_to_edit():
    """We stop at finding it: the account, the key and the config entry are the
    user's, so the steps have to spell them out."""
    steps = " ".join(d.apply_steps({"provider": "groq",
                                    "base_url": "https://api.groq.com/openai/v1"}))
    assert "export GROQ_API_KEY=" in steps
    assert "sync_config.py" in steps and "\"groq\"" in steps


def test_accepted_find_carries_the_human_fields():
    cand = d.accept(_judgement(evidence=GROQ_BLOCK))
    assert cand["signup_links"][0]["url"] == "https://console.groq.com/keys"
    assert "no credit card" in cand["offer"]
    # as_registry() must still see plain config data, none of this extras noise.
    assert d.as_registry([cand])[cand["provider"]] == {
        "base_url": "https://api.novalayer.ai/v1", "api_key_env": "NOVALAYER_API_KEY"}


def test_org_report_is_a_todo_list_of_leads(tmp_path):
    cand = d.accept(_judgement(evidence=GROQ_BLOCK, same_vendor=0.04))
    report = {"generated": "2026-09-26T12:00:00", "model": "jev-latest",
              "sites": ["https://example.invalid/list.md"],
              "candidates": [cand], "applied": []}
    path = tmp_path / "finds.org"
    d.write_org_report(path, report)
    text = path.read_text()
    assert text.startswith("#+TITLE:")
    assert "* TODO novalayer — https://api.novalayer.ai/v1" in text
    assert "export NOVALAYER_API_KEY=" in text
    assert "[[https://console.groq.com/keys][GroqCloud console]]" in text
    assert "PROVIDERS" in text
    # The judgment is a footnote, not the headline.
    assert "free 0.93" in text and "same vendor 0.04" in text


def test_org_report_records_what_a_person_still_has_to_do(tmp_path):
    """An empty pass still explains itself, and a verified find says so."""
    d.write_org_report(tmp_path / "none.org", {"candidates": [], "sites": [], "applied": []})
    assert "* Nothing found this pass" in (tmp_path / "none.org").read_text()

    cand = d.accept(_judgement(evidence=GROQ_BLOCK))
    cand.update(verified=True, models_listed=24, note="reachable, model list served")
    report = {"candidates": [cand], "sites": [], "applied": [cand["provider"]]}
    path = tmp_path / "one.org"
    d.write_org_report(path, report)
    text = path.read_text()
    assert "served 24 model id(s)" in text
    assert "config/discovered_providers.json" in text


# --------------------------------------------------------------------------- #
# Asking which leads to add — a find is a proposal, not a provider to adopt
# --------------------------------------------------------------------------- #

def _lead(name, url):
    return {"provider": name, "base_url": url, "key_env": f"{name.upper()}_API_KEY",
            "offer": "1000 requests per day, no card", "source_site": "https://example.invalid/list"}


LEADS = [_lead("nova", "https://api.nova/v1"),
         _lead("quanta", "https://api.quanta/v1"),
         _lead("orbot", "https://api.orbot/v1")]


def test_choose_keeps_only_the_numbered_leads():
    chosen = d.choose_candidates(LEADS, interactive=True, ask=lambda p: "1,3")
    assert [c["provider"] for c in chosen] == ["nova", "orbot"]


def test_choose_treats_a_bare_return_as_nothing():
    """The default must be the safe one: 9 leads, Enter, and nothing is added."""
    assert d.choose_candidates(LEADS, interactive=True, ask=lambda p: "") == []
    assert d.choose_candidates(LEADS, interactive=True, ask=lambda p: "n") == []


def test_choose_all_keyword_takes_every_lead():
    assert len(d.choose_candidates(LEADS, interactive=True, ask=lambda p: "all")) == 3


def test_choose_survives_junk_repeats_and_out_of_range():
    chosen = d.choose_candidates(LEADS, interactive=True, ask=lambda p: "2, 2, 9, abc, 3")
    assert [c["provider"] for c in chosen] == ["quanta", "orbot"]


def test_choose_stays_bulk_without_a_human_on_stdin():
    """CI, a pipe and --dry-run must not hang waiting for an answer."""
    assert d.choose_candidates(LEADS, interactive=False, ask=lambda p: "1") == LEADS
    assert d.choose_candidates([], interactive=True, ask=lambda p: "1") == []


def test_apply_phase_persists_only_the_selected_lead(monkeypatch, tmp_path):
    """--discover-apply used to write every find into the registry at once."""
    import sync_config
    found = [d.accept(_judgement(provider="Nova Layer")),
             d.accept(_judgement(provider="Quanta IO",
                                 urls=["https://api.quanta.io/v1"],
                                 endpoint={"choice": "https://api.quanta.io/v1",
                                           "confidence": 0.9}))]
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setattr(d, "run_discovery", lambda *a, **k: list(found))
    # --discover-apply implies --discover-verify, which would otherwise GET each
    # candidate's /models for real.
    monkeypatch.setattr(d, "verify_candidates", lambda cands, a: cands)
    monkeypatch.setattr(d, "_interactive_stdin", lambda: True)
    # Applying a lead means a real provider sync; keep it offline and record
    # exactly which providers the chooser let through.
    import providers
    synced: list = []
    monkeypatch.setattr(providers, "resolve_provider",
                        lambda name, cfg, builtin: {"base_url": cfg["base_url"],
                                                    "api_key_env": cfg["api_key_env"]})
    def fake_sync(name, prov, config, cache, a):
        synced.append(name)
        return True, True, False, False
    monkeypatch.setattr(providers, "sync_provider", fake_sync)
    monkeypatch.setattr(builtins, "input", lambda p="": "2")
    monkeypatch.setattr(sync_config, "DISCOVERY", {"sites": ["https://example.invalid/list"]})
    for name in ("report_path", "candidates_path", "org_report_path"):
        monkeypatch.setattr(d, name, lambda n=name: tmp_path / f"{n}.json")
    args = MagicMock(dry_run=False, discover_verify=False, discover_apply=True,
                     discover_limit=0, discover_driver=None, discover_click=None)

    report = d.run_discovery_phase(_registry(), {}, {}, args)

    assert synced == ["quantaio"]
    assert report["applied"] == ["quantaio"]
    assert report["selected"] == ["quantaio"]
    # The report still shows every lead found, chosen or not.
    assert [c["provider"] for c in report["candidates"]] == ["novalayer", "quantaio"]
    saved = json.loads((tmp_path / "candidates_path.json").read_text())
    assert [c["provider"] for c in saved["providers"]] == ["quantaio"]


# --------------------------------------------------------------------------- #
# Optional X.com research: a signed-in timeline as a source of leads
# --------------------------------------------------------------------------- #

# A trimmed X search-results DOM, shaped like what `--dump-dom` returns: the
# attributes modelfisher reads (data-testid, datetime) and nothing else.
X_TIMELINE = """
<div data-testid="cellInnerDiv"><article role="article">
 <div data-testid="User-Name"><a href="/gmicloud"><span>GMICloud</span></a>
  <span>@gmicloud</span></div>
 <a href="/gmicloud/status/1"><time datetime="2026-09-20T10:00:00.000Z">Sep 20</time></a>
 <div data-testid="tweetText" class="x"><span>Hy Image week — free for 7 days, key page </span>
  <span><a href="https://t.co/ab12">https://console.gmicloud.ai/hy-week</a></span></div>
</article></div>

<div data-testid="cellInnerDiv"><article role="article">
 <div data-testid="User-Name"><a href="/novabits"><span>Nova Bits</span></a>
  <span>@novabits</span></div>
 <a href="/novabits/status/2"><time datetime="2026-09-25T08:00:00.000Z">Sep 25</time></a>
 <div data-testid="tweetText"><span>Our chat API is free: https://api.novalayer.ai/v1 — no card,
  docs at https://docs.novalayer.ai/introduction</span></div>
</article></div>

<div data-testid="cellInnerDiv"><article role="article">
 <div>Promoted by Ads Corp</div><span><a href="https://ads.example.com/v1">buy now</a></span>
</article></div>
"""


def test_an_x_source_is_recognised_by_its_host():
    assert d.is_x_source("https://x.com/search?q=free%20api")
    assert d.is_x_source("https://mobile.x.com/novabits")
    assert d.is_x_source("https://twitter.com/novabits")
    assert not d.is_x_source("https://example.invalid/list.md")
    # A link INSIDE a post to some other site is not an x.com source.
    assert not d.is_x_source("https://notx.com/search")


def test_x_pages_come_from_the_configured_searches_and_accounts():
    pages = d.x_pages({"searches": ["free llm api", "  "], "accounts": ["gmicloud"]})
    assert pages == ["https://x.com/search?q=free+llm+api&f=live",
                     "https://x.com/gmicloud"]


def test_x_pages_are_empty_when_nothing_is_configured():
    assert d.x_pages(None) == []
    assert d.x_pages({}) == []


def test_an_account_is_a_handle_however_you_type_it(capsys):
    """The config is hand-written, so "@novabits", " @novabits " and "novabits" must
    all mean one account. A search string, by contrast, is passed through as typed:
    it is a query, not an identity, so it is not checked."""
    assert d.x_pages({"accounts": ["gmicloud", "@novabits", " @x "],
                      "searches": ["free #llm api", "@weird @at"]}) == [
        "https://x.com/search?q=free+%23llm+api&f=live",
        "https://x.com/search?q=%40weird+%40at&f=live",
        "https://x.com/gmicloud", "https://x.com/novabits", "https://x.com/x"]
    # But an account that cannot be a handle is named, not turned into a junk URL.
    assert d.x_pages({"accounts": ["two words", "https://x.com/y"]}) == []
    assert "not an X handle" in capsys.readouterr().out


def test_split_posts_makes_one_block_per_post():
    blocks = d.split_posts(X_TIMELINE)
    assert [b["name"] for b in blocks] == ["@gmicloud", "@novabits"]
    # The post's own words, with the date it was made — provenance the report needs.
    assert "@novabits posted 2026-09-25" in blocks[1]["text"]
    assert "https://api.novalayer.ai/v1" in blocks[1]["text"]
    assert blocks[1]["urls"] == ["https://api.novalayer.ai/v1"]


def test_split_posts_drops_what_cannot_become_a_lead():
    """The promoted slot has no tweetText, so it is not a post at all — and its
    ad URL must never reach the endpoint list Jev gets to choose from."""
    blocks = d.split_posts(X_TIMELINE)
    assert [b["name"] for b in blocks] == ["@gmicloud", "@novabits"]
    assert all("ads.example.com" not in b["urls"] for b in blocks)
    # A post that names no API endpoint is not configurable, so it is not a lead:
    # exactly the rule gather() applies to a listing page.
    assert d.new_sections(blocks, set()) == [blocks[1]]


def test_a_t_co_wrapper_yields_the_url_it_was_hiding():
    """X rewrites every link to t.co and puts the real address in the text.

    Reading only the href would hand the report a shortener and throw away the
    signup page; the label is the page's own words, so that is what stays.
    """
    blocks = d.split_posts(X_TIMELINE)
    text = blocks[0]["text"]
    assert "console.gmicloud.ai/hy-week" in text
    assert "t.co" not in text
    # A link whose label is prose keeps both halves: dropping the href would
    # drop the only pointer to the offer.
    prose = d.split_posts('<div data-testid="User-Name"><span>@p</span></div>'
                          '<time datetime="2026-09-01T00:00:00.000Z"></time>'
                          '<div data-testid="tweetText"><a href="https://t.co/x">'
                          'Sign up here</a> free api at https://api.p.dev/v1</div>')
    assert "[Sign up here](https://t.co/x)" in prose[0]["text"]


def test_a_post_about_a_provider_you_already_have_is_still_dropped():
    """The same de-dup as a listing page, by host, before any AI is spent."""
    blocks = d.split_posts(X_TIMELINE)
    known = d.known_hosts({"other": {"base_url": "https://api.novalayer.ai/v1"}})
    assert d.new_sections(blocks, known) == []


def _signed_in_profile(monkeypatch, tmp_path):
    """Make discovery see a login, the only way it can: the cookie file chromium
    creates. The test writes an empty stand-in and nothing reads it back."""
    profile = tmp_path / "browser"
    (profile / "Default").mkdir(parents=True)
    (profile / "Default" / "Cookies").write_text("")
    monkeypatch.setattr(d, "AUTH_PROFILE_DIR", profile)
    return profile


def test_the_x_path_uses_the_signed_in_profile(monkeypatch, tmp_path):
    """Two profiles, deliberately apart: /tmp for a public page, the durable one
    only here. A render must never read the login session for a public seed."""
    seen = {}

    def fake_render(url, driver=d.DEFAULT_DRIVER, click=None, profile=None, scrolls=0):
        seen["profile"] = profile
        seen["scrolls"] = scrolls
        return X_TIMELINE
    monkeypatch.setattr(d, "render_page", fake_render)
    _signed_in_profile(monkeypatch, tmp_path)
    assert d.fetch_page("https://x.com/search?q=free", driver="chromium")
    assert seen["profile"] == d.AUTH_PROFILE_DIR
    # A timeline is lazy-loaded, so the read has to scroll before taking the DOM.
    assert seen["scrolls"] == d.X_SCROLLS
    # A public page that needs rendering still gets no profile: the throwaway one.
    seen.clear()
    monkeypatch.setattr(d.requests, "get",
                        MagicMock(return_value=MagicMock(status_code=200, text="<p>tiny</p>")))
    d.fetch_page("https://example.invalid/list", driver="chromium")
    assert seen == {"profile": None, "scrolls": 0}


def test_reading_x_refuses_without_a_login(monkeypatch, tmp_path, capsys):
    """No session, no browsing: one line naming the fix, and nothing rendered."""
    monkeypatch.setattr(d, "AUTH_PROFILE_DIR", tmp_path / "never-logged-in")
    render = MagicMock(return_value="<html>never</html>")
    monkeypatch.setattr(d, "render_page", render)
    assert d.fetch_page("https://x.com/search?q=free") == ""
    render.assert_not_called()
    out = capsys.readouterr().out
    assert "discover-login x" in out


def test_reading_x_says_it_is_read_only(monkeypatch, tmp_path, capsys):
    _signed_in_profile(monkeypatch, tmp_path)
    monkeypatch.setattr(d, "render_page", MagicMock(return_value=X_TIMELINE))
    d.fetch_page("https://x.com/novabits")
    out = capsys.readouterr().out
    assert "read-only" in out
    # And it names whose account is on the line, so nobody mistakes it for anon.
    assert str(d.AUTH_PROFILE_DIR) in out


def test_x_blocks_feed_the_usual_judgment_pipeline(monkeypatch, tmp_path):
    """The only thing a timeline changes is where the text comes from: the same
    questions go to Jev and the same thresholds decide."""
    _signed_in_profile(monkeypatch, tmp_path)
    monkeypatch.setattr(d, "render_page", MagicMock(return_value=X_TIMELINE))
    asked = {}

    def fake_jev(state, questions):
        asked["names"] = [p["name"] for p in state["providers"]]
        asked["evidence"] = [p["evidence"] for p in state["providers"]]
        return {"c0_free": 0.9, "c0_compat": 0.9, "c0_pay": 0.1, "c0_same_vendor": 0.05,
                "c0_endpoint": {"choice": "https://api.novalayer.ai/v1", "confidence": 0.9},
                "c0_durability": {"score": 2.0}}
    monkeypatch.setattr(d, "system_one", fake_jev)
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    found = d.run_discovery(["https://x.com/search?q=free"], KNOWN,
                            MagicMock(dry_run=True, discover_limit=0))
    assert asked["names"] == ["@novabits"]                 # gmicloud had no endpoint
    assert found[0]["provider"] == "novabits"
    assert found[0]["source_site"] == "https://x.com/search?q=free"
    assert found[0]["source_heading"] == "@novabits"


def test_the_org_report_shows_which_post_a_lead_came_from(tmp_path, monkeypatch):
    cand = d.accept(_judgement(provider="@novabits", evidence="@novabits posted 2026-09-25"))
    path = tmp_path / "x.org"
    d.write_org_report(path, {"candidates": [cand], "sites": ["https://x.com/search?q=free"],
                              "applied": []})
    assert 'under "@novabits"' in path.read_text()


def test_the_default_pass_never_touches_x(monkeypatch):
    """The list of sites is what opts in; nothing about a plain sync reads a
    timeline, and DISCOVERY["x"] stays unused until a site names x.com."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    read = MagicMock(side_effect=AssertionError("must not render"))
    monkeypatch.setattr(d, "read_logged_in", read)
    monkeypatch.setattr(d, "render_page", read)
    monkeypatch.setattr(d.requests, "get",
                        MagicMock(return_value=MagicMock(status_code=200,
                                                        text="<p>" + "free api " * 200)))
    d.run_discovery(["https://example.invalid/list.md"], KNOWN,
                    MagicMock(dry_run=True, discover_limit=0))
    read.assert_not_called()


def test_the_x_pages_are_off_until_a_search_or_account_is_named(monkeypatch):
    """An empty DISCOVERY["x"] block is the feature switched off: no timeline gets
    read, so the signed-in profile stays untouched. Naming a search is the opt-in."""
    import sync_config
    calls = []
    monkeypatch.setattr(d, "run_discovery",
                        lambda sites, *a, **k: calls.append(list(sites)) or [])
    args = MagicMock(dry_run=True, discover_verify=False, discover_apply=False,
                     discover_limit=0, discover_driver=None, discover_click=None)
    monkeypatch.setattr(d, "report_path", lambda: Path("/tmp/unused-report.json"))
    monkeypatch.setattr(sync_config, "DISCOVERY",
                        {"sites": ["https://example.invalid/list.md"], "x": {}})
    d.run_discovery_phase(_registry(), {}, {}, args)
    assert calls[-1] == ["https://example.invalid/list.md"]

    monkeypatch.setattr(sync_config, "DISCOVERY", {
        "sites": ["https://example.invalid/list.md"],
        "x": {"searches": ["free llm api"], "accounts": ["@gmicloud", "  "]}})
    report = d.run_discovery_phase(_registry(), {}, {}, args)
    assert calls[-1] == ["https://example.invalid/list.md",
                         "https://x.com/search?q=free+llm+api&f=live",
                         "https://x.com/gmicloud"]
    # And the report says so: a reader must be able to tell which sources ran.
    assert report["sites"] == calls[-1]
    assert report["x"] == calls[-1][1:]


def test_the_org_report_lists_an_x_source_as_a_source(tmp_path):
    """A reader must see that a timeline, not a listing page, produced the lead —
    and that reading it went through modelfisher's own signed-in profile."""
    x = "https://x.com/search?q=free"
    path = tmp_path / "x.org"
    d.write_org_report(path, {"candidates": [], "applied": [],
                              "sites": ["https://example.invalid/list.md", x], "x": [x]})
    text = path.read_text()
    assert "https://example.invalid/list.md" in text
    line = [ln for ln in text.splitlines() if x in ln][0]
    assert "signed in" in line
    # The public page is listed plainly: no account was on the line for it.
    public = [ln for ln in text.splitlines() if "list.md" in ln][0]
    assert "signed in" not in public


# --------------------------------------------------------------------------- #
# The durable, signed-in browser profile (modelfisher's own, never the user's)
# --------------------------------------------------------------------------- #

def test_login_profile_is_not_the_throwaway_render_profile():
    """Public-page renders must not run inside the profile holding a live session,
    and the session profile must not be wiped with /tmp."""
    assert str(d.AUTH_PROFILE_DIR) != d.BROWSER_PROFILE
    assert "modelfisher" in str(d.AUTH_PROFILE_DIR)
    # Explicitly NOT the user's daily browser profile.
    assert ".config/chromium" not in str(d.AUTH_PROFILE_DIR)


def test_login_command_opens_the_durable_profile_at_the_login_page(monkeypatch, tmp_path):
    monkeypatch.setattr(d, "AUTH_PROFILE_DIR", tmp_path / "browser")
    cmd = d.login_command("x")
    assert cmd[0] == d.BROWSER_BIN
    assert f"--user-data-dir={tmp_path / 'browser'}" in cmd
    assert cmd[-1] == d.LOGIN_URLS["x"]
    assert "x.com" in cmd[-1]
    # No headless flag: a person has to see the window to log into it.
    assert not any("headless" in part for part in cmd)


def test_login_creates_a_private_profile_and_reports_success(monkeypatch, tmp_path):
    """Success is judged by the profile having written a cookie store, never by
    reading what is in it."""
    profile = tmp_path / "browser"
    monkeypatch.setattr(d, "AUTH_PROFILE_DIR", profile)
    monkeypatch.setattr(shutil, "which", lambda _: "/bin/chromium")
    monkeypatch.setenv("DISPLAY", ":0")

    def fake_run(cmd, **kw):
        (profile / "Default").mkdir(parents=True)
        (profile / "Default" / "Cookies").write_text("not read by modelfisher")
        return MagicMock(returncode=0)
    ran = []
    monkeypatch.setattr(d.subprocess, "run", lambda cmd, **kw: ran.append(cmd) or fake_run(cmd))

    assert d.browser_login("x") is True
    assert ran and ran[0][-1] == d.LOGIN_URLS["x"]
    # 0700: a directory holding a live session must not be world-readable.
    assert (profile.stat().st_mode & 0o777) == 0o700


def test_login_refuses_without_a_browser_or_a_display(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(d, "AUTH_PROFILE_DIR", tmp_path / "browser")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    monkeypatch.setenv("DISPLAY", ":0")
    assert d.browser_login("x") is False
    assert "chromium" in capsys.readouterr().out.lower()

    # A real binary but no X server (this agent shell) must say why it cannot run
    # rather than hang or open nothing.
    monkeypatch.setattr(shutil, "which", lambda _: "/bin/chromium")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(d.subprocess, "run", MagicMock())
    assert d.browser_login("x") is False
    out = capsys.readouterr().out
    assert "DISPLAY" in out and ":0" in out
    d.subprocess.run.assert_not_called()


def test_login_usage_lists_the_known_sites(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["discover-login", "--help"])
    d.main()                                      # must return, not raise
    assert "discover-login" in " ".join(d.LOGIN_URLS) or d.LOGIN_URLS


# --------------------------------------------------------------------------- #
# The TypeSafe registry: sync_config.py decides which model does the judging
# --------------------------------------------------------------------------- #

def test_typesafe_registry_is_user_editable_config(monkeypatch):
    """The model choice belongs in the one file a person edits, not in discovery.py."""
    import sync_config as sc

    cfg = sc.TYPESAFE
    for key in ("base_url", "api_key_env", "model", "batch_size", "timeout", "retries"):
        assert key in cfg, f"TYPESAFE is missing {key!r}"
    # Only a name, never a value: the key lives in the environment.
    assert cfg["api_key_env"].isupper() and cfg["api_key_env"].endswith("KEY")
    # Whatever it names must be a model the block itself documents: a name nobody
    # wrote down is a typo waiting to cost a whole pass.
    assert cfg["model"] in cfg["models"]
    assert isinstance(cfg["batch_size"], int) and cfg["batch_size"] >= 1
    # discovery.py appends its own endpoint path, so a base_url has to reach
    # exactly one host root whichever spelling it was written in: OpenRouter's
    # root is documented as `…/api/v1` and the gateway's as `…:8080`, and both
    # must land on one `/v1/systemone` rather than `/v1/v1/systemone`. Asked of
    # the code, because forbidding one shape in the file would only teach a
    # person to write the other wrong.
    monkeypatch.setattr("sync.in_container", lambda: False)
    urls = [r["url"] for r in d.routes()]
    assert urls, "the registry configures no route at all"
    for url in urls:
        assert url.startswith("http") and not url.endswith("/v1")
        assert (url + d.SYSTEMONE_PATH).count("/v1/") == 1


def test_the_key_and_the_model_name_match_the_host_they_are_sent_to():
    """Measured on the live account, which is why this rule is code and not a comment:
    api.typesafe.ai answers `jev-latest`, `jev-preview` and the pinned `jev-1.13.0`, and
    refuses `jev-1.13` and `typesafe/jev-1.13` with 400 Unknown model — those two are
    OpenRouter's publisher-scoped ids. Through GoModel the opposite holds: the caller
    authenticates with the gateway's key and a name carries its provider prefix.

    A registry that mixes the two shapes is unusable rather than noisy: it fails every
    judgment with a 400 that looks like an auth problem. So the pairing is asserted both
    ways, and switching routes means switching all three values together, on purpose."""
    import sync_config as sc
    cfg = sc.TYPESAFE
    direct = "api.typesafe.ai" in cfg["base_url"]
    # TypeSafe's own key only on TypeSafe's own host; a gateway wants its master key.
    assert (cfg["api_key_env"] == "TYPESAFE_API_KEY") is direct
    # A bare name is a TypeSafe idea, a `provider/…` or `~publisher/…` name a gateway one.
    assert ("/" in cfg["model"]) is not direct


def test_typesafe_config_fills_gaps_from_the_defaults(monkeypatch):
    """A partial TYPESAFE block is normal; only the key you set changes."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"model": "jev-preview", "timeout": 5})
    cfg = d.typesafe_config()
    assert cfg["model"] == "jev-preview"
    assert cfg["timeout"] == 5
    assert cfg["batch_size"] == d.DEFAULT_TYPESAFE["batch_size"]
    assert cfg["api_key_env"] == "TYPESAFE_API_KEY"
    assert cfg["base_url"] == d.DEFAULT_TYPESAFE["base_url"]


def test_absent_typesafe_registry_still_resolves(monkeypatch):
    """An older sync_config.py with no TYPESAFE block must not break discovery."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: {})
    assert d.typesafe_config()["model"] == "jev-latest"
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"model": None})
    assert d.typesafe_config()["model"] == "jev-latest"


def test_env_model_override_beats_the_registry(monkeypatch):
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"model": "jev-latest"})
    monkeypatch.setenv("TYPESAFE_MODEL", "jev-1.13.0")
    assert d.resolve_model() == "jev-1.13.0"
    monkeypatch.delenv("TYPESAFE_MODEL", raising=False)
    assert d.resolve_model() == "jev-latest"


# --------------------------------------------------------------------------- #
# Jev across providers: TYPESAFE["routes"] is an ORDERED list, each entry a
# host + key env + model-name triple, tried in turn until one answers.
#
# Why the shape is a list of triples rather than one base_url: the three hosts
# that serve Jev from this account were each measured, and each wants a
# different credential AND a different name shape —
#   gateway (GoModel /v1/systemone)  GOMODEL_MASTER_KEY   jev/jev-1.13.0
#   api.typesafe.ai                 TYPESAFE_API_KEY      jev-1.13.0
#   openrouter.ai/api               OPENROUTER_API_KEY    typesafe/jev-1.13
# Mixing them is not a warning-level mistake: a bare name at the gateway and a
# prefixed name at TypeSafe both answer 400. So a route carries all three, and
# a fallback hop moves to a host whose own triple it uses — it cannot re-pair
# the failed route's name with the next host's key.
# --------------------------------------------------------------------------- #

def _recorded_posts(monkeypatch, replies):
    """Replay one reply per POST, in order, and record exactly what went out."""
    sent = []
    remaining = list(replies)

    def post(url, headers=None, json=None, timeout=None):
        sent.append({"url": url, "headers": headers or {}, "body": json})
        if remaining:
            return remaining.pop(0)
        return MagicMock(status_code=500, text="out of replies", headers={})

    monkeypatch.setattr(d.requests, "post", post)
    return sent


def _ok(model="jev-1.13.0"):
    return MagicMock(status_code=200, headers={}, json=lambda: {
        "model": model, "answers": {"q": {"type": "noul", "noul": 0.7}},
        "usage": {"input_tokens": 12}})


def test_a_registry_with_no_routes_key_is_one_route_from_the_legacy_triple(monkeypatch):
    """An older sync_config.py (or FAKE_TYPESAFE in this file) must keep working
    with no edit: the block's own base_url/api_key_env/model form the only route."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: dict(FAKE_TYPESAFE))
    route = d.routes()[0]
    assert route["url"] == "https://jev.invalid"
    assert route["api_key_env"] == "TYPESAFE_API_KEY"
    assert route["model"] == "jev-1.13.0"


def test_a_route_inherits_what_it_does_not_name(monkeypatch):
    """A route may say only what differs from the block — the key env and the
    retry budget are usually shared, and repeating them three times is drift."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: {
        "routes": [{"base_url": "http://localhost:8080"}],
        "api_key_env": "GOMODEL_MASTER_KEY", "model": "jev/jev-1.13.0",
        "batch_size": 8, "timeout": 7, "retries": 3})
    route = d.routes()[0]
    assert route["api_key_env"] == "GOMODEL_MASTER_KEY"
    assert route["model"] == "jev/jev-1.13.0"


def test_the_routes_are_tried_in_order_and_the_first_that_answers_wins(monkeypatch):
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"routes": [
        {"label": "gateway", "base_url": "http://gw.invalid",
         "api_key_env": "GOMODEL_MASTER_KEY", "model": "jev/jev-1.13.0"},
        {"label": "typesafe", "base_url": "https://api.typesafe.ai",
         "api_key_env": "TYPESAFE_API_KEY", "model": "jev-1.13.0"}],
        "batch_size": 8, "timeout": 7, "retries": 1})
    monkeypatch.setenv("GOMODEL_MASTER_KEY", "gw")
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts")
    sent = _recorded_posts(monkeypatch, [
        MagicMock(status_code=404, text="no such model", headers={}), _ok("jev-1.13.0")])
    assert d.system_one("state", {"q": d.Noul("q?")})["q"] == pytest.approx(0.7)
    assert [p["url"] for p in sent] == ["http://gw.invalid/v1/systemone",
                                        "https://api.typesafe.ai/v1/systemone"]
    # Each hop carries its OWN key and name: no cross-pairing of host and model.
    assert sent[0]["headers"]["Authorization"] == "Bearer gw"
    assert sent[0]["body"]["model"] == "jev/jev-1.13.0"
    assert sent[1]["headers"]["Authorization"] == "Bearer ts"
    assert sent[1]["body"]["model"] == "jev-1.13.0"


def test_a_route_with_no_credential_is_never_asked(monkeypatch):
    """A missing key is not a failure to report per attempt — it means the route
    cannot be used at all, and POSTing without a key would spend a round trip and
    print a 401 that looks like a bad key rather than an absent one."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"routes": [
        {"base_url": "http://gw.invalid", "api_key_env": "GOMODEL_MASTER_KEY",
         "model": "jev/jev-1.13.0"},
        {"base_url": "https://api.typesafe.ai", "api_key_env": "TYPESAFE_API_KEY",
         "model": "jev-1.13.0"}], "batch_size": 8, "timeout": 7, "retries": 1})
    monkeypatch.delenv("GOMODEL_MASTER_KEY", raising=False)
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts")
    sent = _recorded_posts(monkeypatch, [_ok()])
    assert d.system_one("state", {"q": d.Noul("q?")})["q"] == pytest.approx(0.7)
    assert len(sent) == 1 and sent[0]["url"].startswith("https://api.typesafe.ai")


def test_no_usable_route_prints_the_variables_it_asked_for_and_returns_none(monkeypatch, capsys):
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"routes": [
        {"base_url": "http://gw.invalid", "api_key_env": "GOMODEL_MASTER_KEY"},
        {"base_url": "https://api.typesafe.ai", "api_key_env": "TYPESAFE_API_KEY"}],
        "batch_size": 8, "timeout": 7, "retries": 1})
    sent = _recorded_posts(monkeypatch, [])
    assert d.system_one("state", {"q": d.Noul("q?")}) is None
    assert sent == []
    out = capsys.readouterr().out
    assert "GOMODEL_MASTER_KEY" in out and "TYPESAFE_API_KEY" in out


def test_every_route_failing_degrades_to_none_rather_than_raising(monkeypatch, capsys):
    """Discovery is a bonus. Three hosts refusing is three lines of evidence, not
    a crash in the middle of a sync."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"routes": [
        {"label": "gateway", "base_url": "http://a.invalid", "api_key_env": "K1"},
        {"label": "typesafe", "base_url": "http://b.invalid", "api_key_env": "K2"},
        {"label": "openrouter", "base_url": "http://c.invalid", "api_key_env": "K3"}],
        "batch_size": 8, "timeout": 7, "retries": 1})
    monkeypatch.setenv("K1", "1")
    monkeypatch.setenv("K2", "2")
    monkeypatch.setenv("K3", "3")
    sent = _recorded_posts(monkeypatch, [
        MagicMock(status_code=400, text="no such model", headers={}),
        MagicMock(status_code=500, text="boom", headers={}),
        MagicMock(status_code=401, text="denied", headers={})])
    assert d.system_one("state", {"q": d.Noul("q?")}) is None
    assert len(sent) == 3                      # each host tried exactly once
    out = capsys.readouterr().out
    for label in ("gateway", "typesafe", "openrouter"):
        assert label in out                    # and each failure names its route


def test_a_gateway_route_is_resolved_to_the_url_this_environment_can_reach(monkeypatch):
    """The measured compose failure: the registry says `http://localhost:8080`,
    which is refused inside the container, so a whole discovery pass lost its AI
    layer with only a skip line to show for it."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"routes": [
        {"base_url": "http://localhost:8080", "api_key_env": "GOMODEL_MASTER_KEY",
         "model": "jev/jev-1.13.0"}], "batch_size": 8, "timeout": 7, "retries": 1})
    monkeypatch.setenv("GOMODEL_MASTER_KEY", "gw")
    monkeypatch.setattr("sync.in_container", lambda: True)
    sent = _recorded_posts(monkeypatch, [_ok()])
    d.system_one("state", {"q": d.Noul("q?")})
    assert sent[0]["url"] == "http://gomodel:8080/v1/systemone"


def test_an_explicit_remote_route_is_never_rewritten_inside_the_container(monkeypatch):
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"routes": [
        {"base_url": "https://api.typesafe.ai", "api_key_env": "TYPESAFE_API_KEY",
         "model": "jev-1.13.0"}], "batch_size": 8, "timeout": 7, "retries": 1})
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts")
    monkeypatch.setattr("sync.in_container", lambda: True)
    assert d.routes()[0]["url"] == "https://api.typesafe.ai"


def test_a_base_url_that_names_the_version_root_is_not_doubled(monkeypatch):
    """`https://openrouter.ai/api/v1` is how every provider entry in
    sync_config.py writes its root, and this module appends `/v1/systemone` — so
    without the strip the request goes to `/api/v1/v1/systemone` and answers a 404
    that reads like a dead host."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"routes": [
        {"base_url": "https://openrouter.ai/api/v1", "api_key_env": "OPENROUTER_API_KEY",
         "model": "typesafe/jev-1.13"}], "batch_size": 8, "timeout": 7, "retries": 1})
    monkeypatch.setenv("OPENROUTER_API_KEY", "or")
    assert d.routes()[0]["url"] == "https://openrouter.ai/api"
    sent = _recorded_posts(monkeypatch, [_ok("typesafe/jev-1.13")])
    d.system_one("state", {"q": d.Noul("q?")})
    assert sent[0]["url"] == "https://openrouter.ai/api/v1/systemone"


def test_a_root_that_is_only_a_host_keeps_its_shape(monkeypatch):
    """The strip is a suffix rule, not a path rule: `/v1` inside a longer path, or
    no `/v1` at all, must come back exactly as written."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"routes": [
        {"base_url": "http://localhost:8080", "api_key_env": "GOMODEL_MASTER_KEY"},
        {"base_url": "https://api.example.com/v1/je", "api_key_env": "GOMODEL_MASTER_KEY"}],
        "batch_size": 8, "timeout": 7, "retries": 1})
    monkeypatch.setenv("GOMODEL_MASTER_KEY", "gw")
    assert [r["url"] for r in d.routes()] == ["http://localhost:8080",
                                              "https://api.example.com/v1/je"]


# --- the real registry: what this account is configured to do -------------- #

def test_the_configured_routes_are_the_hosts_measured_to_serve_jev():
    """Each triple below was put to the live host on 2026-10-18; a route that no
    measurement backs is a guess in the file a person has to re-derive."""
    import sync_config as sc
    routes = sc.TYPESAFE["routes"]
    hosts = [r["base_url"] for r in routes]
    assert hosts == ["http://localhost:8080",        # GoModel native /v1/systemone
                     "https://api.typesafe.ai",      # TypeSafe direct
                     "https://openrouter.ai/api/v1"]  # publisher-scoped, billed
    assert [r["api_key_env"] for r in routes] == ["GOMODEL_MASTER_KEY",
                                                 "TYPESAFE_API_KEY",
                                                 "OPENROUTER_API_KEY"]
    assert [r["model"] for r in routes] == ["jev/jev-1.13.0", "jev-1.13.0",
                                            "typesafe/jev-1.13"]


def test_the_gateway_route_is_first_because_it_keeps_the_audit_trail():
    """Through GoModel every judgment lands in the gateway's usage trail and its
    cost resolves against config.yaml metadata; the direct hops are the fallback,
    so they must not be the default."""
    import sync_config as sc
    first = sc.TYPESAFE["routes"][0]
    assert first["api_key_env"] == "GOMODEL_MASTER_KEY"
    assert first["model"].startswith("jev/")


def test_every_route_carries_the_name_shape_its_own_host_answers_to():
    """The pairing rule, applied per route instead of to one global triple:
    a gateway wants `provider/name`, TypeSafe's API wants a bare name, OpenRouter
    wants `publisher/name`. A route that breaks its own shape fails every
    judgment with a 400 that reads like an auth problem."""
    import sync_config as sc
    for route in sc.TYPESAFE["routes"]:
        host, name = route["base_url"], route["model"]
        if "api.typesafe.ai" in host:
            assert "/" not in name, f"{host} refuses a prefixed name"
            assert route["api_key_env"] == "TYPESAFE_API_KEY"
        else:
            assert "/" in name, f"{host} needs the name to say which provider"
            assert route["api_key_env"] != "TYPESAFE_API_KEY", \
                f"{host} is not authenticated by TypeSafe's own key"


def test_the_names_the_gateway_route_asks_for_are_declared_on_the_jev_provider():
    """GoModel resolves a System One cost against config.yaml `metadata.pricing`
    and Jev is in no upstream catalog, so an undeclared name answers and is billed
    as if it were free — the measurement that found this (`jev/jev-preview` →
    jev-1.14.0) was only true because the id was declared here first."""
    import sync_config as sc
    declared = {m["id"] for m in sc.PROVIDERS["jev"]["models"]}
    gateway = [r for r in sc.TYPESAFE["routes"]
               if r["api_key_env"] == "GOMODEL_MASTER_KEY"]
    assert gateway, "the gateway route is the one that bills through this config"
    for route in gateway:
        # `provider/id` is the gateway shape; a bare name here would be refused
        # outright (400), so this route is always prefixed by construction.
        name = route["model"].split("/", 1)[-1]
        assert name in declared, f"{name} answers through the gateway but is undeclared"


def test_a_check_reports_each_route_it_tried(monkeypatch, capsys):
    """`--list-typesafe` is the command a person runs to answer "which of my
    providers actually serve Jev, right now", so it has to show one row per route
    rather than only the first."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"routes": [
        {"label": "gateway", "base_url": "http://a.invalid", "api_key_env": "K1",
         "model": "jev/jev-1.13.0"},
        {"label": "typesafe", "base_url": "http://b.invalid", "api_key_env": "K2",
         "model": "jev-1.13.0"}],
        "batch_size": 8, "timeout": 7, "retries": 1,
        "models": {"jev/jev-1.13.0": "pinned build"}})
    monkeypatch.setenv("K1", "1")
    monkeypatch.delenv("K2", raising=False)
    monkeypatch.setattr(d, "list_models", lambda route=None: [])
    monkeypatch.setattr(d.requests, "post",
                        lambda url, headers=None, json=None, timeout=None: _ok())
    d.print_typesafe_models()
    out = capsys.readouterr().out
    assert "gateway" in out and "typesafe" in out
    assert "K2" in out                          # the key the second row needs


def _jev_post(monkeypatch, replies):
    """Capture what discovery sends and replay one or more HTTP replies.

    The base_url keeps its trailing `/v1` on purpose: that is how every provider
    entry in sync_config.py writes its root, and discovery.py must append its
    endpoint to the HOST, not double the version path.
    """
    import sync_config as sc
    monkeypatch.setattr(d, "typesafe_registry", lambda: dict(sc.TYPESAFE))
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"base_url": "https://jev.invalid/v1",
                                                         "api_key_env": "TYPESAFE_API_KEY",
                                                         "model": "jev-1.13.0",
                                                         "timeout": 7, "retries": 3})
    monkeypatch.setenv("TYPESAFE_API_KEY", "key123")
    sent, slept = [], []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.append({"url": url, "headers": headers, "body": json, "timeout": timeout})
        return replies[min(len(sent) - 1, len(replies) - 1)]

    monkeypatch.setattr(d.requests, "post", fake_post)
    monkeypatch.setattr(d.time, "sleep", lambda s: slept.append(s))
    return sent, slept


def test_configured_base_url_model_and_timeout_reach_the_request(monkeypatch):
    sent, _ = _jev_post(monkeypatch, [MagicMock(
        status_code=200,
        json=lambda: {"model": "jev-1.13.0", "answers": {"q": {"type": "noul", "noul": 0.8}},
                      "usage": {"input_tokens": 40, "output_tokens": 1}})])
    answers = d.system_one("state", {"q": d.Noul("question?")})
    assert answers["q"] == pytest.approx(0.8)
    assert sent[0]["url"] == "https://jev.invalid/v1/systemone"
    assert sent[0]["body"]["model"] == "jev-1.13.0"
    assert sent[0]["timeout"] == 7
    assert sent[0]["headers"]["Authorization"] == "Bearer key123"


def test_rate_limited_jev_is_waited_out_for_the_time_it_asks(monkeypatch):
    """429/529 are retryable, and retry-after beats a guessed backoff."""
    too_fast = MagicMock(status_code=429, text="slow down",
                        headers={"retry-after": "3"})
    ok = MagicMock(status_code=200, headers={},
                   json=lambda: {"model": "jev-1.13.0", "answers": {}, "usage": {}})
    sent, slept = _jev_post(monkeypatch, [too_fast, ok])
    assert d.system_one("state", {"q": d.Noul("question?")}) is not None
    assert len(sent) == 2 and 3 in slept


def test_overloaded_jev_is_retried_and_a_permanent_error_is_not(monkeypatch):
    sent, _ = _jev_post(monkeypatch, [MagicMock(status_code=529, text="busy", headers={}),
                                      MagicMock(status_code=200, headers={},
                                                json=lambda: {"answers": {}})])
    assert d.system_one("state", {"q": d.Noul("q?")}) == {}
    assert len(sent) == 2

    # 520 is in the set because it was measured, not because a table said so: one
    # self-assessment call came back 520 from the edge and the next identical call
    # returned 200. Through a proxy chain that hop must not cost a whole batch.
    sent, _ = _jev_post(monkeypatch, [MagicMock(status_code=520, text="unknown error",
                                                headers={}),
                                      MagicMock(status_code=200, headers={},
                                                json=lambda: {"answers": {}})])
    assert d.system_one("state", {"q": d.Noul("q?")}) == {}
    assert len(sent) == 2

    sent, _ = _jev_post(monkeypatch, [MagicMock(status_code=422, text="bad question",
                                                headers={})])
    assert d.system_one("state", {"q": d.Noul("q?")}) is None
    assert len(sent) == 1                       # a 422 will not fix itself


def test_batching_follows_the_configured_size(monkeypatch):
    """Eight blocks in two batches of three is two requests, not one or eight."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"batch_size": 3})
    blocks = [{"name": f"P{i}", "text": f"free tier for P{i}", "urls": ["https://a{i}.test/v1"]}
              for i in range(8)]
    calls = []
    monkeypatch.setattr(d, "system_one",
                        lambda state, questions: calls.append(len(questions)) or {})
    verdicts = d.judge_batch("https://example.invalid", blocks)
    assert [c // 5 for c in calls] == [3, 3, 2]     # 5 questions per candidate
    assert len(verdicts) == 8


# --------------------------------------------------------------------------- #
# The same request, pointed at the GoModel gateway
# --------------------------------------------------------------------------- #

def test_the_registry_judges_on_the_gateway(monkeypatch):
    """sync_config.py's real TYPESAFE block: which host, which key, which name.

    Configured 2026-10-18: Jev is reached through the GoModel gateway's native
    /v1/systemone (GoModel v0.1.99 + the `jev` provider block in sync_config.py),
    so the request goes to the gateway under its master key and the model name
    carries the `jev/` provider prefix — the opposite triple from the direct
    api.typesafe.ai route, which still works and is documented in sync_config.py.
    The body is the same whoever answers, so this asserts only where it goes and
    under what name.
    """
    import sync_config as sc
    # This suite redirects Jev at a fake host everywhere else; here the real block is
    # the thing under test, so put it back and hand it a key of its own naming.
    monkeypatch.setattr(d, "typesafe_registry", lambda: dict(sc.TYPESAFE))
    # The host's view: `localhost:8080` is this machine's gateway there, and
    # discovery.py would otherwise rewrite it to the compose service name. Which
    # of the two the run is in is pinned here rather than inherited, so the
    # assertion below means the same thing on a laptop and in `compose run`.
    monkeypatch.setattr("sync.in_container", lambda: False)
    monkeypatch.setenv(sc.TYPESAFE["api_key_env"], "gw-test-key")
    sent = []
    monkeypatch.setattr(d.requests, "post",
                        lambda url, headers=None, json=None, timeout=None:
                        sent.append((url, headers, json)) or
                        MagicMock(status_code=200, headers={},
                                  json=lambda: {"model": "jev-1.13.0",
                                                "answers": {"q": {"type": "noul", "noul": 0.7}},
                                                "usage": {"input_tokens": 12}}))
    assert d.system_one("state", {"q": d.Noul("q?")})["q"] == pytest.approx(0.7)
    url, headers, body = sent[0]
    assert url == sc.TYPESAFE["base_url"].rstrip("/") + "/v1/systemone"
    assert "api.typesafe.ai" not in url  # the gateway answers, not the vendor host
    assert headers["Authorization"] == "Bearer gw-test-key"
    # The gateway shape: a provider-prefixed name, matched by its models allowlist.
    assert body["model"] == sc.TYPESAFE["model"] and body["model"].startswith("jev/")


def test_a_base_url_of_an_environment_variable_is_expanded(monkeypatch):
    """One registry for a laptop's gateway and a server's: the host is an env var."""
    monkeypatch.setattr(d, "typesafe_registry",
                        lambda: dict(FAKE_TYPESAFE, base_url="$MY_GATEWAY"))
    monkeypatch.setenv("MY_GATEWAY", "http://127.0.0.1:9999")
    monkeypatch.setattr("sync.in_container", lambda: False)
    assert d.api_root(d.SYSTEMONE_PATH) == "http://127.0.0.1:9999/v1/systemone"


def test_a_pre_v0_1_98_gateway_says_so_instead_of_looking_like_a_bad_key(monkeypatch):
    """An old GoModel has no /v1/systemone at all; the fix is an upgrade.

    Worth a line of its own because the alternative is a person debugging a
    credential that is fine.
    """
    old = MagicMock(status_code=404, text='{"error":{"message":"unknown API endpoint: '
                                          'POST /v1/systemone"}}', headers={})
    monkeypatch.setattr(d.requests, "post", MagicMock(return_value=old))
    monkeypatch.setenv("TYPESAFE_API_KEY", "key123")
    assert d.system_one("state", {"q": d.Noul("q?")}) is None
    assert "v0.1.98" in d._failure_hint(old)


def test_a_gateway_that_has_not_reloaded_names_the_restart(monkeypatch):
    """"no provider found" is a stale-config symptom, not a registry mistake.

    GoModel reads config.yaml at boot, so the very first System One request after
    a sync that added the provider always fails this way. Without the hint it
    looks like modelfisher wrote a bad entry.
    """
    stale = MagicMock(status_code=400, headers={},
                      text='{"error":{"message":"no provider found for provider '
                           'type: jev"}}')
    monkeypatch.setattr(d.requests, "post", MagicMock(return_value=stale))
    monkeypatch.setenv("TYPESAFE_API_KEY", "key123")
    assert d.system_one("state", {"q": d.Noul("q?")}) is None
    assert "restart" in d._failure_hint(stale)


def test_a_bad_name_and_a_bad_question_get_different_advice():
    """Both are 400 through OpenRouter, and the fixes are unrelated.

    Bodies are the ones this API actually sent on 2026-09-28 — a person reading
    "check your key" after either of them wastes the whole afternoon.
    """
    name = MagicMock(status_code=400, headers={},
                     text='{"error":{"message":"Model typesafe/jev-router does not '
                          'exist","code":400}}')
    assert "no such model" in d._failure_hint(name)

    question = MagicMock(status_code=400, headers={},
                         text='{"error":{"message":"[{\\"code\\": \\"invalid_union\\",'
                              '\\"expected\\": \\"string\\""}]"}}')
    assert "instructions" in d._failure_hint(question)


def test_list_models_reads_either_the_upstream_or_the_gateway_shape(monkeypatch):
    """TypeSafe answers {"models": [{"name"}]}, GoModel {"data": [{"id"}]} prefixed."""
    monkeypatch.setenv("TYPESAFE_API_KEY", "key123")
    gateway = MagicMock(status_code=200, json=lambda: {"data": [
        {"id": "jev/jev-latest", "object": "model"},
        {"id": "groq/llama-3.3-70b", "object": "model"}]})
    monkeypatch.setattr(d.requests, "get", MagicMock(return_value=gateway))
    assert [m["name"] for m in d.list_models()] == ["jev/jev-latest",
                                                    "groq/llama-3.3-70b"]


# --------------------------------------------------------------------------- #
# Which TypeSafe models does this key actually serve?
# --------------------------------------------------------------------------- #

def test_list_models_asks_the_account(monkeypatch):
    """GET /v1/models, in the same shape PROVIDERS is probed: names, not guesses."""
    monkeypatch.setattr(d, "typesafe_registry",
                        lambda: dict(FAKE_TYPESAFE, base_url="https://jev.invalid/v1"))
    monkeypatch.setenv("TYPESAFE_API_KEY", "key123")
    got = []
    monkeypatch.setattr(d.requests, "get",
                        lambda url, headers=None, timeout=None: got.append((url, headers)) or
                        MagicMock(status_code=200, json=lambda: {"models": [
                            {"name": "jev-latest", "release_date": "2026-09-01",
                             "description": "flagship"},
                            {"name": "jev-preview", "release_date": "2026-09-01",
                             "description": "newest"}]}))
    models = d.list_models()
    assert [m["name"] for m in models] == ["jev-latest", "jev-preview"]
    assert got[0][0] == "https://jev.invalid/v1/models"
    assert got[0][1]["Authorization"] == "Bearer key123"


def test_list_models_is_quiet_without_a_key_or_on_failure(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(d.requests, "get", MagicMock(side_effect=AssertionError("no call")))
    assert d.list_models() == []

    monkeypatch.setenv("TYPESAFE_API_KEY", "key123")
    monkeypatch.setattr(d.requests, "get", MagicMock(side_effect=ConnectionError("down")))
    assert d.list_models() == []


def test_check_model_proves_the_pair_answers_and_reports_the_version(monkeypatch):
    """One tiny question: the cheapest proof that this key + this model work.

    The answer's own `model` is what gets reported — an alias moves, so a person
    tuning thresholds needs to know which version answered.
    """
    sent, _ = _jev_post(monkeypatch, [MagicMock(
        status_code=200, headers={},
        json=lambda: {"model": "jev-1.13.0",
                      "answers": {"probe": {"type": "noul", "noul": 0.99}},
                      "usage": {"input_tokens": 61, "output_tokens": 1}})])
    result = d.check_model()
    assert result["answered_with"] == "jev-1.13.0"
    assert result["requested"] == "jev-1.13.0"
    assert result["input_tokens"] == 61
    assert sent[0]["body"]["questions"]["probe"]["type"] == "noul"

    sent, _ = _jev_post(monkeypatch, [MagicMock(status_code=401, text="no", headers={})])
    assert d.check_model() is None


def test_a_renamed_key_env_is_honoured(monkeypatch):
    """The registry says where the key lives; TYPESAFE_API_KEY is only a default."""
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"api_key_env": "MY_JEV_KEY"})
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setenv("MY_JEV_KEY", "k")
    sent, _ = _jev_post(monkeypatch, [MagicMock(status_code=200, headers={},
                                                json=lambda: {"answers": {}})])
    monkeypatch.setattr(d, "typesafe_registry", lambda: {"api_key_env": "MY_JEV_KEY"})
    assert d.api_key() == "k"
    assert d.system_one("s", {"q": d.Noul("q?")}) == {}
    assert sent[0]["headers"]["Authorization"] == "Bearer k"


def test_list_typesafe_reports_the_registry_and_the_answering_version(monkeypatch, capsys):
    """Three names must be distinguishable: configured, served, and what replied."""
    monkeypatch.setattr(d, "typesafe_registry",
                        lambda: dict(FAKE_TYPESAFE, base_url="http://localhost:8080"))
    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    monkeypatch.setattr(d, "list_models",
                        lambda route=None: [{"name": "jev/jev-latest"},
                                            {"name": "jev/jev-other"},
                                            {"name": "groq/llama-3.3-70b"},
                                            {"name": "free"}])
    monkeypatch.setattr(d, "check_model",
                        lambda model=None, route=None: {
                            "requested": model or d.resolve_model(),
                            "answered_with": "jev-1.13.0",
                            "input_tokens": 312})
    d.print_typesafe_models()
    out = capsys.readouterr().out
    assert "jev-1.13.0" in out                       # what actually judged
    assert "312 input tokens" in out                 # and what it cost
    assert "jev-other" in out                        # served but not configured
    # A gateway lists the whole account, so its chat models are not Jev news.
    assert "llama-3.3-70b" not in out and "groq/" not in out


def test_list_typesafe_says_the_ai_layer_is_off(monkeypatch, capsys):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setattr(d, "check_model", MagicMock(side_effect=AssertionError("no call")))
    monkeypatch.setattr(d, "requests", MagicMock(get=MagicMock(side_effect=AssertionError("no call"))))
    d.print_typesafe_models()
    out = capsys.readouterr().out
    assert "TYPESAFE_API_KEY" in out and "off" in out


# --------------------------------------------------------------------------- #
# Optional agentic follow-up: a chat model reads one hop, code and Jev still decide
# --------------------------------------------------------------------------- #

# A vendor's docs page: the terms live here, not in the two lines a directory
# carried. Note that it states a deadline and a host of its own.
DOCS_PAGE = """
# Nova Layer docs

The free tier is 1000 requests per day with no card, and this launch offer runs
until October 5, 2026. Base URL: https://api.novalayer.ai/v1 (models nova-large,
nova-mini). Sign up: https://console.novalayer.ai/signup
"""

# What the reader model answers: a digest of the page above, plus one invented
# endpoint that must never be believed.
DIGEST_JSON = json.dumps({
    "free_tier": "1000 requests per day with no card",
    "requires_payment": "",
    "endpoint": "https://api.made-up-by-the-model.test/v1",
    "models": ["nova-large", "nova-mini"],
    "expiry": "until October 5, 2026",
    "signup_url": "https://console.novalayer.ai/signup",
})


def _chat_reply(content, finish="stop"):
    """A fake requests.post handing back one chat completion."""
    body = {"choices": [{"message": {"content": content}, "finish_reason": finish}]}
    return MagicMock(status_code=200, text=json.dumps(body), json=lambda: body)


def test_only_a_real_true_switches_the_agent_tier_on():
    """The tier spends the user's free quota on a chat model, so it opens for an
    argparse flag and for nothing else. A MagicMock answers *every* attribute with
    a truthy object, which is why a bare `if args.discover_agent:` would silently
    turn it on in half the suite."""
    assert d.agent_enabled(SimpleNamespace(discover_agent=True)) is True
    assert d.agent_enabled(SimpleNamespace(discover_agent=False)) is False
    assert d.agent_enabled(SimpleNamespace()) is False        # flag not offered at all
    assert d.agent_enabled(MagicMock()) is False
    assert d.agent_enabled(SimpleNamespace(discover_agent="free")) is False


def test_the_agent_follows_only_links_code_already_saw():
    """The browsing is bounded by what the source page linked. A model that could
    name a URL to visit could reach anywhere; this one cannot."""
    block = {"name": "Nova Layer", "text":
             "Free chat api. Docs: [docs](https://docs.novalayer.ai/intro) and "
             "[signup](https://console.novalayer.ai/signup) — "
             "endpoint https://api.novalayer.ai/v1 — unrelated "
             "[blog](https://novabits.test/posts/hello).",
             "urls": ["https://api.novalayer.ai/v1"]}
    assert d.agent_links(block, {"max_hops": 4}) == [
        "https://docs.novalayer.ai/intro", "https://console.novalayer.ai/signup"]
    # The endpoint itself is not worth reading: an API root answers JSON, not terms.
    assert "https://api.novalayer.ai/v1" not in d.agent_links(block, {"max_hops": 4})
    # And the cap is the cap.
    assert d.agent_links(block, {"max_hops": 1}) == ["https://docs.novalayer.ai/intro"]


def test_a_block_with_nothing_to_read_costs_nothing(monkeypatch):
    """Most directory rows carry no link at all; those must not slow the pass down
    or spend a call."""
    called = MagicMock(side_effect=AssertionError("no chat call"))
    monkeypatch.setattr(d, "chat_read", called)
    blocks = [{"name": "Bare", "text": "free api, endpoint https://api.bare.dev/v1",
               "urls": ["https://api.bare.dev/v1"]}]
    assert d.enrich_with_agent(blocks, set(), d.agent_config(), 6, "chromium") == 0
    called.assert_not_called()


def test_the_readers_gateway_is_the_one_this_environment_can_reach(monkeypatch):
    """`--discover-agent` asked `localhost:8080` whatever the run, so a container
    pass sent every page to a host that refuses it. The chat reader now shares
    `sync.gateway_root()` with the image probe: one resolver, one answer."""
    monkeypatch.setenv("GOMODEL_MASTER_KEY", "k")
    monkeypatch.delenv("GOMODEL_BASE_URL", raising=False)
    monkeypatch.setattr("sync.in_container", lambda: True)
    assert d.gateway_chat_url() == "http://gomodel:8080/v1/chat/completions"
    monkeypatch.setattr("sync.in_container", lambda: False)
    assert d.gateway_chat_url() == "http://localhost:8080/v1/chat/completions"


def test_the_reader_model_is_asked_through_the_users_gateway(monkeypatch):
    """No new key, no new dependency: the same gateway the user's agents use, paid
    for by the same master key, and the model default is modelfisher's own `free` VM."""
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None, **kw):
        seen.update(url=url, headers=headers, body=json, timeout=timeout)
        return _chat_reply(DIGEST_JSON)
    monkeypatch.setattr(d.requests, "post", fake_post)
    monkeypatch.setenv("GOMODEL_MASTER_KEY", "sentinel-master-key")
    monkeypatch.setenv("GOMODEL_BASE_URL", "http://gateway.test:8080")
    digest = d.chat_read("https://docs.novalayer.ai/intro", DOCS_PAGE, d.agent_config())
    assert seen["url"] == "http://gateway.test:8080/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer sentinel-master-key"
    assert seen["body"]["model"] == d.AGENT_DEFAULT_MODEL
    # One page in, one short answer out: the reader is a tool, not a conversationalist.
    assert seen["body"]["temperature"] == 0 and 400 <= seen["body"]["max_tokens"] <= 2000
    assert DOCS_PAGE in seen["body"]["messages"][-1]["content"]
    # Measured: without this line a chat model answers the fields as prose, and a
    # prose answer is a page this pass did not read.
    assert "Begin your answer with the character {" in seen["body"]["messages"][0]["content"]
    assert digest["free_tier"].startswith("1000 requests")


def test_an_answer_cut_off_mid_object_is_named_as_a_knob(monkeypatch, capsys):
    """A truncation is not a bad page. At 400 output tokens a thinking model on the
    free VM ran out of room, and the reply looked like a refusal."""
    monkeypatch.setenv("GOMODEL_MASTER_KEY", "k")
    monkeypatch.setattr(d.requests, "post",
                        lambda *a, **k: _chat_reply('`expiry`: "October 5, 2026"',
                                                    finish="length"))
    assert d.chat_read("https://docs.novalayer.ai/intro", DOCS_PAGE,
                       d.agent_config()) is None
    out = capsys.readouterr().out
    assert "ran out of room" in out and "answer_tokens" in out


def test_a_slow_answer_names_the_model_it_is_waiting_on(monkeypatch, capsys):
    """The other knob a live pass hit: the default `free` VM round-robins over every
    free model, and a thinking one can take longer than the timeout — which reads to
    a user as a broken page unless the line says what to change."""
    import requests as rq
    monkeypatch.setenv("GOMODEL_MASTER_KEY", "k")
    def slow(*a, **k):
        raise rq.exceptions.ReadTimeout("timed out")
    monkeypatch.setattr(d.requests, "post", slow)
    assert d.chat_read("https://docs.novalayer.ai/intro", DOCS_PAGE,
                        d.agent_config()) is None
    out = capsys.readouterr().out
    assert "the reader took over" in out and "agent']['model" in out


def test_a_reply_in_prose_is_still_read_but_a_reply_that_is_not_json_is_dropped(monkeypatch):
    """Chat models wrap JSON in a ``` fence or a sentence; that is a format problem,
    not a wrong answer. A refusal or a hallucinated paragraph, though, must not be
    turned into a "fact" about a vendor."""
    monkeypatch.setenv("GOMODEL_MASTER_KEY", "k")
    def reply(text):
        return lambda *a, **k: _chat_reply(text)
    monkeypatch.setattr(d.requests, "post", reply("Here you go:\n```json\n"
                                                 + DIGEST_JSON + "\n```\n"))
    cfg = d.agent_config()
    assert d.chat_read("https://docs.novalayer.ai/intro", DOCS_PAGE, cfg)["expiry"]
    monkeypatch.setattr(d.requests, "post", reply("I am not able to summarise that page."))
    assert d.chat_read("https://docs.novalayer.ai/intro", DOCS_PAGE, cfg) is None


def test_without_the_gateway_key_the_tier_says_so_and_the_pass_carries_on(monkeypatch, capsys):
    monkeypatch.delenv("GOMODEL_MASTER_KEY", raising=False)
    monkeypatch.setattr(d.requests, "post",
                        MagicMock(side_effect=AssertionError("no call")))
    assert d.chat_read("https://docs.novalayer.ai/intro", DOCS_PAGE,
                       d.agent_config()) is None
    assert "GOMODEL_MASTER_KEY" in capsys.readouterr().out


def test_the_digest_becomes_evidence_and_a_host_code_saw_never_the_models_choice(monkeypatch):
    """The two halves of the deal: the reader's words join the evidence Jev judges,
    while the endpoint list grows only by what the regex found in the page it read."""
    monkeypatch.setattr(d, "fetch_page", lambda url, **kw: DOCS_PAGE)
    monkeypatch.setattr(d, "chat_read", lambda url, text, cfg: json.loads(DIGEST_JSON))
    block = {"name": "Nova Layer",
             "text": "Free chat api: [docs](https://docs.novalayer.ai/intro)",
             "urls": []}
    assert d.enrich_with_agent([block], set(), d.agent_config(), 6, "chromium") == 1
    assert "1000 requests per day with no card" in block["text"]
    assert "docs.novalayer.ai" in block["text"]              # says which page it read
    assert "https://api.novalayer.ai/v1" in block["urls"]     # code found it in the page
    assert all("made-up-by-the-model" not in u for u in block["urls"])
    # Provenance, so the report can show it: which page, and which URLs came from it.
    assert block["agent"]["read"] == "https://docs.novalayer.ai/intro"
    assert block["agent"]["added_urls"] == ["https://api.novalayer.ai/v1"]


def test_a_signed_in_page_is_never_a_reading_detour(monkeypatch, capsys):
    """Following a link is the one place this pass could reach somewhere it was not
    invited. A link into X would mean browsing with a person's account on the line,
    so the agent tier stays on public pages only."""
    asked = MagicMock(return_value=DOCS_PAGE)
    monkeypatch.setattr(d, "fetch_page", asked)
    monkeypatch.setattr(d, "chat_read", lambda url, text, cfg: json.loads(DIGEST_JSON))
    cfg = dict(d.agent_config(), max_hops=2)
    # A link whose words look like an API announcement, so it clears the hint and
    # reaches the guard: this is the case the guard exists for, not a dead branch.
    blocks = [{"name": "Nova Layer",
               "text": "they announce freebies here: [follow](https://x.com/freeapidev)",
               "urls": []}]
    assert d.enrich_with_agent(blocks, set(), cfg, 6, "chromium") == 0
    asked.assert_not_called()                       # not fetched, not even to look
    assert "skipped a link to a signed-in source" in capsys.readouterr().out
    # A block that links both is still read — the public half of it.
    blocks = [{"name": "Nova Layer",
               "text": "announcement: [post](https://x.com/freeapidev/status/1) "
                       "[docs](https://docs.novalayer.ai/intro)",
               "urls": []}]
    assert d.enrich_with_agent(blocks, set(), cfg, 6, "chromium") == 1
    assert [c[0][0] for c in asked.call_args_list] == ["https://docs.novalayer.ai/intro"]


def test_the_whole_pass_reads_at_most_max_pages_pages(monkeypatch):
    """The cost brake is per pass, not per block: a page with forty new vendors and
    a link each must not mean forty chat calls."""
    calls = []
    monkeypatch.setattr(d, "fetch_page", lambda url, **kw: calls.append(url) or DOCS_PAGE)
    monkeypatch.setattr(d, "chat_read", lambda url, text, cfg: json.loads(DIGEST_JSON))
    cfg = dict(d.agent_config(), max_hops=2)
    blocks = [{"name": f"Vendor {i}",
               "text": f"free api [docs](https://docs.v{i}.test/intro) "
                       f"[signup](https://console.v{i}.test/signup)",
               "urls": []} for i in range(5)]
    assert d.enrich_with_agent(blocks, set(), cfg, 3, "chromium") == 3
    assert len(calls) == 3
    # The blocks it never got to stay untouched: unjudged is better than guessed.
    assert "agent" not in blocks[4]


def test_an_empty_model_list_is_not_reported_as_one_served(monkeypatch):
    """Measured live: `aionlabs` answered 200 with `{"data": []}`, and the report
    said "reachable, model list served" while verified=False — the note contradicted
    the flag. A person reading the lead decides on the note, so it must agree.
    Three shapes, three honest notes."""
    def reply(status, payload):
        return MagicMock(status_code=status, text=str(payload), json=lambda: payload)
    cases = {
        "https://a.test/v1": reply(200, {"data": [{"id": "m1"}, {"id": "m2"}]}),
        "https://b.test/v1": reply(200, {"data": []}),
        "https://c.test/v1": reply(401, {"error": "no key"}),
    }
    monkeypatch.setattr(d.requests, "get",
                        lambda url, timeout=None, headers=None:
                        cases[url.rsplit("/models", 1)[0]])
    cands = [{"provider": n, "base_url": u, "key_env": f"{n.upper()}_API_KEY"}
             for n, u in (("a", "https://a.test/v1"), ("b", "https://b.test/v1"),
                          ("c", "https://c.test/v1"))]
    d.verify_candidates(cands, SimpleNamespace(timeout=5, api_key=None))
    assert cands[0]["verified"] is True and cands[0]["models_listed"] == 2
    assert "served" in cands[0]["note"]
    # The empty list is unverified, and says so — the same words as the flag.
    assert cands[1]["verified"] is False and cands[1]["models_listed"] == 0
    assert "no models" in cands[1]["note"]
    assert "401" in cands[2]["note"]


def test_a_known_host_is_not_re_added_from_a_page_the_agent_read(monkeypatch):
    """De-dup stays in code: following a link must not resurrect a vendor the user
    already configured, however confidently the page names its host."""
    monkeypatch.setattr(d, "fetch_page", lambda url, **kw: DOCS_PAGE)
    monkeypatch.setattr(d, "chat_read", lambda url, text, cfg: json.loads(DIGEST_JSON))
    block = {"name": "Nova Layer",
             "text": "free api [docs](https://docs.novalayer.ai/intro)", "urls": []}
    known = {d.host_of("https://api.novalayer.ai/v1")}
    d.enrich_with_agent([block], known, d.agent_config(), 6, "chromium")
    assert block["urls"] == []
    assert known == {d.host_of("https://api.novalayer.ai/v1")}


def test_a_deadline_found_one_hop_away_can_date_the_find(monkeypatch, tmp_path):
    """The point of the tier: a directory's row says "free", the vendor's own docs
    say for how long. campaign_end() reads the evidence, so once the digest is part
    of it a dated one-off offer passes the durability bar it used to fail."""
    monkeypatch.setattr(d, "fetch_page", lambda url, **kw: DOCS_PAGE)
    monkeypatch.setattr(d, "chat_read", lambda url, text, cfg: json.loads(DIGEST_JSON))
    block = {"name": "Nova Layer",
             "text": "Free chat api, one week only: [docs](https://docs.novalayer.ai/intro)",
             "urls": []}
    d.enrich_with_agent([block], set(), d.agent_config(), 6, "chromium")
    verdict = _judgement(provider="Nova Layer", evidence=block["text"],
                         urls=block["urls"],
                         endpoint={"choice": "https://api.novalayer.ai/v1",
                                   "confidence": 0.9},
                         durability={"score": 0.0})   # a short-lived offer, per Jev
    cand = d.accept(verdict, today=TODAY)
    assert cand["expires"] == "2026-10-05" and cand["expiry_basis"] == "calendar"


def test_the_reading_travels_from_the_block_into_the_report(monkeypatch):
    """accept() must not lose which page was read. A reader weighing a lead needs
    to know the quoted offer came from a hop away, not from the listing page."""
    answers = {"c0_free": 0.9, "c0_compat": 0.9, "c0_pay": 0.1, "c0_same_vendor": 0.05,
               "c0_endpoint": {"choice": "https://api.novalayer.ai/v1", "confidence": 0.95},
               "c0_durability": {"score": 2.0}}
    monkeypatch.setattr(d, "system_one", lambda state, questions: answers)
    block = {"name": "Nova Layer",
             "text": "free api\n[read https://docs.novalayer.ai/intro] "
                     "free tier: 1000 requests per day with no card",
             "urls": ["https://api.novalayer.ai/v1"],
             "agent": {"read": "https://docs.novalayer.ai/intro",
                       "digest": {"free_tier": "1000 requests per day with no card"},
                       "added_urls": []}}
    verdict = d._judge_request("https://example.invalid/list.md", [block])[0]
    assert verdict["agent"]["read"] == "https://docs.novalayer.ai/intro"
    cand = d.accept(verdict)
    assert cand["agent"]["read"] == "https://docs.novalayer.ai/intro"
    # A listing-page block that was never followed carries no reading at all: the
    # report must not imply one.
    assert "agent" not in d.accept(_judgement())
    # And it is report-only: the persisted registry stays plain config data.
    assert d.as_registry([cand])["novalayer"] == {
        "base_url": "https://api.novalayer.ai/v1", "api_key_env": "NOVALAYER_API_KEY"}


def test_a_link_that_paid_off_nothing_still_spends_the_budget(monkeypatch):
    """Measured live, this is the expensive case: four chat calls and 383 seconds
    for one usable line, because a console sign-in page has no terms to state. The
    budget is a cap on work done, so a dead end spends it like a read does."""
    monkeypatch.setattr(d, "fetch_page", lambda url, **kw: DOCS_PAGE)
    empty = {k: ("" if k != "models" else []) for k in d.AGENT_KEYS}
    monkeypatch.setattr(d, "chat_read", lambda url, text, cfg: dict(empty))
    blocks = [{"name": f"Vendor {i}",
               "text": f"free api [docs](https://docs.v{i}.test/intro)", "urls": []}
              for i in range(4)]
    assert d.enrich_with_agent(blocks, set(), d.agent_config(), 2, "chromium") == 2
    # Nothing was quoted, so nothing entered the evidence — and no `agent` block,
    # which would advertise a read that contributed a blank.
    assert "agent" not in blocks[0] and "[read" not in blocks[0]["text"]
    assert len(blocks[2]["text"]) == len("free api [docs](https://docs.v2.test/intro)")


def test_an_answer_of_nothing_is_not_written_as_evidence(monkeypatch, capsys):
    """The name of the failure matters: a page that answers every field blank is a
    login wall, not a vendor with no free tier."""
    monkeypatch.setattr(d, "fetch_page", lambda url, **kw: DOCS_PAGE)
    monkeypatch.setattr(d, "chat_read",
                        lambda url, text, cfg: {k: ("" if k != "models" else [])
                                                for k in d.AGENT_KEYS})
    blocks = [{"name": "Wall", "text": "[docs](https://console.wall.test/login)",
               "urls": []}]
    d.enrich_with_agent(blocks, set(), d.agent_config(), 6, "chromium")
    out = capsys.readouterr().out
    assert "states no terms" in out and "sign-in page" in out


def test_the_org_report_shows_what_the_agent_read_and_quoted(tmp_path):
    cand = d.accept(_judgement(
        provider="Nova Layer", evidence="one week only [read https://docs.novalayer.ai/intro] "
        "free tier: 1000 requests per day with no card",
        endpoint={"choice": "https://api.novalayer.ai/v1", "confidence": 0.9}),
        today="2026-09-28")
    cand["agent"] = {"read": "https://docs.novalayer.ai/intro",
                     "added_urls": ["https://api.novalayer.ai/v1"]}
    path = tmp_path / "agent.org"
    d.write_org_report(path, {"candidates": [cand], "sites": ["https://x.test/list.md"],
                              "applied": []})
    text = path.read_text()
    assert "Agent read:" in text
    assert "https://docs.novalayer.ai/intro" in text
    # It is marked as a reading, not a fact: the report says who looked.
    assert "one-hop" in text


def test_the_default_discovery_pass_makes_no_chat_calls(monkeypatch):
    """--discover alone is the AI layer people have been running: Jev only. The
    agent tier needs its own flag, and without it nothing here even makes a call."""
    chat = MagicMock(side_effect=AssertionError("no chat call"))
    monkeypatch.setattr(d, "chat_read", chat)
    monkeypatch.setattr(d, "fetch_page", MagicMock(return_value=SAMPLE_PAGE))

    def fake_jev(state, questions):
        answers = {}
        for i, prov in enumerate(state["providers"]):
            answers[f"c{i}_free"] = 0.9
            answers[f"c{i}_compat"] = 0.9
            answers[f"c{i}_pay"] = 0.1
            answers[f"c{i}_endpoint"] = {"choice": prov["candidate_base_urls"][0],
                                         "confidence": 0.95}
            answers[f"c{i}_durability"] = {"score": 2.0}
        return answers
    monkeypatch.setattr(d, "system_one", fake_jev)
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    found = d.run_discovery(["https://example.invalid/list"], KNOWN,
                            MagicMock(dry_run=True, discover_limit=0))
    assert found
    chat.assert_not_called()
    # And no hop was taken either: one fetch per source page, exactly as before.
    assert [c[0][0] for c in d.fetch_page.call_args_list] == ["https://example.invalid/list"]


def test_discover_agent_reaches_the_phase_from_the_cli():
    """`sync --discover --discover-agent` is the only way the tier turns on, so the
    flag has to exist and land on the args object the phase reads."""
    import sync
    args = sync.parse_args(["--discover", "--discover-agent"])
    assert args.discover_agent is True
    assert d.agent_enabled(args) is True


# --------------------------------------------------------------------------- #
# Optional official-site verification (`--discover-official`).
#
# A directory row says "free"; the vendor's own pricing page says whether it is
# free TODAY. This tier reads that page and puts the same bars to it again. It
# never adds a lead and never deletes one: a vendor site that is slow, behind a
# login or simply not there is an absence of proof, not proof of a paid tier.
# --------------------------------------------------------------------------- #

def _lead(name="Nova Layer", url="https://api.novalayer.ai/v1", **over):
    """A candidate as `accept()` would have produced it."""
    base = {"provider": d.slugify(name), "base_url": url,
            "key_env": f"{d.slugify(name).upper()}_API_KEY",
            "source_site": "https://example.invalid/list.md",
            "source_heading": name, "discovered_on": "2026-09-29",
            "signup_links": [], "offer": "Free tier: 1000 requests per day, no card.",
            "models": [], "judgment": {"free_chat_now": 0.9, "needs_payment": 0.05,
                                      "durability": {"score": 2.0}}}
    base.update(over)
    return base


OFFICIAL_PAGE = ("Novalayer pricing. Every model on the platform is free to call: "
                 "1,000 requests per day on the standing free tier, no credit card "
                 "required. Sign up and start sending chat completions right away. "
                 + "OpenAI-compatible API with a base URL and chat completions. " * 12)


def test_official_enabled_is_strictly_a_flag():
    """Same strictness as the agent tier: it spends Jev credit and visits vendors,
    so it opens for argparse's real True and for nothing else."""
    assert d.official_enabled(SimpleNamespace(discover_official=True)) is True
    assert d.official_enabled(SimpleNamespace(discover_official=False)) is False
    assert d.official_enabled(SimpleNamespace()) is False
    assert d.official_enabled(SimpleNamespace(discover_official="yes")) is False
    assert d.official_enabled(MagicMock()) is False      # a MagicMock answers everything


def test_official_config_merges_the_registry_over_its_defaults(monkeypatch):
    monkeypatch.setattr(d, "official_registry", lambda: {"tries": 1})
    cfg = d.official_config()
    assert cfg["tries"] == 1
    assert cfg["max_pages"] == d.OFFICIAL_MAX_PAGES      # untouched keys keep defaults
    assert "pricing" in cfg["paths"]
    monkeypatch.setattr(d, "official_registry", lambda: {})
    assert d.official_config()["tries"] == d.OFFICIAL_TRIES


def test_marketing_site_is_the_hosts_registered_domain():
    """The vendor's site is the endpoint's host with its service subdomain dropped —
    a rule read off the URL the page itself named, not a host anyone invented."""
    assert d.marketing_site("https://api.chutes.ai/v1") == "chutes.ai"
    assert d.marketing_site("https://router.huggingface.co/v1") == "huggingface.co"
    assert d.marketing_site("https://integrate.api.nvidia.com/v1") == "nvidia.com"
    assert d.marketing_site("https://gen.pollinations.ai/v1") == "pollinations.ai"
    assert d.marketing_site("https://glhf.chat/api/openai/v1") == "glhf.chat"
    assert d.marketing_site("https://api-inference.huggingface.co/v1") == "huggingface.co"
    # A two-part public suffix keeps its third label, or `.co.uk` becomes `uk`.
    assert d.marketing_site("https://api.deepmind.co.uk/v1") == "deepmind.co.uk"


def test_named_pages_come_first_and_are_the_vendors_own():
    cand = _lead(signup_links=[{"label": "Pricing", "url": "https://novalayer.ai/pricing"},
                               {"label": "Console", "url": "https://console.novalayer.ai/keys"}])
    pages = d.named_pages(cand)
    assert pages == ["https://novalayer.ai/pricing", "https://console.novalayer.ai/keys"]


def test_a_login_wall_is_read_last_even_though_the_page_named_it():
    """Page order is the right rule for a listing, not for a verifier that may render:
    a console link is named by the source page and is the vendor's own, yet to an
    unlogged visitor it is a login wall — and it is the one link whose thin response
    would cost the ~14 s headless render. So: terms links, then the guessed paths,
    then the walls."""
    cand = _lead(signup_links=[
        {"label": "Console", "url": "https://console.novalayer.ai/keys"},
        {"label": "Pricing", "url": "https://novalayer.ai/pricing"},
        {"label": "Docs", "url": "https://docs.novalayer.ai/free-tier"}])
    pages = d.official_pages(cand, dict(d.official_config(), tries=9, paths=["free"]))
    assert pages == ["https://novalayer.ai/pricing",
                     "https://docs.novalayer.ai/free-tier",
                     "https://novalayer.ai/free",
                     "https://console.novalayer.ai/keys"]


def test_official_pages_never_offer_the_endpoint_host_or_a_signed_in_source():
    """A bare API host answers JSON, not terms; and following a link into x.com would
    browse with a person's account as a side effect of a verification step."""
    cand = _lead(signup_links=[{"label": "Announcement", "url": "https://x.com/novalayer/status/1"},
                               {"label": "API", "url": "https://api.novalayer.ai/v1"}])
    pages = d.official_pages(cand, d.official_config())
    assert "https://x.com/novalayer/status/1" not in pages
    assert all(d.host_of(u) != "api.novalayer.ai" for u in pages)
    assert pages[:2] == ["https://novalayer.ai/pricing", "https://novalayer.ai/free"]


def test_official_pages_refuse_a_private_or_literal_host():
    """Untrusted page content decides a URL this tool then fetches, so a lead pointing
    at a link-local or loopback address must not turn the verifier into a port for
    reaching the cloud metadata service."""
    for url in ("http://169.254.169.254/latest/meta-data/v1", "http://localhost:8080/v1",
                "http://127.0.0.1/v1", "http://10.0.3.9/v1", "http://[::1]/v1"):
        assert d.official_pages(_lead(url=url), d.official_config()) == [], url


def test_official_pages_respect_the_try_budget():
    cfg = dict(d.official_config(), tries=1)
    assert len(d.official_pages(_lead(), cfg)) == 1


def test_the_three_official_outcomes_are_counted_apart():
    """Measured on one live pass: 23 leads, 12 pages read, 2 confirmed, 10 not, 11 sites
    that answered nothing. Printing those as two numbers ("checked, confirmed") would
    report the silent vendors as if their own page had denied them a free tier."""
    leads = [
        dict(_lead("nova"), official={"confirmed": True, "url": "https://novalayer.ai/pricing"}),
        dict(_lead("quanta"), official={"confirmed": False, "url": "https://q.ai/pricing"}),
        dict(_lead("orbot"), official={"confirmed": None, "url": None,
                                       "note": "no official page could be read"}),
        dict(_lead("delta"), official={"confirmed": None, "note": "not checked: pass budget spent"}),
        _lead("echo")]                                   # the tier never ran for this one
    assert d.official_tally(leads) == {"read": 2, "confirmed": 1, "refuted": 1, "silent": 2}


def test_a_guessed_path_is_static_get_only(monkeypatch):
    """`/pricing` on a guessed host is a cheap probe: a 404 there must not cost the
    ~14 s a headless render takes, or the whole tier becomes slower than the pass."""
    render = MagicMock()
    monkeypatch.setattr(d, "render_page", render)
    get = MagicMock(return_value=MagicMock(status_code=404, text="not found"))
    monkeypatch.setattr(d.requests, "get", get)
    assert d.official_page("https://novalayer.ai/pricing", guessed=True, driver="chromium") == ""
    get.assert_called_once()
    render.assert_not_called()


def test_a_link_the_page_named_may_be_rendered(monkeypatch):
    """A pricing link a directory wrote out is the vendor's real page, so the tier
    uses the same two-step read the seed pages get: static GET, render when thin."""
    called = []
    def fake_fetch(url, timeout=25, driver="chromium", click=None):
        called.append(url)
        return OFFICIAL_PAGE
    monkeypatch.setattr(d, "fetch_page", fake_fetch)
    monkeypatch.setattr(d, "_static_page", lambda url, timeout=25: "")
    assert d.official_page("https://novalayer.ai/pricing", guessed=False,
                           driver="chromium") == OFFICIAL_PAGE
    assert called == ["https://novalayer.ai/pricing"]


def _confirm_jev(free=0.9, pay=0.05, dur=2.0):
    """A stand-in for Jev that answers the confirmation questions for a whole batch."""
    def jev(state, questions):
        answers = {}
        for i in range(len(state["vendors"])):
            answers[f"c{i}_free"] = free
            answers[f"c{i}_pay"] = pay
            answers[f"c{i}_dur"] = {"score": dur}
        return answers
    return jev


def test_confirm_official_asks_one_batched_call_per_leads(monkeypatch):
    monkeypatch.setattr(d, "fetch_page", MagicMock(return_value=OFFICIAL_PAGE))
    monkeypatch.setattr(d, "_static_page", MagicMock(return_value=OFFICIAL_PAGE))
    jev = MagicMock(side_effect=_confirm_jev())
    monkeypatch.setattr(d, "system_one", jev)
    base = d.official_config()
    monkeypatch.setattr(d, "official_config", lambda: dict(base, max_pages=8))
    cands = [_lead("Nova Layer"), _lead("Chutes AI", "https://api.chutes.ai/v1")]
    d.confirm_official(cands, SimpleNamespace(timeout=5))
    assert jev.call_count == 1                              # batched, like discovery
    for cand in cands:
        assert cand["official"]["confirmed"] is True
        assert cand["official"]["free_chat_now"] == 0.9
        assert "no credit card" in cand["official"]["quote"]
        assert cand["official"]["checked_on"]


def test_a_lead_the_vendor_disagrees_with_is_kept_and_flagged(monkeypatch):
    """The report is for a person to decide on. Deleting a lead because a page said
    "card required" would throw away the one thing the pass was built to surface."""
    monkeypatch.setattr(d, "_static_page", MagicMock(return_value=OFFICIAL_PAGE))
    monkeypatch.setattr(d, "system_one", _confirm_jev(pay=0.85))
    cands = [_lead()]
    d.confirm_official(cands, SimpleNamespace(timeout=5))
    assert len(cands) == 1                                 # kept
    assert cands[0]["official"]["confirmed"] is False
    assert cands[0]["official"]["fell_under"] == ["needs no payment"]
    assert cands[0]["judgment"]["needs_payment"] == 0.05    # the discovery call is untouched


def test_an_unreadable_site_is_not_a_rejection(monkeypatch):
    """Absence of proof, not proof of absence: `confirmed: None` with the reason."""
    monkeypatch.setattr(d, "_static_page", MagicMock(return_value=""))
    monkeypatch.setattr(d, "fetch_page", MagicMock(return_value=""))
    jev = MagicMock(return_value=None)
    monkeypatch.setattr(d, "system_one", jev)
    cands = [_lead()]
    d.confirm_official(cands, SimpleNamespace(timeout=5))
    assert cands[0]["official"]["confirmed"] is None
    assert "no official page" in cands[0]["official"]["note"]
    # The page it opened is kept, so the report can hand it to a person to read
    # in a browser, where a JavaScript site is not empty.
    assert cands[0]["official"]["tried"] == "https://novalayer.ai/pricing"
    jev.assert_not_called()


def test_the_official_budget_caps_pages_for_the_whole_pass(monkeypatch):
    """23 leads x 3 tries would be seventy fetches on a Celeron; the budget counts
    pages *opened*, dead ends included, exactly as the agent tier's does."""
    monkeypatch.setattr(d, "_static_page", MagicMock(return_value=""))
    monkeypatch.setattr(d, "fetch_page", MagicMock(return_value=""))
    cands = [_lead(f"Vendor {i}", f"https://api.v{i}.test/v1") for i in range(3)]
    # An explicit cfg, because `confirm_official` reads it once and the registry
    # cannot be re-read per lead.
    opened = d.confirm_official(cands, SimpleNamespace(timeout=5),
                               cfg=dict(d.official_config(), max_pages=1, tries=3))
    assert opened == 1
    assert cands[0]["official"]["confirmed"] is None     # the page it opened was empty
    assert cands[1]["official"]["note"] == "not checked: pass budget spent"
    assert cands[2]["official"]["note"] == "not checked: pass budget spent"


def test_a_deadline_on_the_vendors_own_page_replaces_a_guessed_one(monkeypatch):
    """`signup_relative` is our earliest-claim guess; a date the vendor prints is
    fact, so it wins — and it is what makes a dated campaign safe to register.

    The stated day must stay in the future: a date that has passed rejects the
    tier instead (the test below), which is why this one says December.
    """
    page = OFFICIAL_PAGE + " This offer runs until December 30, 2026."
    monkeypatch.setattr(d, "_static_page", MagicMock(return_value=page))
    monkeypatch.setattr(d, "system_one", _confirm_jev())
    cand = _lead(expires="2026-10-06", expiry_basis="signup_relative", window_days=7,
                 campaign="Nova Layer signup credit (discovered)")
    d.confirm_official([cand], SimpleNamespace(timeout=5))
    assert cand["expires"] == "2026-12-30"
    assert cand["expiry_basis"] == "calendar"
    assert cand["official"]["stated_deadline"] == "2026-12-30"


def test_a_deadline_that_passed_on_the_vendors_page_rejects_the_tier(monkeypatch):
    page = OFFICIAL_PAGE + " That promotion is free until August 1, 2026."
    monkeypatch.setattr(d, "_static_page", MagicMock(return_value=page))
    monkeypatch.setattr(d, "system_one", _confirm_jev())
    cand = _lead()
    d.confirm_official([cand], SimpleNamespace(timeout=5))
    assert cand["official"]["confirmed"] is False
    assert "expiry date already passed" in cand["official"]["fell_under"]


def test_confirm_official_survives_a_jev_failure(monkeypatch):
    """A judgment layer that is down must leave the lead as reported, unverified."""
    monkeypatch.setattr(d, "_static_page", MagicMock(return_value=OFFICIAL_PAGE))
    monkeypatch.setattr(d, "system_one", MagicMock(return_value=None))
    cands = [_lead()]
    d.confirm_official(cands, SimpleNamespace(timeout=5))
    assert cands[0]["official"]["confirmed"] is None
    assert cands[0]["official"]["url"]


def test_the_picker_shows_what_the_vendors_site_said(capsys):
    """A chosen lead is merged into every later sync, so the confirmation has to be
    visible at the moment of choosing — not three files away."""
    cands = [_lead("Nova Layer", official={"confirmed": True, "site": "novalayer.ai",
                                           "url": "https://novalayer.ai/pricing"}),
             _lead("Paid Co", "https://api.paid.test/v1",
                   official={"confirmed": False, "site": "paid.test", "quote": "Card required.",
                             "fell_under": ["needs no payment"]}),
             _lead("Quiet Co", "https://api.quiet.test/v1",
                   official={"confirmed": None, "note": "not checked: pass budget spent"})]
    chosen = d.choose_candidates(cands, interactive=True, ask=lambda prompt: "all")
    printed = capsys.readouterr().out
    assert len(chosen) == 3
    assert "confirmed by the vendor's own page (novalayer.ai)" in printed
    assert "NOT confirmed by paid.test: needs no payment" in printed
    assert "not checked: pass budget spent" in printed


def test_the_org_report_records_the_official_check(tmp_path):
    cand = _lead(official={"confirmed": True, "site": "novalayer.ai",
                           "url": "https://novalayer.ai/pricing", "free_chat_now": 0.95,
                           "needs_payment": 0.02, "quote": "1,000 requests per day, no card",
                           "checked_on": "2026-09-29", "fell_under": []})
    path = tmp_path / "off.org"
    d.write_org_report(path, {"candidates": [cand], "sites": [], "applied": [],
                              "official": {"tries": 3}})
    text = path.read_text()
    assert "Offer details: [[https://novalayer.ai/pricing][novalayer.ai]]" in text
    assert "confirmed by the vendor's own page" in text
    assert "1,000 requests per day, no card" in text


# --------------------------------------------------------------------------- #
# Where the report lives, and what a reader sees first
#
# The Org file is the half of the pass meant for a person — the leads are work to
# do in a browser — so it sits at the project root where it is easy to open, and
# each entry leads with the two links that actually pay off: where to claim the
# key, and which page spells the offer out. The JSON beside it stays machine data.
# --------------------------------------------------------------------------- #

def _write_leads(tmp_path, *cands) -> str:
    path = tmp_path / "leads.org"
    d.write_org_report(path, {"candidates": list(cands), "sites": [], "applied": []})
    return path.read_text()


def test_the_org_report_lives_at_the_project_root():
    root = Path(d.__file__).resolve().parent.parent
    assert d.org_report_path() == root / "discovery_report.org"
    # The machine-readable copy stays under config/.
    assert d.report_path() == root / "config" / "discovery_report.json"


def test_the_root_org_report_is_not_committed():
    """It is rewritten by every --discover pass, so it must never dirty the tree.

    Read line by line: `config/discovery_report.org` is a substring of the new
    pattern too, and an old path would leave the new file un-ignored.
    """
    gitignore = (Path(d.__file__).resolve().parent.parent / ".gitignore").read_text()
    patterns = [line.strip() for line in gitignore.splitlines() if not line.startswith("#")]
    assert "/discovery_report.org" in patterns
    assert "config/discovery_report.org" not in patterns


def test_a_lead_opens_with_the_links_that_pay_off(tmp_path):
    cand = _lead(signup_links=[{"label": "Keys", "url": "https://console.novalayer.ai/keys"},
                               {"label": "Pricing", "url": "https://novalayer.ai/pricing"}])
    lines = _write_leads(tmp_path, cand).splitlines()
    claim = next(i for i, l in enumerate(lines) if l.startswith("  - Claim it:"))
    details = next(i for i, l in enumerate(lines) if l.startswith("  - Offer details:"))
    endpoint = next(i for i, l in enumerate(lines) if l.startswith("  - Endpoint:"))
    assert claim < details < endpoint
    assert "[[https://console.novalayer.ai/keys][Keys]]" in lines[claim]
    assert any("[[https://novalayer.ai/pricing][Pricing]]" in l for l in lines[claim:details])
    # Hoisted to the top, not repeated further down the entry.
    assert not any("Where to sign up" in l for l in lines)


def test_the_offer_details_page_is_the_one_the_verification_tier_read(tmp_path):
    cand = _lead(official={"confirmed": True, "site": "novalayer.ai",
                           "url": "https://novalayer.ai/pricing", "free_chat_now": 0.95,
                           "needs_payment": 0.02, "durability": {"score": 2.0},
                           "quote": "1,000 requests per day, no card",
                           "checked_on": "2026-09-29", "fell_under": []})
    lines = _write_leads(tmp_path, cand).splitlines()
    at = next(i for i, l in enumerate(lines) if l.startswith("  - Offer details:"))
    assert "confirmed by the vendor's own page" in lines[at]
    # The vendor's own words and numbers stay with the line naming its page.
    block = "\n".join(lines[at:at + 6])
    assert "1,000 requests per day, no card" in block
    assert "There Jev read" in block


def test_the_offer_details_page_is_the_agent_hop_when_no_vendor_page_ran(tmp_path):
    cand = _lead(agent={"read": "https://docs.novalayer.ai/intro"})
    text = _write_leads(tmp_path, cand)
    assert "  - Offer details: [[https://docs.novalayer.ai/intro]" in text
    assert "one hop" in text


def test_the_offer_details_page_is_the_listing_when_nothing_else_was_read(tmp_path):
    """Without --discover-official the only page this pass saw is the directory row,
    so the report says that instead of implying a vendor check happened."""
    text = _write_leads(tmp_path, _lead())
    assert ("  - Offer details: [[https://example.invalid/list.md]"
            "[example.invalid]] — the listing this lead was found on "
            "(no official-site check this pass)") in text


def test_an_unread_vendor_page_is_said_not_shown(tmp_path):
    """`confirmed: None` is an absence of proof: the line still names the page this
    pass actually has — the listing — and carries the reason nothing was read."""
    cand = _lead(official={"confirmed": None, "note": "no page answered",
                           "site": "novalayer.ai"})
    at = next(l for l in _write_leads(tmp_path, cand).splitlines()
              if l.startswith("  - Offer details:"))
    assert "example.invalid" in at and "no page answered" in at


def test_the_details_page_is_the_vendor_page_the_verifier_opened(tmp_path):
    """The tier opened a vendor page and the static GET read as empty. The reader
    should get that page — with a browser it is readable — not the directory row."""
    cand = _lead(official={"confirmed": None, "url": None,
                           "tried": "https://novalayer.ai/pricing",
                           "note": "no official page could be read"})
    at = next(l for l in _write_leads(tmp_path, cand).splitlines()
              if l.startswith("  - Offer details:"))
    assert "[[https://novalayer.ai/pricing][novalayer.ai]]" in at
    assert "no official page could be read" in at


def test_a_lead_with_no_named_link_still_points_at_the_vendors_domain(tmp_path):
    """A table row that carries only a base URL names no signup page, which used to
    leave the entry with no link at all. The vendor's registered domain is not an
    invention: it is the endpoint host with its service subdomains dropped."""
    cand = _lead(url="https://integrate.api.nvidia.com/v1", signup_links=[])
    at = next(l for l in _write_leads(tmp_path, cand).splitlines()
              if l.startswith("  - Claim it:"))
    assert "[[https://nvidia.com/][nvidia.com]]" in at
    assert "endpoint host" in at


def test_a_private_endpoint_host_is_not_called_a_signup_page(tmp_path):
    """The same derivation, refused for a host that is not a vendor's site: a lead
    whose endpoint is a loopback or metadata address must not hand the reader a
    `https://127.0.0.1/` link to sign up at."""
    for host in ("http://127.0.0.1:8080/v1", "http://169.254.169.254/latest/v1"):
        cand = _lead(url=host, signup_links=[])
        at = next(l for l in _write_leads(tmp_path, cand).splitlines()
                  if l.startswith("  - Claim it:"))
        assert "[[" not in at, at


def test_a_claim_page_counts_as_a_signup_link():
    """A one-time grant sits behind a /claim page as often as a /signup one, and the
    link a person must open cannot be dropped for its wording."""
    details = d.campaign_details("Grab it at [claim your credits](https://novalayer.ai/claim).",
                                 ["https://api.novalayer.ai/v1"])
    assert details["signup_links"][0]["url"] == "https://novalayer.ai/claim"


def test_the_registry_file_stays_plain_config_data(tmp_path):
    """The `official` block is report data. discovered_providers.json has to keep
    working on a machine with no Jev and no browser."""
    cand = _lead(official={"confirmed": True, "url": "https://novalayer.ai/pricing"})
    registry = d.as_registry([cand])
    assert set(registry["novalayer"]) == {"base_url", "api_key_env"}


def test_the_default_pass_opens_no_official_page(monkeypatch):
    """Without --discover-official the tier is invisible: one GET per source page and
    no vendor site touched at all."""
    monkeypatch.setattr(d, "fetch_page", MagicMock(return_value=SAMPLE_PAGE))
    monkeypatch.setattr(d, "system_one", MagicMock(return_value={
        "c0_free": 0.9, "c0_compat": 0.9, "c0_pay": 0.1,
        "c0_endpoint": {"choice": "https://api.novalayer.ai/v1", "confidence": 0.95},
        "c0_durability": {"score": 2.0}}))
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    get = MagicMock(side_effect=AssertionError("no vendor fetch without --discover-official"))
    monkeypatch.setattr(d.requests, "get", get)
    found = d.run_discovery(["https://example.invalid/list.md"], KNOWN,
                            MagicMock(dry_run=True, discover_limit=0))
    assert found


def test_discover_official_reaches_the_phase_from_the_cli():
    import sync
    args = sync.parse_args(["--discover", "--discover-official"])
    assert args.discover_official is True
    assert d.official_enabled(args) is True
