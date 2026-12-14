#!/usr/bin/env python3
"""
modelfisher CLI dispatcher.

Entry points (pyproject [project.scripts]):
  modelfisher [sync|agents|benchmarks] [args...]   # multi-command
  sync [args...]                                 # full sync
  agents [args...]                               # agent config sync
  benchmarks [args...]                           # benchmark sync

The domain modules use flat imports (from providers import ...), so this
dispatcher puts its own directory on sys.path before importing them.
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

COMMANDS = {
    "sync": "sync",
    "agents": "agents",
    "benchmarks": "benchmarks",
    "image": "images",
    "discover-login": "discovery",
}

# Shorthand: `modelfisher discover [args]` == `modelfisher sync --discover [args]`.
# The AI layer is opt-in, so it gets its own verb rather than a default.
ALIASES = {
    "discover": ("sync", ["--discover"]),
}

USAGE = """usage: modelfisher <command> [args...]

commands:
  sync        full sync (providers + cross-provider VMs + benchmarks + agents)
  discover    sync + the OPTIONAL AI discovery pass (free providers/campaigns
              beyond sync_config.py; needs the Jev key in TYPESAFE["api_key_env"])
              extra tiers: --discover-agent reads one docs page per candidate,
              --discover-official re-checks each find on the vendor's own site
  agents      agent config sync only
  benchmarks  benchmark sync only
  image       generate an image with a campaign media model (e.g. Hy Image),
              through the gateway's passthrough route
  discover-login
              open a sign-in page in modelfisher's OWN browser profile, once, so
              discovery can read freebies that sit behind a login (opt-in; the
              default sync never touches a browser identity)

run 'modelfisher <command> --help' for per-command options.
`uv run modelfisher <command>`, `uv run <command>` and the standalone
`uv run python scripts/<module>.py` all work.
"""


def _run(module_name: str) -> None:
    module = __import__(module_name)
    module.main()


def main() -> None:
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return
    command, extra = argv[0], []
    if command in ALIASES:
        command, extra = ALIASES[command]
    if command not in COMMANDS:
        print(f"Unknown command: {command}\n")
        print(USAGE)
        sys.exit(1)
    sys.argv = [f"modelfisher {command}"] + extra + argv[1:]
    _run(COMMANDS[command])


def sync_main() -> None:
    sys.argv = ["sync"] + sys.argv[1:]
    _run("sync")


def discover_main() -> None:
    """`modelfisher discover` / `uv run discover`: sync plus the optional AI pass."""
    sys.argv = ["sync", "--discover"] + sys.argv[1:]
    _run("sync")


def agents_main() -> None:
    sys.argv = ["agents"] + sys.argv[1:]
    _run("agents")


def benchmarks_main() -> None:
    sys.argv = ["benchmarks"] + sys.argv[1:]
    _run("benchmarks")


def image_main() -> None:
    """`modelfisher image` / `uv run image`: one-shot image generation."""
    sys.argv = ["image"] + sys.argv[1:]
    _run("images")


def discover_login_main() -> None:
    """`modelfisher discover-login` / `uv run discover-login`: one-time sign-in."""
    sys.argv = ["discover-login"] + sys.argv[1:]
    _run("discovery")


if __name__ == "__main__":
    main()
