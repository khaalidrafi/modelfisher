#!/usr/bin/env python3
"""
llmfisher CLI dispatcher.

Entry points (pyproject [project.scripts]):
  llmfisher [sync|agents|benchmarks] [args...]   # multi-command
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
}

USAGE = """usage: llmfisher <command> [args...]

commands:
  sync        full sync (providers + cross-provider VMs + benchmarks + agents)
  agents      agent config sync only
  benchmarks  benchmark sync only

run 'llmfisher <command> --help' for per-command options.
`uv run llmfisher <command>`, `uv run <command>` and the standalone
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
    command = argv[0]
    if command not in COMMANDS:
        print(f"Unknown command: {command}\n")
        print(USAGE)
        sys.exit(1)
    sys.argv = [f"llmfisher {command}"] + argv[1:]
    _run(COMMANDS[command])


def sync_main() -> None:
    sys.argv = ["sync"] + sys.argv[1:]
    _run("sync")


def agents_main() -> None:
    sys.argv = ["agents"] + sys.argv[1:]
    _run("agents")


def benchmarks_main() -> None:
    sys.argv = ["benchmarks"] + sys.argv[1:]
    _run("benchmarks")


if __name__ == "__main__":
    main()
