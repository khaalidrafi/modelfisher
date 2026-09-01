#!/usr/bin/env python3
"""Run every provider *_sync.py script, then cross_sync.py last.

Discovers all *_sync.py files in this directory, runs each one (skipping
cross_sync.py and itself), then runs cross_sync.py at the very end to build
the cross-provider virtual models.

Each script's stdout/stderr is STREAMED live to the terminal so you can watch
progress (e.g. "Testing: model -> ✅") as it happens. A failure in one
provider does not stop the others; a summary is printed at the end.

Usage:
    python all_sync.py                                   # each script uses its default config
    python all_sync.py --config config/config.yaml       # forward a specific config path
    python all_sync.py --list                            # preview the run order only
"""

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
CROSS_SYNC = "cross_sync.py"
ALL_SYNC = "all_sync.py"


# --------------------------------------------------------------------------- #
# Discovery + execution
# --------------------------------------------------------------------------- #

def discover_provider_scripts():
    """Return all *_sync.py scripts except cross_sync.py and all_sync.py."""
    scripts = sorted(SCRIPTS_DIR.glob("*_sync.py"))
    return [s for s in scripts if s.name not in (CROSS_SYNC, ALL_SYNC)]


def run_script(script: Path, config_path: Path = None) -> int:
    """Run a single sync script, streaming its output live. Returns exit code.

    The child runs with `python -u` (unbuffered) and inherits our stdout/
    stderr, so its output appears in real time instead of being held until
    the process exits.
    """
    # Flush our own buffers so the header prints before the child's output.
    sys.stdout.flush()
    sys.stderr.flush()

    cmd = [sys.executable, "-u", str(script)]
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])

    # stdout/stderr=None -> inherit ours -> streams straight to the terminal.
    result = subprocess.run(cmd)
    return result.returncode


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Run all provider sync scripts (streaming), then cross_sync.py last.")
    parser.add_argument("--config", type=Path, default=None,
                        help="Path to GoModel config.yaml (forwarded to each script)")
    parser.add_argument("--list", action="store_true",
                        help="Show the run order without executing")
    args = parser.parse_args()

    provider_scripts = discover_provider_scripts()
    cross_script = SCRIPTS_DIR / CROSS_SYNC

    # --- Preview mode ------------------------------------------------------ #
    if args.list:
        print("Run order:")
        for i, s in enumerate(provider_scripts, 1):
            print(f"  {i}. {s.name}")
        if cross_script.exists():
            print(f"  {len(provider_scripts) + 1}. {cross_script.name}  (last)")
        else:
            print("  (cross_sync.py not found — skipped)")
        return

    if not provider_scripts and not cross_script.exists():
        sys.exit("No *_sync.py scripts found in " + str(SCRIPTS_DIR))

    results = []

    print("=" * 70)
    print("GoModel Sync — running provider scripts (streaming output)")
    if args.config:
        print(f"Config: {args.config}")
    print("=" * 70)

    # --- Run each provider sync script ------------------------------------ #
    for script in provider_scripts:
        print(f"\n>>> {script.name}")
        print("-" * 70)
        returncode = run_script(script, args.config)
        ok = returncode == 0
        results.append((script.name, ok))
        if not ok:
            print(f"⚠️  {script.name} exited with code {returncode} (continuing)")

    # --- cross_sync.py always runs last ----------------------------------- #
    if cross_script.exists():
        print(f"\n>>> {cross_script.name}")
        print("-" * 70)
        returncode = run_script(cross_script, args.config)
        results.append((cross_script.name, returncode == 0))
    else:
        print("\n(cross_sync.py not found — skipping cross-provider step)")

    # --- Summary ---------------------------------------------------------- #
    print("\n" + "=" * 70)
    print("SYNC SUMMARY")
    print("=" * 70)
    for name, ok in results:
        print(f"  {'✅' if ok else '❌'} {name}")

    failed = [n for n, ok in results if not ok]
    print("-" * 70)
    if failed:
        print(f"{len(failed)} script(s) failed: {', '.join(failed)}")
        sys.exit(1)
    print("All sync scripts completed successfully. ✅")


if __name__ == "__main__":
    main()
