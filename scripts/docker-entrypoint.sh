#!/usr/bin/env bash
set -euo pipefail

# --------------------------------------------------------------------------- #
# modelfisher docker entrypoint
#
# Checks a timestamp cache to decide if sync is needed.
#   SYNC_INTERVAL unset/empty  → one-shot sync every boot (no cache check).
#   SYNC_INTERVAL set           → only sync if interval has passed since last.
#
# Examples:
#   SYNC_INTERVAL=1w    # sync at most once every 7 days
#   SYNC_INTERVAL=7d
#   SYNC_INTERVAL=604800 # seconds
#
# The timestamp cache lives at /app/config/.modelfisher_last_sync.
# Gomodel starts after this container exits (one-shot mode).
# --------------------------------------------------------------------------- #

CACHE_FILE="/app/config/.modelfisher_last_sync"
SYNC_BIN="modelfisher"

# Parse interval into seconds.
parse_interval() {
    local raw="$1"
    local num="${raw%%[a-zA-Z]*}"
    local unit="${raw#"$num"}"
    case "$unit" in
        w) echo $(( num * 7 * 24 * 3600 )) ;;
        d) echo $(( num * 24 * 3600 )) ;;
        h) echo $(( num * 3600 )) ;;
        m) echo $(( num * 60 )) ;;
        s|"") echo "$num" ;;
        *) echo "Unknown interval unit: $unit" >&2; exit 1 ;;
    esac
}

# Check if sync is needed based on interval and last sync timestamp.
sync_needed() {
    if [ -z "${SYNC_INTERVAL:-}" ]; then
        return 0  # no interval set → always sync
    fi
    if [ ! -f "$CACHE_FILE" ]; then
        return 0  # no cache → sync needed
    fi
    local last_sync now elapsed
    last_sync=$(cat "$CACHE_FILE" 2>/dev/null || echo 0)
    now=$(date +%s)
    elapsed=$(( now - last_sync ))
    local interval
    interval=$(parse_interval "$SYNC_INTERVAL")
    if [ "$elapsed" -ge "$interval" ]; then
        return 0  # interval passed → sync needed
    fi
    echo "  Skipping: last sync ${elapsed}s ago (interval ${interval}s)"
    return 1
}

# Run sync once; returns its exit code.
#
# The gateway reload is NOT done here any more: scripts/sync.py reloads GoModel
# itself right after it writes config.yaml (see reload_after_write), which covers
# every entry point — this entrypoint, `docker compose run`, a host shell, and
# the --cross-only/--benchmarks paths. Reloading from here as well would ask the
# gateway to re-read its config twice per sync, and the old SIGHUP-over-the-socket
# approach was measured NOT to pick up a new provider.
run_sync() {
    echo "$(date -Iseconds)  Starting modelfisher sync..."
    local rc=0
    $SYNC_BIN sync "$@" || rc=$?
    if [ "$rc" -eq 0 ]; then
        date +%s > "$CACHE_FILE"
        echo "$(date -Iseconds)  Sync completed successfully."
    else
        echo "$(date -Iseconds)  Sync failed (rc=$rc)."
    fi
    return "$rc"
}

# --- entry point ----------------------------------------------------------- #

# Merge SYNC_FLAGS env var with command-line args
FLAGS=()
if [ -n "${SYNC_FLAGS:-}" ]; then
    # shellcheck disable=SC2206
    FLAGS=($SYNC_FLAGS)
fi
FLAGS+=("$@")

if sync_needed; then
    run_sync "${FLAGS[@]}"
fi
