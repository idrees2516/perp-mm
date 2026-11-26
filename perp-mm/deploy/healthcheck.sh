#!/usr/bin/env bash
# perp-mm healthcheck — the ONE script systemd, the LB and the
# standby promotion procedure all ask the same question:
#
#   exit 0  = web answers AND the engine snapshot is fresh
#   exit 1  = web answers but the engine state is STALE
#             (engine loop wedged — page on-call, standby keeps waiting)
#   exit 2  = web does not answer at all (process/port down)
#
# Staleness budget: MAX_STALE_S seconds since prod_state.json's
# mtime (the engine cycle is 60s + runtime; 10 min covers one slow
# capture cycle).

set -uo pipefail
URL="${1:-http://127.0.0.1:3000/api/health}"
STATE="${2:-/opt/perp-mm/data/prod_stack/prod_state.json}"
MAX_STALE_S="${MAX_STALE_S:-600}"

# 1. process-level: the web terminal must answer
if ! curl -fsS --max-time 5 "$URL" >/tmp/perp-mm-health.json 2>/dev/null; then
  echo "CRITICAL: web terminal not answering ($URL)"
  exit 2
fi

# 2. data-level: the engine snapshot must be fresh
if [ ! -f "$STATE" ]; then
  echo "CRITICAL: no engine snapshot at $STATE"
  exit 1
fi
AGE=$(( $(date +%s) - $(stat -c %Y "$STATE") ))
if [ "$AGE" -gt "$MAX_STALE_S" ]; then
  echo "WARN: engine snapshot is ${AGE}s stale (budget ${MAX_STALE_S}s) — engine loop wedged?"
  exit 1
fi

echo "OK: web answering, engine snapshot ${AGE}s old"
exit 0
