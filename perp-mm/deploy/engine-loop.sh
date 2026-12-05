#!/usr/bin/env bash
# perp-mm engine loop — the systemd service entrypoint.
#
# One cycle = capture fresh tapes (if a capture interval elapsed) +
# run the paper-session engine + run the prod-stack session that
# feeds the Production tab. Fail-closed: a failed cycle keeps the
# previous snapshots (staleness is surfaced by /api/health, never
# papered over), and the loop never exits on a transient error —
# systemd restarts it only if the loop itself dies.
#
# Env (override in /etc/default/perp-mm):
#   CAPTURE_EVERY_MIN  minutes between tape captures (default: 30)
#   PYTHON             python3 for the capture script
#
# v0.12: the capture script runs in `auto` mode (base-if-needed +
# roll-until-30-min-window + finalize) and covers the perp DEX pair
# too — Hyperliquid (WS trades feed) + Lighter (recentTrades polling,
# auto-skipped on WAF-blocked hosts).

set -uo pipefail

PERP_MM_HOME="${PERP_MM_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
CAPTURE_EVERY_MIN="${CAPTURE_EVERY_MIN:-30}"
CAPTURE_EVERY_S=$(( CAPTURE_EVERY_MIN * 60 ))
PYTHON="${PYTHON:-python3}"
LOG_DIR="${PERP_MM_LOG_DIR:-/var/log/perp-mm}"
mkdir -p "$LOG_DIR" 2>/dev/null || LOG_DIR="$PERP_MM_HOME/logs"
mkdir -p "$LOG_DIR"
cd "$PERP_MM_HOME"

LAST_CAPTURE=0
CYCLE=0

log() { printf '[engine %s] %s\n' "$(date -Iseconds)" "$*"; }

while true; do
  CYCLE=$((CYCLE + 1))
  NOW=$(date +%s)

  # ---- 1. refresh the rolling tape captures ----------------------
  # (auto driver: base-if-no-state, roll toward the >= 30-min window,
  #  finalize when it lands; state persists across invocations)
  if [ $((NOW - LAST_CAPTURE)) -ge "$CAPTURE_EVERY_S" ] && [ -f scripts/capture_live_pairs.py ]; then
    log "cycle $CYCLE: refreshing rolling captures (>= 30 min windows, incl. hyperliquid + lighter)..."
    # shellcheck disable=SC2015
    timeout 1800 "$PYTHON" scripts/capture_live_pairs.py auto 25 >> "$LOG_DIR/capture.log" 2>&1 \
      && LAST_CAPTURE=$NOW \
      || log "capture failed — engine continues on the existing tapes (health shows tape age)"
  fi

  # ---- 1b. fee-tier pins from the latest pairs sweep --------------
  # (sweep verdicts → per-pair maker tier pins; the paper session
  #  quotes only pairs whose edge clears the pinned tier's fee)
  if cargo run --release -q -p prod --example tier_pins >/dev/null 2>&1; then
    log "cycle $CYCLE: tier pins refreshed"
  else
    log "cycle $CYCLE: tier_pins FAILED — paper session falls back to desk tier + fee gate (fail-closed)"
  fi

  # ---- 2. paper-session engine (sim, or OKX demo when keys set) --
  if cargo run --release -q -p prod --example paper_session >/tmp/paper_session.log 2>&1; then
    log "cycle $CYCLE: paper session ok — $(grep 'cycle done' /tmp/paper_session.log | tail -1)"
  else
    log "cycle $CYCLE: paper session FAILED (kept previous session.json)"
  fi

  # ---- 3. prod-stack session (Production tab state) --------------
  if cargo run --release -q -p prod --example prod_stack >/tmp/prod_stack.log 2>&1; then
    log "cycle $CYCLE: prod stack ok"
  else
    log "cycle $CYCLE: prod stack FAILED (kept previous prod_state.json)"
  fi

  sleep 60
done
