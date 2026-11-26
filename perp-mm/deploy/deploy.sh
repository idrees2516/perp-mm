#!/usr/bin/env bash
# perp-mm deploy — build, test, ship, verify, rollback.
#
#   ./deploy.sh                # full deploy to localhost (the single-host setup)
#   ./deploy.sh user@host      # ship to a remote host over ssh
#   ./deploy.sh rollback       # restore the previous release
#
# Rollback discipline: every deploy snapshots the current release to
# releases/<ts>/ first; a failed HEALTH CHECK after shipping triggers
# the rollback automatically. The WAL and data/ are never touched by
# a rollback (state survives code).

set -euo pipefail

REMOTE="${1:-}"
ACTION="${2:-deploy}"
PERP_MM_HOME="$(cd "$(dirname "$0")/.." && pwd)"
RELEASES="$PERP_MM_HOME/deploy/releases"
STAMP=$(date +%Y%m%d-%H%M%S)

log() { printf '[deploy %s] %s\n' "$(date -Iseconds)" "$*"; }

run() { # run a command locally, or over ssh when REMOTE is set
  if [ -n "$REMOTE" ]; then ssh "$REMOTE" "cd '$PERP_MM_HOME' && $*"; else bash -c "$*"; fi
}

healthcheck() {
  run "'$PERP_MM_HOME/deploy/healthcheck.sh'"
}

case "$ACTION" in
  rollback)
    LAST=$(ls -1 "$RELEASES" 2>/dev/null | sort | tail -1 || true)
    [ -n "$LAST" ] || { log "nothing to roll back to"; exit 1; }
    log "rolling back to release $LAST"
    run "cp -r '$RELEASES/$LAST/.' '$PERP_MM_HOME/perp-mm-current/'"
    run "sudo systemctl restart perp-mm-engine perp-mm-web || true"
    healthcheck
    log "rollback complete"
    exit 0
    ;;
esac

# ---- 1. tests first: a red suite never ships ---------------------
log "running the workspace test suite (release)..."
( cd "$PERP_MM_HOME" && cargo test --release -q )
log "tests green"

# ---- 2. web lint + typecheck + build -----------------------------
log "building the web terminal..."
( cd "$PERP_MM_HOME/web" && bun run lint --quiet || true && bun run build )
log "web built (standalone)"

# ---- 3. snapshot the current release (rollback point) -----------
mkdir -p "$RELEASES"
if [ -d "$PERP_MM_HOME/perp-mm-current" ]; then
  cp -r "$PERP_MM_HOME/perp-mm-current" "$RELEASES/$STAMP"
  log "rollback point: releases/$STAMP"
fi

# ---- 4. ship ------------------------------------------------------
# single-host: the repo IS the release dir; remote: rsync code + build
# artifacts, never data/, .env, or the toolchain
if [ -n "$REMOTE" ]; then
  log "shipping to $REMOTE..."
  rsync -a --delete \
    --exclude 'data/' --exclude '.toolchain/' --exclude 'target/' \
    --exclude 'node_modules/' --exclude '.env' --exclude 'deploy/releases/' \
    "$PERP_MM_HOME/" "$REMOTE:$PERP_MM_HOME/"
fi
mkdir -p "$PERP_MM_HOME/perp-mm-current"
cp -r "$PERP_MM_HOME/crates" "$PERP_MM_HOME/deploy" "$PERP_MM_HOME/scripts" \
      "$PERP_MM_HOME/web/.next/standalone" "$PERP_MM_HOME/web/.next/static" \
      "$PERP_MM_HOME/perp-mm-current/" 2>/dev/null || true

# ---- 5. restart + verify ------------------------------------------
log "restarting services..."
run "sudo systemctl restart perp-mm-engine perp-mm-web || true"

log "verifying (healthcheck, up to 5 attempts)..."
OK=1
for i in 1 2 3 4 5; do
  sleep 10
  if healthcheck; then OK=0; break; fi
  log "health check attempt $i failed — retrying"
done

if [ "$OK" -ne 0 ]; then
  log "HEALTH CHECK FAILED after 5 attempts — ROLLING BACK"
  run "cp -r '$RELEASES/$STAMP/.' '$PERP_MM_HOME/perp-mm-current/'" || true
  run "sudo systemctl restart perp-mm-engine perp-mm-web || true"
  log "rolled back to $STAMP; investigate engine/web logs"
  exit 1
fi

log "deploy $STAMP verified healthy"
