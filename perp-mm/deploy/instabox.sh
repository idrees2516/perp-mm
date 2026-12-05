#!/usr/bin/env bash
# perp-mm on InstaBox — bootstrap + supervise the whole desk on a box.
#
# The engine loop (capture -> sweep -> tier pins -> paper session -> prod
# stack) plus the web terminal (Next.js standalone), kept alive by a small
# watchdog loop (no systemd inside a box): every 30 s it restarts whatever
# died, and /api/health answers the liveness question the operator asks.
#
#   deploy/instabox.sh bootstrap   # deps + clone + build (idempotent, ~15 min)
#   deploy/instabox.sh start       # engine loop + web + watchdog (nohup)
#   deploy/instabox.sh status      # processes + health + last log lines
#   deploy/instabox.sh stop        # stop everything
#   deploy/instabox.sh update      # git pull + rebuild + restart
#
# Env:
#   PERP_MM_HOME  repo dir (default /opt/perp-mm, falls back to ~/perp-mm)
#   REPO_URL      git remote (default https://github.com/idrees2516/perp-mm.git)
#   WEB_PORT      web terminal port (default 3000)
#   CAPTURE_EVERY_MIN  minutes between tape captures (default 30)
#
# The engine loop needs: cargo (rustup installed if missing), python3 +
# websocket-client (pip --user installed if missing), curl, git.
# The web needs bun (installed if missing).

set -uo pipefail

PERP_MM_HOME="${PERP_MM_HOME:-/opt/perp-mm}"
[ -d "$PERP_MM_HOME" ] || PERP_MM_HOME="$HOME/perp-mm"
REPO_URL="${REPO_URL:-https://github.com/idrees2516/perp-mm.git}"
WEB_PORT="${WEB_PORT:-3000}"
CAPTURE_EVERY_MIN="${CAPTURE_EVERY_MIN:-30}"
RUN_DIR="$PERP_MM_HOME/.run"
LOG_DIR="${PERP_MM_LOG_DIR:-$PERP_MM_HOME/logs}"

log() { printf '[instabox %s] %s\n' "$(date -Iseconds)" "$*"; }

# ---------------------------------------------------------------- deps
ensure_deps() {
  local pkgs=()
  command -v git >/dev/null || pkgs+=(git)
  command -v curl >/dev/null || pkgs+=(curl)
  command -v python3 >/dev/null || pkgs+=(python3)
  if [ "${#pkgs[@]}" -gt 0 ]; then
    log "apt install: ${pkgs[*]}"
    (sudo apt-get update -qq && sudo apt-get install -y -qq "${pkgs[@]}") \
      || apt-get update -qq && apt-get install -y -qq "${pkgs[@]}" \
      || log "WARN: apt install failed — continuing (some deps may exist)"
  fi
  # rust toolchain (engine build + `cargo run` steps of the loop)
  if ! command -v cargo >/dev/null 2>&1; then
    log "installing rust (rustup, stable, minimal)..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --default-toolchain stable --profile minimal
  fi
  . "$HOME/.cargo/env" 2>/dev/null || true
  # hyperliquid WS capture feed
  if ! python3 -c "import websocket" >/dev/null 2>&1; then
    log "pip install --user websocket-client..."
    python3 -m pip install --user --quiet websocket-client \
      || log "WARN: websocket-client install failed — HL tape capture skips (engine continues)"
  fi
  # bun (web build/runtime)
  if ! command -v bun >/dev/null 2>&1; then
    log "installing bun..."
    curl -fsSL https://bun.sh/install | bash >/dev/null 2>&1 \
      || log "WARN: bun install failed — web terminal disabled (engine still runs)"
  fi
  export PATH="$HOME/.bun/bin:$HOME/.cargo/bin:$PATH"
}

# ---------------------------------------------------------------- clone/build
do_clone() {
  if [ -d "$PERP_MM_HOME/.git" ]; then
    log "repo exists at $PERP_MM_HOME — pulling"
    git -C "$PERP_MM_HOME" pull --ff-only || log "WARN: git pull failed — building what is checked out"
  else
    log "cloning $REPO_URL -> $PERP_MM_HOME"
    mkdir -p "$(dirname "$PERP_MM_HOME")"
    git clone --depth 1 "$REPO_URL" "$PERP_MM_HOME"
  fi
}

do_build() {
  . "$HOME/.cargo/env" 2>/dev/null || true
  export PATH="$HOME/.bun/bin:$HOME/.cargo/bin:$PATH"
  log "cargo build --release (the engine workspace — first build ~10 min)"
  (cd "$PERP_MM_HOME" && cargo build --release --workspace) || { log "FATAL: engine build failed"; return 1; }
  if command -v bun >/dev/null 2>&1; then
    log "building the web terminal (next build)"
    (cd "$PERP_MM_HOME/web" \
      && bun install --frozen-lockfile \
      && (bunx prisma generate || true) \
      && bun run build) || log "WARN: web build failed — engine runs without the terminal"
  else
    log "no bun — web terminal skipped"
  fi
}

# ---------------------------------------------------------------- runtime
start_engine() {
  mkdir -p "$RUN_DIR" "$LOG_DIR"
  if [ -f "$RUN_DIR/engine.pid" ] && kill -0 "$(cat "$RUN_DIR/engine.pid")" 2>/dev/null; then
    log "engine loop already running (pid $(cat "$RUN_DIR/engine.pid"))"
    return
  fi
  . "$HOME/.cargo/env" 2>/dev/null || true
  export PATH="$HOME/.bun/bin:$HOME/.cargo/bin:$PATH"
  export PERP_MM_HOME PERP_MM_LOG_DIR="$LOG_DIR" CAPTURE_EVERY_MIN
  nohup "$PERP_MM_HOME/deploy/engine-loop.sh" >> "$LOG_DIR/engine.log" 2>&1 &
  echo $! > "$RUN_DIR/engine.pid"
  log "engine loop started (pid $(cat "$RUN_DIR/engine.pid")) — capture every ${CAPTURE_EVERY_MIN} min"
}

start_web() {
  command -v bun >/dev/null 2>&1 || { log "no bun — web terminal not started"; return; }
  [ -f "$PERP_MM_HOME/web/.next/standalone/server.js" ] || { log "web not built — skipping"; return; }
  if [ -f "$RUN_DIR/web.pid" ] && kill -0 "$(cat "$RUN_DIR/web.pid")" 2>/dev/null; then
    log "web already running (pid $(cat "$RUN_DIR/web.pid"))"
    return
  fi
  mkdir -p "$RUN_DIR" "$LOG_DIR"
  (cd "$PERP_MM_HOME/web" \
    && PORT="$WEB_PORT" HOSTNAME=0.0.0.0 nohup bun .next/standalone/server.js >> "$LOG_DIR/web.log" 2>&1 & echo $! > "$RUN_DIR/web.pid")
  log "web terminal started (pid $(cat "$RUN_DIR/web.pid")) on :$WEB_PORT"
}

start_watchdog() {
  if [ -f "$RUN_DIR/watchdog.pid" ] && kill -0 "$(cat "$RUN_DIR/watchdog.pid")" 2>/dev/null; then
    log "watchdog already running"
    return
  fi
  mkdir -p "$RUN_DIR"
  nohup bash -c '
    # watchdog: restart whatever died, every 30 s, forever
    while true; do
      sleep 30
      if [ -f "'"$RUN_DIR"'/engine.pid" ] && ! kill -0 "$(cat '"$RUN_DIR"'/engine.pid)" 2>/dev/null; then
        echo "[watchdog $(date -Iseconds)] engine dead — restarting" >> "'"$LOG_DIR"'/watchdog.log"
        rm -f "'"$RUN_DIR"'/engine.pid"
        '"$0"' start-engine >> "'"$LOG_DIR"'/watchdog.log" 2>&1
      fi
      if [ -f "'"$RUN_DIR"'/web.pid" ] && ! kill -0 "$(cat '"$RUN_DIR"'/web.pid)" 2>/dev/null; then
        echo "[watchdog $(date -Iseconds)] web dead — restarting" >> "'"$LOG_DIR"'/watchdog.log"
        rm -f "'"$RUN_DIR"'/web.pid"
        '"$0"' start-web >> "'"$LOG_DIR"'/watchdog.log" 2>&1
      fi
    done
  ' >/dev/null 2>&1 &
  echo $! > "$RUN_DIR/watchdog.pid"
  log "watchdog started (pid $(cat "$RUN_DIR/watchdog.pid"))"
}

cmd_status() {
  for name in engine web watchdog; do
    pid="$(cat "$RUN_DIR/$name.pid" 2>/dev/null || true)"
    if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then
      echo "  $name  : RUNNING (pid $pid)"
    else
      echo "  $name  : DOWN"
    fi
  done
  echo
  echo "health endpoint:"
  curl -fsS --max-time 5 "http://127.0.0.1:$WEB_PORT/api/health" | head -c 600 || echo "(not answering yet)"
  echo
  echo "engine log (last 12 lines):"
  tail -12 "$LOG_DIR/engine.log" 2>/dev/null || true
  echo
  echo "capture log (last 8 lines):"
  tail -8 "$LOG_DIR/capture.log" 2>/dev/null || true
}

cmd_stop() {
  for name in watchdog web engine; do
    pid="$(cat "$RUN_DIR/$name.pid" 2>/dev/null || true)"
    if [ -n "${pid:-}" ] && kill -0 "$pid" 2>/dev/null; then
      # the web pid file points at the wrapper; also sweep the port server
      kill "$pid" 2>/dev/null && log "stopped $name (pid $pid)"
    fi
    rm -f "$RUN_DIR/$name.pid"
  done
  pkill -f ".next/standalone/server.js" 2>/dev/null && log "web server processes swept" || true
  pkill -f "deploy/engine-loop.sh" 2>/dev/null && log "engine loop processes swept" || true
}

cmd_bootstrap() {
  ensure_deps
  do_clone || { log "FATAL: clone failed"; exit 1; }
  do_build || exit 1
  log "bootstrap done — run: deploy/instabox.sh start"
}

cmd_start() {
  ensure_deps >/dev/null 2>&1 || true
  start_engine
  start_web
  start_watchdog
  log "started — status: deploy/instabox.sh status | health: http://127.0.0.1:$WEB_PORT/api/health"
}

cmd_update() {
  cmd_stop
  ensure_deps
  do_clone
  do_build
  cmd_start
}

case "${1:-}" in
  bootstrap)   cmd_bootstrap ;;
  start)       cmd_start ;;
  start-engine) start_engine ;;
  start-web)   start_web ;;
  stop)        cmd_stop ;;
  status)      cmd_status ;;
  update)      cmd_update ;;
  restart)     cmd_update ;;
  *) sed -n '2,26p' "$0"; exit 1 ;;
esac
