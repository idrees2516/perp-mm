# perp-mm deployment & operations

Two supported shapes, both driven by the same artifacts:

| | single host (systemd) | docker compose |
|---|---|---|
| engine | `deploy/systemd/perp-mm-engine.service` → `deploy/engine-loop.sh` | `deploy/Dockerfile.engine` |
| web | `deploy/systemd/perp-mm-web.service` (standalone Next.js) | `deploy/Dockerfile.web` |
| proxy | — | `deploy/Caddyfile` (caddy, TLS) |
| health | `deploy/healthcheck.sh` → `/api/health` | compose healthcheck → `/api/health` |
| deploy | `deploy/deploy.sh [user@host]` (+ `rollback`) | build + `docker compose up -d` |

## Single host (systemd)

```bash
# once: provision the host (Debian/Ubuntu)
sudo useradd -m perp
sudo mkdir -p /opt/perp-mm /var/log/perp-mm && sudo chown -R perp:perp /opt/perp-mm /var/log/perp-mm
# ship the repo (rsync, git clone — never copy .env or data/ by hand)
# build
cd /opt/perp-mm && cargo build --release -p prod --example paper_session -p prod --example prod_stack
cd web && bun install && bun run build

# install services
sudo cp deploy/systemd/*.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now perp-mm-engine perp-mm-web
```

Secrets (OKX demo keys — trade-only scope, the secrets store refuses
withdrawal scope) live in `/etc/default/perp-mm`, mode 0600:

```
OKX_DEMO=1
OKX_API_KEY=...
OKX_API_SECRET=...
OKX_API_PASSPHRASE=
```

Without keys the engine runs the deterministic sim executor — the
same stack, paper fills from the queue-friction model.

## The engine loop

`deploy/engine-loop.sh`, every cycle:

1. refresh rolling tape captures when the 30-minute interval elapsed
   (`scripts/capture_live_pairs.py`, ≥30-minute windows),
2. refresh the fee-tier pins from the latest pairs sweep
   (`tier_pins` example → `data/prod_stack/tier_pins.json`: per pair
   QUOTE / PIN lower tier / WITHDRAW — the fee-tier downgrade applied
   to the loop; fail-closed: no sweep → desk tier + fee gate),
3. run the fee-aware paper-session engine — it reads the tape pair's
   pin: QUOTE/PIN sets the sim's maker fee + the fee gate (a level is
   only quoted when its distance clears 1.25 × the pinned tier's
   per-side maker fee); WITHDRAW pairs run observe-only (no quotes)
   (writes `data/prod_stack/session.json`, `attribution.csv`),
4. run the prod-stack session (writes `data/prod_stack/prod_state.json`,
   `wal.jsonl`).

Fail-closed: a failed step keeps the previous snapshot — staleness is
a health signal, surfaced by `/api/health`, never overwritten with
half-state.

## Health

`GET /api/health` answers, per component: web uptime, engine snapshot
age (fresh / stale / missing), session mode, last kill drill, recon
match. `deploy/healthcheck.sh` maps that to exit codes systemd and
the standby procedure consume: 0 ok, 1 stale engine, 2 web down.

## Deploy & rollback

```bash
./deploy/deploy.sh              # test → build → ship → healthcheck → (auto-rollback on failure)
./deploy/deploy.sh user@host    # same, remote
./deploy/deploy.sh "" rollback  # restore the previous release (state/data untouched)
```

## Cold standby host

The standby runs the same two services with the engine loop paused
(`systemctl stop perp-mm-engine`; the web terminal serves the synced
snapshots read-only). Data sync: rsync `data/` from the primary every
minute (cron) — the WAL journal is append-only JSONL, safe to sync
incrementally.

Promotion procedure (this is `prod::recovery::StandbyPlan`, in code,
order enforced — a step cannot complete before its predecessors):

1. `acquire_promotion_lock` — take the lease (zoo file on shared
   storage / LB config). Split-brain costs more than downtime; lock
   FIRST, always.
2. `confirm_primary_down` — heartbeat silent ≥ TTL (30 s default)
   AND `/api/health` failing from two vantage points.
3. `verify_data_freshness` — the synced WAL copy lag is within
   tolerance (≤ 60 s).
4. `replay_wal` — `OrderManager::recover` over the synced journal
   (the `RecoveryDrill` verifies open orders, positions, sequence
   continuity, and exactly-once on a duplicate fill re-delivery).
5. `reconcile_venues` — orders/positions/balances against the venues
   (recon.rs) before any quote.
6. `shadow_mode` — feeds up, quotes shadowed (no orders leave).
7. `enable_live` — operator sign-off; quoting on.

Drill it monthly: `cargo run --release -p prod --example prod_stack`
ends with the recovery drill result (RTO vs the 30 s target, PASS/FAIL
per check). A drill that cannot run reports FAIL — never a silent
pass.

## Logs

systemd: `/var/log/perp-mm/{engine,web}.log`. The audit trail
(order lifecycle, risk rejects, kill events, recon findings,
operator actions) is the WAL + `data/prod_stack/` JSONL — see
`docs/runbooks.md` for the daily loop.
