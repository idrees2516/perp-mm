# Runbooks — perp-mm production operations

Version 1.0 · 2026-11-26 · owner: the desk on-call rotation

These are the incident procedures for the production-readiness layer
(`crates/prod`). Every procedure maps to a component with a tested
code path; drill the ones marked **[DRILL]** weekly until the muscle
memory exists. The kill-switch drill target: **trigger-to-flat under
5 seconds** (phase-1 exit criterion).

---

## RB-1 · Kill-switch trip (automatic trigger)

**Symptoms**: Production tab shows `KILL SWITCH: TRIPPED` with a
trigger code (`drawdown`, `vol_spike`, `staleness`, `markout`,
`reject_spike`, `recon_drift`, `circuit_breaker`).

**The system already did** (fail-closed, no operator action needed):
1. Stopped quoting — order manager gated, pre-trade gate closed.
2. Demanded cancel-all — escalation ladder with cancel priority in
   the rate governor.
3. Journaled the trip + will journal your clear (audit trail).

**You do**:
1. Identify the trigger code on the Production tab.
2. Triage by code:
   - `drawdown` — check attribution panel: is it one pair (pull that
     pair's policy pin) or the book (halt for the session)?
   - `vol_spike` — check the venue status pages; if the whole market
     spiked, wait for `sigma_fast` to fall under the multiple, then
     clear.
   - `staleness` — go to RB-2. Do NOT clear until the feed is fresh.
   - `markout` — the strategy is being adversely selected. This is a
     POLICY problem: pin the pair to `neutral-ladder` (registry
     rollback) before clearing, or you will be re-tripped.
   - `reject_spike` — go to RB-4 (usually a parameter bug: sizes
     rejected by the pre-trade collar).
   - `recon_drift` — go to RB-3 BEFORE clearing. Never clear a recon
     drift with unexplained orders on the venue.
   - `circuit_breaker` — go to RB-5.
3. Clear: `kill.clear("operator-name", ts)` — the ONLY path back to
   quoting. The system never re-arms itself after an automatic trip.
4. Write the incident line in the desk log (what tripped, what you
   did, what cleared it).

**[DRILL] RB-1D — weekly**: `kill.begin_drill()` → cancel-all path →
`end_drill()`. PASS = under 5 s. Log the drill time on the Production
tab (it grades itself).

---

## RB-2 · Degraded / stale feed

**Symptoms**: watchdog fires `PullQuotes` (feed age beyond budget or
heartbeat silence); alerts key `feed_stale:<venue>:<pair>`.

**The system already did**: quotes for that feed's instruments came
OFF (a stale book is worse than no book — never quote blind), the kill
switch latched if the staleness exceeded its threshold.

**You do**:
1. Check the feed's age on the Production tab (watchdog panel).
2. If a sequence gap fired (`Resnapshot`): the resnapshot already
   pulled a fresh book via REST; verify the feed shows fresh and
   quotes resumed after the resnapshot landed.
3. If heartbeat silence: check the venue status page — WebSocket
   maintenance windows are announced. If maintenance, wait it out with
   quotes off (correct behavior).
4. If the feed recovers and the kill latched: clear once (RB-1). If
   it re-trips on markout after the clear, LEAVE IT DOWN — that is the
   desk telling you the quiet book was hiding adverse selection.
5. If one venue is persistently stale across sessions: open its
   circuit breaker manually and quote the pair on the other venue
   (multi-venue session manager, P2).

---

## RB-3 · Reconciliation drift

**Symptoms**: recon panel shows phantoms/orphans/position or balance
drift; kill trigger `recon_drift`.

**Classes and the safe resolution (already proposed by the system)**:
- **Phantom** (in our journal, not on the venue): mark canceled
  locally — venue truth wins. If phantom count is high, suspect the
  WebSocket fill stream dropped; resync via the REST order sweep.
- **Orphan** (on the venue, not in our journal): **cancel on sight.**
  Never adopt an order you cannot attribute — it may be another desk's
  key or a stuck amend. Investigate AFTER it is flat.
- **Position drift**: halt the instrument (the journal is incomplete —
  every downstream number is suspect) and pull the venue's fill
  history for the gap window. Reconcile fills by ID into the journal.
- **Balance drift**: alert accounting; check the venue statement for
  fees/funding lines the model missed.

**You do**: apply the proposed resolutions (the executor drives them
through the rate governor with cancel priority), then re-run the
recon pass. Only clear the kill when a pass comes back CLEAN.

---

## RB-4 · Order-reject spike

**Symptoms**: kill trigger `reject_spike`; pre-trade panel shows a
reject code dominating (`size`, `collar`, `no_mid`, `position_cap`…).

**Triage by code**:
- `no_mid` — the estimator feed is stale (RB-2); the collar correctly
  refuses to validate without a mid.
- `collar` — strategy asked for a price far from mid: check for a
  stale `d0` parameter or a sigma blowup; if legitimate (huge move),
  the market should re-stabilize before clearing.
- `size`/`position_cap` — sizing model vs limits mismatch; check the
  canary caps vs the strategy's desired lots.
- `venue api rejects` (not pre-trade) — venue-side trouble: check
  rate governor saturation (RB-4 companion below) and the venue
  status page.

**Companion — rate-limit saturation**: if the governor shows repeated
`Denied` + a venue 429 backoff engaged, the governor already shed
orders and protected cancels. After the cooldown, quoting resumes
automatically. If it keeps saturating: the strategy's requote rate is
too high for the venue tier — reduce requote frequency, not the
budgets.

---

## RB-5 · Venue outage (circuit breaker open)

**Symptoms**: circuit panel shows `open` for a venue; consecutive
errors on the order path.

**The system already did**: breaker opened after 5 consecutive
failures, quotes pulled for that venue, kill switch observed it.

**You do**:
1. Confirm on the venue status page (Gate/OKX incidents are usually
   announced; cancel endpoints fail precisely when needed most).
2. The breaker half-opens after 30 s and sends ONE probe (a cheap
   read). If the probe succeeds it closes; if not, it re-opens.
3. If the outage is long: leave the breaker open (manual override),
   journal the decision, and if the pair exists on the second venue,
   quote it there instead.
4. After recovery: run a reconciliation pass (RB-3) BEFORE resuming —
   the venue's view of our orders may have changed during the outage.

---

## RB-6 · Key rotation (credential hygiene)

**Cadence**: every 90 days max (the secrets panel shows `due` at 75,
`overdue` at 90 — overdue blocks the pre-canary checklist).

**Steps**:
1. Create the NEW key on the venue: **trade-only scope, no withdrawal
   permission, ever**; add the desk egress IPs to the allowlist.
2. Stage the new credential in the vault (file mode 0600 — the loader
   refuses group/world-readable files).
3. `secrets.load()` — a withdrawal-scoped key REFUSES to boot; that
   refusal is correct, fix the key on the venue, not the loader.
4. Swap, verify one signed read (account balance), then deactivate the
   old key on the venue.
5. The audit trail records the rotation event (no secret material in
   logs — the redaction layer strips known values).

---

## RB-7 · Policy incident (bad RL policy live)

**Symptoms**: drift monitor verdict `pull_policy`; canary `aborted`;
attribution shows spread capture collapsing while inventory bleeds.

**You do**:
1. The drift monitor already pulled the policy — the pair falls back
   to the pinned version or `neutral-ladder` (an RL policy in
   production only ever nudges geometry, never invents it).
2. Registry rollback if a previous version was healthy:
   `registry.rollback(pair)` — seconds-fast, journaled.
3. Post-mortem with the walk-forward history: which window did it
   pass, and what regime changed? A policy that passed 3 windows and
   still failed live is a REGIME SHIFT finding — document it, feed the
   window into the next training set.
4. Re-promotion only through the walk-forward gate: 3 consecutive
   passing windows. No exceptions, no optimism.

---

## RB-8 · Daily research loop (cron)

The loop: capture (base + roll chunks + finalize) → grade all pairs →
ladder sweep → fee-tier reprice → gate refresh → prod-stack session →
Production tab refresh.

- The capture is chunked and resumable (state on disk) — if a chunk
  dies, re-run `roll` and continue; never restart from scratch.
- Alert on loop failure (the alert manager raises `loop_stall` if the
  manifest timestamp ages beyond 2× the window).
- Every promotion decision cites the walk-forward history, not a
  single window's PnL.

---

## RB-9 · Standby promotion (primary host lost)

The procedure is code, not a wiki page: `prod::recovery::StandbyPlan`
enforces the order (a step cannot complete before its predecessors).
The steps, in order, with the human checks:

1. `acquire_promotion_lock` — take the lease. Split-brain costs more
   than the outage; lock FIRST, even before being sure the primary
   is down.
2. `confirm_primary_down` — heartbeat silent ≥ 30 s AND `/api/health`
   failing from two vantage points (LB + your laptop).
3. `verify_data_freshness` — the rsynced WAL copy lag ≤ 60 s. An
   older copy means trading on stale state: STOP, page the desk lead.
4. `replay_wal` — `OrderManager::recover` over the journal. The
   monthly `prod_stack` drill reports the RTO and every check (open
   orders, positions, sequence continuity, exactly-once on a
   duplicate fill re-delivery).
5. `reconcile_venues` — run recon against the venues BEFORE quoting;
   the venue is the truth, the journal is our claim.
6. `shadow_mode` — feeds up, quotes shadowed. Watch the drift monitor.
7. `enable_live` — operator sign-off. The sign-off is the point where
   a human decides the desk should be quoting again.

Drill monthly: `cargo run --release -p prod --example prod_stack` —
the recovery drill result is in the summary and `prod_state.json`
(verdict, RTO vs the 30 s target, per-check PASS/FAIL, standby
checklist state). A drill that cannot run reports FAIL — never a
silent pass.

## RB-10 · Capital floor breach (venue below working minimum)

The capital desk plans the response automatically; this runbook is
what the operator does when the plan contains an `alert`:

1. Check `/api/production` → capital section: which venue, how far
   below floor, what the reserve and credit rooms are.
2. If the desk reserve can cover it (`top_up` action planned): execute
   the transfer, confirm `on_balance` reflects it, done.
3. If credit was drawn (`borrow` action): margin_used rose — check the
   venue's margin ratio and reduce quoting notional until the draw is
   repaid at the next scheduled sweep.
4. If the action is `alert` (no reserve room, no credit room): the
   venue's quoting is already stopped (`can_quote` fails closed).
   Decide: wire capital in, or retire the venue for the session (the
   session manager fails over to the standby venue for the pair).
5. Never override `can_quote` — it is the floor that keeps a starved
   venue from becoming a stuck-position venue.

## RB-11 · Multi-venue failover observed

The session manager emits `failed_over` / `failback` / `switched` /
`quotes_pulled` events (Production tab → v0.9 panel, and the audit
trail):

- `failed_over` with `breaker_open` or `feed_stale`: the venue went
  dark; quoting moved to the best eligible standby. Nothing to do —
  verify the venue status page, watch the new venue's inventory.
- `quotes_pulled`: EVERY venue ineligible for the pair. Positions
  remain (they live at their venues); decide manually whether to
  unwind through taker orders — that is a desk decision, not an
  automatic one.
- `failback`: the failed venue led the incumbent for 6 consecutive
  health ticks by the margin. Automatic. If you disagree, pin the
  pair to the incumbent venue in the session config.
- The desk position NEVER changes on failover — it is the net across
  venues; the risk layer gates on that number, not a per-venue one.

## RB-12 · Deploy (and rollback)

`deploy/deploy.sh` runs: workspace tests → web build → snapshot the
current release → ship → restart → health check (5 attempts) →
automatic rollback on failure. Manual rollback:
`deploy/deploy.sh "" rollback` — state and WALs are never touched by
a rollback (data survives code). See `deploy/README.md` for the
systemd / docker-compose shapes, the health budget (10 min snapshot
staleness), and the standby provisioning.

## RB-13 · Fee-tier pin change (pair quotes at the wrong tier)

**Symptoms**: Production tab v0.10 panel shows a pair as PIN (needs a
lower tier) or WITHDRAW (no tier clears) while the engine keeps
quoting it — or a QUOTE pair whose edge collapsed after a regime
change (the pin is one 30-min window old).

**The system already did**: the engine loop refreshes
`data/prod_stack/tier_pins.json` from the latest pairs sweep every
cycle; the paper session applies the tape pair's pin (fee gate at the
pinned tier; WITHDRAW = observe-only, zero quotes). Fail-closed: a
missing sweep leaves the previous pins in place and the fee gate on.

**You do**:
1. Confirm the sweep is fresh: the v0.10 panel header shows the pair
   count and the pins file mtime (`data/prod_stack/tier_pins.json`).
   Stale (>1 capture interval): `scripts/capture_live_pairs.py` then
   re-run the sweep; note the sweep CHECKPOINT reuses old rows for
   unchanged pair names — delete
   `data/backtest/live_pairs_partial.tsv` before a full regrade.
2. A pair you WANT to quote shows PIN: the desk tier (1.5 bps maker)
   does not clear its edge. Options: accumulate volume to the vip
   milestone, or open the venue MM-agreement conversation (BD row
   above) for the zero/rebate tiers. Never widen the ladder to fake
   the edge — the gate refuses sub-fee levels by design.
3. A pair shows WITHDRAW: no tier in the six-tier table clears it.
   Leave it observe-only; the sweep re-evaluates every capture.
4. After any tier change lands on the venue, re-run the sweep so the
   pins re-derive from real held-out economics.

---

## Escalation contacts (fill in per desk)

| Role | When | Contact |
|---|---|---|
| On-call (L1) | any automatic kill trip | ___ |
| Desk lead (L2) | drawdown > 50% of limit, recon position drift | ___ |
| Security | key compromise suspicion, unexpected withdrawal-capable key | ___ |
| Venue BD | MM-agreement negotiation, tier changes | ___ |
