# ARCHITECTURE.md

## Data flow

```text
                       ┌──────────────────────────────────────────────┐
                       │                SimVenue                      │
                       │  mid model (GBM / RFSV rough)               │
                       │  MQH-lite book dynamics (LO/CO/MO flows)    │
                       │  our fills: Cox intensity lambda(delta)     │
                       │            + public sweeps (FIFO, queue)    │
                       │  adverse selection, fees, funding, ADL      │
                       └───────┬──────────────────────────┬──────────┘
                     frames   │                          │ venue events
                    (codec)   │                          v
                       ┌──────v──────┐          ┌─────────────────┐
                       │ OrderBook   │          │ RiskEngine      │
                       │ (glass trie │          │ inventory gates │
                       │  + L3 FIFO) │          │ throttle, halts │
                       └──────┬──────┘          │ kill-switch     │
                              │                 └────────┬────────┘
                       ┌──────v───────────────────────────┴─────────┐
                       │            EstimatorStack                 │
                       │  EWMA vol (fast/slow) · LM08 jump flags    │
                       │  Roll+serial spread · micro-price (RLS)   │
                       │  OFI + impact · CLF · RFSV forecast        │
                       └──────┬────────────────────────────────────┘
                              │ MarketState snapshot
                       ┌──────v──────────┐
                       │ QuotingStrategy │  static | as | hjb | queue
                       │                 │  micro  | options (+delta hedge)
                       └──────┬──────────┘
                              │ desired quotes (ticks, lots)
                       ┌──────v──────────┐        ┌──────────────┐
                       │  quote diffing  │───────>│ venue orders │
                       └─────────────────┘        └──────────────┘
                              │
                       ┌──────v──────────┐
                       │ RunMetrics      │  PnL attribution, CSV
                       └─────────────────┘
```

The same frame stream can be driven over a real transport: `SimVenue::
drain_frames()` produces the codec's wire format, and `FeedHandler`
consumes any `Transport` (UDP socket, channel, replay, or the io_uring
reader) into the sequence-validated `DeltaStream`.

## Real-exchange layer (stage 3)

```text
  [xconn]  HttpTransport (curl subprocess | mock) — TLS outside the crate
     ├── Deribit JSON-RPC (public verified live; private deri-hmac
     │   signed, MMP + mass-quote scaffolding)
     ├── Derive v3 path-based JSON-RPC (public verified live; EIP-191/712
     │   session scaffolding via the DeriveSigner trait)
     ├── Paradex REST v1 (markets/orderbook verified live; JWT-stark doc)
     ├── Paradigm DRFQ v2 (HMAC signed, fixture-tested; auth-gated live)
     ├── OKX v5 (public verified live; OK-ACCESS signing fixture-tested)
     ├── Binance eapi (public verified live; SAPI signing)
     └── Aevo REST (ping/markets verified live; EIP-712 doc)

  [engine/examples]  live_deribit   — live book -> AS quoter + dynamic
                     real_backtest — 80k-trade tape replay (consistent
                                     time travel), fee-economics studies
  [rl]  TuneEnv(MarketMaker) -> PPO agent -> TuningScalars
        (spread/skew/size multipliers, clamped 0.5..2.0 safety layer)
```

## The Laya System-1 layer (stage 4)

```text
market state (8 estimator features + venue/sym tokens)
     │ Encoder::forward — ONE state read per decision
     ▼
shared representation r ──┬── regime     (choice · 4 labels)
                          ├── widen      (bool)
                          ├── lean       (bool)
                          ├── toxicity   (score 0..1)
                          ├── inv_press (score 0..1)
                          └── action     (choice · 7 RL actions) ──► prior for PPO
```

`crates/laya` is the distilled core of the Laya System-1 decision
model (open Apache-2.0, convaiinnovations / NandhaKishorM): typed
questions answered in a single forward pass (non-autoregressive —
no decode loop), per-head temperature calibration with a 10-bin
reliability diagram (ECE on every learn), a schema router whose
batch path shares state encodings, and online distillation from
realized transitions (`MarketAdvisor::learn_from_transition` — the
hindsight labels include the inverse-nudge rule: a multiplicative
nudge that hurt points at its opposite).

The RL integration (`crates/rl/src/guided.rs`) wires the answers into
PPO three ways: state augmentation (obs 8 → 15), a `β·conf`
prior-agreement reward term, and the distillation loop itself — the
System-1 sharpens while the policy trains. The browser terminal runs
the numerically parallel TS port (`web/src/lib/laya/layaCore.ts` ↔
`crates/laya`).

Venue roster: 14 adapters in `xconn` (`xconn::venues()`); the web
terminal's Live Exchanges tab polls Hyperliquid / Bitget / Gate live
alongside Deribit / Bybit / OKX / Binance / Paradex and renders the
connectivity matrix (live-verified vs documented-shapes vs
geofenced), with honest per-venue status notes.

## Complexity table

| Operation | Complexity | Notes |
|---|---|---|
| `glass` insert / erase / find | O(13) worst, ~O(1) amortized with cached path | depth bounded by key width, not by n |
| `glass` best bid/ask | O(1) | cached extrema |
| `glass` next/prev (successor) | O(13) | sibling walk with parent pointers |
| `glass` ladder scan (k levels) | O(k · 13) | cached-path jumps between near levels |
| L3 add / cancel | O(1) | intrusive doubly-linked FIFO |
| L3 execute_fifo (sweep) | O(fills) | consumes front of queue |
| codec decode/encode | O(1) per frame | fixed-width layouts |
| estimator tick | O(1) amortized | ring buffers; slow cadences gated |
| rough-vol refresh | O(m³) m≤128 | Gaussian elimination on the conditioning system, every 128 steps |
| HJB solve | O(steps · q_dim) | RK4 over the q-lattice; 300 steps × 41 states ≈ sub-ms |
| HJB quote | O(1) | interpolation of the precomputed policy |
| ADL capped pro-rata | O(n log n) | sort by caps + water-fill |
| queue fill probability | O(1) | closed form `(mu/(mu+nu))^m` |

## The CU (compute-unit) budget

Solana programs run under a hard compute budget per transaction,
metered per instruction. We apply the same discipline to feed events:

```rust
budget.begin_event();
budget.charge(OpClass::CodecDecode);       // 8 CU
budget.charge(OpClass::BookLevelUpdate);   // 3 CU
budget.charge(OpClass::EstimatorTick);     // 14 CU
if budget.charge(OpClass::QuoteCompute) {  // 25 CU
    budget.charge(OpClass::RiskFilter);    // 4 CU
} else {
    // over budget: degrade gracefully — hold current quotes,
    // skip cold-path estimators, never drop the book update
}
budget.end_event();
```

Calibrated to measured ns on this machine (the ratios mirror Solana's
cheap-arithmetic / memory / full-reprice tiers), a typical event costs
**58 CU of a 200 CU budget — 71% headroom** — and the histogram in
`bench_report` shows the degradation path is never hit in normal
operation (0.00% of events above 192 CU).

## Numerical-methods inventory

| Method | Where | Validation |
|---|---|---|
| RK4 backward integration of the v-system ODE | `models::hjb` | terminal FOC = AS closed form exactly; grid convergence 200→1600 steps within 5e-3; MC entropic-CE optimality |
| Closed-form FOC quotes with impact offsets | `models::hjb` | impact widens quotes against inventory (directional test) |
| Davies-Harte circulant embedding fBm (radix-2 FFT) | `micro::rough` | variance scaling `Var(B_{t+Delta}-B_t) = Delta^{2H}` within 25% |
| Gaussian conditional expectation (Riccati-free) | `micro::rough::RfsvModel::forecast` | walk-forward MSE beats climatology |
| Gauss-Jordan matrix inversion | `micro::microprice` | chain micro-price ordering test |
| Kahan-free Poisson tail | `models::queue` | MC within 2% |
| CRR binomial American options | `models::options` | parity, IV roundtrip, FD greeks |
| Water-filling with caps (KKT) | `perps::adl` | budget balance to 1e-6; order-stability |
| Quadratic-in-z exact CS estimator | `micro::spread` | MC recovery within 35% |
| BNS variance re-derivation | `micro::jump` | recovers `theta = pi²/4+pi-5` exactly; size within 10% at alpha=5% |

## Error budget and honest caveats

- The v-system solver's quote levels agree with the AS closed form to
  <15% in the low-intensity regime; at high fill intensity the exact
  solution legitimately skews less (the MC CE test shows it dominates).
- The GLFT survey asymptotics are structural anchors (same sign, same
  order); the exact solver is the ground truth.
- The queue-race "level death" is degenerate under refill protection
  (P=1, MC-confirmed); we implement the non-degenerate races instead.
- Thm 6's `gamma_2(t)` (eq. 32) was not transcribed by our extraction;
  the identity-payoff exact form and the substitution rule cover the
  regimes where it applies.
- The options strategy is dormant in the perp-only simulation (no
  option series in the venue); its quote/hedge paths are unit-tested.
- The MQH simulator is a reduced form (top-of-book meta-queues), not
  the full 12-event Hawkes model.

## The gateway & frontend (stage 2)

```text
                         Unix-domain socket (4-byte length framing)
   ┌────────────────────┐   snapshots ~20 Hz (567 B)     ┌──────────────────┐
   │   mm-daemon        │ ─────────────────────────────▶ │   mm-tui         │
   │ ┌────────────────┐ │   trade prints / acks          │ ┌──────────────┐ │
   │ │ MarketMaker    │ │                                │ │ App          │ │
   │ │ venue+est+strat│ │ ◀───────────────────────────── │ │ 7 pages     │ │
   │ │ option market  │ │   commands (strategy switch,   │ │ order entry │ │
   │ │ markout+risk   │ │    params, pause/kill, orders) │ └──────┬───────┘ │
   │ └───────┬────────┘ │                                │        │         │
   │         │          │                                │ ┌──────▼───────┐ │
   │ ┌───────▼────────┐ │                                │ │ Screen       │ │
   │ │ gateway.rs     │ │                                │ │ cell grid + │ │
   │ │ snapshot build │ │                                │ │ diff render │ │
   │ │ cmd apply      │ │                                │ │ (272 B/frame)│ │
   │ │ latency ring   │ │                                │ └──────┬───────┘ │
   │ └────────────────┘ │                                │        │ ANSI    │
   └────────────────────┘                                │   poll(stdin,sock,33ms)
                                                         └────────┬─────────┘
                                                                  │ write(1)
                                                              terminal
```

- **Protocol** (`feed::proto`): tag-prefixed little-endian frames —
  `Snapshot` (book ladder, our orders, PnL attribution, markout
  multiplier, option-leg greeks + per-strike IV quotes, engine-step
  latency percentiles, drops), `Trade`, `Ack`, and ten `Command`
  variants. Encode 262 ns / decode 280 ns; garbage input rejected with
  trailing-byte checks.
- **Transport** (`feed::uds`): `UdsGateway` fans out non-blocking writes
  and drops stalled clients (never blocks the engine); `UdsClient`
  exposes `send`/`recv`/`fd()` for the TUI's poll loop.
- **Daemon** (`engine/src/bin/mm-daemon.rs`): single thread — engine
  batches paced to `--speed`, command intake + acks, ~20 Hz snapshot
  publish, per-step latency percentiles via a 512-slot ring.
- **TUI** (`tui` crate): raw-mode via direct `ioctl(TCGETS/TCSETS)`
  syscalls (no libc crate), double-buffered cell grid with a run-coalescing
  diff renderer (cursor moves only between dirty runs, SGR only on style
  change — 272 bytes/frame vs ~11 KB full repaint, 41×), braille
  sparklines (2×4 sub-pixels/cell), resize handling via per-frame
  `TIOCGWINSZ` (no signal handling needed), one `write(1)` syscall per
  frame. Full client tick 18.6 µs p50 = 0.06% of the 30 Hz budget.

## Option-market data flow (stage 2)

```text
 SSVI surface (atm_iv ← vol-of-vol GBM; θ = atm²·t)
   │  fair IV per strike (moneyness ladder)
   ▼
 OptMm (GLFT in vega space + per-fill hedge-cost floor + inventory skew)
   │  iv_bid / iv_ask per strike
   ▼
 OptionMarket.step — client requests at a_v·e^{−κ_v·δ}  →  fills at our IVs
   │  positions per leg                     ┌──────────────────────┐
   ▼                                        │ perp CLOB (SimVenue) │
 book greeks (delta in PERP lots, vega, γ)  │ passive volmm quotes │
   │                                        │ around combined Δ    │
   ▼                                        │ SMP-protected takers │
 hedge executor: |unhedged| > band?         │ (rebalance to band   │
   → venue.take(excess)                     │  edge, not to zero)  │
                                            └──────────────────────┘
```

## The production-readiness layer (stage 5, `crates/prod`)

The code answer to the v0.7 production-readiness report: every P0 gap
has a module, every module is unit-tested, and the whole stack runs
end-to-end against a real tape in `prod_stack` (the example that also
generates the web terminal's Production tab state).

```text
  operator ──▶ kill.rs ─────────── global kill switch: manual + auto
       │          (drawdown · vol · staleness · markout · reject
       │           spike · recon drift · circuit breaker; drills
       │           graded against the 5s trigger-to-flat target)
       ▼
  pretrade.rs ── fail-closed checks: size · price collar vs mid
       │          (missing mid = REJECT) · self-cross · position ·
       │          per-order/venue notional · loss floor · order rate
       ▼
  orders.rs ──── order state machine + event-sourced WAL journal:
       │          idempotent client order IDs, exactly-once fills by
       │          fill ID, cancel/replace, illegal-transition
       │          anomalies journaled, crash recovery = replay
       ▼
  ratelimit.rs ─ token buckets per (venue, endpoint class); cancels
       │          outrank orders when budget is low; venue 429s
       │          engage refill backoff + shedding
       ▼
  xconn private paths (Gate v4 HMAC-SHA512, OKX OK-ACCESS HMAC):
  place / cancel / cancel-all / amend / open-orders / positions /
  account — DELETE + PATCH added to the transport, header-aware GETs

  watchdog.rs ── staleness (book/trade budgets) + sequence-gap →
  │              resnapshot + heartbeat silence; a stale book PULLS
  │              QUOTES, never quotes blind. Latency rings: tick→quote,
  │              quote→ack, fill lag (p50/p95/p99)
  recon.rs ───── local journal vs exchange truth: phantom (mark
  │              canceled) · orphan (cancel on sight) · position ·
  │              balance drift, each with the safe resolution
  circuit.rs ─── per-venue breakers: closed → open (N consecutive
  │              errors) → half-open probe → close/re-open
  secrets.rs ─── credential vault: trade-only scope enforced (a
  │              withdrawal-scoped key REFUSES to boot), 0600 file
  │              mode, rotation age, IP allowlist, log redaction
  policy.rs ──── policy registry (immutable versions, per-pair pins,
  │              seconds-fast rollback) + walk-forward gate (promote
  │              only after N consecutive passing windows; one fail
  │              resets) + canary harness (drawdown/markout aborts)
  drift.rs ───── realized vs replayed: markout mean-shift +
  │              distribution-collapse (histogram overlap) + fill
  │              ratios per distance bucket; beyond tolerance =
  │              pull the policy, neutral ladder takes over
  shadow.rs ──── shadow mode: policy quotes against the live book,
  │              zero risk; predicted (tape-crossing) vs conservative
  │              (latency-delayed, queue-gated, close-confirmed) fills
  │              — the replay-optimism measurement, per pair
  fees.rs ────── per-venue schedules: VIP tiers, MM-program rebate
  │              tiers, funding; per-pair tier pins; the
  │              tier-needed-for-edge lookup (ladder study, runtime)
  attribution.rs ─ daily split: spread capture · inventory MTM · fees
  │              · rebates · funding, with the identity residual (a
  │              large residual is itself an alarm)
  compliance.rs ─ market-conduct metrics: quote-to-trade ratio,
  │              order lifetimes, STP hits, traded/displayed size —
  │              anti-spoofing by measurement, not assertion
  alerts.rs ──── rule-based alerting (dedupe window, severity
                 escalation, pluggable sinks) + the JSONL audit trail
                 (order lifecycle, risk rejects, ops actions — the
                 same artifact as crash recovery)
```

**The prod-stack session** (`cargo run --release -p prod --example
prod_stack`): drives the entire stack over a real captured tape (the
45-min Gate BTC_USDT rolling window, 15,274 trades → 2,340 bars) and
injects the four incidents a desk must survive — a sequence gap, a
rate-limit storm with a venue 429, a 30-bar feed silence (watchdog
pulls quotes, kill latches, a human clears once, the markout trigger
re-trips and correctly keeps the session down), and a timed kill
drill. Outputs the replayable WAL, the attribution CSV, and
`prod_state.json` (the Production tab's data source: kill state,
pre-trade stats, governor budgets, watchdog/latency, recon, secrets,
policy registry + walk-forward, drift, shadow verdicts, fee tiers,
attribution, compliance, alerts, audit tail, and the P0/P1/P2
readiness checklist).

Fail-closed philosophy throughout: a missing mid rejects, a stale
feed pulls quotes, a withdrawal-scoped key refuses to boot, a
rate-limit denial sheds orders before cancels, and the system never
re-arms risk after an automatic trip without a human.

## The v0.9 layers (stage 6, `crates/prod`)

Four modules close the remaining P1/P2 readiness gaps, plus the
deployment automation that turns "runbooks written" into "deploys
executed":

```text
  fillcal.rs ──── fill-probability calibration: the shadow engine
  │               records one observation per predicted-track touch
  │               (distance to mid in bps, volume-at-touch ÷ queue,
  │               conservative outcome); a logistic model on
  │               [1, ln(1+dist), ln(1+vol)] is fit by deterministic
  │               gradient descent. Brier vs the constant baseline +
  │               reliability buckets. Fail-closed: < 200 samples →
  │               base rate, 0 samples → predict 0.
  session.rs ──── multi-venue session manager: per-pair venue scores
  │               (spread/depth/latency/fees, each normalized, floor
  │               gated), quote the better book; forced failover the
  │               instant the active venue is ineligible (breaker,
  │               staleness, score collapse — safety exits ignore
  │               dwell); graded switches (margin + dwell, anti-flap);
  │               failback EARNED by N consecutive leading ticks. The
  │               desk position is the net across venues — failover
  │               never changes it.
  capital.rs ──── capital desk: per-venue working floors (quoting
  │               stops below — fail-closed can_quote), scheduled
  │               excess sweeps to the reserve (dust guard, fraction
  │               cap, floor respected), IMMEDIATE top-ups on floor
  │               breach, credit-line borrowing bounded by margin
  │               room, alert when nothing can cover it.
  recovery.rs ─── recovery drills + standby promotion: snapshot the
  │               live order manager, destroy nothing but recover
  │               from the WAL alone, verify open orders / positions /
  │               sequence continuity, re-deliver the last fill to
  │               prove exactly-once across the crash boundary, gate
  │               on the measured RTO. StandbyPlan = the ordered
  │               promotion checklist (lock first; shadow before
  │               live) that refuses out-of-order completion.
  paper.rs ────── (now compiled + driven) the phase-1 paper gateway:
  │               PaperSession over SimExecutor (queue-friction
  │               fills — the bar feed reaches the venue) or
  │               OkxDemoExecutor (real signed demo orders). The
  │               `paper_session` example is the engine-loop binary:
  │               newest tape → full stack → kill drill → recon →
  │               session.json for /api/health.
```

**Driven on real data** (`prod_stack` example): venue B for the
session manager is the real 53-minute kraken BTC_USD capture; health
metrics come from the tapes (Roll's effective spread on 1s mid
changes, per-bar volume as the depth proxy) and the fee book. The
session demonstrates the full story: gate active → gate breaker opens
→ forced failover to kraken → gate recovers and leads for 6
consecutive ticks → earned failback. The calibration consumes the
shadow run's 805 real touches (base rate 14%, Brier 0.121 → 0.057).

**Deployment** (`deploy/`): systemd units (engine loop + web, both
hardened, engine watchdog), docker-compose (engine + web + caddy),
`deploy.sh` (tests → build → ship → healthcheck ×5 → automatic
rollback; state never rolled back), `healthcheck.sh` (exit 0/1/2 =
ok / stale engine / web down), and `/api/health` (web uptime, engine
snapshot freshness, paper session facts). The engine loop captures
rolling tapes, runs the paper session and the prod stack every cycle,
fail-closed: a failed cycle keeps the previous snapshot — staleness
is a health signal, never overwritten.
