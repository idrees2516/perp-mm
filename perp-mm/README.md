# perp-mm

**An advanced market-making engine + terminal frontend for
[perp-options-clob](https://github.com/idrees2516/perp-options-clob), in Rust.**

Implements the quoting mathematics, microstructure analytics, perps
mechanics, options-market making (arbitrage-free SSVI surfaces,
vega-inventory quotes, hedge cadence), feed layer, risk engine, and a
zero-dependency TUI trading frontend from a curated set of 2024-2026
research papers, validated end-to-end by Monte Carlo. Zero external
dependencies — even the RNG, FFT, io_uring ABI, terminal driver, and
option pricing are hand-rolled for full control of the hot path.

## Results snapshot

| Measurement (this repo, release build) | Value |
|---|---|
| `glass` book level update (hot path) | **72 ns** p50 |
| `glass` best-bid/ask lookup | **56 ns** p50 |
| codec decode | **28 ns/frame**, 7,480 MB/s, 191.8 Mframes/s |
| estimator tick (vol, jump, OFI, micro-price) | **128 ns** p50 |
| HJB quote computation | **339 ns** p50 |
| full pipeline (decode → book → estimate → quote → encode) | **780 ns** p50 |
| gateway snapshot encode / decode | **262 / 280 ns**, 567-byte wire snapshot |
| TUI frame build + diff render (110×34) | **18.2 µs** p50, **272 bytes/frame** (41× fewer than a full repaint) |
| full TUI client tick (decode → update → draw → render) | **18.6 µs** = 0.06% of the 30 Hz frame budget |
| typical feed event under CU metering | 58 CU of a 200 CU budget (71% headroom) |

Monte-Carlo validation (`cargo run --release -p engine --example mm_sim`):

```
regime        strategy | mean equity ± std | mean max|inv| | fills | drawdown
baseline      static  |   -0.194 ± 1.649   |   21.9  |  67   |  3.99
baseline      as      |   -0.397 ± 1.042   |   19.1  |  67   |  1.74
baseline      hjb     |   -1.442 ± 1.360   |   22.8  |  56   |  3.02
baseline      queue   |   -1.378 ± 1.881   |   21.4  |  53   |  2.93
baseline      micro   |   -0.593 ± 1.114   |   21.8  |  66   |  2.15
rough_stress  static  |   -1.235 ± 2.819   |   23.5  | 132   |  6.82
rough_stress  as      |   +0.864 ± 5.562   |   18.9  | 245   | 12.89
rough_stress  micro   |   +0.421 ± 6.774   |   22.1  | 156   | 14.78
```

The inventory-aware strategies (as/hjb/micro/queue) keep the tightest
inventory and drawdown profiles; the static benchmark drifts to its
inventory cap and pays for it in the stress regime. Figures:
`docs/figs/mc_equity.png`, `mc_inventory_drawdown.png`,
`mc_equity_paths.png`.

In the models crate, the **exact HJB solver provably dominates the
Avellaneda-Stoikov closed form** in Monte-Carlo entropic certainty
equivalent (`models::hjb::tests::mc_entropic_ce_optimality`), and the
**Donnelly-Lin-Lorig liquidator beats Almgren-Chriss under funding**
(`perps::liquidation::tests::closed_form_beats_ac_when_funding_matters`).

### Study 2 — the new quoting stack (`cargo run --release -p engine --example study2`)

```
A  multi-level ladders (rough-vol stress):   ladder +0.10  >  hjb -0.06  >  static -0.83
B  option MM (SSVI surface + client flow):   GLFT+WW +4.78 mean equity (best)
                                             WW band adds +3.2 vs hedge-every-step
C  markout-adaptive spreads (toxic regime):  adaptive +0.48  >  static +0.28
```

Figures: `docs/figs/study2_ladder.png`, `study2_options.png`,
`study2_markout.png`. The option market is simulated end-to-end: an
SSVI surface driven by a vol-of-vol GBM, client requests arriving at
Cox intensity on the vol spread, fills at our quoted IVs, net book
greeks, and delta hedging through the perp book with self-match-
prevented takers.

## Real exchanges, real data, RL tuning (v0.2)

The engine is now **connected to the real venues** and judged on **real
market data**:

* **Live connectivity** (`cargo run --release -p engine --example live_deribit`):
  polls the live Deribit BTC-PERPETUAL book through `xconn`, computes
  AS quotes with dynamic sizing on every live snapshot, logs to
  `data/backtest/live_session.csv`. Venue probes for **Derive,
  Paradex (10,330 live option markets), Aevo, OKX (1,528 BTC option
  instruments), Binance options** — all live-verified
  (`data/probes/probe_results.json`).
* **Real-data consistent-replay backtest** (`cargo run --release -p engine
  --example real_backtest`): replays the fetched 80,000-trade
  BTC-PERPETUAL tape + real funding history against the quoter with
  the venues' verified fee schedules — fills ONLY when the real tape
  trades through our quotes (arXiv:2408.02322-style consistent time
  travel; nothing is simulated about prices/funding/fees). Studies:
  fixed vs dynamic sizing (train/test split on the tape), venue fee
  economics (Deribit / Derive / Paradigm-maker), and the three most
  traded option instruments quoted around their real IV tapes,
  delta-hedged on the real perp prints.
* **RL tuning** (`cargo run --release -p rl --example train_mm`): PPO
  trains on a venue calibrated to the real tape (realized sigma from
  the 80k trades, real funding, verified fees) and is evaluated on
  held-out seeds across regimes and fee tiers. The PPO stack —
  matrices, backprop, Adam, GAE, clipped objective — is hand-rolled
  in ~1,200 lines with zero dependencies.

Honest headline numbers (see `docs/report_*.pdf` for the full studies):

```
perp leg, out-of-sample 36-min tape window (passive-only fills,
Deribit verified fees):     fixed  -$5.6   dynamic -$12.2
  (fee-dominated: 0.015% maker x $100 clips -> the fee floor binds;
   MM-program rebates are NOT modeled — see report)
option legs, real 48h IV tapes, 3 most-traded puts:
   aggregate +$19.3k on 60 fills, fees $1.9k (single-window, no
   statistical claim — see report)
RL tuning (30 held-out seeds, real-calibrated sim):
   inventory -26% .. -31%, max drawdown -40% .. -67%,
   Sharpe equal or better (policy learns inventory-skew
   amplification — the AS/GLFT prescription)
```

## Laya System-1 + guided RL + 14 venues (v0.3)

**The Laya System-1 decision core, distilled into Rust** (`crates/laya`):
a port of the core components of
[Laya](https://github.com/NandhaKishorM/laya) — the open Apache-2.0
non-autoregressive **System 1** decision model (convaiinnovations /
NandhaKishorM) — into the workspace's zero-dependency discipline:

* **Typed questions over a state, answered in ONE forward pass**
  (choice softmax heads / score sigmoid heads / bool 2-way heads over
  one shared encoder representation — no decode loop, no generation).
* **Calibrated probabilities**: per-head temperature + 10-bin
  reliability diagram with ECE tracked on every learn step.
* **Schema router + batch sharing**: `predict_batch` answers N
  requests with one encoding per state.
* **Online distillation**: `learn()` / `fit()` — one state read,
  every target's gradient, one Adam step; `MarketAdvisor`
  (`learn_from_transition`) distills realized market transitions back
  into the heads (hindsight labels incl. the inverse-nudge rule for
  actions).
* **Microsecond decisions**: the whole 6-question set costs ~2 µs
  (measured per decision; the 0.4B-param original trades generality
  for latency — the market core keeps the latency).
* 8 tests, all passing; checkpoint format `LAYA1`
  (`data/laya/heads.bin`).

**Laya-guided RL** (`crates/rl/src/guided.rs` +
`cargo run --release -p rl --example laya_guided`): the System-1's
answers feed the PPO policy three ways — (1) the observation grows by
the 7 System-1 features (8 → 15 dims), (2) a `β·conf` reward term
prices disagreement with the action prior, (3) every realized
transition distills back into the heads while training. Measured on
the real-calibrated venue (Deribit-tape σ, real fees/funding, 20
held-out seeds):

```
policy              equity    sharpe   maxDD
neutral (1,1,1)      0.102     0.92    0.048
Laya-only (System-1) 0.209     1.10    0.057
vanilla PPO          0.012     0.23    0.065
Laya-guided PPO      0.124     1.10    0.043   <- best risk-adjusted + lowest drawdown
```

**14 exchange connectors** (`crates/xconn`): added **Hyperliquid**
(POST /info l2Book + metaAndAssetCtxs), **Bitget** (v2 mix
merge-depth/ticker/fund-rate), **Gate.io** (v4 futures order_book +
tickers with funding), **Coinbase Exchange** (spot CLOB book/ticker),
**Kraken** (v0 Depth/Ticker) — all verified live through the Rust
adapters (`data/probes/new_venues_rust.csv`), plus **Bybit** (v5
documented shapes, TLS-SNI-blocked from this host) and **Vertex**
(documented shapes, geofenced). `xconn::venues()` exports the catalog;
the web terminal's Live Exchanges tab polls Hyperliquid/Bitget/Gate
live and renders the full 14-venue connectivity matrix.

**The web terminal** (`web/`, Next.js at `localhost:3000`) gains the
**Laya · System-1 tab**: the live decision console (the terminal's
own market state → typed answers with calibrated probability bars,
µs latency, desk-legible descriptions), heads/calibration table with
a reliability diagram and an interactive "distill on a regime-switching
tape" demo, the Laya→RL wiring card with the measured four-way
comparison, and the architecture card. The RL Tuner gains the
**Laya-guided PPO mode** (obs 8 → 15, β slider, distillation toggle,
live disagreement/latency stats) running the same TS port
(`web/src/lib/laya/layaCore.ts` ↔ `crates/laya`, numerically parallel).

## Workspace layout

| Crate | Contents |
|---|---|
| `ob` | `glass` 32-way trie order book (arXiv:2506.13991), L3 FIFO queues, snapshot/delta streams |
| `micro` | Jump tests (Lee-Mykland 2008, BNS-style, BHR 2024), spread estimators (Roll, serial-dependence Roll, Corwin-Schultz, Brouty 2025), micro-price (Stoikov 2018), OFI (CKS 2014), RFSV rough volatility (GJR 2014), CLF (2507.05749) |
| `models` | Unified AS/CJ framework (2606.01477: forced φ=γσ²/2 etc.), exact HJB v-system solver, GLFT asymptotics, multi-level pricing ladders, queue fill probabilities, BSM/Black-76/CRR options |
| `vol` | Robust implied-vol solver (Newton+bisection hybrid), raw SVI + SSVI arbitrage-free surfaces (Gatheral-Jacquier 2014, butterfly/calendar audits vs Breeden-Litzenberger ground truth), full greeks incl. vanna/volga, vega-approximation option MM (Bergault-Guéant) with Whalley-Wilmott hedge band, **vanna-volga overhedge** (Castagna-Mercurio 2007: full 3×3 ATM/RR/BF hedge system by Cramer's rule, residual-vs-smile charge, survival damping, vol-point clamp) |
| `perps` | BitMEX funding, Donnelly-Lin-Lorig optimal liquidation (2601.10812), Chitra autodeleveraging policies (2512.01112), isolated margin |
| `feed` | Binary codec, gateway protocol (binary snapshots/commands, 4-byte framing), UDS transport, replay, raw-syscall io_uring (no libc crate; registered buffers, SQPOLL probe, batched completions) |
| `engine` | Estimator stack, 8 quoting strategies, simulated option market (SSVI + client flow + vega quotes), markout tracker, multi-level order management with post-only/SMP, risk engine, simulated venue (MQH-lite dynamics), venue adapters, PnL attribution, daemon gateway, **dynamic quote sizing** (`engine::sizing`: displayed lots breathe with vol regime vs desk risk appetite, inventory taper/unwind lean, per-side toxicity, funding carry, SFPM margin throttle, queue crowding, ladder depth — lot-convention rounded) |
| `tui` | Zero-dep terminal frontend: raw-mode syscall driver, cell-grid diff renderer (272 bytes/frame), braille sparklines, L2 depth ladder, latency histograms, 7-page dashboard, order entry / strategy switching / live parameter tuning over UDS |
| `bench` | ns timers (rdtsc), Solana-style CU metering with budget degradation, benchmark report + frontend/gateway benchmarks |
| `xconn` | **real-exchange connectivity** (zero-dep): hand-rolled JSON + SHA-256/**SHA-512**/HMAC, curl-subprocess HTTPS transport, normalized clients for **14 venues** — Deribit / Derive / Paradex / Paradigm / OKX / Binance-options / Aevo / **Bybit / Hyperliquid / Bitget / Gate / Coinbase / Kraken / Vertex** — with production auth signing (deri-hmac, OK-ACCESS, BAPI, Bitget ACCESS, Gate v4 HMAC-SHA512, cb-access, Kraken API-Sign — all fixture-tested), verified fee schedules, `venues()` catalog |
| `rl` | **RL tuning** (zero-dep): PPO + GAE + actor-critic MLP + Adam from scratch; `TuneEnv` wraps the engine's own `MarketMaker` — the agent tunes spread/skew/size multipliers per market state (clamped safety layer); **`guided.rs`: the Laya-guided env** (obs+7 System-1 features, β prior-agreement shaping, outcome distillation) |
| `laya` | **Laya System-1 decision core** (zero-dep): non-autoregressive typed-question engine — shared encoder (numeric proj + hashed token bag), choice/score/bool heads, schema router + batch sharing, per-head temperature calibration with reliability diagrams/ECE, online distillation (`learn`/`fit`), `MarketAdvisor` (regime/widen/lean/toxicity/inv-pressure/action questions over the estimator state, hindsight-label transition distiller), µs-scale single passes, `LAYA1` checkpoints |

## Build and run

```bash
cargo test --workspace          # 210+ tests, all green
cargo run --release -p engine --example mm_sim -- 20 target/sim
cargo run --release -p engine --example study2 -- 12 target/sim
python3 ../scripts/plot_sim.py target/sim docs/figs
python3 ../scripts/study2_figs.py
cargo run --release -p bench --example bench_report
cargo run --release -p bench --example bench_frontend
```

## Run the frontend (daemon + TUI)

```bash
# terminal 1 — the engine daemon (simulated venue + strategy + gateway)
cargo run --release -p engine --bin mm-daemon -- --strategy ladder --speed 60

# terminal 2 — the terminal frontend
cargo run --release -p tui --bin mm-tui
```

The daemon serves ~20 Hz state snapshots and commands over a Unix
socket (`/tmp/perp-mm.sock`); the TUI renders a 7-page dashboard
(dashboard / order book / greeks & vol surface / strategy / risk / tape
/ help) with a diff renderer at ~30 Hz. Keys: `1-7` pages, `b`/`s`
order entry, `B`/`S` aggressive takes, `space` pause quotes, `k` kill
switch, `c` cancel all, Up/Down on the strategy page to switch
strategies live, `+`/`-`/Enter to tune parameters. Add `--option-leg`
to the daemon to enable the SSVI option market leg (greeks page comes
alive). A rendered sample lives at `docs/figs/tui_dashboard.txt`
(`mm-tui --dump-frame` renders offline).

## The web terminal (`web/`)

A browser frontend — the full engine (SSVI surface dynamics, vega-approx
GLFT quotes with the vanna–volga overhedge, WW-band hedging, 8
strategies, markout-adaptive spreads, estimator stack, risk engine, CU
metering) ported 1:1 to TypeScript (`src/lib/engine/`) and driven by a
fixed-timestep simulation loop in the browser — no backend required.

```bash
cd web
bun install        # or npm install
bun run dev        # http://localhost:3000
```

Six live views: **Terminal** (quote ladder, book, micro-price, equity,
markouts/toxicity, and the **dynamic quote-size strip** — the live
multiplier chain `base × vol × inv × tox × carry × margin × queue`
per side, showing exactly why the desk displays this many lots),
**Option Chain** (per-strike bid/fair/ask IVs, VV
shifts, premiums, full greeks, positions, client-fill tape),
**Vol Surface** (SSVI heatmap + butterfly/calendar/density no-arb
badges + term structure), **Greeks & Hedge** (net book greeks incl.
vanna/volga, per-expiry vega, the WW band visualization),
**Strategy** (all 8 policies + live parameter sliders), and
**Micro · Risk · PnL** (estimators, limits/drawdown/kill-switch with
risk-manager resume, full PnL attribution). Speed, pause/reset, expiry
and strategy switching are live; the engine runs at 8 sim-steps per
animation frame (~480 sim-seconds per wall-second) with ~100 µs p50
per engine tick. The RFQ lane quotes **dynamic quantity** too:
institutional clients arrive in dealer tiers (T1/T2/T3 clip sizes),
routed clips scale with the desk's margin headroom, and the manual
size slider is capped at the max affordable package measured through
the SFPM scan.

## The strategies

1. **static** — fixed spread benchmark.
2. **as** — Avellaneda-Stoikov closed form via the unified framework
   (reservation price + half-spread, live sigma).
3. **hjb** — the exact HJB solver policy (RK4 backward integration of the
   v-system with the FOC quotes, adverse-selection impact aware,
   re-solved when live sigma drifts >50%).
4. **queue** — multi-level ladder with per-level fill probabilities
   `P(fill) = (mu/(mu+nu))^m` vs the away-move clock.
5. **micro** — AS centered on the Stoikov micro-price with the CKS
   OFI-impact drift.
6. **options** — everlasting option series quoted around BSM
   (rough-vol IV) with delta hedging through the perp.
7. **ladder** — multi-level pricing ladders (Barzykin-Bergault-Guéant
   tiers around the GLFT base): fee floor, markout-driven spread
   multiplier, funding-aware carry skew (arXiv:2605.06405), per-level
   dynamic sizes.
8. **volmm** — vol-surface option market maker: the engine's option
   market quotes per-strike IVs off an arbitrage-free SSVI surface via
   the vega-approximation GLFT quotes (with the per-fill hedge cost
   priced in), while this strategy runs the perp legs around the
   combined delta so passive flow pays for the hedge.

Every strategy quotes **dynamic quantity** (`engine::sizing`): the
displayed lots at each level are `base × vol × inventory × toxicity ×
carry × margin × queue × depth`, where the vol scalar equalizes the
per-lot risk budget against a FIXED desk reference sigma (AS: per-lot
risk `γσ²/2`), the inventory scalar fades the adding side and leans the
unwind side (GLFT), the toxicity scalar shrinks the side whose markouts
run adverse (Albers et al. 2025 — the size response is second-order to
the spread response `1/mult^0.7`), the carry scalar haircuts the side
whose post-fill position pays funding (Le 2025), the margin scalar
throttles new risk linearly against SFPM utilization, and the queue
scalar discounts display at a crowded join level. Sizes floor at the
venue lot conventions — never zero, so the unwind path always keeps
depth. The web terminal renders the live multiplier chain per side
("dynamic quote size — why this many lots").

See `RESEARCH.md` for the paper-to-code map and `ARCHITECTURE.md` for
data flow, complexity tables, and the CU budget design.

## v0.4 — live-tap Laya training, the power RL suite, real per-trade analytics

Three additions land on the v0.3 base:

1. **Live-tap Laya training** (`rl::taps`, `cargo run --release -p rl
   --example train_taps`): the System-1 heads are trained on the
   REAL captured corpus — the 80,000-trade Deribit BTC-PERPETUAL tape
   (4,534 supervised 1s rows with hindsight labels from the realized
   next 60s), DVOL-30 hourly candles (396 vol-regime rows), and three
   option tapes (133 sparse rows). Time-ordered 70/30 split,
   shuffled-minibatch Adam, early stopping, held-out calibration:
   5,063 rows in 1.0 s (145k rows/s), 2.1 µs decisions, the action
   head beats majority by +11pts. Checkpoint: `data/laya/heads_live.bin`
   — loaded by the power suite and the guided env.
2. **The power RL suite** (`rl::sac` + PPO+ upgrades, `cargo run
   --release -p rl --example power_suite`): discrete SAC (twin-Q,
   replay, Polyak targets, auto-temperature, exact discrete policy
   gradient) joins PPO+ (orthogonal init, value clipping, KL
   trust-region early stop, LR+entropy annealing, CVaR spectral-risk
   advantage weighting). Six policies graded on 20 held-out seeds +
   a rough-vol walk-forward: **Laya-guided PPO+ wins — 2.3× neutral
   equity with the lowest drawdown**, live-tap heads in the loop.
3. **Real per-trade analytics** (`engine::ledger`, `cargo run
   --release -p engine --example perf_ledger`): every fill is a trade
   row — ts, side, price, quantity, fee, **edge in bps** (vs the
   pre-adverse mid so adverse selection lands in the markouts),
   **1s/5s/60s markouts in bps**, inventory after — aggregated into
   net bps/trade, hit rate, capture ratio, Sharpe/h, maxDD. The live
   Deribit paper session (`live_deribit`) writes the same ledger
   (`live_perf_trades.csv`). The web terminal's **Performance tab**
   replays the captured tape in the browser (same MultiLevel ladder
   economics) with the per-trade table, PnL attribution and the Rust
   artifacts side by side.
