//! **Live-pairs profitability study** — the full RL stack graded on every
//! freshly captured LIVE tape: blue chips across venues, live perps, and
//! NEW listings, one harness, one profitability gate.
//!
//! For every tape under `data/live_pairs/*.json` (captured minutes ago by
//! `scripts/capture_live_pairs.py` — Coinbase deep history, Deribit perps,
//! Gate/Bitget rolling live windows, OKX new listings):
//!
//! 1. **Supervision** — the tape is bucketed to 1-second bars and labeled
//!    with the SAME hindsight machinery as the BTC-PERP taps: every row
//!    carries the realized PnL of each of the 7 hindsight actions
//!    (`taps::samples_from_tape`), and the Laya System-1 heads train on
//!    the PnL-weighted soft target (time-ordered split, early stopping).
//! 2. **RL on the tape** — [`TapeExecEnv`] makes the pair's own tape the
//!    venue: quotes filled by the tape's highs/lows, maker fees paid,
//!    every fill in the real [`PerfLedger`]. PPO+ and Laya-guided PPO+
//!    train on the first 65% of bars; **SAC gets the longer budget**
//!    (2x the env steps of PPO+, 2 gradient updates per step — it trails
//!    PPO+ at equal wall-clock, so it buys more signal here).
//! 3. **Held-out grading** — every policy runs once, deterministically,
//!    over the tail 35% of the tape it never trained on. The trades are
//!    REAL: per-trade ledger CSVs land in
//!    `data/backtest/live_pairs_trades/` (price, fee, edge bps, 1s/5s/60s
//!    markouts, inventory) — the real PnL of the trades the policy took.
//! 4. **The gate** — a pair only earns `TRADE_LIVE` when the supervision
//!    is profitable out-of-sample (head net bps ≥ +1.0), the best RL
//!    policy actually makes money on its own held-out tape with real fees
//!    (PnL > 0, Sharpe/hr > 0.25, ≥ 100 fills). `WATCH` = profitable but
//!    below the bar. `PASS` = not profitable.
//!
//! Economics (v0.7: FEE-TIER aware — the user's "lower fee tier" ask):
//! the default grade runs at the desk's MM-tier maker fee 1.5 bps, lot
//! notional normalized to $620/lot, the same 2σ ladder, same inventory
//! gates. `FEE_TIER_BPS=<maker bps>` regrades the whole book at another
//! tier (VIP/negotiated/zero-maker/rebate) with its own checkpoint file,
//! and every grade carries an EXACT re-pricing of the same held-out
//! trade sequence at tiers {1.0, 0.5, 0.25, 0.0} bps — fees are linear
//! in the tier (fee_i = notional_i · f/1e4; fills never depend on f), so
//! `PnL(f) = PnL(tier) − (f − tier)/1e4 · Σnotional` and
//! `head_net_bps(f) = head_net_bps + 2·(tier − f)` are identities, not
//! approximations. The **break-even maker fee** is reported per pair
//! (`f_be = tier + net_bps/2`) plus `flip_fee_tier` — the highest tier at
//! which the pair's verdict becomes TRADE_LIVE ("this pair needs a maker
//! fee ≤ X bps to be worth quoting live").
//!
//! Env vars: `FEE_TIER_BPS` (default 1.5), `PAIRS_FILTER` (comma list of
//! `venue__PAIR` to grade — subset regrades), `FORCE=1` (regrade all).
//!
//! Outputs: `data/backtest/live_pairs_profit.csv` (the table),
//! `data/laya/pairs_eval.json` (UI-ready), and
//! `data/backtest/live_pairs_trades/<venue>__<pair>.csv` (the real trade
//! ledgers).
//!
//! `cargo run --release -p rl --example pairs_profitability`
//!
//! **Resumable**: every graded pair checkpoints-ships to
//! `data/backtest/live_pairs_partial.tsv` immediately, so the run can be
//! interrupted / continued across sessions — re-running grades only the
//! tapes not yet graded (set `FORCE=1` to regrade everything).

use std::time::Instant;

use engine::ledger::PerfLedger;
use laya::{MarketAdvisor, MarketState};
use micro::Rng;

use rl::env::Env;
use rl::exec::{TapeExecCfg, TapeExecEnv};
use rl::guided::{GuidedCfg, LayaGuidedEnv};
use rl::mlp::{ActorCritic, Nets};
use rl::ppo::{PpoConfig, PpoTrainer};
use rl::sac::{SacConfig, SacTrainer};
use rl::taps::{samples_from_tape, train_on_taps, Bar, HindsightCfg, TapDataset, TapDatasetReport, TapTrainCfg};

fn data_dir() -> String {
    // PERP_MM_DATA override (non-repo layouts) — default is the
    // workspace-root `data/` dir (the engine loop and all prod
    // examples run from the repo root; cargo examples inherit cwd)
    std::env::var("PERP_MM_DATA").unwrap_or_else(|_| "data".into())
}

/// Desk lot notional (0.01 BTC at the $62k reference — parity with the
/// BTC-PERP pipeline economics).
const LOT_USD: f64 = 620.0;
/// The desk's MM-tier maker fee (uniform across pairs for comparability;
/// per-pair break-even fee is reported alongside).
const DESK_FEE_BPS: f64 = 1.5;
/// The analytic re-pricing tiers — every grade re-prices its held-out
/// trade sequence at these LOWER tiers too (exact, same fills).
const RETIER_BPS: [f64; 4] = [1.0, 0.5, 0.25, 0.0];

/// The maker fee tier this run grades at (default: the desk tier).
fn fee_tier_bps() -> f64 {
    std::env::var("FEE_TIER_BPS")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(DESK_FEE_BPS)
}

// ---------------------------------------------------------------------------
// tape loading
// ---------------------------------------------------------------------------

struct Tape {
    venue: String,
    pair: String,
    kind: String,
    /// The tape file's `captured_at_ms` — drives the checkpoint
    /// refresh (a re-captured tape with the same venue__pair name is
    /// a NEW window and must regrade; only unchanged tapes replay
    /// their cached result).
    captured_at_ms: u64,
    ticks: Vec<(u64, f64, f64, i32)>,
}

fn load_tapes(dir: &str) -> Vec<Tape> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(dir) else { return out };
    let mut paths: Vec<_> = rd
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "json").unwrap_or(false))
        .collect();
    paths.sort();
    for p in paths {
        let Some(name) = p.file_name().and_then(|n| n.to_str()) else { continue };
        if name == "manifest.json" {
            continue;
        }
        let Ok(s) = std::fs::read_to_string(&p) else { continue };
        let Ok(v) = xconn::json::parse(&s) else { continue };
        let trades = v.get("trades").and_then(|t| t.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
        let mut ticks = Vec::with_capacity(trades.len());
        for t in &trades {
            let ts = t.get("ts").and_then(|x| x.as_u64()).unwrap_or(0);
            let px = t.get("price").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let amt = t.get("amount").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let dir = if t.get("dir").and_then(|x| x.as_i64()).unwrap_or(0) < 0 { -1 } else { 1 };
            if px > 0.0 && amt > 0.0 && ts > 0 {
                ticks.push((ts, px, amt, dir));
            }
        }
        let venue = v.get("venue").and_then(|x| x.as_str()).unwrap_or("?").to_string();
        let pair = v.get("pair").and_then(|x| x.as_str()).unwrap_or(name).to_string();
        let kind = v.get("kind").and_then(|x| x.as_str()).unwrap_or("spot").to_string();
        let captured_at_ms = v.get("captured_at_ms").and_then(|x| x.as_u64()).unwrap_or(0);
        if !ticks.is_empty() {
            out.push(Tape { venue, pair, kind, captured_at_ms, ticks });
        }
    }
    out.sort_by(|a, b| b.ticks.len().cmp(&a.ticks.len()));
    out
}

// ---------------------------------------------------------------------------
// per-pair result + the gate
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct PairResult {
    venue: String,
    pair: String,
    kind: String,
    bars: usize,
    rows: usize,
    slow: usize,
    // head scorecard (validation tail, USD per label window / bps)
    head_net_bps: f64,
    head_pnl: f64,
    rule_pnl: f64,
    oracle_pnl: f64,
    keep_pnl: f64,
    breakeven_bps: f64,
    // RL held-out execution (USD on the tail 35% of the tape)
    neutral_pnl: f64,
    headpol_pnl: f64,
    ppo_pnl: f64,
    guided_pnl: f64,
    sac_pnl: f64,
    best_rl: String,
    best_rl_pnl: f64,
    sharpe_hr: f64,
    max_dd: f64,
    fills_eval: u64,
    fees_usd: f64,
    // v0.7 fee-tier re-pricing (exact, same held-out fills)
    raw_notional_usd: f64, // Σ price·qty over ALL fills (both sides)
    pnl_at_tiers: Vec<(f64, f64)>, // (maker bps, best-policy PnL) — RETIER_BPS order
    flip_fee_tier: f64,            // highest tier where the verdict is TRADE_LIVE; NaN = never
    // gate
    verdict: String,
    reason: String,
    /// The tape window this result graded (captured_at_ms) — the
    /// checkpoint replays a cached row ONLY when the tape is byte-
    /// unchanged (same window); a re-capture regrades.
    captured_at_ms: u64,
}

/// The verdict the pair would earn at maker fee `f` — same rules as
/// [`verdict_for`], with the held-out PnL/head EXACTLY re-priced
/// (sharpe carried from the run tier: same equity shape, less drag).
fn verdict_at_tier(r: &PairResult, tier: f64, f: f64) -> (&'static str, f64) {
    let pnl_f = r.best_rl_pnl - (f - tier) / 1.0e4 * r.raw_notional_usd;
    let head_f = r.head_net_bps + 2.0 * (tier - f);
    let v = if head_f >= 1.0 && pnl_f > 0.0 && r.sharpe_hr > 0.25 && r.fills_eval >= 100 {
        "TRADE_LIVE"
    } else if pnl_f > 0.0 || head_f >= 0.5 {
        "WATCH"
    } else {
        "PASS"
    };
    (v, pnl_f)
}

fn verdict_for(r: &mut PairResult, rl_ok: bool) {
    if !rl_ok {
        // tape too thin for a trustworthy execution grade — judge on
        // supervision only
        r.verdict = if r.head_net_bps >= 1.0 { "WATCH_THIN".into() } else { "PASS_THIN".into() };
        r.reason = format!("tape too short for an execution grade ({} bars)", r.bars);
        return;
    }
    let head_ok = r.head_net_bps >= 1.0;
    let rl_win = r.best_rl_pnl > 0.0 && r.sharpe_hr > 0.25;
    let busy = r.fills_eval >= 100;
    let detail = format!(
        "head {:+.1} bps, {} PnL {:+.0} USD, sharpe/hr {:.2}, {} fills",
        r.head_net_bps, r.best_rl, r.best_rl_pnl, r.sharpe_hr, r.fills_eval
    );
    if head_ok && rl_win && busy {
        r.verdict = "TRADE_LIVE".into();
        r.reason = detail;
    } else if r.best_rl_pnl > 0.0 || r.head_net_bps >= 0.5 {
        r.verdict = "WATCH".into();
        r.reason = detail;
    } else {
        r.verdict = "PASS".into();
        r.reason = detail;
    }
}

// ---------------------------------------------------------------------------
// policy helpers (all deterministic on the tape)
// ---------------------------------------------------------------------------

fn head_action(advisor: &mut MarketAdvisor, obs: &[f64], venue: &str, sym: &str) -> usize {
    advisor.decide(&MarketState::from_obs(obs, venue, sym)).action
}

fn run_full_ac(env: &mut TapeExecEnv, ac: &mut ActorCritic) -> rl::exec::ExecRunStats {
    env.run_policy(|obs: &[f64]| {
        let _ = ac.forward(obs);
        ac.argmax()
    })
}

fn run_full_guided(
    env: &mut LayaGuidedEnv<TapeExecEnv>,
    ac: &mut ActorCritic,
) -> rl::exec::ExecRunStats {
    // full-slice held-out run: reset the inner tape env over its whole
    // slice, refresh the advisor decision, then grade the POLICY (β=0)
    let mut rng = Rng::new(0x9EED);
    let obs8 = env.inner.reset_full();
    env.fresh_decision(&obs8);
    let mut obs = env.extend(&obs8);
    loop {
        let action = {
            let _ = ac.forward(&obs);
            ac.argmax()
        };
        let (nobs, _r, done) = env.step(action, &mut rng);
        obs = nobs;
        if done {
            break;
        }
    }
    env.inner.stats.clone()
}

fn dump_ledger(env: &TapeExecEnv, path: &str) {
    let l: &PerfLedger = &env.ledger;
    if l.is_empty() {
        return;
    }
    // csv_header()/csv_row() already end with '\n'
    let mut csv = engine::ledger::TradeRecord::csv_header();
    for row in l.rows() {
        csv.push_str(&row.csv_row());
    }
    if let Some(parent) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(parent).ok();
    }
    std::fs::write(path, csv).ok();
}

fn ppo_cfg() -> PpoConfig {
    PpoConfig {
        lr: 5.0e-4,
        ent_coef: 0.005,
        epochs: 3,
        minibatch: 64,
        max_ep_steps: 200,
        value_clip: 0.2,
        kl_target: 0.03,
        anneal_lr_frac: 0.1,
        anneal_ent_frac: 0.25,
        cvar_alpha: 0.15,
        cvar_lambda: 0.5,
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// the per-pair pipeline
// ---------------------------------------------------------------------------

fn run_pair(t: &Tape, ledger_dir: &str, tier: f64) -> PairResult {
    let mut r = PairResult {
        venue: t.venue.clone(),
        pair: t.pair.clone(),
        kind: t.kind.clone(),
        captured_at_ms: t.captured_at_ms,
        pnl_at_tiers: RETIER_BPS.iter().map(|&f| (f, 0.0)).collect(),
        ..Default::default()
    };
    let bars = rl::taps::bucket_tape(&t.ticks, 1_000);
    r.bars = bars.len();
    let mean_px = bars.iter().map(|b: &Bar| b.c).sum::<f64>() / bars.len().max(1) as f64;
    // sparse tapes: shorter reference window so more of the tape stays quotable
    let slow = if r.bars >= 900 { 300 } else if r.bars >= 600 { 200 } else { 120 };
    r.slow = slow;
    let label_win = 60usize;
    let hcfg = HindsightCfg {
        lot_size: LOT_USD / mean_px.max(1e-9), // $620/lot regardless of the pair price
        maker_fee_bps: tier,
        ..HindsightCfg::default()
    };

    // ---- 1. hindsight-PnL supervision + head training ----
    let mut samples = samples_from_tape(&bars, "live-pairs", &t.venue, &t.pair, label_win, slow, &hcfg);
    // big tapes: stride-sample (keep time order) — adjacent rows share
    // most of their 60-bar label window anyway
    let stride = if samples.len() > 2500 { 2 } else { 1 };
    if stride > 1 {
        samples = samples.into_iter().step_by(stride).collect();
    }
    r.rows = samples.len();
    if samples.len() < 120 {
        r.verdict = "SKIP_THIN".into();
        r.reason = format!("only {} supervised rows", samples.len());
        return r;
    }
    let dataset = TapDataset { supervised: samples, probes: vec![], report: TapDatasetReport::default() };
    let tcfg = TapTrainCfg { epochs: 30, patience: 8, batch: 128, hindsight: hcfg, ..TapTrainCfg::default() };
    let (advisor, out) = train_on_taps(&dataset, tcfg);
    r.head_net_bps = out.action_net_bps_pred;
    r.head_pnl = out.action_pnl_pred;
    r.rule_pnl = out.action_pnl_rule;
    r.oracle_pnl = out.action_pnl_oracle;
    r.keep_pnl = out.action_pnl_keep;
    r.breakeven_bps = tier + out.action_net_bps_pred / 2.0;

    // ---- 2. RL on this pair's own tape ----
    // thin tapes (< 1500 bars) grade on a 50/50 split so the held-out
    // tail stays big enough for an execution grade
    let warm = slow + 5;
    let usable = r.bars.saturating_sub(warm);
    let train_frac = if r.bars < 1500 { 0.5 } else { 0.65 };
    let train_end = warm + ((usable as f64) * train_frac) as usize;
    let exec_cfg = TapeExecCfg { econ: hcfg, slow_window: slow, decision_bars: 10, episode_bars: 600, zeta: 2.0, eta: 10.0 };
    let rl_ok = r.bars >= train_end + 180;
    if !rl_ok {
        verdict_for(&mut r, false);
        return r;
    }
    let eval_slice = (train_end, r.bars);
    let train_slice = (warm, train_end);

    // (a) neutral — always keep the default multipliers
    {
        let mut ev = TapeExecEnv::new(bars.clone(), eval_slice, exec_cfg);
        let st = ev.run_policy(|_| 0);
        r.neutral_pnl = st.pnl_usd;
    }
    // (b) the trained System-1 head AS the policy (obs -> MarketState)
    {
        let mut ev = TapeExecEnv::new(bars.clone(), eval_slice, exec_cfg);
        let mut adv = advisor;
        let st = ev.run_policy(|obs: &[f64]| head_action(&mut adv, obs, &t.venue, &t.pair));
        r.headpol_pnl = st.pnl_usd;
    }
    // (c) PPO+ on the train slice (8-dim obs)
    let mut ppo_ac = {
        let mut env = TapeExecEnv::new(bars.clone(), train_slice, exec_cfg);
        let mut rng = Rng::new(2026_1122 ^ r.bars as u64);
        let ac = ActorCritic::new_orthogonal(Nets { obs: 8, hidden: 32, actions: 7 }, &mut rng);
        let mut tr = PpoTrainer::new(ac, ppo_cfg());
        let _ = tr.train(&mut env, &mut rng, 18, 4);
        tr.ac
    };
    {
        let mut ev = TapeExecEnv::new(bars.clone(), eval_slice, exec_cfg);
        let st = run_full_ac(&mut ev, &mut ppo_ac);
        r.ppo_pnl = st.pnl_usd;
    }
    // (d) Laya-guided PPO+ (the advisor distills ONLINE while training)
    let mut guided_ac = {
        let mut env = LayaGuidedEnv::new(
            TapeExecEnv::new(bars.clone(), train_slice, exec_cfg),
            GuidedCfg { beta: 0.15, distill: true, seed: 2026_1122 },
        );
        let mut rng = Rng::new(2026_1122 ^ 0xBEEF);
        let ac = ActorCritic::new_orthogonal(Nets { obs: 15, hidden: 32, actions: 7 }, &mut rng);
        let mut tr = PpoTrainer::new(ac, ppo_cfg());
        let _ = tr.train(&mut env, &mut rng, 18, 4);
        tr.ac
    };
    {
        let mut ev = LayaGuidedEnv::new(
            TapeExecEnv::new(bars.clone(), eval_slice, exec_cfg),
            GuidedCfg { beta: 0.0, distill: false, seed: 2026_1122 },
        );
        let st = run_full_guided(&mut ev, &mut guided_ac);
        r.guided_pnl = st.pnl_usd;
    }
    // (e) SAC — the LONGER budget: 2x PPO+'s env steps (PPO+ used 18x4
    //     episodes x ~60 steps ≈ 4300 env steps; SAC runs 144 episodes x
    //     60 steps ≈ 8600) with 2 gradient updates per step.
    let mut sac_tr = {
        let mut env = TapeExecEnv::new(bars.clone(), train_slice, exec_cfg);
        let mut rng = Rng::new(2026_1122 ^ 0xC0FFEE);
        let cfg = SacConfig {
            lr: 1.0e-3,
            warmup: 600,
            batch: 64,
            updates_per_step: 2, // the longer-budget setting
            replay_cap: 80_000,
            target_entropy_frac: 0.75,
            tau: 0.005,
            ..Default::default()
        };
        let mut tr = SacTrainer::new(env.obs_dim(), env.n_actions(), cfg, &mut rng);
        let _ = tr.train(&mut env, &mut rng, 144, 1);
        tr
    };
    {
        let mut ev = TapeExecEnv::new(bars.clone(), eval_slice, exec_cfg);
        let st = ev.run_policy(|obs: &[f64]| sac_tr.act(obs));
        r.sac_pnl = st.pnl_usd;
    }

    // ---- best RL policy of {ppo+, guided, sac} ----
    let mut best = ("ppo+", r.ppo_pnl);
    if r.guided_pnl > best.1 {
        best = ("guided ppo+", r.guided_pnl);
    }
    if r.sac_pnl > best.1 {
        best = ("sac", r.sac_pnl);
    }
    r.best_rl = best.0.to_string();
    r.best_rl_pnl = best.1;

    // ---- the REAL trades of the best policy: re-run on the held-out
    //      slice (deterministic) and dump the per-trade ledger ----
    let mut ev_best = TapeExecEnv::new(bars.clone(), eval_slice, exec_cfg);
    let st = match best.0 {
        "sac" => ev_best.run_policy(|obs: &[f64]| sac_tr.act(obs)),
        "guided ppo+" => {
            let mut gev = LayaGuidedEnv::new(
                TapeExecEnv::new(bars.clone(), eval_slice, exec_cfg),
                GuidedCfg { beta: 0.0, distill: false, seed: 2026_1122 },
            );
            let st = run_full_guided(&mut gev, &mut guided_ac);
            ev_best = gev.inner; // the inner tape env holds the ledger
            st
        }
        _ => run_full_ac(&mut ev_best, &mut ppo_ac),
    };
    r.sharpe_hr = st.sharpe_per_hour(10);
    r.max_dd = st.max_drawdown();
    r.fills_eval = st.fills;
    r.fees_usd = st.fees_usd;
    // v0.7: the exact fee-tier re-pricing — Σ raw notional over ALL fills
    // (fees are linear in the tier; fills/edges/markouts never depend on f)
    r.raw_notional_usd = ev_best.ledger.rows().iter().map(|x| x.price * x.qty_base).sum();
    r.pnl_at_tiers = RETIER_BPS
        .iter()
        .map(|&f| {
            let pnl_f = r.best_rl_pnl - (f - tier) / 1.0e4 * r.raw_notional_usd;
            (f, pnl_f)
        })
        .collect();
    dump_ledger(
        &ev_best,
        &format!(
            "{ledger_dir}/{}__{}{}.csv",
            t.venue,
            t.pair,
            if (tier - DESK_FEE_BPS).abs() < 1e-9 { String::new() } else { format!("_f{tier}") }
        ),
    );

    verdict_for(&mut r, true);
    // the flip tier (AFTER the verdict): the pair is LIVE at its own
    // tier, else the HIGHEST lower tier where the verdict would flip to
    // TRADE_LIVE — the "pair needs fee ≤ X" answer
    r.flip_fee_tier = if r.verdict == "TRADE_LIVE" {
        tier
    } else {
        let mut flip = f64::NAN;
        for &f in RETIER_BPS.iter() {
            if verdict_at_tier(&r, tier, f).0 == "TRADE_LIVE" {
                flip = f;
                break;
            }
        }
        flip
    };
    r
}

// ---------------------------------------------------------------------------
// checkpoint (resume across sessions)
// ---------------------------------------------------------------------------

/// TSV fields in a FIXED order (tab-separated; reason is last and never
/// contains a tab). v0.7 appends the tier fields (older 25-field lines
/// still load — `r_from_tsv` defaults them).
fn r_tsv(r: &PairResult) -> String {
    format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        r.venue, r.pair, r.kind, r.bars, r.rows, r.slow, r.head_net_bps, r.head_pnl, r.rule_pnl,
        r.oracle_pnl, r.keep_pnl, r.breakeven_bps, r.neutral_pnl, r.headpol_pnl, r.ppo_pnl,
        r.guided_pnl, r.sac_pnl, r.best_rl, r.best_rl_pnl, r.sharpe_hr, r.max_dd, r.fills_eval,
        r.fees_usd, r.raw_notional_usd,
        r.pnl_at_tiers.iter().map(|(f, p)| format!("{f}:{p:.2}")).collect::<Vec<_>>().join(";"),
        r.flip_fee_tier, r.verdict, r.reason, r.captured_at_ms
    )
}

fn r_from_tsv(line: &str) -> Option<PairResult> {
    let f: Vec<&str> = line.split('\t').collect();
    if f.len() < 25 {
        return None;
    }
    let p = |i: usize| f.get(i).and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
    let u = |i: usize| f.get(i).and_then(|x| x.parse::<u64>().ok()).unwrap_or(0) as u64;
    let s = |i: usize| f.get(i).unwrap_or(&"").to_string();
    let tiers = f
        .get(24)
        .map(|x| {
            x.split(';')
                .filter_map(|kv| {
                    let mut it = kv.split(':');
                    let a = it.next()?.parse::<f64>().ok()?;
                    let b = it.next()?.parse::<f64>().ok()?;
                    Some((a, b))
                })
                .collect::<Vec<_>>()
        })
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| RETIER_BPS.iter().map(|&x| (x, 0.0)).collect());
    Some(PairResult {
        venue: s(0),
        pair: s(1),
        kind: s(2),
        bars: u(3) as usize,
        rows: u(4) as usize,
        slow: u(5) as usize,
        head_net_bps: p(6),
        head_pnl: p(7),
        rule_pnl: p(8),
        oracle_pnl: p(9),
        keep_pnl: p(10),
        breakeven_bps: p(11),
        neutral_pnl: p(12),
        headpol_pnl: p(13),
        ppo_pnl: p(14),
        guided_pnl: p(15),
        sac_pnl: p(16),
        best_rl: s(17),
        best_rl_pnl: p(18),
        sharpe_hr: p(19),
        max_dd: p(20),
        fills_eval: u(21),
        fees_usd: p(22),
        raw_notional_usd: p(23),
        pnl_at_tiers: tiers,
        flip_fee_tier: f.get(25).and_then(|x| x.parse::<f64>().ok()).unwrap_or(f64::NAN),
        verdict: if f.len() < 27 { s(23) } else { s(26) },
        reason: if f.len() < 27 { s(24) } else { s(27) },
        // v0.12: the graded window — 0 on old checkpoints (regrades
        // once), then stable while the tape file is unchanged
        captured_at_ms: u(28),
    })
}

fn load_checkpoint(path: &str) -> Vec<PairResult> {
    let mut out = Vec::new();
    if let Ok(s) = std::fs::read_to_string(path) {
        for line in s.lines() {
            if line.starts_with("venue\t") || line.trim().is_empty() {
                continue;
            }
            if let Some(r) = r_from_tsv(line) {
                out.push(r);
            }
        }
    }
    out
}

fn save_checkpoint(path: &str, results: &[PairResult]) {
    let mut s = String::from("venue\tpair\tkind\tbars\trows\tslow\thead_net_bps\thead_pnl\trule_pnl\toracle_pnl\tkeep_pnl\tbreakeven_bps\tneutral_pnl\thead_policy_pnl\tppo_pnl\tguided_pnl\tsac_pnl\tbest_rl\tbest_rl_pnl\tsharpe_hr\tmax_dd\tfills\tfees_usd\traw_notional_usd\tpnl_at_tiers\tflip_fee_tier\tverdict\treason\tcaptured_at_ms\n");
    for r in results {
        s.push_str(&r_tsv(r));
        s.push('\n');
    }
    std::fs::write(path, s).ok();
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

fn main() {
    let dir = data_dir();
    let tape_dir = format!("{dir}/live_pairs");
    let ledger_dir = format!("{dir}/backtest/live_pairs_trades");
    std::fs::create_dir_all(&ledger_dir).ok();
    let tier = fee_tier_bps();
    let tier_suffix = if (tier - DESK_FEE_BPS).abs() < 1e-9 { String::new() } else { format!("_f{tier}") };
    let tapes = load_tapes(&tape_dir);
    println!("=== LIVE-PAIRS PROFITABILITY STUDY (fee tier {tier:+.2} bps maker) ===");
    println!(
        "economics: maker fee {tier:+.2} bps (this run's tier), ${:.0}/lot ladder, 2σ distance, 3 levels — break-even fee + exact re-pricing at {:?} bps reported per pair",
        LOT_USD, RETIER_BPS
    );
    if tapes.is_empty() {
        println!("\nno tapes under {tape_dir} — run scripts/capture_live_pairs.py first");
        return;
    }
    // optional subset regrade (comma list venue__PAIR)
    let filter: Vec<String> = std::env::var("PAIRS_FILTER")
        .map(|v| v.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
        .unwrap_or_default();
    if !filter.is_empty() {
        println!("PAIRS_FILTER: {} pair(s)", filter.len());
    }
    println!("\n{} tapes loaded (blue chips, live perps, new listings)\n", tapes.len());

    let t0 = Instant::now();
    let ckpt_path = format!("{dir}/backtest/live_pairs_partial{tier_suffix}.tsv");
    let force = std::env::var("FORCE").map(|v| v == "1").unwrap_or(false);
    let prior = load_checkpoint(&ckpt_path);
    if !prior.is_empty() && !force {
        println!("resuming: {} pairs already graded (FORCE=1 regrades)", prior.len());
    }
    let mut results: Vec<PairResult> = prior;
    for (i, t) in tapes.iter().enumerate() {
        if !filter.is_empty() && !filter.contains(&format!("{}__{}", t.venue, t.pair)) {
            continue;
        }
        // already graded THIS EXACT WINDOW (checkpoint) — skip unless
        // FORCE or the tape was re-captured since (window changed)
        if !force {
            if let Some(existing) = results.iter().find(|r| r.venue == t.venue && r.pair == t.pair) {
                if existing.captured_at_ms == t.captured_at_ms {
                    println!(
                        "  [{:>2}/{}] {:<9} {:<14} cached — {} (head {:+.1} bps, {} {:+.1})",
                        i + 1, tapes.len(), t.venue, t.pair, existing.verdict, existing.head_net_bps, existing.best_rl, existing.best_rl_pnl
                    );
                    continue;
                }
                println!(
                    "  [{:>2}/{}] {:<9} {:<14} re-captured (window {} -> {}) — regrading",
                    i + 1, tapes.len(), t.venue, t.pair, existing.captured_at_ms, t.captured_at_ms
                );
                results.retain(|r| !(r.venue == t.venue && r.pair == t.pair));
            }
        } else {
            results.retain(|r| !(r.venue == t.venue && r.pair == t.pair));
        }
        let tp = Instant::now();
        let r = run_pair(t, &ledger_dir, tier);
        println!(
            "  [{:>2}/{}] {:<9} {:<14} {:>5} bars {:>5} rows  head {:+6.1} bps  b.e.fee {:>5.1}  rl[{}] {:+8.1}  fills {:>4}  flip≤{}  {:<10} {:.1}s",
            i + 1,
            tapes.len(),
            t.venue,
            t.pair,
            r.bars,
            r.rows,
            r.head_net_bps,
            r.breakeven_bps,
            r.best_rl,
            r.best_rl_pnl,
            r.fills_eval,
            if r.flip_fee_tier.is_nan() { "never".to_string() } else { format!("{:.2}bps", r.flip_fee_tier) },
            r.verdict,
            tp.elapsed().as_secs_f64()
        );
        results.push(r);
        save_checkpoint(&ckpt_path, &results);
    }
    println!("\nall pairs graded in {:.1}s", t0.elapsed().as_secs_f64());

    // ---- the table ----
    println!("\n=== THE CROSS-PAIR PROFITABILITY TABLE (held-out tails, real fees) ===");
    println!(
        "{:<9} {:<14} {:>6} {:>6} {:>8} {:>7} {:>8} {:>8} {:>8} {:>8} {:>7} {:>5} {:>10}",
        "venue", "pair", "bars", "rows", "headbps", "b.e.fee", "neutral", "ppo+", "guided", "sac", "sh/hr", "fills", "verdict"
    );
    for r in &results {
        if r.verdict.starts_with("SKIP") {
            println!(
                "{:<9} {:<14} {:>6} {:>6}  ---- skipped: {} ----",
                r.venue, r.pair, r.bars, r.rows, r.reason
            );
            continue;
        }
        println!(
            "{:<9} {:<14} {:>6} {:>6} {:>+8.1} {:>7.1} {:>8.1} {:>8.1} {:>8.1} {:>8.1} {:>7.2} {:>5} {:>10}",
            r.venue, r.pair, r.bars, r.rows, r.head_net_bps, r.breakeven_bps, r.neutral_pnl, r.ppo_pnl, r.guided_pnl, r.sac_pnl, r.sharpe_hr, r.fills_eval, r.verdict
        );
    }

    // ---- the gate summary ----
    let live: Vec<&PairResult> = results.iter().filter(|r| r.verdict == "TRADE_LIVE").collect();
    let watch: Vec<&PairResult> =
        results.iter().filter(|r| r.verdict == "WATCH" || r.verdict == "WATCH_THIN").collect();
    println!("\n=== THE LIVE-TRADING GATE ===");
    println!("  TRADE_LIVE : {} pairs", live.len());
    for r in &live {
        println!("    {:<9} {:<14} {}", r.venue, r.pair, r.reason);
    }
    println!("  WATCH      : {} pairs", watch.len());
    for r in &watch {
        println!("    {:<9} {:<14} {}", r.venue, r.pair, r.reason);
    }

    // ---- artifacts ----
    let mut csv = String::from(
        "venue,pair,kind,bars,rows,slow,head_net_bps,head_pnl_usd,rule_pnl_usd,oracle_pnl_usd,keep_pnl_usd,breakeven_fee_bps,neutral_pnl_usd,head_policy_pnl_usd,ppo_pnl_usd,guided_pnl_usd,sac_pnl_usd,best_rl,best_rl_pnl_usd,sharpe_per_hour,max_dd_usd,fills_eval,fees_usd,raw_notional_usd,pnl_at_100bps,pnl_at_50bps,pnl_at_25bps,pnl_at_0bps,flip_fee_tier_bps,verdict,reason\n",
    );
    for r in &results {
        let at = |f: f64| r.pnl_at_tiers.iter().find(|(x, _)| (*x - f).abs() < 1e-9).map(|(_, p)| *p).unwrap_or(0.0);
        csv.push_str(&format!(
            "{},{},{},{},{},{},{:.3},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{:.2},{:.3},{:.2},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},\"{}\"\n",
            r.venue, r.pair, r.kind, r.bars, r.rows, r.slow, r.head_net_bps, r.head_pnl, r.rule_pnl, r.oracle_pnl, r.keep_pnl,
            r.breakeven_bps, r.neutral_pnl, r.headpol_pnl, r.ppo_pnl, r.guided_pnl, r.sac_pnl, r.best_rl, r.best_rl_pnl,
            r.sharpe_hr, r.max_dd, r.fills_eval, r.fees_usd, r.raw_notional_usd, at(1.0), at(0.5), at(0.25), at(0.0),
            if r.flip_fee_tier.is_nan() { "".to_string() } else { format!("{:.2}", r.flip_fee_tier) },
            r.verdict, r.reason.replace('"', "'")
        ));
    }
    std::fs::write(format!("{dir}/backtest/live_pairs_profit{tier_suffix}.csv"), &csv).ok();
    // the DESK-tier file keeps its canonical name (the UI reads it)
    if tier_suffix.is_empty() {
        std::fs::write(format!("{dir}/backtest/live_pairs_profit.csv"), csv).ok();
    }

    let mut json = String::from("{\"pairs\":[");
    let rows: Vec<String> = results
        .iter()
        .map(|r| {
            let tiers: Vec<String> = r
                .pnl_at_tiers
                .iter()
                .map(|(f, p)| {
                    let (v, _) = verdict_at_tier(r, tier, *f);
                    format!("{{\"fee_tier_bps\":{f:.2},\"pnl_usd\":{p:.2},\"verdict\":\"{v}\"}}")
                })
                .collect();
            format!(
                "{{\"venue\":\"{}\",\"pair\":\"{}\",\"kind\":\"{}\",\"bars\":{},\"rows\":{},\"head_net_bps\":{:.3},\"breakeven_fee_bps\":{:.3},\"head\":{{\"pred\":{:.2},\"rule\":{:.2},\"oracle\":{:.2},\"keep\":{:.2}}},\"rl\":{{\"neutral\":{:.2},\"head_policy\":{:.2},\"ppo\":{:.2},\"guided\":{:.2},\"sac\":{:.2},\"best\":\"{}\",\"best_pnl\":{:.2},\"sharpe_hr\":{:.3},\"max_dd\":{:.2},\"fills\":{},\"fees_usd\":{:.2}}},\"raw_notional_usd\":{:.2},\"tiers\":[{}],\"flip_fee_tier_bps\":{},\"verdict\":\"{}\",\"reason\":\"{}\"}}",
                r.venue, r.pair, r.kind, r.bars, r.rows, r.head_net_bps, r.breakeven_bps,
                r.head_pnl, r.rule_pnl, r.oracle_pnl, r.keep_pnl,
                r.neutral_pnl, r.headpol_pnl, r.ppo_pnl, r.guided_pnl, r.sac_pnl, r.best_rl, r.best_rl_pnl, r.sharpe_hr, r.max_dd, r.fills_eval, r.fees_usd,
                r.raw_notional_usd, tiers.join(","),
                if r.flip_fee_tier.is_nan() { "null".to_string() } else { format!("{:.2}", r.flip_fee_tier) },
                r.verdict, r.reason.replace('"', "'")
            )
        })
        .collect();
    json.push_str(&rows.join(","));
    json.push_str(&format!(
        "],\"economics\":{{\"desk_maker_fee_bps\":{DESK_FEE_BPS},\"run_fee_tier_bps\":{tier:.2},\"lot_usd\":{LOT_USD},\"d0_sigma\":2.0}},\"gate\":{{\"trade_live\":{},\"watch\":{}}}}}",
        live.len(), watch.len()
    ));
    if tier_suffix.is_empty() {
        std::fs::write(format!("{dir}/laya/pairs_eval.json"), json).ok();
    } else {
        std::fs::write(format!("{dir}/laya/pairs_eval{tier_suffix}.json"), json).ok();
    }
    println!(
        "\noutputs: {dir}/backtest/live_pairs_profit{tier_suffix}.csv, {dir}/laya/pairs_eval{tier_suffix}.json, {ledger_dir}/<venue>__<pair>{tier_suffix}.csv (the real trades)"
    );
}
