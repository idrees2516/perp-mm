//! **Live-tap training** — the Laya System-1 heads trained on the REAL
//! captured market data, not on simulator hindsight.
//!
//! Data sources (all captured live in earlier sessions, under
//! `data/`):
//!
//! | tap | file | supervision |
//! |---|---|---|
//! | Deribit BTC-PERPETUAL tape | `deribit/perp_trades_12h.json` (80,000 trades) | 1-second buckets -> 8-dim microstructure state + hindsight labels from the REALIZED next 60 s |
//! | Deribit DVOL-30 index | `deribit/dvol_30d_1h.json` (hourly candles) | vol-regime states + labels from the realized next 24 h of implied vol |
//! | Deribit option tapes | `deribit/opttrades_*.json` (3 puts) | underlying-index states + option-flow toxicity labels |
//! | 14-venue book probes | `probes/*_book.json` | unlabeled -> **probe states** (the advisor reads the REAL venue books after training; reported, never supervised) |
//!
//! Every supervised row is a [`laya::MarketState`] — the EXACT feature
//! layout `rl::env::TuneEnv` and `rl::guided::LayaGuidedEnv` expose — so a
//! checkpoint trained here drops into the RL loop with zero translation.
//! Labels use the same head semantics as
//! [`laya::MarketAdvisor::learn_from_transition`] (regime / widen / lean /
//! toxicity / inv_pressure / action) so live online distillation keeps
//! sharpening what the taps already taught.
//!
//! Training protocol (the "maximum efficiency" ask): time-ordered
//! train/val split (no leakage across the boundary), shuffled-minibatch
//! Adam distillation (`Laya::fit_minibatch`), early stopping on
//! validation loss with best-checkpoint restore, and a held-out
//! calibration pass (per-head temperature fit + ECE/accuracy report).
//! The whole pipeline is throughput-measured (rows/sec, µs/decision).
//!
//! **PnL action supervision (sharper than the rule)**: every supervised
//! row also carries the **REALIZED PnL of each of the 7 hindsight
//! actions** — a counterfactual quote-and-fill pass over the realized
//! label window (each action's spread/skew/size multipliers held for the
//! window, ladder quoted at the previous close, filled by the tape's
//! own highs/lows, maker fees paid, inventory marked at the window
//! close). The action label becomes the hindsight-argmax-PnL action, and
//! the action head trains on a **PnL-weighted soft target**
//! `softmax((pnl_a − pnl_keep)/scale)` — supervision graded by what each
//! nudge actually earned, not by a hand rule.
//!
//! **Continual learning**: [`continual_on_taps`] streams the tape in
//! time order — prequential forward-validation on each unseen chunk,
//! then chunk training mixed with a replay ring of older rows (the
//! anti-forgetting term), with a measured retention/forgetting metric on
//! the first chunk. The online distillation path
//! (`MarketAdvisor::learn_from_transition`, `LayaGuidedEnv`) keeps the
//! same loop running live.

use std::time::Instant;

use laya::{Calib, Kind, MarketAdvisor, MarketState, StateView, Target};
use micro::Rng;
use xconn::json::{self, Value};

/// One supervised row from a live tap.
#[derive(Clone, Debug)]
pub struct TapSample {
    pub state: MarketState,
    /// Head labels, in `QUESTIONS` registration order.
    pub regime: usize,
    pub widen: usize,
    pub lean: usize,
    pub toxicity: f64,
    pub inv_pressure: f64,
    /// **Hindsight-optimal action** = argmax realized PnL over the 7
    /// actions (the sharper label; `keep` wins ties).
    pub action: usize,
    /// The v0.4 rule label (kept for the honest head-to-head report).
    pub action_rule: usize,
    /// **Realized PnL (USD) of EACH hindsight action** over the label
    /// window — the counterfactual quote-and-fill pass.
    pub pnl_actions: [f64; 7],
    /// Filled notional (USD) of each hindsight action (for bps stats).
    pub notional_actions: [f64; 7],
    /// The window-sigma P&L of one base lot (USD) at this state — the
    /// natural normalization for the PnL soft target (σ_ref·mid·lot·
    /// base_lots·√label_win, recorded when the labels were graded).
    pub pnl_scale: f64,
    /// Tap provenance (reporting only).
    pub source: &'static str,
}

/// A venue book probe — a REAL state we read (never supervise).
#[derive(Clone, Debug)]
pub struct TapProbe {
    pub venue: String,
    pub state: MarketState,
    pub mid: f64,
    pub spread_bps: f64,
}

/// Dataset provenance for the report.
#[derive(Clone, Debug, Default)]
pub struct TapDatasetReport {
    pub deribit_perp_rows: usize,
    pub dvol_rows: usize,
    pub option_rows: usize,
    pub supervised_rows: usize,
    pub probe_books: usize,
    pub tape_first_ts: Option<u64>,
    pub tape_last_ts: Option<u64>,
}

impl TapDatasetReport {
    pub fn print(&self) {
        println!(
            "  deribit-perp tape : {:>5} supervised rows",
            self.deribit_perp_rows
        );
        println!("  dvol-30 tape      : {:>5} supervised rows", self.dvol_rows);
        println!(
            "  option tapes      : {:>5} supervised rows (3 instruments)",
            self.option_rows
        );
        println!(
            "  book probes       : {:>5} REAL venue states (unlabeled, eval-only)",
            self.probe_books
        );
        if let (Some(a), Some(b)) = (self.tape_first_ts, self.tape_last_ts) {
            println!("  perp tape window  : {:.1} minutes", (b - a) as f64 / 60_000.0);
        }
    }
}

// ---------------------------------------------------------------------------
// tap ingestion -> bars
// ---------------------------------------------------------------------------

/// One aggregated bar off a real tape (price process + signed flow).
/// `ts_ms` is the bucket's opening timestamp (first trade in it).
#[derive(Clone, Copy, Debug, Default)]
pub struct Bar {
    pub ts_ms: u64,
    pub o: f64,
    pub c: f64,
    pub h: f64,
    pub l: f64,
    /// signed flow (taker buys − taker sells), in native units
    pub flow: f64,
    /// absolute flow volume
    pub vol: f64,
}

impl Bar {
    fn from_trades(ts_ms: u64, trades: &[(f64, f64, i32)], open: f64) -> Bar {
        // trades: (price, amount, dir) already time-sorted
        let mut b = Bar { ts_ms, o: open, c: open, h: open.max(1e-9), l: open.min(f64::INFINITY), flow: 0.0, vol: 0.0 };
        for (p, a, d) in trades {
            let p = *p;
            b.c = p;
            b.h = b.h.max(p);
            b.l = if b.l.is_finite() { b.l.min(p) } else { p };
            b.flow += *a * *d as f64;
            b.vol += *a;
        }
        if !b.l.is_finite() {
            b.l = b.o;
        }
        b
    }

    /// The bar's mid proxy (quote on the previous close, per the
    /// tick-crossing fill convention).
    pub fn mid(&self) -> f64 {
        0.5 * (self.o + self.c)
    }
}

/// Bucket a raw tape into `bucket_ms` bars (ts = first trade's bucket).
pub fn bucket_tape(ticks: &[(u64, f64, f64, i32)], bucket_ms: u64) -> Vec<Bar> {
    let mut bars: Vec<Bar> = Vec::new();
    let mut cur_bucket: Option<u64> = None;
    let mut acc: Vec<(f64, f64, i32)> = Vec::new();
    let mut open = 0.0f64;
    let mut open_ts = 0u64;
    for (ts, px, amt, dir) in ticks {
        let b = ts / bucket_ms.max(1);
        if cur_bucket != Some(b) {
            if cur_bucket.is_some() {
                let bar = Bar::from_trades(open_ts, &acc, open.max(1e-9));
                bars.push(bar);
            }
            cur_bucket = Some(b);
            open = *px;
            open_ts = *ts;
            acc.clear();
        }
        acc.push((*px, *amt, *dir));
    }
    if !acc.is_empty() {
        let bar = Bar::from_trades(open_ts, &acc, open.max(1e-9));
        bars.push(bar);
    }
    bars
}

// ---------------------------------------------------------------------------
// bar stream -> (MarketState, hindsight labels)
// ---------------------------------------------------------------------------

const FAST: usize = 30;
const SLOW: usize = 300;
const FLOW_EWMA: f64 = 0.05;
const OFI_WIN: usize = 5;

fn std_win(rets: &[f64]) -> f64 {
    let n = rets.len();
    if n < 4 {
        return 0.0;
    }
    let mean = rets.iter().sum::<f64>() / n as f64;
    let var = rets.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / (n - 1) as f64;
    var.sqrt()
}

// ---------------------------------------------------------------------------
// the hindsight-PnL quote/fill model (SHARED by the action labels and the
// tape-execution RL environment — same economics, one implementation)
// ---------------------------------------------------------------------------

/// Quoting economics of the counterfactual hindsight pass: the same
/// shape the engine's MultiLevel strategy and the browser replay use
/// (vol-scaled level distances 1 + 0.7·i, γ-inventory center skew, base
/// size with inventory taper, maker fees, hard inventory gates).
#[derive(Clone, Copy, Debug)]
pub struct HindsightCfg {
    /// Inventory-skew γ on the ladder center (per |I|/q_max, in d0 units).
    pub gamma: f64,
    /// Maker fee in bps of filled notional.
    pub maker_fee_bps: f64,
    /// Base size per level (lots).
    pub base_lots: f64,
    /// Base units per lot (BTC).
    pub lot_size: f64,
    /// Hard inventory limit (lots, signed both sides).
    pub q_max_lots: f64,
    /// Base level distance in sigmas of the reference per-bar vol.
    pub d0_sigma: f64,
    /// Ladder levels per side.
    pub levels: usize,
}

impl Default for HindsightCfg {
    fn default() -> Self {
        HindsightCfg {
            gamma: 0.12,
            maker_fee_bps: 1.5,
            base_lots: 10.0, // 0.1 BTC per level
            lot_size: 0.01,
            q_max_lots: 200.0, // 2 BTC
            // the desk's profitable default: 2σ base distance (at 1σ the
            // quoted edge sits below the 1.5 bps maker fee on this tape —
            // the fee-dominated regime, see the replay study)
            d0_sigma: 2.0,
            levels: 3,
        }
    }
}

/// One step of the shared ladder economics: quote one bar (around
/// `mid`), return the fills that the bar's own high/low produced.
/// Pure function — used by the hindsight labels AND `TapeExecEnv`.
pub fn ladder_quote_fills(
    mid: f64,
    inv_lots: f64,
    sigma_ref: f64,
    tuning: (f64, f64, f64),
    cfg: &HindsightCfg,
) -> Vec<(bool, f64, f64)> {
    // (we_bought, price, lots) for each fill this bar produced
    let (ds, dk, dq) = tuning;
    let d0 = (sigma_ref * mid * cfg.d0_sigma).max(1e-9);
    let shift = cfg.gamma * (inv_lots / cfg.q_max_lots) * d0 * dk;
    let center = mid - shift;
    let mut out = Vec::new();
    for i in 0..cfg.levels {
        let d = d0 * (1.0 + 0.7 * i as f64) * ds;
        // inventory taper on size (the desk's dynamic sizing),
        // whole-lot rounded (the ledger and the P&L account agree)
        let inv_scale = (1.0 - (inv_lots.abs() / cfg.q_max_lots)).clamp(0.0, 1.0);
        let sz = (cfg.base_lots * (0.5 + 0.5 * inv_scale) * dq).round().max(1.0);
        if inv_lots < cfg.q_max_lots {
            out.push((true, center - d, sz));
        }
        if inv_lots > -cfg.q_max_lots {
            out.push((false, center + d, sz));
        }
    }
    out
}

/// The per-action realized outcome of one hindsight window.
#[derive(Clone, Copy, Debug)]
pub struct HindsightPnl {
    /// Realized PnL per action (USD, mark-to-window-close, fees paid).
    pub pnl: [f64; 7],
    /// Filled notional per action (USD, one side).
    pub notional: [f64; 7],
    /// Fill count per action.
    pub fills: [u64; 7],
}

/// **The counterfactual pass**: for each of the 7 tuning actions, quote
/// the label window `i+1..=j` as if that action's multipliers had been
/// held for the whole window, fill against the tape's own highs/lows,
/// pay maker fees, respect the inventory gates, and mark the book at the
/// window close. Each action starts from flat inventory (an independent
/// counterfactual — "what would action a have earned from THIS state").
/// Deterministic given the bars; no randomness anywhere.
pub fn hindsight_action_pnls(
    bars: &[Bar],
    i: usize,
    label_win: usize,
    sigma_ref: f64,
    cfg: &HindsightCfg,
) -> HindsightPnl {
    let j = (i + label_win).min(bars.len() - 1);
    let mut out = HindsightPnl { pnl: [0.0; 7], notional: [0.0; 7], fills: [0u64; 7] };
    for a in 0..7usize {
        let tuning = crate::env::action_effect(a);
        let mut cash = 0.0f64;
        let mut inv = 0.0f64; // lots
        let mut notional = 0.0f64;
        let mut fills = 0u64;
        for t in i + 1..=j {
            let mid = bars[t - 1].c; // quote around the previous close
            for (we_bought, price, sz) in ladder_quote_fills(mid, inv, sigma_ref, tuning, cfg) {
                let filled = if we_bought { bars[t].l <= price } else { bars[t].h >= price };
                if !filled {
                    continue;
                }
                let usd = sz * cfg.lot_size * price;
                let fee = usd * cfg.maker_fee_bps / 1.0e4;
                if we_bought {
                    cash -= usd + fee;
                    inv += sz;
                } else {
                    cash += usd - fee;
                    inv -= sz;
                }
                notional += usd;
                fills += 1;
            }
        }
        // mark the residual book at the window close — the honest
        // realized PnL of this action from this state
        let pnl = cash + inv * cfg.lot_size * bars[j].c;
        out.pnl[a] = pnl;
        out.notional[a] = 0.5 * notional;
        out.fills[a] = fills;
    }
    out
}

/// Argmax over the 7 hindsight PnLs (ties -> `keep`, index 0 — the
/// conservative default when nothing separates the actions).
pub fn argmax_pnl(pnl: &[f64; 7]) -> usize {
    let mut best = 0usize;
    let mut bp = f64::NEG_INFINITY;
    for (a, &v) in pnl.iter().enumerate() {
        if v > bp + 1e-12 {
            bp = v;
            best = a;
        }
    }
    best
}

/// Compute the feature stream + labels for one bar series.
/// Returns supervised samples (only bars with enough history AND a
/// realizable next window are supervised).
fn build_series(
    bars: &[Bar],
    source: &'static str,
    venue: &str,
    sym: &str,
    label_win: usize,
    hcfg: &HindsightCfg,
) -> Vec<TapSample> {
    build_series_slow(bars, source, venue, sym, label_win, SLOW, hcfg)
}

/// **The public per-pair entry point**: build supervised tap rows from ANY
/// bar series (any venue, any pair, bucketed by [`bucket_tape`]) — the
/// same feature estimators and the same hindsight-PnL labeling the
/// built-in taps use, with an explicit `slow` reference window for sparse
/// tapes. This is what the live-pairs profitability study runs on each
/// freshly captured tape.
pub fn samples_from_tape(
    bars: &[Bar],
    source: &'static str,
    venue: &str,
    sym: &str,
    label_win: usize,
    slow: usize,
    hcfg: &HindsightCfg,
) -> Vec<TapSample> {
    build_series_slow(bars, source, venue, sym, label_win, slow, hcfg)
}

/// Same, with a configurable slow-vol window (sparse tapes train with a
/// shorter one — documented per source).
fn build_series_slow(
    bars: &[Bar],
    source: &'static str,
    venue: &str,
    sym: &str,
    label_win: usize,
    slow: usize,
    hcfg: &HindsightCfg,
) -> Vec<TapSample> {
    let n = bars.len();
    if n < slow + label_win + 2 {
        // not enough real data to supervise anything — emit nothing
        return Vec::new();
    }
    // per-bar log returns
    let rets: Vec<f64> = bars
        .windows(2)
        .map(|w| (w[1].c / w[0].c.max(1e-12)).ln())
        .collect(); // len n-1, rets[i] = bar i+1's return
    // rolling flow EWMA
    let mut ewma_flow = 0.0f64;
    let mut ewma_abs = 0.0f64;
    let mut inv_ewma = 0.0f64;
    let mut inv_std: f64 = 1.0;
    let mut inv_hist: Vec<f64> = Vec::new();
    let mut vwap_num = 0.0;
    let mut vwap_den = 0.0;
    let mut out = Vec::new();
    // i indexes the STATE bar; features look BACK, labels look FORWARD
    for i in slow..n.saturating_sub(label_win + 1) {
        let bar = &bars[i];
        // ---- update rolling streams (inclusive of bar i) ----
        ewma_flow += (bar.flow - ewma_flow) * FLOW_EWMA;
        ewma_abs += (bar.vol - ewma_abs) * FLOW_EWMA;
        inv_ewma += (bar.flow - inv_ewma) * 0.01;
        inv_hist.push(inv_ewma);
        if inv_hist.len() > 512 {
            inv_hist.remove(0);
        }
        if inv_hist.len() % 64 == 0 && inv_hist.len() >= 64 {
            inv_std = (std_win(&inv_hist).max(1e-9), inv_std).0;
        }
        vwap_num = vwap_num * 0.9 + bar.c * bar.vol.max(1e-9);
        vwap_den = vwap_den * 0.9 + bar.vol.max(1e-9);
        // ---- features (all REAL, computed from the tape) ----
        let rets_fast: Vec<f64> = rets[i.saturating_sub(FAST) + 1..i + 1].to_vec();
        let rets_slow: Vec<f64> = rets[i.saturating_sub(slow) + 1..i + 1].to_vec();
        let sigma_fast = std_win(&rets_fast);
        let sigma_ref = std_win(&rets_slow).max(1e-9);
        let sigma_ratio = (sigma_fast / sigma_ref - 1.0).clamp(-3.0, 3.0);
        // imbalance: direction of net flow, in [-1, 1]
        let imbalance = if ewma_abs > 1e-12 { (ewma_flow / ewma_abs).clamp(-1.0, 1.0) } else { 0.0 };
        // OFI: net flow over the last few bars vs typical flow
        let ofi_win: f64 = bars[i.saturating_sub(OFI_WIN) + 1..i + 1].iter().map(|b| b.flow).sum();
        let ofi_scale = ewma_abs * OFI_WIN as f64 / 5.0 + 1e-12;
        let ofi = (ofi_win / ofi_scale).clamp(-3.0, 3.0);
        // inventory-pressure proxy: normalized accumulated flow
        let inv_norm = (inv_ewma / inv_std).clamp(-1.0, 1.0) * 0.8;
        // realized range as the spread proxy (no synthetic book in a tape)
        let range = ((bar.h - bar.l) / bar.c.max(1e-12)).max(1e-9);
        let range_ref = (sigma_ref * 4.0).max(1e-9);
        let spread = (range / range_ref).clamp(0.0, 3.0);
        // micro-price displacement: close vs VWAP, in vol units
        let vwap = vwap_num / vwap_den.max(1e-12);
        let micro_disp = ((bar.c - vwap) / (sigma_ref * 10.0 + 1e-12)).clamp(-3.0, 3.0);
        // jump: a >4-sigma bar-to-bar move
        let last_ret = rets.get(i - 1).copied().unwrap_or(0.0);
        let jump = last_ret.abs() > 4.0 * sigma_ref && last_ret.abs() > 0.0005;
        let t_left = ((i % 600) as f64) / 600.0;

        // ---- labels: the REALIZED next window ----
        let j = (i + label_win).min(n - 1);
        let ret_next = (bars[j].c / bar.c.max(1e-12)).ln();
        let rets_next: Vec<f64> = rets[i + 1..j].to_vec();
        let sigma_next = std_win(&rets_next).max(1e-12);
        let ratio_next = (sigma_next / sigma_ref - 1.0).clamp(-3.0, 3.0);
        let jump_next = ret_next.abs() > 4.0 * sigma_ref && ret_next.abs() > 0.0005;
        // next-window flow stats
        let flow_next: f64 = bars[i + 1..=j].iter().map(|b| b.flow).sum();
        let abs_next: f64 = bars[i + 1..=j].iter().map(|b| b.vol).sum();
        let imb_next = if abs_next > 1e-12 { (flow_next / abs_next).clamp(-1.0, 1.0) } else { 0.0 };
        let ofi_next = (flow_next / (abs_next / 5.0 + 1e-12)).clamp(-3.0, 3.0);
        let disp_next = ((bars[j].c - bars[j].o) / (sigma_ref * 10.0 + 1e-12)).clamp(-3.0, 3.0);
        let inv_next = inv_norm; // pressure at the decision bar (proxy)
        // regime: same thresholds as learn_from_transition
        let regime = if jump_next || ratio_next > 1.6 {
            3 // jumpy
        } else if ratio_next.abs() < 0.35 && ofi_next.abs() < 0.8 {
            0 // calm
        } else if imb_next.abs() > 0.55 {
            2 // trend
        } else {
            1 // chop
        };
        let widen = ((ratio_next - sigma_ratio).abs() > 0.25 || jump_next) as usize;
        let lean = (ofi_next.abs() > 1.0 || disp_next.abs() > 1.0) as usize;
        let toxicity = (ofi_next.abs() / 2.0).clamp(0.0, 1.0);
        let inv_pressure = inv_next.abs().clamp(0.0, 1.0);
        // ---- the v0.4 rule label (kept for the honest comparison) ----
        let action_rule = if ratio_next - sigma_ratio > 0.25 {
            1
        } else if sigma_ratio - ratio_next > 0.25 {
            2
        } else if ofi_next.abs() > 1.0 {
            6
        } else if inv_next.abs() > 0.5 {
            3
        } else if ofi_next.abs() < 0.3 && sigma_ratio.abs() < 0.35 {
            5
        } else {
            0
        };
        // ---- SHARPER SUPERVISION: the realized PnL of each hindsight
        // action over this window (the counterfactual quote-and-fill
        // pass), label = argmax realized PnL ----
        let hp = hindsight_action_pnls(bars, i, label_win, sigma_ref, hcfg);
        let action = argmax_pnl(&hp.pnl);
        let pnl_scale = sigma_ref * bar.c * hcfg.lot_size * hcfg.base_lots * (label_win as f64).sqrt();
        out.push(TapSample {
            state: MarketState {
                sigma_ratio,
                imbalance,
                inv_norm,
                spread,
                ofi,
                micro_disp,
                jump,
                t_left,
                venue: venue.to_string(),
                sym: sym.to_string(),
            },
            regime,
            widen,
            lean,
            toxicity,
            inv_pressure,
            action,
            action_rule,
            pnl_actions: hp.pnl,
            notional_actions: hp.notional,
            pnl_scale,
            source,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// tap loaders (real captured files)
// ---------------------------------------------------------------------------

fn read_json(path: &str) -> Option<Value> {
    std::fs::read_to_string(path).ok().and_then(|s| json::parse(&s).ok())
}

/// Deribit BTC-PERPETUAL trade tape -> supervised rows.
fn load_deribit_perp(data: &str, hcfg: &HindsightCfg) -> (Vec<TapSample>, Option<(u64, u64)>) {
    let path = format!("{data}/deribit/perp_trades_12h.json");
    let Some(v) = read_json(&path) else {
        return (Vec::new(), None);
    };
    let trades = v.get("trades").and_then(|t| t.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
    let mut ticks: Vec<(u64, f64, f64, i32)> = Vec::with_capacity(trades.len());
    let mut first = u64::MAX;
    let mut last = 0u64;
    for t in &trades {
        let ts = t.get("timestamp").and_then(|x| x.as_u64()).unwrap_or(0);
        let px = t.get("price").and_then(|x| x.as_f64()).unwrap_or(0.0);
        let amt = t.get("amount").and_then(|x| x.as_f64()).unwrap_or(0.0);
        // Deribit direction = the TAKER side; buy aggressor = +flow
        let dir = match t.get("direction").and_then(|x| x.as_str()).unwrap_or("buy") {
            "sell" => -1,
            _ => 1,
        };
        if px > 0.0 && ts > 0 {
            first = first.min(ts);
            last = last.max(ts);
            ticks.push((ts, px, amt, dir));
        }
    }
    if ticks.is_empty() {
        return (Vec::new(), None);
    }
    let bars = bucket_tape(&ticks, 1_000);
    let rows = build_series(&bars, "deribit-perp", "deribit", "BTC-PERP", 60, hcfg);
    (rows, Some((first, last)))
}

/// The REAL Deribit BTC-PERPETUAL tape as 1-second bars — the shared
/// loader for the hindsight labels, the tape-execution RL environment
/// and any replay. Returns `(bars, (first_ts_ms, last_ts_ms))`.
pub fn load_perp_bars(data: &str) -> Option<(Vec<Bar>, (u64, u64))> {
    let path = format!("{data}/deribit/perp_trades_12h.json");
    let v = read_json(&path)?;
    let trades = v.get("trades").and_then(|t| t.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
    let mut ticks: Vec<(u64, f64, f64, i32)> = Vec::with_capacity(trades.len());
    let mut first = u64::MAX;
    let mut last = 0u64;
    for t in &trades {
        let ts = t.get("timestamp").and_then(|x| x.as_u64()).unwrap_or(0);
        let px = t.get("price").and_then(|x| x.as_f64()).unwrap_or(0.0);
        let amt = t.get("amount").and_then(|x| x.as_f64()).unwrap_or(0.0);
        let dir = match t.get("direction").and_then(|x| x.as_str()).unwrap_or("buy") {
            "sell" => -1,
            _ => 1,
        };
        if px > 0.0 && ts > 0 {
            first = first.min(ts);
            last = last.max(ts);
            ticks.push((ts, px, amt, dir));
        }
    }
    if ticks.is_empty() {
        return None;
    }
    Some((bucket_tape(&ticks, 1_000), (first, last)))
}

/// DVOL-30 hourly candles -> vol-regime rows.
fn load_dvol(data: &str, hcfg: &HindsightCfg) -> Vec<TapSample> {
    let path = format!("{data}/deribit/dvol_30d_1h.json");
    let Some(v) = read_json(&path) else {
        return Vec::new();
    };
    let candles = v.get("data").and_then(|d| d.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
    let bars: Vec<Bar> = candles
        .iter()
        .filter_map(|c| {
            let ts = c.idx(0).and_then(|x| x.as_f64()).unwrap_or(0.0) as u64;
            let o = c.idx(1).and_then(|x| x.as_f64())?;
            let h = c.idx(2).and_then(|x| x.as_f64())?;
            let l = c.idx(3).and_then(|x| x.as_f64())?;
            let cl = c.idx(4).and_then(|x| x.as_f64())?;
            Some(Bar { ts_ms: ts, o, c: cl, h, l, flow: 0.0, vol: 1.0 })
        })
        .collect();
    if bars.len() < SLOW + 24 + 2 {
        return Vec::new();
    }
    build_series(&bars, "dvol", "deribit-dvol", "DVOL-30", 24, hcfg)
}

/// Deribit option trade tapes (underlying index path + option flow).
fn load_option_tapes(data: &str, hcfg: &HindsightCfg) -> Vec<TapSample> {
    let dir = format!("{data}/deribit");
    let names = [
        "opttrades_BTC_27NOV26_50000_P.json",
        "opttrades_BTC_27NOV26_56000_P.json",
        "opttrades_BTC_27NOV26_62000_P.json",
        "option_trades_tape.json",
    ];
    let mut out = Vec::new();
    for name in names {
        let path = format!("{dir}/{name}");
        let Some(v) = read_json(&path) else {
            continue;
        };
        let trades = v.get("trades").and_then(|t| t.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
        if trades.len() < 50 {
            continue;
        }
        // underlying index path + signed option notional flow
        let mut ticks: Vec<(u64, f64, f64, i32)> = Vec::with_capacity(trades.len());
        for t in &trades {
            let ts = t.get("timestamp").and_then(|x| x.as_u64()).unwrap_or(0);
            let px = t.get("index_price").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let amt = t.get("amount").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let dir = match t.get("direction").and_then(|x| x.as_str()).unwrap_or("buy") {
                "sell" => -1,
                _ => 1,
            };
            if px > 0.0 && ts > 0 {
                ticks.push((ts, px, amt, dir));
            }
        }
        // option tapes are sparse: bucket to 30 s so the bar stream covers
        // enough history for the rolling estimators
        let bars = bucket_tape(&ticks, 60_000);
        if bars.len() < 24 + 6 + 2 {
            continue;
        }
        // sparse tapes: 60-second bars, short slow window (24 bars),
        // small label horizon (6 bars) — the tapes span ~22 h with a
        // handful of prints per minute, so only a coarse window works
        out.extend(build_series_slow(&bars, "deribit-opt", "deribit-opt", "BTC-OPT-P", 6, 24, hcfg));
    }
    out
}

/// REAL venue book probes (unlabeled — eval-only states).
fn load_book_probes(data: &str) -> Vec<TapProbe> {
    let dir = format!("{data}/probes");
    let files = [
        ("hyperliquid_book.json", "hyperliquid"),
        ("bybit_book.json", "bybit"),
        ("okx_book.json", "okx"),
        ("bitget_book.json", "bitget"),
        ("gate_book.json", "gate"),
        ("kraken_book.json", "kraken"),
        ("coinbase_book.json", "coinbase"),
        ("paradex_perp_book.json", "paradex"),
        ("aevo_markets.json", "aevo"),
        ("paradex_option_book.json", "paradex-opt"),
    ];
    let mut out = Vec::new();
    for (file, venue) in files {
        let Some(v) = read_json(&format!("{dir}/{file}")) else {
            continue;
        };
        if let Some(p) = parse_generic_book(&v, venue) {
            out.push(p);
        }
    }
    out
}

/// Best level of one side, scanning up to N levels and picking the best
/// price for the side (max for bids / min for asks) — ordering-agnostic
/// across venues. Levels: `[px, qty]` arrays (string or numeric), dicts
/// with `px`/`sz` (hyperliquid), or dicts with `p`/`s` (gate).
fn best_level(levels: &Value, is_bid: bool) -> Option<(f64, f64)> {
    let arr: &[Value] = levels.as_arr()?;
    let mut best: Option<(f64, f64)> = None;
    for l in arr.iter().take(12) {
        let (px, q) = match l {
            Value::Arr(a) => {
                let p = a
                    .first()
                    .and_then(|x| x.as_f64())
                    .or_else(|| a.first().and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok()))?;
                let q = a
                    .get(1)
                    .and_then(|x| x.as_f64())
                    .or_else(|| a.get(1).and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok()))?;
                (p, q)
            }
            Value::Obj(_) => {
                let pv = l.get("px").or_else(|| l.get("p"))
                    .and_then(|x| x.as_f64())
                    .or_else(|| l.get("px").or_else(|| l.get("p")).and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok()))?;
                let q = l.get("sz").or_else(|| l.get("s"))
                    .and_then(|x| x.as_f64())
                    .or_else(|| l.get("sz").or_else(|| l.get("s")).and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok()))
                    .unwrap_or(1.0);
                (pv, q)
            }
            Value::Num(p) => (*p, 1.0),
            _ => continue,
        };
        if px <= 0.0 {
            continue;
        }
        best = Some(match best {
            Some((bp, _)) if is_bid && px <= bp => (bp, best.unwrap().1),
            Some((ap, _)) if !is_bid && px >= ap => (ap, best.unwrap().1),
            _ => (px, q),
        });
    }
    best
}

/// Extract (best_bid, bid_qty, best_ask, ask_qty) from a generic
/// book shape — checks the common layouts across our 14 adapters
/// (top-level, `result` wrapper, kraken pair wrapper, okx `data[0]`,
/// paradex `results`, hyperliquid `levels`).
fn parse_generic_book(v: &Value, venue: &str) -> Option<TapProbe> {
    let mut sides: Option<(&Value, &Value)> = None;
    // shape 1: top-level "bids"/"asks"
    if let (Some(b), Some(a)) = (v.get("bids"), v.get("asks")) {
        sides = Some((b, a));
    }
    // shape 2: result wrapper (bybit/kraken family)
    if sides.is_none() {
        if let Some(res) = v.get("result") {
            if let (Some(b), Some(a)) = (res.get("bids"), res.get("asks")) {
                sides = Some((b, a));
            }
            // kraken: result -> {"XXBTZUSD": {bids, asks}}
            if sides.is_none() {
                if let Value::Obj(pairs) = res {
                    for (_, pair) in pairs.iter() {
                        if let (Some(b), Some(a)) = (pair.get("bids"), pair.get("asks")) {
                            sides = Some((b, a));
                            break;
                        }
                    }
                }
            }
        }
    }
    // shape 3: hyperliquid {"levels": [[bids], [asks]]}
    if sides.is_none() {
        if let Some(levels) = v.get("levels").and_then(|l| l.as_arr()) {
            if levels.len() >= 2 {
                sides = levels.first().and_then(|b| Some((b, levels.get(1)?)));
            }
        }
    }
    // shape 4: okx {"data": [{"bids": [...], "asks": [...]}, ...]}
    if sides.is_none() {
        if let Some(data) = v.get("data").and_then(|d| d.as_arr()) {
            if let Some(first) = data.first() {
                if let (Some(b), Some(a)) = (first.get("bids"), first.get("asks")) {
                    sides = Some((b, a));
                }
            }
        }
    }
    // shape 5: paradex {"results": {"bids": [...], "asks": [...]}}
    if sides.is_none() {
        if let Some(res) = v.get("results") {
            if let (Some(b), Some(a)) = (res.get("bids"), res.get("asks")) {
                sides = Some((b, a));
            }
        }
    }
    let (b, a) = sides?;
    let (bp, bq) = best_level(b, true)?;
    let (ap, aq) = best_level(a, false)?;
    if bp <= 0.0 || ap <= 0.0 || bp >= ap {
        return None;
    }
    let mid = 0.5 * (bp + ap);
    let spread_bps = (ap - bp) / mid * 1e4;
    let imb = ((bq - aq) / (bq + aq).max(1e-9)).clamp(-1.0, 1.0);
    let state = MarketState {
        sigma_ratio: 0.0, // a snapshot has no vol history — honest zero
        imbalance: imb,
        inv_norm: 0.0,
        spread: (spread_bps / 100.0).clamp(0.0, 3.0),
        ofi: 0.0,
        micro_disp: 0.0,
        jump: false,
        t_left: 1.0,
        venue: venue.to_string(),
        sym: "BTC-PERP".to_string(),
    };
    Some(TapProbe { venue: venue.to_string(), state, mid, spread_bps })
}

/// The full live-tap dataset.
#[derive(Debug, Default)]
pub struct TapDataset {
    pub supervised: Vec<TapSample>,
    pub probes: Vec<TapProbe>,
    pub report: TapDatasetReport,
}

impl TapDataset {
    /// Load every tap under `data_dir` (the live-captured corpus),
    /// supervised with hindsight **PnL labels** under `hcfg`.
    pub fn load(data_dir: &str) -> TapDataset {
        Self::load_with(data_dir, &HindsightCfg::default())
    }

    /// Same, with explicit hindsight-PnL economics.
    pub fn load_with(data_dir: &str, hcfg: &HindsightCfg) -> TapDataset {
        let mut supervised = Vec::new();
        let mut report = TapDatasetReport::default();
        let (perp, win) = load_deribit_perp(data_dir, hcfg);
        report.deribit_perp_rows = perp.len();
        report.tape_first_ts = win.map(|w| w.0);
        report.tape_last_ts = win.map(|w| w.1);
        supervised.extend(perp);
        let dvol = load_dvol(data_dir, hcfg);
        report.dvol_rows = dvol.len();
        supervised.extend(dvol);
        let opts = load_option_tapes(data_dir, hcfg);
        report.option_rows = opts.len();
        supervised.extend(opts);
        let probes = load_book_probes(data_dir);
        report.probe_books = probes.len();
        report.supervised_rows = supervised.len();
        TapDataset { supervised, probes, report }
    }
}

// ---------------------------------------------------------------------------
// the training harness
// ---------------------------------------------------------------------------

/// Training configuration.
#[derive(Clone, Copy, Debug)]
pub struct TapTrainCfg {
    /// Adam LR for the distillation.
    pub lr: f64,
    /// Minibatch size (rows per Adam step).
    pub batch: usize,
    /// Max epochs.
    pub epochs: usize,
    /// Early-stopping patience (epochs without val improvement).
    pub patience: usize,
    /// Held-out fraction (tail of the time-ordered set).
    pub val_frac: f64,
    /// Advisor weight seed.
    pub seed: u64,
    /// **PnL soft-target temperature** (τ on the normalized hindsight
    /// PnL z-scores). `None` = hard argmax-PnL labels instead of the
    /// soft PnL-weighted distribution.
    pub pnl_soft_tau: Option<f64>,
    /// The hindsight quote/fill economics the labels were graded with.
    pub hindsight: HindsightCfg,
}

impl Default for TapTrainCfg {
    fn default() -> Self {
        TapTrainCfg {
            lr: 8.0e-4,
            batch: 256,
            epochs: 120,
            patience: 16,
            val_frac: 0.3,
            seed: 2026_1122,
            pnl_soft_tau: Some(1.0),
            hindsight: HindsightCfg::default(),
        }
    }
}

/// Per-head held-out report.
#[derive(Clone, Debug, Default)]
pub struct HeadEval {
    pub qid: String,
    pub kind: String,
    pub val_accuracy: f64,
    pub val_ece: f64,
    pub tau: f64,
    /// Majority-class baseline (accuracy of always guessing the most
    /// common label) — the bar the head must beat.
    pub baseline: f64,
}

/// Full training outcome.
#[derive(Clone, Debug, Default)]
pub struct TapTrainOutcome {
    pub train_curve: Vec<f64>,
    pub val_curve: Vec<f64>,
    pub stopped_epoch: usize,
    pub best_val_loss: f64,
    pub heads: Vec<HeadEval>,
    pub train_rows: usize,
    pub val_rows: usize,
    pub train_seconds: f64,
    pub rows_per_second: f64,
    pub decision_us: f64,
    // ---- the sharper-supervisor scorecard (validation means, USD per
    // label window unless stated) ----
    /// Realized PnL of the TRAINED HEAD's predicted action.
    pub action_pnl_pred: f64,
    /// Realized PnL of the v0.4 RULE label's action.
    pub action_pnl_rule: f64,
    /// Realized PnL of the HINDSIGHT ORACLE (argmax PnL).
    pub action_pnl_oracle: f64,
    /// Realized PnL of always keeping (the do-nothing reference).
    pub action_pnl_keep: f64,
    /// Net bps of the head's predicted action (PnL / filled notional).
    pub action_net_bps_pred: f64,
    /// Same for the rule label.
    pub action_net_bps_rule: f64,
    /// Same for the oracle.
    pub action_net_bps_oracle: f64,
    /// Mean max target probability (how sharp the soft supervision is).
    pub soft_target_sharpness: f64,
}

impl TapTrainOutcome {
    /// A JSON blob for the UI / report artifacts.
    pub fn to_json(&self, report: &TapDatasetReport) -> String {
        let heads: Vec<String> = self
            .heads
            .iter()
            .map(|h| {
                format!(
                    "{{\"qid\":\"{}\",\"kind\":\"{}\",\"val_accuracy\":{:.4},\"val_ece\":{:.4},\"tau\":{:.3},\"baseline\":{:.4}}}",
                    h.qid, h.kind, h.val_accuracy, h.val_ece, h.tau, h.baseline
                )
            })
            .collect();
        format!(
            "{{\"train_rows\":{},\"val_rows\":{},\"stopped_epoch\":{},\"best_val_loss\":{:.4},\"train_seconds\":{:.2},\"rows_per_second\":{:.0},\"decision_us\":{:.1},\"heads\":[{}],\"dataset\":{{\"deribit_perp\":{},\"dvol\":{},\"options\":{},\"probes\":{},\"supervised\":{}}},\"action_pnl\":{{\"pred\":{:.2},\"rule\":{:.2},\"oracle\":{:.2},\"keep\":{:.2},\"net_bps_pred\":{:.2},\"net_bps_rule\":{:.2},\"net_bps_oracle\":{:.2},\"soft_sharpness\":{:.3}}}}}",
            self.train_rows,
            self.val_rows,
            self.stopped_epoch,
            self.best_val_loss,
            self.train_seconds,
            self.rows_per_second,
            self.decision_us,
            heads.join(","),
            report.deribit_perp_rows,
            report.dvol_rows,
            report.option_rows,
            report.probe_books,
            report.supervised_rows,
            self.action_pnl_pred,
            self.action_pnl_rule,
            self.action_pnl_oracle,
            self.action_pnl_keep,
            self.action_net_bps_pred,
            self.action_net_bps_rule,
            self.action_net_bps_oracle,
            self.soft_target_sharpness
        )
    }
}

fn targets_for(advisor: &MarketAdvisor, s: &TapSample, cfg: &TapTrainCfg) -> Vec<(usize, Target)> {
    let idx = |id: &str| advisor.laya.head_index(id).expect("registered");
    // ---- the sharper action supervision: PnL-weighted soft target
    // softmax((pnl_a − pnl_keep) / (pnl_scale·τ)) — graded by how much
    // each hindsight action actually beat doing nothing ----
    let action_target = match cfg.pnl_soft_tau {
        Some(tau) => Target::Soft(pnl_soft_target(&s.pnl_actions, s.pnl_scale, tau)),
        None => Target::Label(s.action),
    };
    vec![
        (idx("regime"), Target::Label(s.regime)),
        (idx("widen_quotes"), Target::Label(s.widen)),
        (idx("lean_passive"), Target::Label(s.lean)),
        (idx("toxicity"), Target::Value(s.toxicity)),
        (idx("inv_pressure"), Target::Value(s.inv_pressure)),
        (idx("action"), action_target),
    ]
}

/// The soft target over the 7 actions given each action's realized PnL
/// and the sample's recorded window-sigma scale.
fn pnl_soft_target(pnl: &[f64; 7], scale: f64, tau: f64) -> Vec<f64> {
    let s = (scale.max(1e-9)) * tau.max(1e-6);
    let z: Vec<f64> = pnl.iter().map(|v| (v - pnl[0]) / s).collect();
    let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = z.iter().map(|v| (v - m).exp()).collect();
    let sum: f64 = exps.iter().sum();
    exps.iter().map(|e| e / sum.max(1e-300)).collect()
}

/// Held-out loss + per-head accuracy, evaluated WITHOUT learning.
fn eval_heads(advisor: &mut MarketAdvisor, val: &[TapSample], cfg: &TapTrainCfg) -> (f64, Vec<f64>) {
    let n_heads = 6usize;
    let mut hits = vec![0usize; n_heads];
    let examples: Vec<(StateView, Vec<(usize, Target)>)> =
        val.iter().map(|s| (s.state.view(), targets_for(advisor, s, cfg))).collect();
    let mut per_head_loss = vec![0.0f64; n_heads];
    for (view, targets) in examples.iter() {
        let d = advisor.laya.decide(view);
        for (hi, t) in targets {
            let ans = d.answers.iter().find(|a| a.qid == advisor.laya.heads[*hi].q.id).unwrap();
            match t {
                Target::Label(l) => {
                    per_head_loss[*hi] -= ans.probs.get(*l).copied().unwrap_or(1e-9).max(1e-9).ln();
                    if ans.chosen == *l {
                        hits[*hi] += 1;
                    }
                }
                Target::Soft(d) => {
                    for (i, tv) in d.iter().enumerate() {
                        let p = ans.probs.get(i).copied().unwrap_or(0.0).clamp(1e-9, 1.0);
                        per_head_loss[*hi] -= tv * p.ln();
                    }
                    let want = d
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    if ans.chosen == want {
                        hits[*hi] += 1;
                    }
                }
                Target::Value(v) => {
                    let p = ans.probs[0].clamp(1e-9, 1.0 - 1e-9);
                    per_head_loss[*hi] -= v * p.ln() + (1.0 - v) * (1.0 - p).ln();
                    if (p - v).abs() < 0.25 {
                        hits[*hi] += 1;
                    }
                }
            }
        }
    }
    let loss = per_head_loss.iter().sum::<f64>() / val.len().max(1) as f64;
    let accs: Vec<f64> = hits.iter().map(|h| *h as f64 / val.len().max(1) as f64).collect();
    (loss, accs)
}

/// Majority-class baselines per head (the bar to beat).
fn majority_baselines(val: &[TapSample]) -> Vec<f64> {
    let mut counts = vec![0usize; 7];
    let mut wid = 0usize;
    let mut lean = 0usize;
    for s in val {
        counts[s.action] += 1;
        wid += s.widen;
        lean += s.lean;
    }
    let n = val.len().max(1) as f64;
    let act_base = *counts.iter().max().unwrap_or(&0) as f64 / n;
    let wid_base = wid.max(n as usize - wid) as f64 / n;
    let lean_base = lean.max(n as usize - lean) as f64 / n;
    // score heads: constant predictor of the mean value, hit = |p−v|<0.25
    // (the same criterion eval_heads uses)
    let tox_mean = val.iter().map(|s| s.toxicity).sum::<f64>() / n;
    let inv_mean = val.iter().map(|s| s.inv_pressure).sum::<f64>() / n;
    let tox_base = val.iter().filter(|s| (tox_mean - s.toxicity).abs() < 0.25).count() as f64 / n;
    let inv_base = val.iter().filter(|s| (inv_mean - s.inv_pressure).abs() < 0.25).count() as f64 / n;
    // regime baseline
    let mut reg = vec![0usize; 4];
    for s in val {
        reg[s.regime] += 1;
    }
    let reg_base = *reg.iter().max().unwrap_or(&0) as f64 / n;
    vec![reg_base, wid_base, lean_base, tox_base, inv_base, act_base]
}

/// Held-out calibration pass: fresh reliability diagrams per head on the
/// validation rows (no learning), reading the controller's temperature.
fn calibration_pass(advisor: &mut MarketAdvisor, val: &[TapSample]) -> Vec<(f64, f64, f64)> {
    // reset the reliability diagrams, record the held-out outcomes (no
    // learning), read back accuracy / ECE / the fitted temperature
    let ids = ["regime", "widen_quotes", "lean_passive", "toxicity", "inv_pressure", "action"];
    let saved_calib = std::mem::replace(&mut advisor.laya.calib, vec![Calib::new(); advisor.laya.heads.len()]);
    for s in val {
        let d = advisor.laya.decide(&s.state.view());
        for (hi, id) in ids.iter().enumerate() {
            if hi >= advisor.laya.heads.len() {
                break;
            }
            let ans = d.answers.iter().find(|a| a.qid == *id);
            let Some(ans) = ans else { continue };
            let correct = match advisor.laya.heads[hi].q.kind {
                Kind::Score => {
                    let v = if *id == "toxicity" { s.toxicity } else { s.inv_pressure };
                    1.0 - (ans.probs[0] - v).abs().min(1.0)
                }
                _ => {
                    let l = match *id {
                        "regime" => s.regime,
                        "widen_quotes" => s.widen,
                        "lean_passive" => s.lean,
                        "action" => s.action,
                        _ => 0,
                    };
                    (ans.chosen == l) as usize as f64
                }
            };
            let conf = ans.confidence;
            advisor.laya.calib[hi].record(conf, correct);
        }
    }
    let out: Vec<(f64, f64, f64)> = advisor
        .laya
        .calib
        .iter()
        .map(|c| (c.accuracy(), c.ece(), c.tau))
        .collect();
    // apply the held-out temperature to the shipped heads, restore the
    // production reliability diagrams (they keep learning online)
    for (hi, (_, _, tau)) in out.iter().enumerate() {
        advisor.laya.heads[hi].tau = *tau;
    }
    let _ = std::mem::replace(&mut advisor.laya.calib, saved_calib);
    out
}

/// The sharper-supervisor scorecard on a row set: realized PnL of the
/// head's predicted action vs the rule label vs the hindsight oracle vs
/// always-keep, plus net bps (PnL / filled notional).
fn pnl_scorecard(advisor: &mut MarketAdvisor, rows: &[TapSample]) -> (f64, f64, f64, f64, f64, f64, f64) {
    let n = rows.len().max(1) as f64;
    let (mut p_pred, mut p_rule, mut p_oracle, mut p_keep) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let (mut bps_pred, mut bps_rule, mut bps_oracle) = (0.0f64, 0.0f64, 0.0f64);
    let (mut bps_n, mut rule_n, mut oracle_n) = (0usize, 0usize, 0usize);
    for s in rows {
        let d = advisor.laya.decide(&s.state.view());
        let ans = d
            .answers
            .iter()
            .find(|a| a.qid == "action")
            .expect("action head answered");
        let a_pred = ans.chosen.min(6);
        p_pred += s.pnl_actions[a_pred];
        p_rule += s.pnl_actions[s.action_rule];
        p_oracle += s.pnl_actions.iter().cloned().fold(f64::NEG_INFINITY, f64::max).max(s.pnl_actions[0]);
        p_keep += s.pnl_actions[0];
        if s.notional_actions[a_pred] > 1e-9 {
            bps_pred += s.pnl_actions[a_pred] / s.notional_actions[a_pred] * 1.0e4;
            bps_n += 1;
        }
        if s.notional_actions[s.action_rule] > 1e-9 {
            bps_rule += s.pnl_actions[s.action_rule] / s.notional_actions[s.action_rule] * 1.0e4;
            rule_n += 1;
        }
        let best_a = argmax_pnl(&s.pnl_actions);
        if s.notional_actions[best_a] > 1e-9 {
            bps_oracle += s.pnl_actions[best_a] / s.notional_actions[best_a] * 1.0e4;
            oracle_n += 1;
        }
    }
    (
        p_pred / n,
        p_rule / n,
        p_oracle / n,
        p_keep / n,
        bps_pred / bps_n.max(1) as f64,
        bps_rule / rule_n.max(1) as f64,
        bps_oracle / oracle_n.max(1) as f64,
    )
}

/// Mean max target probability over a row set — how sharp the PnL soft
/// supervision is (1.0 = hard one-hot).
fn soft_sharpness(rows: &[TapSample], cfg: &TapTrainCfg) -> f64 {
    let n = rows.len().max(1) as f64;
    let mut s = 0.0f64;
    for r in rows {
        if let Some(tau) = cfg.pnl_soft_tau {
            let t = pnl_soft_target(&r.pnl_actions, r.pnl_scale, tau);
            s += t.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        }
    }
    if cfg.pnl_soft_tau.is_some() { s / n } else { 1.0 }
}

/// Train the Laya heads on the live-tap dataset.
///
/// Time-ordered split (train head / validation tail — no shuffling
/// across the boundary), shuffled-minibatch Adam, early stopping on the
/// validation loss with best-checkpoint restore, held-out calibration
/// pass. The action head trains on the **PnL-weighted soft target**
/// (each hindsight action graded by its realized PnL). Returns the
/// trained advisor (best checkpoint loaded) + outcome.
pub fn train_on_taps(
    dataset: &TapDataset,
    cfg: TapTrainCfg,
) -> (MarketAdvisor, TapTrainOutcome) {
    let t0 = Instant::now();
    let n = dataset.supervised.len();
    let n_val = ((n as f64) * cfg.val_frac).round() as usize;
    let n_train = n.saturating_sub(n_val);
    let train = &dataset.supervised[..n_train];
    let val = &dataset.supervised[n_train..];
    let mut advisor = MarketAdvisor::new(cfg.seed);
    advisor.laya.set_lr(cfg.lr);
    // example list for fit_minibatch
    let examples: Vec<(StateView, Vec<(usize, Target)>)> =
        train.iter().map(|s| (s.state.view(), targets_for(&advisor, s, &cfg))).collect();
    let mut rng = Rng::new(cfg.seed ^ 0x5EED);
    let mut outcome = TapTrainOutcome {
        train_rows: n_train,
        val_rows: n_val,
        ..Default::default()
    };
    let mut best: Option<Vec<u8>> = None;
    let mut best_val = f64::INFINITY;
    let mut best_epoch = 0usize;
    let mut patience_left = cfg.patience;
    let mut last_decision_us = 0.0f64;
    for epoch in 0..cfg.epochs {
        // one epoch of shuffled-minibatch distillation
        let ep = advisor.laya.fit_minibatch(&examples, cfg.batch, 1, &mut rng);
        // held-out eval (no learning)
        let (vloss, _) = eval_heads(&mut advisor, val, &cfg);
        let tl = *ep.first().unwrap_or(&0.0);
        outcome.train_curve.push(tl);
        outcome.val_curve.push(vloss);
        if vloss < best_val - 1e-9 {
            best_val = vloss;
            best_epoch = epoch;
            best = Some(advisor.laya.save_bytes());
            patience_left = cfg.patience;
        } else {
            if patience_left == 0 {
                outcome.stopped_epoch = epoch;
                break;
            }
            patience_left -= 1;
        }
        // keep an eye on the single-pass decision latency while training
        if epoch % 10 == 0 && !val.is_empty() {
            let t1 = Instant::now();
            let _ = advisor.laya.decide(&val[0].state.view());
            last_decision_us = t1.elapsed().as_secs_f64() * 1e6;
        }
    }
    // restore the best checkpoint
    if let Some(bytes) = best {
        let _ = advisor.laya.load_bytes(&bytes);
    }
    outcome.stopped_epoch = outcome.stopped_epoch.max(best_epoch);
    outcome.best_val_loss = best_val;
    // held-out metrics with the best weights
    let (vloss, accs) = eval_heads(&mut advisor, val, &cfg);
    let _ = vloss;
    let calib = calibration_pass(&mut advisor, val);
    let bases = majority_baselines(val);
    let (
        action_pnl_pred,
        action_pnl_rule,
        action_pnl_oracle,
        action_pnl_keep,
        action_net_bps_pred,
        action_net_bps_rule,
        action_net_bps_oracle,
    ) = pnl_scorecard(&mut advisor, val);
    outcome.action_pnl_pred = action_pnl_pred;
    outcome.action_pnl_rule = action_pnl_rule;
    outcome.action_pnl_oracle = action_pnl_oracle;
    outcome.action_pnl_keep = action_pnl_keep;
    outcome.action_net_bps_pred = action_net_bps_pred;
    outcome.action_net_bps_rule = action_net_bps_rule;
    outcome.action_net_bps_oracle = action_net_bps_oracle;
    outcome.soft_target_sharpness = soft_sharpness(train, &cfg);
    let ids = [
        ("regime", "choice"),
        ("widen_quotes", "bool"),
        ("lean_passive", "bool"),
        ("toxicity", "score"),
        ("inv_pressure", "score"),
        ("action", "choice"),
    ];
    outcome.heads = ids
        .iter()
        .enumerate()
        .map(|(i, (qid, kind))| HeadEval {
            qid: qid.to_string(),
            kind: kind.to_string(),
            val_accuracy: accs[i],
            val_ece: calib[i].1,
            tau: calib[i].2,
            baseline: bases[i],
        })
        .collect();
    outcome.train_seconds = t0.elapsed().as_secs_f64();
    let total_rows = (cfg.epochs.max(outcome.train_curve.len()) * n_train) as f64;
    outcome.rows_per_second = if outcome.train_seconds > 1e-9 {
        (n_train as f64 * outcome.train_curve.len() as f64) / outcome.train_seconds
    } else {
        total_rows / 1.0
    };
    outcome.decision_us = last_decision_us;
    (advisor, outcome)
}

// ---------------------------------------------------------------------------
// continual learning — the tape as a STREAM, not a static dataset
// ---------------------------------------------------------------------------

/// Continual-learning configuration.
#[derive(Clone, Copy, Debug)]
pub struct ContinualCfg {
    /// Supervised rows per stream chunk.
    pub chunk_rows: usize,
    /// Replay ring capacity (rows). Replay is the anti-forgetting term:
    /// each chunk trains on itself + a sample of OLD rows.
    pub replay_cap: usize,
    /// Fraction of each chunk's minibatch drawn from the replay ring.
    pub replay_frac: f64,
    /// Distillation LR (kept low — continual updates are small).
    pub lr: f64,
    /// Minibatch size.
    pub batch: usize,
    /// Epochs of chunk training per chunk.
    pub epochs_per_chunk: usize,
    /// Advisor seed.
    pub seed: u64,
}

impl Default for ContinualCfg {
    fn default() -> Self {
        ContinualCfg {
            chunk_rows: 600,
            replay_cap: 2_400,
            replay_frac: 0.35,
            lr: 6.0e-4,
            batch: 128,
            epochs_per_chunk: 6,
            seed: 2026_1122,
        }
    }
}

/// One streamed chunk's prequential report (everything measured BEFORE
/// the chunk is trained on — the honest forward metric).
#[derive(Clone, Debug)]
pub struct ContinualChunk {
    pub chunk: usize,
    pub rows: usize,
    /// Mean loss over the chunk (pre-training).
    pub forward_loss: f64,
    /// Per-head accuracy on the chunk (pre-training).
    pub forward_acc: Vec<f64>,
    /// Realized PnL of the head's predicted action over the chunk
    /// (pre-training) — what the System-1 would have earned streaming.
    pub forward_pnl_pred: f64,
    /// Realized PnL of the hindsight oracle over the chunk (the ceiling).
    pub forward_pnl_oracle: f64,
    /// Realized PnL of the v0.4 rule labels over the chunk.
    pub forward_pnl_rule: f64,
    /// Train loss after the chunk's update (chunk + replay mix).
    pub train_loss: f64,
    /// Replay rows mixed into this chunk's training.
    pub replay_rows: usize,
}

/// Continual-learning outcome.
#[derive(Clone, Debug)]
pub struct ContinualOutcome {
    pub chunks: Vec<ContinualChunk>,
    /// Per-head accuracy on chunk 0 measured right after chunk 0 was
    /// trained (the fresh baseline).
    pub fresh_acc: Vec<f64>,
    /// Per-head accuracy on chunk 0 measured at the very END of the
    /// stream (retention).
    pub retained_acc: Vec<f64>,
    /// `fresh − retained` per head (positive = forgot).
    pub forgetting: Vec<f64>,
    pub rows: usize,
    pub seconds: f64,
}

impl ContinualOutcome {
    /// JSON blob for the UI / report artifacts.
    pub fn to_json(&self) -> String {
        let chunks: Vec<String> = self
            .chunks
            .iter()
            .map(|c| {
                let accs: Vec<String> = c.forward_acc.iter().map(|a| format!("{:.4}", a)).collect();
                format!(
                    "{{\"chunk\":{},\"rows\":{},\"forward_loss\":{:.4},\"forward_acc\":[{}],\"forward_pnl_pred\":{:.2},\"forward_pnl_oracle\":{:.2},\"forward_pnl_rule\":{:.2},\"train_loss\":{:.4},\"replay_rows\":{}}}",
                    c.chunk,
                    c.rows,
                    c.forward_loss,
                    accs.join(","),
                    c.forward_pnl_pred,
                    c.forward_pnl_oracle,
                    c.forward_pnl_rule,
                    c.train_loss,
                    c.replay_rows
                )
            })
            .collect();
        let v = |xs: &[f64]| -> String { xs.iter().map(|x| format!("{:.4}", x)).collect::<Vec<_>>().join(",") };
        format!(
            "{{\"rows\":{},\"chunks\":[{}],\"fresh_acc\":[{}],\"retained_acc\":[{}],\"forgetting\":[{}],\"seconds\":{:.2}}}",
            self.rows,
            chunks.join(","),
            v(&self.fresh_acc),
            v(&self.retained_acc),
            v(&self.forgetting),
            self.seconds
        )
    }
}

/// **Continual learning on the tape**: stream the supervised rows in
/// strict time order; for each chunk (1) measure the heads PREQUENTIALLY
/// on the unseen chunk (loss, per-head accuracy, realized PnL of the
/// predicted action — what the System-1 would earn streaming), then
/// (2) train on the chunk mixed with a replay ring of older rows, then
/// (3) push the chunk into the ring. At the end, chunk 0 is re-measured
/// to compute retention/forgetting. Returns the continually-trained
/// advisor + outcome.
pub fn continual_on_taps(
    dataset: &TapDataset,
    cfg: ContinualCfg,
    train_cfg: TapTrainCfg,
) -> (MarketAdvisor, ContinualOutcome) {
    let t0 = Instant::now();
    let rows = &dataset.supervised;
    let mut advisor = MarketAdvisor::new(cfg.seed);
    advisor.laya.set_lr(cfg.lr);
    let mut rng = Rng::new(cfg.seed ^ 0xC0FF_EEEE);
    let mut replay: Vec<TapSample> = Vec::with_capacity(cfg.replay_cap + cfg.chunk_rows);
    let mut outcome = ContinualOutcome {
        chunks: Vec::new(),
        fresh_acc: vec![0.0; 6],
        retained_acc: vec![0.0; 6],
        forgetting: vec![0.0; 6],
        rows: rows.len(),
        seconds: 0.0,
    };
    for (k, chunk) in rows.chunks(cfg.chunk_rows).enumerate() {
        // ---- (1) prequential forward validation (no learning) ----
        let (floss, facc) = eval_heads(&mut advisor, chunk, &train_cfg);
        let (p_pred, _, p_oracle, _, _, _, _) = pnl_scorecard(&mut advisor, chunk);
        let p_rule = chunk.iter().map(|s| s.pnl_actions[s.action_rule]).sum::<f64>() / chunk.len().max(1) as f64;
        // ---- (2) chunk + replay training ----
        let n_replay = if replay.is_empty() {
            0
        } else {
            ((chunk.len() as f64 * cfg.replay_frac) as usize).min(replay.len())
        };
        let mut batch_rows: Vec<&TapSample> = Vec::with_capacity(chunk.len() + n_replay);
        batch_rows.extend(chunk.iter());
        for _ in 0..n_replay {
            // sample WITH replacement from the ring (replay semantics)
            batch_rows.push(&replay[rng.below(replay.len() as u64) as usize]);
        }
        let examples: Vec<(StateView, Vec<(usize, Target)>)> = batch_rows
            .iter()
            .map(|s| (s.state.view(), targets_for(&advisor, s, &train_cfg)))
            .collect();
        let losses = advisor
            .laya
            .fit_minibatch(&examples, cfg.batch, cfg.epochs_per_chunk, &mut rng);
        // ---- (3) push the chunk into the replay ring ----
        replay.extend(chunk.iter().cloned());
        if replay.len() > cfg.replay_cap {
            let overflow = replay.len() - cfg.replay_cap;
            replay.drain(0..overflow);
        }
        outcome.chunks.push(ContinualChunk {
            chunk: k,
            rows: chunk.len(),
            forward_loss: floss,
            forward_acc: facc,
            forward_pnl_pred: p_pred,
            forward_pnl_oracle: p_oracle,
            forward_pnl_rule: p_rule,
            train_loss: losses.last().copied().unwrap_or(0.0),
            replay_rows: n_replay,
        });
        // chunk 0 fresh accuracy right after its own training
        if k == 0 {
            let (_, facc0) = eval_heads(&mut advisor, chunk, &train_cfg);
            outcome.fresh_acc = facc0;
        }
    }
    // ---- retention: chunk 0 re-measured at the end of the stream ----
    if let Some(first) = rows.chunks(cfg.chunk_rows).next() {
        let (_, racc) = eval_heads(&mut advisor, first, &train_cfg);
        outcome.retained_acc = racc;
    }
    outcome.forgetting = outcome
        .fresh_acc
        .iter()
        .zip(outcome.retained_acc.iter())
        .map(|(f, r)| f - r)
        .collect();
    outcome.seconds = t0.elapsed().as_secs_f64();
    (advisor, outcome)
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bar_aggregation_matches_manual() {
        let ticks = vec![
            (1_000u64, 100.0f64, 1.0f64, 1i32),
            (1_500, 101.0, 2.0, -1),
            (2_100, 102.0, 3.0, 1),
        ];
        let bars = bucket_tape(&ticks, 1_000);
        assert_eq!(bars.len(), 2);
        assert!((bars[0].o - 100.0).abs() < 1e-9);
        assert!((bars[0].c - 101.0).abs() < 1e-9);
        assert!((bars[0].flow - (1.0 - 2.0)).abs() < 1e-9);
        assert!((bars[1].c - 102.0).abs() < 1e-9);
        assert_eq!(bars[0].ts_ms, 1_000);
    }

    fn test_hcfg() -> HindsightCfg {
        HindsightCfg::default()
    }

    #[test]
    fn build_series_labels_are_in_range_and_time_ordered() {
        // synthetic but strictly-ordered tape: alternating flow regimes
        let mut ticks = Vec::new();
        let mut px = 60_000.0f64;
        for i in 0..4_000 {
            let ts = 1_000u64 * (i as u64 + 1);
            let dir = if i % 7 < 4 { 1 } else { -1 };
            px *= 1.0 + 0.00002 * ((i as f64 * 0.7).sin() + 0.3);
            ticks.push((ts, px, 5.0, dir));
        }
        let bars = bucket_tape(&ticks, 1_000);
        let rows = build_series(&bars, "test", "t", "S", 60, &test_hcfg());
        assert!(rows.len() > 500, "rows {}", rows.len());
        for r in &rows {
            assert!(r.regime < 4);
            assert!(r.action < 7);
            assert!(r.action_rule < 7);
            assert!(r.widen <= 1 && r.lean <= 1);
            assert!((0.0..=1.0).contains(&r.toxicity));
            assert!((0.0..=1.0).contains(&r.inv_pressure));
            assert!(r.state.venue == "t");
            // every hindsight PnL is a finite USD number and the oracle
            // (max) >= keep, always
            for v in r.pnl_actions {
                assert!(v.is_finite());
            }
            assert!(r.pnl_scale > 0.0);
            let oracle = r.pnl_actions.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            assert!(oracle >= r.pnl_actions[0] - 1e-12);
            assert_eq!(r.action, argmax_pnl(&r.pnl_actions));
        }
    }

    /// Deterministic hindsight check: a flat tape quotes never fill, so
    /// every action's realized PnL is EXACTLY zero and `keep` wins the
    /// tie (the conservative default).
    #[test]
    fn hindsight_flat_tape_no_fills_keep_wins() {
        let bars: Vec<Bar> = (0..80)
            .map(|i| Bar {
                ts_ms: 1_000 * i as u64,
                o: 100.0,
                c: 100.0,
                h: 100.0,
                l: 100.0,
                flow: 0.0,
                vol: 1.0,
            })
            .collect();
        let hp = hindsight_action_pnls(&bars, 0, 60, 0.02, &test_hcfg());
        for (a, &v) in hp.pnl.iter().enumerate() {
            assert!((v - 0.0).abs() < 1e-9, "action {a} pnl {v}");
            assert!(hp.fills[a] == 0);
        }
        assert_eq!(argmax_pnl(&hp.pnl), 0);
    }

    /// Deterministic hindsight check: a spike-and-return bar of height
    /// between tighten's and keep's level-0 ask distances pays ONLY the
    /// tighten action → tighten is the hindsight-argmax action.
    #[test]
    fn hindsight_spike_returns_pick_tighten_or_widen() {
        let cfg = test_hcfg();
        // price 100, sigma_ref 0.02 → d0 = 2.0 (d0_sigma 2) — manageable
        // distances. base 10 lots × 0.01 → fee ≈ 0.9, edge per level-0
        // fill ≈ 0.89·d0·0.1 = 1.78 — fills are net-positive.
        let mk = |spike: f64| -> Vec<Bar> {
            (0..80)
                .map(|i| Bar {
                    ts_ms: 1_000 * i as u64,
                    o: 100.0,
                    c: 100.0,
                    h: 100.0 + spike,
                    l: 100.0,
                    flow: 0.0,
                    vol: 1.0,
                })
                .collect()
        };
        let sigma = 0.02;
        // spike height 0.95·d0: tighten (0.89·d0) fills, keep (1.0·d0)
        // doesn't → tighten is the unique earner
        let d0 = sigma * 100.0 * cfg.d0_sigma;
        let hp = hindsight_action_pnls(&mk(0.95 * d0), 0, 60, sigma, &cfg);
        assert!(hp.fills[2] > 0, "tighten must fill");
        assert!(hp.fills[0] == 0 && hp.fills[1] == 0, "keep/widen must not fill");
        assert!(hp.pnl[2] > 0.0, "tighten pnl {} must be positive", hp.pnl[2]);
        assert_eq!(argmax_pnl(&hp.pnl), 2);
        // spike height 1.3·d0: everyone fills level 0, the WIDEN action's
        // fill is the farthest out (1.12·d0) → biggest edge → argmax
        let hp2 = hindsight_action_pnls(&mk(1.3 * d0), 0, 60, sigma, &cfg);
        assert!(hp2.fills[1] > 0 && hp2.fills[2] > 0 && hp2.fills[0] > 0);
        assert!(hp2.pnl[1] > hp2.pnl[2] && hp2.pnl[1] > hp2.pnl[0]);
        assert_eq!(argmax_pnl(&hp2.pnl), 1);
    }

    /// The soft PnL target: keep-centered, sums to 1, sharpness grows as
    /// the PnL gap grows, and identical PnLs give the uniform target.
    #[test]
    fn pnl_soft_target_shape() {
        let mut pnl = [0.0f64; 7];
        let t = pnl_soft_target(&pnl, 1.0, 1.0);
        assert!((t.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(t.iter().all(|v| (v - 1.0 / 7.0).abs() < 1e-12));
        pnl[1] = 4.0; // widen beats keep by 4 window-sigmas
        let t2 = pnl_soft_target(&pnl, 1.0, 1.0);
        assert!((t2.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(t2[1] > 0.9, "a 4σ winner must dominate: {:?}", t2);
        assert!((t2[2] - t2[3]).abs() < 1e-12, "tighten (equal loser) must tie the other losers: {:?}", t2);
        // sharper τ sharpens the target further
        let t3 = pnl_soft_target(&pnl, 1.0, 0.25);
        assert!(t3[1] >= t2[1] - 1e-12);
    }

    #[test]
    fn train_on_synthetic_tap_beats_majority_on_regime() {
        // construct a tape whose regime label is learnable: vol clusters
        // high/low in 600-bar blocks; the label depends on the NEXT block
        let mut ticks = Vec::new();
        let mut px = 60_000.0f64;
        for i in 0..8_000 {
            let block = (i / 600) % 2; // alternating vol blocks
            let vol = if block == 1 { 0.0006 } else { 0.00004 };
            px *= 1.0 + vol * ((i as f64 * 0.9).cos());
            ticks.push((1_000u64 * (i as u64 + 1), px, 5.0, if i % 2 == 0 { 1 } else { -1 }));
        }
        let bars = bucket_tape(&ticks, 1_000);
        let rows = build_series(&bars, "test", "t", "S", 60, &test_hcfg());
        let ds = TapDataset {
            supervised: rows,
            probes: Vec::new(),
            report: TapDatasetReport::default(),
        };
        let (mut advisor, out) = train_on_taps(&ds, TapTrainCfg {
            epochs: 40,
            batch: 128,
            patience: 8,
            val_frac: 0.25,
            lr: 3.0e-3,
            seed: 7,
            pnl_soft_tau: Some(1.0),
            ..Default::default()
        });
        assert!(out.heads.len() == 6);
        let regime = out.heads.iter().find(|h| h.qid == "regime").unwrap();
        assert!(
            regime.val_accuracy > regime.baseline,
            "regime acc {:.3} must beat majority {:.3}",
            regime.val_accuracy,
            regime.baseline
        );
        // the PnL scorecard is populated and ordered sanely
        assert!(out.action_pnl_oracle >= out.action_pnl_keep - 1e-9);
        assert!(out.action_pnl_oracle >= out.action_pnl_pred - 1e-9);
        assert!(out.soft_target_sharpness > 1.0 / 7.0);
        // decisions remain calibrated numbers
        let st = MarketState::from_obs(&[1.5, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.5], "t", "S");
        let o = advisor.decide(&st);
        let s: f64 = o.regime_probs.iter().sum();
        assert!((s - 1.0).abs() < 1e-9);
    }

    /// Continual learning: the streamed chunks train, forward accuracy
    /// improves as the tape streams, and the replay mix keeps forgetting
    /// bounded (retention on chunk 0 stays close to the fresh measurement).
    #[test]
    fn continual_learning_streams_and_retains() {
        let mut ticks = Vec::new();
        let mut px = 60_000.0f64;
        for i in 0..8_000 {
            let block = (i / 600) % 2;
            let vol = if block == 1 { 0.0006 } else { 0.00004 };
            px *= 1.0 + vol * ((i as f64 * 0.9).cos());
            ticks.push((1_000u64 * (i as u64 + 1), px, 5.0, if i % 2 == 0 { 1 } else { -1 }));
        }
        let bars = bucket_tape(&ticks, 1_000);
        let rows = build_series(&bars, "test", "t", "S", 60, &test_hcfg());
        let ds = TapDataset {
            supervised: rows,
            probes: Vec::new(),
            report: TapDatasetReport::default(),
        };
        let (_adv, out) = continual_on_taps(
            &ds,
            ContinualCfg {
                chunk_rows: 500,
                replay_cap: 1_500,
                replay_frac: 0.35,
                lr: 3.0e-3,
                batch: 128,
                epochs_per_chunk: 4,
                seed: 11,
            },
            TapTrainCfg { pnl_soft_tau: Some(1.0), ..Default::default() },
        );
        assert!(out.chunks.len() >= 6, "chunks {}", out.chunks.len());
        // forward accuracy on the LAST chunk (measured after all previous
        // chunks trained) beats the FIRST chunk's (measured on fresh heads)
        let first = &out.chunks[0].forward_acc;
        let last = out.chunks.last().unwrap();
        assert!(
            last.forward_acc[0] > first[0],
            "regime forward acc must improve while streaming: {} -> {}",
            first[0],
            last.forward_acc[0]
        );
        // replay keeps forgetting bounded
        assert!(
            out.forgetting.iter().all(|f| *f < 0.35),
            "forgetting {:?}",
            out.forgetting
        );
        // the JSON artifact renders
        let j = out.to_json();
        assert!(j.contains("\"chunks\":") && j.contains("\"forgetting\":"));
    }

    #[test]
    fn book_probe_extraction_covers_the_common_shapes() {
        // shape 1: {"bids": [[px, qty]], "asks": [[px, qty]]}
        let s1 = r#"{"bids":[[60100.0,2.0],[60099.0,1.0]],"asks":[[60102.0,1.5]]}"#;
        let v = xconn::json::parse(s1).unwrap();
        let p = parse_generic_book(&v, "x").unwrap();
        assert!((p.mid - 60101.0).abs() < 1e-9);
        assert!((p.state.imbalance - (2.0 - 1.5) / 3.5).abs() < 1e-6);
        // shape 3: hyperliquid levels with string px/sz dicts
        let s3 = r#"{"levels":[[{"px":"60012.0","sz":"9.2"},{"px":"60011.0","sz":"2.3"}],[{"px":"60014.0","sz":"1.1"}]]}"#;
        let v3 = xconn::json::parse(s3).unwrap();
        let p3 = parse_generic_book(&v3, "hl").unwrap();
        assert!((p3.mid - 60013.0).abs() < 1e-6);
        // crossed/empty books are rejected, not guessed
        let bad = r#"{"bids":[[60000.0,1.0]],"asks":[[59999.0,1.0]]}"#;
        let vb = xconn::json::parse(bad).unwrap();
        assert!(parse_generic_book(&vb, "bad").is_none());
    }
}
