//! **Ladder-distance × FEE-TIER sensitivity study** — two questions:
//!
//! 1. (v0.6) On fee-dominated majors, does tightening the quoted ladder
//!    below the desk default (d0 < 2σ) net MORE after fees?
//! 2. (v0.7, the user's ask) At a LOWER fee tier — VIP/negotiated maker
//!    rates down to zero-maker and rebate tiers — does tightening win,
//!    and which tier does each pair/asset NEED?
//!
//! Economics are grounded in the venues' public schedules (2026-11):
//! Kraken Pro tops out at 0.00% maker, OKX VIP pays maker rebates
//! (e.g. -0.0050% at $125M 30-day volume), Gate/Bitget VIP tier down
//! from the 0.10% base. Our 1.5 bps desk rate is already an MM-program
//! assumption, so "lower tier" means the negotiated/VIP ladder:
//!
//!   fee tiers (maker bps): 1.5 desk · 1.0 VIP · 0.5 MM-negotiated
//!                          · 0.25 top VIP · 0.0 zero-maker · -0.5 rebate
//!   d0_sigma:              {0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0 desk, 2.5}
//!
//! The NEUTRAL policy (action 0) rides the same held-out tail slices as
//! the pairs study, so the measurement isolates ladder GEOMETRY × FEE
//! TIER from the RL layer that rides on top. Fills do not depend on the
//! fee (quotes are placed, the tape crosses them), so every (tier, d0)
//! cell is the SAME fill sequence re-priced — exact, not approximated.
//!
//! Per (pair, tier, d0) row — all REAL numbers from the per-trade ledger:
//!   fills, fill rate per 100 quotable bars, quoted-edge bps, fee bps,
//!   net bps/trade (edge + 1s markout − fee), PnL USD, Sharpe/h, maxDD,
//!   mean |inventory|.
//!
//! Per pair the headline answers:
//!   * for EVERY tier: the best-net d0 at that tier and whether
//!     tightening beats the desk-distance quote AT THE SAME TIER;
//!   * `tier_needed_to_tighten` — the HIGHEST fee tier at which some
//!     d0 < 2σ beats 2σ at that same tier ("tighten needs ≤ X bps");
//!   * break-even maker fee at d0 = 0.75σ and at the desk 2σ
//!     (f_be = net_bps(fee=0) / 2 — the round-trip fee is 2·f bps of
//!     one-sided notional, so net(f) = net(0) − 2f).
//!
//! Outputs: `data/backtest/ladder_sensitivity.csv` (all rows) and
//! `data/laya/ladder_eval.json` (UI-ready; `rows` kept at the desk tier
//! for backward compat + a `tiers[]` block per pair).
//!
//! `cargo run --release -p rl --example ladder_sensitivity`

use std::time::Instant;

use rl::exec::{TapeExecCfg, TapeExecEnv};
use rl::taps::{bucket_tape, Bar, HindsightCfg};

fn data_dir() -> String {
    std::env::var("PERP_MM_DATA").unwrap_or_else(|_| "/home/z/my-project/perp-mm/data".into())
}

/// Desk lot notional — identical to the pairs study (comparability).
const LOT_USD: f64 = 620.0;
/// The desk's MM-tier maker fee — the TOP of the fee-tier sweep.
const DESK_FEE_BPS: f64 = 1.5;
const ROUNDTRIP_FEE_BPS: f64 = 2.0 * DESK_FEE_BPS;
/// The desk-default base ladder distance.
const DESK_D0_SIGMA: f64 = 2.0;
/// The d0 sweep — tightened below the desk default, plus contrast points.
const SWEEP: [f64; 8] = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5];
/// The fee-tier ladder, desk → rebate (grounded in public VIP schedules:
/// Kraken Pro 0.00% top maker, OKX VIP maker rebates, Gate/Bitget VIP).
const FEE_TIERS: [f64; 6] = [1.5, 1.0, 0.5, 0.25, 0.0, -0.5];

const MAJORS: [&str; 13] = [
    "BTC", "ETH", "SOL", "XRP", "DOGE", "ADA", "AVAX", "LINK", "LTC", "BCH", "TRX", "DOT", "BNB",
];

fn base_of(pair: &str) -> String {
    pair.split(['_', '-']).next().unwrap_or(pair).to_string()
}

// ---------------------------------------------------------------------------
// tape loading (same shape as pairs_profitability)
// ---------------------------------------------------------------------------

struct Tape {
    venue: String,
    pair: String,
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
        if !ticks.is_empty() {
            out.push(Tape { venue, pair, ticks });
        }
    }
    out.sort_by(|a, b| b.ticks.len().cmp(&a.ticks.len()));
    out
}

// ---------------------------------------------------------------------------
// one sweep row
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct SweepRow {
    fee_tier_bps: f64,
    d0_sigma: f64,
    d0_bps: f64,
    fills: u64,
    fill_rate: f64, // fills per 100 eval bars
    edge_bps: f64,
    fee_bps: f64,
    net_bps: f64,
    pnl_usd: f64,
    sharpe_hr: f64,
    max_dd: f64,
    mean_abs_inv: f64,
}

fn sweep_one(bars: &[Bar], eval: (usize, usize), slow: usize, d0_sigma: f64, fee_bps: f64, lot_size: f64) -> SweepRow {
    let econ = HindsightCfg {
        lot_size,
        maker_fee_bps: fee_bps,
        d0_sigma,
        ..HindsightCfg::default()
    };
    let cfg = TapeExecCfg { econ, slow_window: slow, decision_bars: 10, episode_bars: 600, zeta: 2.0, eta: 10.0 };
    let mut env = TapeExecEnv::new(bars.to_vec(), eval, cfg);
    let st = env.run_policy(|_| 0); // neutral: keep the default multipliers
    let lsum = env.ledger.summary();
    let eval_bars = (eval.1 - eval.0).max(1) as f64;
    // mean quoted base distance in bps (sigma_ref * d0_sigma)
    let d0_bps = d0_sigma * mean_sigma_bps(bars, eval) * 1.0;
    SweepRow {
        fee_tier_bps: fee_bps,
        d0_sigma,
        d0_bps,
        fills: st.fills,
        fill_rate: st.fills as f64 / eval_bars * 100.0,
        edge_bps: lsum.edge_bps_mean,
        fee_bps: lsum.fee_bps_mean,
        net_bps: lsum.net_bps_mean,
        pnl_usd: st.pnl_usd,
        sharpe_hr: st.sharpe_per_hour(10),
        max_dd: st.max_drawdown(),
        mean_abs_inv: lsum.mean_abs_inventory,
    }
}

/// Mean reference per-bar vol (σ of close-to-close returns) over the eval
/// slice, expressed in bps of price.
fn mean_sigma_bps(bars: &[Bar], eval: (usize, usize)) -> f64 {
    let (s, e) = (eval.0.max(1), eval.1.min(bars.len()));
    let mut rets = Vec::new();
    for w in bars[s..e.max(s + 1)].windows(2) {
        if w[0].c > 0.0 {
            rets.push((w[1].c - w[0].c) / w[0].c);
        }
    }
    if rets.len() < 8 {
        return 0.0;
    }
    let n = rets.len() as f64;
    let mean = rets.iter().sum::<f64>() / n;
    let var = rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
    var.sqrt() * 1.0e4
}

// ---------------------------------------------------------------------------
// per-pair result
// ---------------------------------------------------------------------------

/// One fee tier's verdict for one pair.
#[derive(Clone, Debug, Default)]
struct TierRow {
    fee_tier_bps: f64,
    /// best-net d0 at THIS tier
    best_net_d0: f64,
    best_net_bps: f64,
    /// net at the desk distance 2σ at THIS tier (the honest baseline)
    desk_net_bps: f64,
    /// net at 0.75σ at this tier (the "tightened" probe)
    tight075_net_bps: f64,
    tightened_better: bool,
    widened_better: bool,
    /// PnL-based (the desk view): best-PnL d0 / PnL at this tier, the
    /// desk-distance PnL, and whether a TIGHT d0 wins on PnL here
    best_pnl_d0: f64,
    best_pnl_usd: f64,
    desk_pnl_usd: f64,
    tighten_better_pnl: bool,
    rows: Vec<SweepRow>,
}

#[derive(Clone, Debug, Default)]
struct PairLadder {
    venue: String,
    pair: String,
    bars: usize,
    sigma_bps: f64,
    d0_2sigma_bps: f64,
    fee_dominated: bool,
    major: bool,
    tiers: Vec<TierRow>,
    // desk-tier compat fields (the v0.6 UI reads these)
    best_net_d0: f64,
    best_net_bps: f64,
    best_pnl_d0: f64,
    best_pnl_usd: f64,
    fill_elasticity: f64, // fills at 0.5σ / fills at 2σ (fee-independent)
    desk_net_bps: f64,    // net bps at the desk default 2σ AND desk fee
    tightened_better: bool,
    widened_better: bool,
    // the v0.7 fee-tier answers
    /// highest fee tier where SOME d0 < 2σ beats 2σ at that same tier;
    /// f64::NAN = tightening never wins, even at the rebate tier.
    tier_needed_to_tighten: f64,
    /// break-even maker fee (bps) at d0 = 0.75σ: net(fee=0, 0.75σ) / 2
    breakeven_fee_075: f64,
    /// break-even maker fee (bps) at the desk 2σ distance
    breakeven_fee_2sigma: f64,
    /// PnL-based: the HIGHEST tier where the best-d0 PnL is positive —
    /// "this pair is quotable at fee ≤ X"; NaN = not even at rebate
    tier_needed_profitable: f64,
}

fn main() {
    let dir = data_dir();
    let tape_dir = format!("{dir}/live_pairs");
    let tapes = load_tapes(&tape_dir);
    println!("=== LADDER × FEE-TIER SENSITIVITY STUDY (d0 sweep at 6 maker-fee tiers) ===");
    println!(
        "economics: fee tiers {} bps maker (desk first), ${LOT_USD:.0}/lot, 3 levels, γ 0.12 — fills are fee-independent, each cell is the same fill sequence re-priced",
        FEE_TIERS.iter().map(|f| format!("{f:+.2}")).collect::<Vec<_>>().join("/")
    );
    if tapes.is_empty() {
        println!("\nno tapes under {tape_dir}");
        return;
    }
    let t0 = Instant::now();
    let mut pairs: Vec<PairLadder> = Vec::new();

    for (i, t) in tapes.iter().enumerate() {
        let bars = bucket_tape(&t.ticks, 1_000);
        if bars.len() < 400 {
            continue; // far too short to quote meaningfully
        }
        let mean_px = bars.iter().map(|b: &Bar| b.c).sum::<f64>() / bars.len() as f64;
        let slow = if bars.len() >= 900 { 300 } else if bars.len() >= 600 { 200 } else { 120 };
        let warm = slow + 5;
        let usable = bars.len().saturating_sub(warm);
        let train_frac = if bars.len() < 1500 { 0.5 } else { 0.65 };
        let train_end = warm + ((usable as f64) * train_frac) as usize;
        if bars.len() < train_end + 120 {
            continue; // eval tail too short for a sensitivity read
        }
        let eval = (train_end, bars.len());
        let sigma_bps = mean_sigma_bps(&bars, eval);
        let d0_2sigma = 2.0 * sigma_bps;
        let fee_dominated = d0_2sigma < ROUNDTRIP_FEE_BPS;
        let major = MAJORS.contains(&base_of(&t.pair).as_str());
        let lot_size = LOT_USD / mean_px.max(1e-9);

        // the full tier × d0 grid — every cell a real env run at that tier
        let mut tiers: Vec<TierRow> = Vec::new();
        for &fee in FEE_TIERS.iter() {
            let rows: Vec<SweepRow> = SWEEP
                .iter()
                .map(|&d0| sweep_one(&bars, eval, slow, d0, fee, lot_size))
                .collect();
            let at = |d0: f64| rows.iter().find(|r| (r.d0_sigma - d0).abs() < 1e-9);
            let best_net = rows.iter().cloned().fold(rows[0].clone(), |a, b| if b.net_bps > a.net_bps { b } else { a });
            let best_pnl = rows.iter().cloned().fold(rows[0].clone(), |a, b| if b.pnl_usd > a.pnl_usd { b } else { a });
            let desk_net = at(DESK_D0_SIGMA).map(|r| r.net_bps).unwrap_or(0.0);
            let desk_pnl = at(DESK_D0_SIGMA).map(|r| r.pnl_usd).unwrap_or(0.0);
            let tight075 = at(0.75).map(|r| r.net_bps).unwrap_or(0.0);
            tiers.push(TierRow {
                fee_tier_bps: fee,
                best_net_d0: best_net.d0_sigma,
                best_net_bps: best_net.net_bps,
                desk_net_bps: desk_net,
                tight075_net_bps: tight075,
                tightened_better: best_net.net_bps > desk_net + 1e-9 && best_net.d0_sigma < DESK_D0_SIGMA - 1e-9,
                widened_better: best_net.net_bps > desk_net + 1e-9 && best_net.d0_sigma > DESK_D0_SIGMA + 1e-9,
                best_pnl_d0: best_pnl.d0_sigma,
                best_pnl_usd: best_pnl.pnl_usd,
                desk_pnl_usd: desk_pnl,
                tighten_better_pnl: best_pnl.pnl_usd > desk_pnl + 1e-9 && best_pnl.d0_sigma < DESK_D0_SIGMA - 1e-9,
                rows,
            });
        }

        // desk-tier compat + the headline answers
        let desk_tier = tiers.iter().find(|tr| (tr.fee_tier_bps - DESK_FEE_BPS).abs() < 1e-9).cloned().unwrap_or_default();
        let zero_tier = tiers.iter().find(|tr| tr.fee_tier_bps.abs() < 1e-9).cloned().unwrap_or_default();
        let best_pnl = desk_tier
            .rows
            .iter()
            .cloned()
            .fold(desk_tier.rows[0].clone(), |a, b| if b.pnl_usd > a.pnl_usd { b } else { a });
        let f_half = desk_tier.rows.iter().find(|r| (r.d0_sigma - 0.5).abs() < 1e-9).map(|r| r.fills).unwrap_or(0);
        let f_desk = desk_tier.rows.iter().find(|r| (r.d0_sigma - DESK_D0_SIGMA).abs() < 1e-9).map(|r| r.fills).unwrap_or(0);
        // tier needed to tighten (net-bps view): HIGHEST tier where
        // tightening wins (NaN if even the rebate tier doesn't flip it)
        let tier_needed = tiers
            .iter()
            .find(|tr| tr.tightened_better)
            .map(|tr| tr.fee_tier_bps)
            .unwrap_or(f64::NAN);
        // tier needed to be PROFITABLE at all (PnL view): the highest
        // tier where the best-d0 PnL is positive
        let tier_profitable = tiers
            .iter()
            .find(|tr| tr.best_pnl_usd > 0.0)
            .map(|tr| tr.fee_tier_bps)
            .unwrap_or(f64::NAN);
        // break-even fees from the ZERO-fee tier rows (net(0)/2 — the
        // round-trip fee is 2f bps of one-sided notional)
        let be075 = zero_tier.rows.iter().find(|r| (r.d0_sigma - 0.75).abs() < 1e-9).map(|r| r.net_bps / 2.0).unwrap_or(f64::NAN);
        let be2 = zero_tier.rows.iter().find(|r| (r.d0_sigma - DESK_D0_SIGMA).abs() < 1e-9).map(|r| r.net_bps / 2.0).unwrap_or(f64::NAN);

        let p = PairLadder {
            venue: t.venue.clone(),
            pair: t.pair.clone(),
            bars: bars.len(),
            sigma_bps,
            d0_2sigma_bps: d0_2sigma,
            fee_dominated,
            major,
            best_net_d0: desk_tier.best_net_d0,
            best_net_bps: desk_tier.best_net_bps,
            best_pnl_d0: best_pnl.d0_sigma,
            best_pnl_usd: best_pnl.pnl_usd,
            fill_elasticity: if f_desk > 0 { (f_half as f64 / f_desk as f64).min(99.0) } else { 99.0 },
            desk_net_bps: desk_tier.desk_net_bps,
            tightened_better: desk_tier.tightened_better,
            widened_better: desk_tier.widened_better,
            tier_needed_to_tighten: tier_needed,
            breakeven_fee_075: be075,
            breakeven_fee_2sigma: be2,
            tier_needed_profitable: tier_profitable,
            tiers,
        };
        println!(
            "  [{:>2}/{}] {:<9} {:<14} {:>5} bars  σ {:>5.2} bps  2σ-edge {:>5.2} bps {}  desk-tier best d0 {:.2}σ ({:+.1} bps)  b.e.fee@0.75σ {:>5.2} bps  tier-to-tighten {}",
            i + 1,
            tapes.len(),
            p.venue,
            p.pair,
            p.bars,
            p.sigma_bps,
            p.d0_2sigma_bps,
            if fee_dominated { "FEE-DOM" } else { "" },
            p.best_net_d0,
            p.best_net_bps,
            p.breakeven_fee_075,
            if tier_needed.is_nan() { "never".to_string() } else { format!("≤{tier_needed:.2} bps") }
        );
        pairs.push(p);
    }
    println!("\nswept {} pairs × {} tiers × {} d0 in {:.1}s", pairs.len(), FEE_TIERS.len(), SWEEP.len(), t0.elapsed().as_secs_f64());

    // ---- the fee-dominated-majors verdict, PER TIER ----
    let fdm: Vec<&PairLadder> = pairs.iter().filter(|p| p.fee_dominated && p.major).collect();
    println!("\n=== FEE-DOMINATED MAJORS: does TIGHTENING (d0<2σ) win at each fee tier? ===");
    for &fee in FEE_TIERS.iter() {
        let n_tight = fdm.iter().filter(|p| p.tiers.iter().any(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9 && tr.tightened_better)).count();
        let n_wide = fdm.iter().filter(|p| p.tiers.iter().any(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9 && tr.widened_better)).count();
        println!("  tier {fee:+.2} bps maker: tighten wins {n_tight}/{}  widen wins {n_wide}/{}  (rest: desk-distance best)", fdm.len(), fdm.len());
    }
    println!("\n  per-pair: tier NEEDED before tightening wins (and b.e. fee @0.75σ):");
    for p in &fdm {
        println!(
            "  {:<9} {:<14} tighten wins at ≤ {}   b.e.fee@0.75σ {:>5.2} bps   b.e.fee@2σ {:>5.2} bps",
            p.venue,
            p.pair,
            if p.tier_needed_to_tighten.is_nan() { "never (widen instead)".to_string() } else { format!("{:.2} bps", p.tier_needed_to_tighten) },
            p.breakeven_fee_075,
            p.breakeven_fee_2sigma
        );
    }

    // ---- the WHOLE-BOOK verdict per tier (PnL-based, the desk view) ----
    println!("\n=== THE WHOLE BOOK (43-pair ladder, PnL-based): tighten vs widen vs profitable ===");
    for &fee in FEE_TIERS.iter() {
        let n_tight = pairs.iter().filter(|p| p.tiers.iter().any(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9 && tr.tighten_better_pnl)).count();
        let n_pos = pairs.iter().filter(|p| p.tiers.iter().any(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9 && tr.best_pnl_usd > 0.0)).count();
        let tot_best: f64 = pairs
            .iter()
            .filter_map(|p| p.tiers.iter().find(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9))
            .map(|tr| tr.best_pnl_usd)
            .sum();
        let tot_desk: f64 = pairs
            .iter()
            .filter_map(|p| p.tiers.iter().find(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9))
            .map(|tr| tr.desk_pnl_usd)
            .sum();
        println!(
            "  tier {fee:+.2} bps: best-d0 PnL total {tot_best:+9.0} USD (2σ: {tot_desk:+9.0})  pairs profitable {n_pos}/{}  tighten-wins-on-PnL {n_tight}/{}",
            pairs.len(),
            pairs.len()
        );
    }

    // ---- CSV artifact: every (pair, tier, d0) cell ----
    let mut csv = String::from(
        "venue,pair,bars,sigma_bps,d0_2sigma_bps,fee_dominated,major,fee_tier_bps,d0_sigma,d0_bps,fills,fill_rate_per_100b,edge_bps,fee_bps,net_bps,pnl_usd,sharpe_hr,max_dd_usd,mean_abs_inv\n",
    );
    for p in &pairs {
        for tr in &p.tiers {
            for r in &tr.rows {
                csv.push_str(&format!(
                    "{},{},{},{:.3},{:.3},{},{},{:.2},{:.2},{:.2},{},{:.3},{:.2},{:.2},{:.2},{:.2},{:.3},{:.2},{:.2}\n",
                    p.venue, p.pair, p.bars, p.sigma_bps, p.d0_2sigma_bps, p.fee_dominated, p.major,
                    tr.fee_tier_bps, r.d0_sigma, r.d0_bps, r.fills, r.fill_rate, r.edge_bps, r.fee_bps, r.net_bps,
                    r.pnl_usd, r.sharpe_hr, r.max_dd, r.mean_abs_inv
                ));
            }
        }
    }
    std::fs::write(format!("{dir}/backtest/ladder_sensitivity.csv"), csv).ok();

    // ---- UI-ready JSON (rows @desk tier kept for compat + tiers[]) ----
    let jrows: Vec<String> = pairs
        .iter()
        .map(|p| {
            let tier_json: Vec<String> = p
                .tiers
                .iter()
                .map(|tr| {
                    let rows: Vec<String> = tr
                        .rows
                        .iter()
                        .map(|r| {
                            format!(
                                "{{\"d0_sigma\":{:.2},\"d0_bps\":{:.2},\"fills\":{},\"fill_rate\":{:.3},\"edge_bps\":{:.2},\"fee_bps\":{:.2},\"net_bps\":{:.2},\"pnl_usd\":{:.2},\"sharpe_hr\":{:.3},\"max_dd\":{:.2},\"mean_abs_inv\":{:.1}}}",
                                r.d0_sigma, r.d0_bps, r.fills, r.fill_rate, r.edge_bps, r.fee_bps, r.net_bps, r.pnl_usd, r.sharpe_hr, r.max_dd, r.mean_abs_inv
                            )
                        })
                        .collect();
                    format!(
                        "{{\"fee_tier_bps\":{:.2},\"best_net_d0\":{:.2},\"best_net_bps\":{:.2},\"desk_net_bps\":{:.2},\"tight075_net_bps\":{:.2},\"tightened_better\":{},\"widened_better\":{},\"best_pnl_d0\":{:.2},\"best_pnl_usd\":{:.2},\"desk_pnl_usd\":{:.2},\"tighten_better_pnl\":{},\"rows\":[{}]}}",
                        tr.fee_tier_bps, tr.best_net_d0, tr.best_net_bps, tr.desk_net_bps, tr.tight075_net_bps, tr.tightened_better, tr.widened_better,
                        tr.best_pnl_d0, tr.best_pnl_usd, tr.desk_pnl_usd, tr.tighten_better_pnl, rows.join(",")
                    )
                })
                .collect();
            // desk-tier rows at top level (the v0.6 UI contract)
            let desk_rows: String = p
                .tiers
                .iter()
                .find(|tr| (tr.fee_tier_bps - DESK_FEE_BPS).abs() < 1e-9)
                .map(|tr| {
                    tr.rows
                        .iter()
                        .map(|r| {
                            format!(
                                "{{\"d0_sigma\":{:.2},\"d0_bps\":{:.2},\"fills\":{},\"fill_rate\":{:.3},\"edge_bps\":{:.2},\"fee_bps\":{:.2},\"net_bps\":{:.2},\"pnl_usd\":{:.2},\"sharpe_hr\":{:.3},\"max_dd\":{:.2},\"mean_abs_inv\":{:.1}}}",
                                r.d0_sigma, r.d0_bps, r.fills, r.fill_rate, r.edge_bps, r.fee_bps, r.net_bps, r.pnl_usd, r.sharpe_hr, r.max_dd, r.mean_abs_inv
                            )
                        })
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .unwrap_or_default();
            format!(
                "{{\"venue\":\"{}\",\"pair\":\"{}\",\"bars\":{},\"sigma_bps\":{:.3},\"d0_2sigma_bps\":{:.3},\"fee_dominated\":{},\"major\":{},\"best_net_d0\":{:.2},\"best_net_bps\":{:.2},\"best_pnl_d0\":{:.2},\"best_pnl_usd\":{:.2},\"fill_elasticity\":{:.2},\"desk_net_bps\":{:.2},\"tightened_better\":{},\"widened_better\":{},\"tier_needed_to_tighten\":{},\"breakeven_fee_075\":{:.3},\"breakeven_fee_2sigma\":{:.3},\"tier_needed_profitable\":{},\"rows\":[{}],\"tiers\":[{}]}}",
                p.venue, p.pair, p.bars, p.sigma_bps, p.d0_2sigma_bps, p.fee_dominated, p.major,
                p.best_net_d0, p.best_net_bps, p.best_pnl_d0, p.best_pnl_usd, p.fill_elasticity,
                p.desk_net_bps, p.tightened_better, p.widened_better,
                if p.tier_needed_to_tighten.is_nan() { "null".to_string() } else { format!("{:.2}", p.tier_needed_to_tighten) },
                if p.breakeven_fee_075.is_nan() { 0.0 } else { p.breakeven_fee_075 },
                if p.breakeven_fee_2sigma.is_nan() { 0.0 } else { p.breakeven_fee_2sigma },
                if p.tier_needed_profitable.is_nan() { "null".to_string() } else { format!("{:.2}", p.tier_needed_profitable) },
                desk_rows, tier_json.join(",")
            )
        })
        .collect();
    // per-tier tighten/widen counts on the fee-dominated majors + the
    // whole-book PnL view
    let tier_counts: Vec<String> = FEE_TIERS
        .iter()
        .map(|&fee| {
            let n_tight = fdm.iter().filter(|p| p.tiers.iter().any(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9 && tr.tightened_better)).count();
            let n_wide = fdm.iter().filter(|p| p.tiers.iter().any(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9 && tr.widened_better)).count();
            let n_tight_pnl = pairs.iter().filter(|p| p.tiers.iter().any(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9 && tr.tighten_better_pnl)).count();
            let n_pos = pairs.iter().filter(|p| p.tiers.iter().any(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9 && tr.best_pnl_usd > 0.0)).count();
            let tot_best: f64 = pairs.iter().filter_map(|p| p.tiers.iter().find(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9)).map(|tr| tr.best_pnl_usd).sum();
            let tot_desk: f64 = pairs.iter().filter_map(|p| p.tiers.iter().find(|tr| (tr.fee_tier_bps - fee).abs() < 1e-9)).map(|tr| tr.desk_pnl_usd).sum();
            format!("{{\"fee_tier_bps\":{fee:.2},\"tighten_wins\":{n_tight},\"widen_wins\":{n_wide},\"tighten_wins_pnl\":{n_tight_pnl},\"pairs_profitable\":{n_pos},\"best_pnl_total_usd\":{tot_best:.1},\"desk_pnl_total_usd\":{tot_desk:.1}}}")
        })
        .collect();
    let json = format!(
        "{{\"pairs\":[{}],\"economics\":{{\"desk_maker_fee_bps\":{DESK_FEE_BPS},\"roundtrip_fee_bps\":{ROUNDTRIP_FEE_BPS},\"lot_usd\":{LOT_USD},\"desk_d0_sigma\":{DESK_D0_SIGMA},\"sweep\":[{}],\"fee_tiers\":[{}]}},\"summary\":{{\"fee_dominated_majors\":{},\"tighten_better\":{},\"widen_better\":{},\"tier_counts\":[{}]}},\"fee_tier_note\":\"tiers grounded in public VIP schedules (Kraken Pro 0.00% top maker, OKX VIP maker rebates, Gate/Bitget VIP from 0.10% base); desk 1.5 bps is an MM-program assumption\"}}",
        jrows.join(","),
        SWEEP.iter().map(|d| format!("{d:.2}")).collect::<Vec<_>>().join(","),
        FEE_TIERS.iter().map(|f| format!("{f:.2}")).collect::<Vec<_>>().join(","),
        fdm.len(),
        fdm.iter().filter(|p| p.tightened_better).count(),
        fdm.iter().filter(|p| p.widened_better).count(),
        tier_counts.join(",")
    );
    std::fs::write(format!("{dir}/laya/ladder_eval.json"), json).ok();
    println!(
        "\noutputs: {dir}/backtest/ladder_sensitivity.csv ({} rows), {dir}/laya/ladder_eval.json ({} pairs × {} tiers × {} d0)",
        pairs.len() * FEE_TIERS.len() * SWEEP.len(),
        pairs.len(),
        FEE_TIERS.len(),
        SWEEP.len()
    );
}
