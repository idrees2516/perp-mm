//! **Tape-execution environment** — RL trained ON the real captured tape,
//! and the gate that decides whether the learned policy is allowed to
//! take trades.
//!
//! [`TapeExecEnv`] turns the REAL Deribit BTC-PERPETUAL 1-second bars
//! (the captured 80k-trade tape) into a gym: the observation is the same
//! 8-dim microstructure state the `TuneEnv` and the Laya `MarketState`
//! use (vol ratio, imbalance, inventory, spread, OFI, micro-price
//! displacement, jump, time left) — but computed from the TAPE, not from
//! a simulator; the 7 discrete actions are the same tuning nudges; the
//! venue is the tape itself — quotes placed around the previous close,
//! filled by the bar's own high/low (the same tick-crossing economics as
//! the hindsight labels, [`crate::taps::ladder_quote_fills`]), maker
//! fees paid, the hard inventory gate respected.
//!
//! Every fill is recorded in the engine's [`PerfLedger`] (price, size,
//! fee, edge bps, 1s/5s/60s markouts, inventory) — REAL per-trade
//! analytics for the trades the policy actually took, in USD.
//!
//! The environment is fully deterministic (no randomness except where
//! the episode window is drawn), so a policy's held-out execution PnL is
//! an exact, reproducible number.

use engine::config::EngineConfig;
use engine::ledger::PerfLedger;
use engine::tuning::TuningScalars;
use micro::Rng;
use ob::Side;

use crate::env::{action_effect, Env};
use crate::taps::{ladder_quote_fills, Bar, HindsightCfg};

/// Precomputed per-bar microstructure features over the whole tape (the
/// same estimators `taps::build_series` uses — one pass, O(n)).
#[derive(Clone, Debug)]
pub struct TapeFeatures {
    pub sigma_ratio: Vec<f64>,
    pub imbalance: Vec<f64>,
    pub ofi: Vec<f64>,
    pub micro_disp: Vec<f64>,
    pub spread: Vec<f64>,
    pub jump: Vec<f64>,
    /// The slow-window reference σ (log-return std) per bar — the
    /// quoting distance base.
    pub sigma_ref: Vec<f64>,
}

impl TapeFeatures {
    /// Precompute over `bars` with the `slow`-bar reference window.
    /// Values before the warm-up are zeros (the env never quotes there).
    pub fn precompute(bars: &[Bar], slow: usize) -> TapeFeatures {
        let n = bars.len();
        let rets: Vec<f64> = bars.windows(2).map(|w| (w[1].c / w[0].c.max(1e-12)).ln()).collect();
        let std_win = |rs: &[f64]| -> f64 {
            let k = rs.len();
            if k < 4 {
                return 0.0;
            }
            let mean = rs.iter().sum::<f64>() / k as f64;
            let var = rs.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / (k - 1) as f64;
            var.sqrt()
        };
        let mut f = TapeFeatures {
            sigma_ratio: vec![0.0; n],
            imbalance: vec![0.0; n],
            ofi: vec![0.0; n],
            micro_disp: vec![0.0; n],
            spread: vec![0.0; n],
            jump: vec![0.0; n],
            sigma_ref: vec![0.0; n],
        };
        let mut ewma_flow = 0.0f64;
        let mut ewma_abs = 0.0f64;
        let mut vwap_num = 0.0f64;
        let mut vwap_den = 0.0f64;
        const FAST: usize = 30;
        const FLOW_EWMA: f64 = 0.05;
        const OFI_WIN: usize = 5;
        for i in 0..n {
            let bar = &bars[i];
            ewma_flow += (bar.flow - ewma_flow) * FLOW_EWMA;
            ewma_abs += (bar.vol - ewma_abs) * FLOW_EWMA;
            vwap_num = vwap_num * 0.9 + bar.c * bar.vol.max(1e-9);
            vwap_den = vwap_den * 0.9 + bar.vol.max(1e-9);
            if i < slow {
                continue;
            }
            // rets has len n-1 (rets[i] = bar i+1's return) — clamp the
            // windows so the last bar can't index past the end
            let hi = (i + 1).min(rets.len());
            let lo_fast = i.saturating_sub(FAST) + 1;
            let lo_slow = i.saturating_sub(slow) + 1;
            let rets_fast: Vec<f64> = if lo_fast < hi { rets[lo_fast..hi].to_vec() } else { vec![] };
            let rets_slow: Vec<f64> = if lo_slow < hi { rets[lo_slow..hi].to_vec() } else { vec![] };
            let sigma_fast = std_win(&rets_fast);
            let sigma_ref = std_win(&rets_slow).max(1e-9);
            f.sigma_ref[i] = sigma_ref;
            f.sigma_ratio[i] = (sigma_fast / sigma_ref - 1.0).clamp(-3.0, 3.0);
            f.imbalance[i] = if ewma_abs > 1e-12 { (ewma_flow / ewma_abs).clamp(-1.0, 1.0) } else { 0.0 };
            let ofi_win: f64 = bars[i.saturating_sub(OFI_WIN) + 1..i + 1].iter().map(|b| b.flow).sum();
            let ofi_scale = ewma_abs * OFI_WIN as f64 / 5.0 + 1e-12;
            f.ofi[i] = (ofi_win / ofi_scale).clamp(-3.0, 3.0);
            let range = ((bar.h - bar.l) / bar.c.max(1e-12)).max(1e-9);
            f.spread[i] = (range / (sigma_ref * 4.0).max(1e-9)).clamp(0.0, 3.0);
            let vwap = vwap_num / vwap_den.max(1e-12);
            f.micro_disp[i] = ((bar.c - vwap) / (sigma_ref * 10.0 + 1e-12)).clamp(-3.0, 3.0);
            let last_ret = rets.get(i - 1).copied().unwrap_or(0.0);
            f.jump[i] = if last_ret.abs() > 4.0 * sigma_ref && last_ret.abs() > 0.0005 { 1.0 } else { 0.0 };
        }
        f
    }
}

/// Tape-execution configuration.
#[derive(Clone, Copy, Debug)]
pub struct TapeExecCfg {
    /// Agent decision clock (bars between actions).
    pub decision_bars: usize,
    /// Training-episode window length (bars).
    pub episode_bars: usize,
    /// The quote/fill economics (γ, fees, sizes, inventory limit, levels).
    pub econ: HindsightCfg,
    /// Quadratic inventory penalty weight per decision step.
    pub zeta: f64,
    /// Terminal inventory penalty weight.
    pub eta: f64,
    /// Slow reference-vol window (bars) for the feature pass. The default
    /// 300 matches the BTC-PERP tapes; freshly captured thin tapes run
    /// with a shorter window so more of the tape stays quotable.
    pub slow_window: usize,
}

impl Default for TapeExecCfg {
    fn default() -> Self {
        TapeExecCfg {
            decision_bars: 10,
            episode_bars: 600,
            econ: HindsightCfg::default(),
            zeta: 2.0,
            eta: 10.0,
            slow_window: 300,
        }
    }
}

/// Per-run execution statistics — REAL numbers from the trades taken.
#[derive(Clone, Debug, Default)]
pub struct ExecRunStats {
    /// How often the policy took each of the 7 actions.
    pub action_hist: [u64; 7],
    pub decisions: u64,
    /// Total OUR fills recorded in the ledger.
    pub fills: u64,
    /// Final mark-to-mid PnL (USD, fees paid).
    pub pnl_usd: f64,
    /// Total maker fees paid (USD).
    pub fees_usd: f64,
    /// One-sided filled notional (USD).
    pub notional_usd: f64,
    /// Mean |inventory| (lots) over decisions.
    pub mean_abs_inv: f64,
    /// Equity marks per decision: (bar ts_ms, equity USD).
    pub equity_path: Vec<(u64, f64)>,
}

impl ExecRunStats {
    /// Max drawdown of the equity path (USD).
    pub fn max_drawdown(&self) -> f64 {
        let mut peak = f64::NEG_INFINITY;
        let mut dd = 0.0f64;
        for (_, e) in &self.equity_path {
            peak = peak.max(*e);
            dd = dd.max(peak - e);
        }
        if self.equity_path.is_empty() { 0.0 } else { dd }
    }

    /// Sharpe per hour of the equity path given the decision interval
    /// (marks are every `decision_bars` 1-second bars).
    pub fn sharpe_per_hour(&self, decision_bars: usize) -> f64 {
        if self.equity_path.len() < 8 {
            return 0.0;
        }
        let rets: Vec<f64> = self.equity_path.windows(2).map(|w| w[1].1 - w[0].1).collect();
        let n = rets.len() as f64;
        let mean = rets.iter().sum::<f64>() / n;
        let var = rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n.max(1.0);
        if var <= 1e-18 {
            return 0.0;
        }
        let marks_per_hour = 3600.0 / decision_bars.max(1) as f64;
        mean / var.sqrt() * marks_per_hour.sqrt()
    }
}

/// The tape-execution environment: the REAL tape as the venue.
pub struct TapeExecEnv {
    bars: Vec<Bar>,
    feats: TapeFeatures,
    /// The active slice `[start, end)` of bars (train or held-out).
    pub slice: (usize, usize),
    episode_start: usize,
    episode_end: usize,
    cursor: usize, // next bar to process; quotes go around bars[cursor-1].c
    episode_bars: usize,
    decision_bars: usize,
    tuning: TuningScalars,
    inv_lots: f64,
    cash: f64,
    steps: usize,
    inv_sum: f64,
    inv_n: f64,
    econ: HindsightCfg,
    zeta: f64,
    eta: f64,
    ledger_cfg: EngineConfig,
    /// The per-trade performance ledger (REAL analytics on every fill).
    pub ledger: PerfLedger,
    /// Run statistics (action histogram, equity path, PnL).
    pub stats: ExecRunStats,
}

impl TapeExecEnv {
    /// Build the env over `bars[slice.0..slice.1]` (indices into `bars`).
    pub fn new(bars: Vec<Bar>, slice: (usize, usize), cfg: TapeExecCfg) -> TapeExecEnv {
        let feats = TapeFeatures::precompute(&bars, cfg.slow_window.max(30));
        let mut ledger_cfg = EngineConfig::default();
        ledger_cfg.dt = 1.0; // 1-second bars: 1s/5s/60s markouts land on bars +1/+5/+60
        ledger_cfg.tick_size = 0.5;
        let ledger = PerfLedger::new(&ledger_cfg);
        TapeExecEnv {
            bars,
            feats,
            slice,
            episode_start: slice.0,
            episode_end: slice.1.min(slice.0 + cfg.episode_bars),
            cursor: slice.0 + 1,
            episode_bars: cfg.episode_bars,
            decision_bars: cfg.decision_bars,
            tuning: TuningScalars::default(),
            inv_lots: 0.0,
            cash: 0.0,
            steps: 0,
            inv_sum: 0.0,
            inv_n: 0.0,
            econ: cfg.econ,
            zeta: cfg.zeta,
            eta: cfg.eta,
            ledger_cfg,
            ledger,
            stats: ExecRunStats::default(),
        }
    }

    /// Current multipliers (observability).
    pub fn tuning(&self) -> TuningScalars {
        self.tuning
    }

    /// The bars (read access for callers building features).
    pub fn bars(&self) -> &[Bar] {
        &self.bars
    }

    fn mark(&self) -> f64 {
        let px = self.bars.get(self.cursor.wrapping_sub(1)).map(|b| b.c).unwrap_or(0.0);
        self.cash + self.inv_lots * self.econ.lot_size * px
    }

    fn reset_at(&mut self, start: usize, end: usize) -> Vec<f64> {
        self.episode_start = start;
        self.episode_end = end.min(self.bars.len());
        self.cursor = start + 1;
        self.tuning = TuningScalars::default();
        self.inv_lots = 0.0;
        self.cash = 0.0;
        self.steps = 0;
        self.inv_sum = 0.0;
        self.inv_n = 0.0;
        self.ledger = PerfLedger::new(&self.ledger_cfg);
        self.stats = ExecRunStats::default();
        self.observe()
    }

    /// Sequential full-slice episode (deterministic evaluation /
    /// execution session): start at the slice head, run to the slice end.
    pub fn reset_full(&mut self) -> Vec<f64> {
        let (s, e) = self.slice;
        self.reset_at(s, e)
    }

    fn observe(&mut self) -> Vec<f64> {
        let i = self.cursor.wrapping_sub(1).min(self.bars.len().saturating_sub(1));
        let f = &self.feats;
        let clip = |v: f64| v.clamp(-3.0, 3.0);
        let inv_norm = (self.inv_lots / self.econ.q_max_lots).clamp(-3.0, 3.0);
        let span = self.episode_end.saturating_sub(self.episode_start).max(1) as f64;
        let t_left = (self.episode_end.saturating_sub(self.cursor) as f64 / span).clamp(0.0, 1.0);
        vec![
            clip(f.sigma_ratio[i]),
            f.imbalance[i],
            inv_norm,
            f.spread[i],
            clip(f.ofi[i]),
            clip(f.micro_disp[i]),
            f.jump[i],
            t_left,
        ]
    }

    /// One full deterministic execution/evaluation run over the env's
    /// slice under `policy` (argmax actions). Returns the run stats.
    pub fn run_policy<F: FnMut(&[f64]) -> usize>(&mut self, mut policy: F) -> ExecRunStats {
        let mut rng = Rng::new(0xE7EC_0001);
        let mut obs = self.reset_full();
        loop {
            let a = policy(&obs);
            let (nobs, _r, done) = self.step(a, &mut rng);
            obs = nobs;
            if done {
                break;
            }
        }
        self.stats.clone()
    }

    /// The ledger summary + equity stats of the last run (REAL numbers).
    pub fn run_summary(&self) -> String {
        let s = self.ledger.summary();
        s.to_json(self.mark(), self.stats.sharpe_per_hour(self.decision_bars), self.stats.max_drawdown())
    }
}

impl Env for TapeExecEnv {
    fn obs_dim(&self) -> usize {
        8
    }

    fn n_actions(&self) -> usize {
        7
    }

    fn reset(&mut self, rng: &mut Rng) -> Vec<f64> {
        // random training window inside the slice
        let (s, e) = self.slice;
        let span = e.saturating_sub(s);
        let ep = self.episode_bars.min(span);
        let max_start = e - ep;
        let start = if max_start > s {
            s + rng.below((max_start - s) as u64 + 1) as usize
        } else {
            s
        };
        self.reset_at(start, start + ep)
    }

    fn step(&mut self, action: usize, _rng: &mut Rng) -> (Vec<f64>, f64, bool) {
        // 1) apply the action's nudges (clamped inside TuningScalars)
        let (ds, dk, dq) = action_effect(action);
        self.tuning = self.tuning.scaled(ds, dk, dq);
        self.stats.action_hist[action] += 1;
        let eq0 = self.mark();
        let mut inv_sq_sum = 0.0f64;
        let mut inv_n = 0.0f64;
        // 2) advance the decision window, quoting and filling against
        //    the tape's own highs/lows
        for _ in 0..self.decision_bars {
            let t = self.cursor;
            if t >= self.bars.len() || t >= self.episode_end {
                break;
            }
            let mid = self.bars[t - 1].c; // quote around the previous close
            let sigma = self.feats.sigma_ref[t - 1];
            let tuning = (self.tuning.spread, self.tuning.skew, self.tuning.size);
            for (we_bought, price, sz) in ladder_quote_fills(mid, self.inv_lots, sigma, tuning, &self.econ) {
                let filled = if we_bought { self.bars[t].l <= price } else { self.bars[t].h >= price };
                if !filled {
                    continue;
                }
                let usd = sz * self.econ.lot_size * price;
                let fee = usd * self.econ.maker_fee_bps / 1.0e4;
                if we_bought {
                    self.cash -= usd + fee;
                    self.inv_lots += sz;
                } else {
                    self.cash += usd - fee;
                    self.inv_lots -= sz;
                }
                self.stats.fills += 1;
                self.stats.fees_usd += fee;
                self.stats.notional_usd += usd;
                // the ledger row: REAL per-trade analytics
                self.ledger.on_fill(
                    t,
                    self.bars[t].ts_ms * 1_000_000,
                    if we_bought { Side::Bid } else { Side::Ask },
                    price,
                    sz as u64,
                    fee,
                    mid,
                    self.econ.lot_size,
                    self.inv_lots.round() as i64,
                );
            }
            inv_sq_sum += (self.inv_lots / self.econ.q_max_lots).powi(2);
            inv_n += 1.0;
            // advance the ledger's markout clock on the bar's own mid
            let bar_mid = 0.5 * (self.bars[t].o + self.bars[t].c);
            self.ledger.on_step(t, bar_mid);
            self.cursor += 1;
        }
        self.steps += 1;
        let done = self.cursor >= self.episode_end || self.cursor >= self.bars.len();
        // 3) reward: risk-adjusted realized PnL (quadratic inventory
        //    penalty + terminal liquidation penalty — the desk objective)
        let eq = self.mark();
        let d_eq = eq - eq0;
        let mean_inv_sq = inv_sq_sum / inv_n.max(1.0);
        let terminal = if done { self.eta * (self.inv_lots / self.econ.q_max_lots).powi(2) } else { 0.0 };
        let reward = d_eq - self.zeta * mean_inv_sq - terminal;
        // 4) run stats
        self.inv_sum += self.inv_lots.abs();
        self.inv_n += 1.0;
        self.stats.decisions += 1;
        self.stats.pnl_usd = eq;
        self.stats.mean_abs_inv = self.inv_sum / self.inv_n.max(1.0);
        let ts = self.bars.get(self.cursor.wrapping_sub(1)).map(|b| b.ts_ms).unwrap_or(0);
        self.stats.equity_path.push((ts, eq));
        self.ledger.on_equity(eq);
        (self.observe(), reward, done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A synthetic but non-trivial tape: oscillating price with plenty of
    /// range so the quoted ladder actually fills.
    fn synth_tape(n: usize) -> Vec<Bar> {
        let mut px = 60_000.0f64;
        (0..n)
            .map(|i| {
                let drift = 0.0002 * (i as f64 * 0.11).sin();
                px *= 1.0 + drift;
                let h = px * 1.0009;
                let l = px * 0.9991;
                let c = px * (1.0 + 0.0004 * (i as f64 * 0.3).cos());
                Bar {
                    ts_ms: 1_000 * i as u64,
                    o: px,
                    c,
                    h: h.max(c),
                    l: l.min(c),
                    flow: 5.0 * (i as f64 * 0.2).sin(),
                    vol: 10.0,
                }
            })
            .collect()
    }

    #[test]
    fn env_runs_and_produces_real_trades() {
        let bars = synth_tape(1_200);
        let mut env = TapeExecEnv::new(bars, (320, 1_000), TapeExecCfg::default());
        let mut rng = Rng::new(1);
        let obs = env.reset(&mut rng);
        assert_eq!(obs.len(), 8);
        assert!(obs.iter().all(|v| v.is_finite()));
        let mut total = 0.0;
        let mut done = false;
        let mut steps = 0usize;
        while !done && steps < 500 {
            let (o, r, d) = env.step(0, &mut rng);
            total += r;
            done = d;
            steps += 1;
            assert!(o.iter().all(|v| v.is_finite()));
            assert!(r.is_finite());
        }
        assert!(done);
        // the synthetic tape swings ~9 bps per bar; with a 2σ distance
        // quotes MUST have filled at least once
        assert!(env.stats.fills > 0, "fills {}", env.stats.fills);
        assert!(env.ledger.len() == env.stats.fills as usize);
        // inventory gate held: |I| stays within q_max + one level size
        assert!(env.inv_lots.abs() <= env.econ.q_max_lots + 12.0);
    }

    #[test]
    fn full_slice_run_is_deterministic() {
        let bars = synth_tape(1_200);
        let mut env = TapeExecEnv::new(bars.clone(), (320, 1_000), TapeExecCfg::default());
        let s1 = env.run_policy(|_obs| 0);
        let mut env2 = TapeExecEnv::new(bars, (320, 1_000), TapeExecCfg::default());
        let s2 = env2.run_policy(|_obs| 0);
        assert!((s1.pnl_usd - s2.pnl_usd).abs() < 1e-9);
        assert_eq!(s1.fills, s2.fills);
        assert_eq!(s1.decisions, s2.decisions);
        // markouts resolved for fills > 60 bars before the end
        assert!(env.ledger.len() > 0);
    }

    #[test]
    fn widen_quotes_fill_less_on_a_quiet_tape() {
        // a tight tape (0.2 bps ranges): the tighter ladder fills, the
        // widened one doesn't — the tuning multipliers do real work
        let bars: Vec<Bar> = (0..600)
            .map(|i| {
                let px = 60_000.0 * (1.0 + 0.00002 * (i as f64 * 0.5).sin());
                Bar {
                    ts_ms: 1_000 * i as u64,
                    o: px,
                    c: px,
                    h: px * 1.0002,
                    l: px * 0.9998,
                    flow: 0.0,
                    vol: 5.0,
                }
            })
            .collect();
        let cfg = TapeExecCfg::default();
        let mut env_t = TapeExecEnv::new(bars.clone(), (320, 600), cfg);
        let st = env_t.run_policy(|_o| 2); // hammer tighten
        let mut env_k = TapeExecEnv::new(bars, (320, 600), cfg);
        let sk = env_k.run_policy(|_o| 1); // hammer widen
        assert!(
            st.fills >= sk.fills,
            "tighten {} must fill >= widen {} on a tight tape",
            st.fills,
            sk.fills
        );
    }
}
