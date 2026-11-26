//! **The performance ledger** — the real-analytics layer: every one of
//! our fills recorded as a trade row with the numbers a desk asks for.
//!
//! Per trade: timestamp (ns), side, **price**, **quantity** (base),
//! **fee**, the **edge captured in basis points** at fill time
//! (fill price vs the mid we were quoting around), the **markout in
//! basis points** at t+1s / t+5s / t+60s (where the mid went after we
//! were filled — the adverse-selection measurement), the realized PnL
//! contribution and the inventory after the fill.
//!
//! Aggregated ([`LedgerSummary`]): gross edge (bps/trade), realized
//! markout bps, fee bps, **net bps per trade**, notional, hit rate,
//! capture ratio (how much of the quoted edge survived one second),
//! equity path stats (PnL, Sharpe per hour, max drawdown), per-side
//! splits — the "how much bps are we getting on each trade" answer,
//! computed on every fill by the same engine that trades.
//!
//! The ledger resolves multi-horizon markouts the same way the
//! markout tracker does: pending fills wait for the mid at
//! `fill_step + horizon/dt` steps; unresolved rows (end of run) are
//! marked `NaN` and excluded from aggregate averages.

use crate::config::EngineConfig;
use ob::Side;

/// One recorded trade (one of our fills).
#[derive(Clone, Copy, Debug)]
pub struct TradeRecord {
    /// Simulated nanosecond timestamp.
    pub ts_ns: u64,
    /// True when WE bought (a bid got lifted by an aggressor sell... no:
    /// a public sell swept into our bid — we bought).
    pub we_bought: bool,
    /// Fill price (quote units).
    pub price: f64,
    /// Filled quantity in BASE units (lots × lot size).
    pub qty_base: f64,
    /// Fee paid on this fill (quote units, always >= 0).
    pub fee: f64,
    /// Mid at fill time (quote units).
    pub mid_at_fill: f64,
    /// Edge captured at fill: (mid − price)·sign / mid × 10⁴ (bps).
    /// A bid fill below the mid is positive edge.
    pub edge_bps: f64,
    /// Markout at t+1s (bps, same sign convention: positive = the mid
    /// moved our way). NaN if unresolved.
    pub markout_1s_bps: f64,
    /// Markout at t+5s (bps).
    pub markout_5s_bps: f64,
    /// Markout at t+60s (bps).
    pub markout_60s_bps: f64,
    /// Inventory AFTER this fill (lots, signed).
    pub inventory_after: i64,
}

impl TradeRecord {
    /// CSV header for the per-trade export.
    pub fn csv_header() -> String {
        "ts_ns,side,price,qty_base,fee,mid_at_fill,edge_bps,markout_1s_bps,markout_5s_bps,markout_60s_bps,inventory_after\n".into()
    }

    /// CSV row (NaN written as `nan`).
    pub fn csv_row(&self) -> String {
        format!(
            "{},{},{:.4},{:.6},{:.6},{:.4},{:.3},{},{},{},{}\n",
            self.ts_ns,
            if self.we_bought { "buy" } else { "sell" },
            self.price,
            self.qty_base,
            self.fee,
            self.mid_at_fill,
            self.edge_bps,
            fmt_opt(self.markout_1s_bps),
            fmt_opt(self.markout_5s_bps),
            fmt_opt(self.markout_60s_bps),
            self.inventory_after
        )
    }

    /// JSON row for the analytics API.
    pub fn json_row(&self) -> String {
        format!(
            "{{\"ts_ns\":{},\"side\":\"{}\",\"price\":{:.4},\"qty_base\":{:.6},\"fee\":{:.6},\"mid\":{:.4},\"edge_bps\":{:.3},\"markout_1s_bps\":{},\"markout_5s_bps\":{},\"markout_60s_bps\":{},\"inventory_after\":{}}}",
            self.ts_ns,
            if self.we_bought { "buy" } else { "sell" },
            self.price,
            self.qty_base,
            self.fee,
            self.mid_at_fill,
            self.edge_bps,
            json_num(self.markout_1s_bps),
            json_num(self.markout_5s_bps),
            json_num(self.markout_60s_bps),
            self.inventory_after
        )
    }
}

fn fmt_opt(v: f64) -> String {
    if v.is_nan() {
        "nan".into()
    } else {
        format!("{:.3}", v)
    }
}

fn json_num(v: f64) -> String {
    if v.is_nan() {
        "null".into()
    } else {
        format!("{:.3}", v)
    }
}

/// Aggregated performance of the whole ledger.
#[derive(Clone, Debug, Default)]
pub struct LedgerSummary {
    pub n_trades: u64,
    /// Total filled notional (quote units, one side counted).
    pub notional: f64,
    pub fees: f64,
    /// Mean edge captured per trade (bps).
    pub edge_bps_mean: f64,
    /// Mean fee per trade (bps of notional).
    pub fee_bps_mean: f64,
    /// Mean realized markout per trade (bps, resolved rows only).
    pub markout_1s_mean: f64,
    pub markout_5s_mean: f64,
    pub markout_60s_mean: f64,
    /// **Net bps per trade**: edge + markout_1s − fee (bps) — what one
    /// average fill actually put in the book.
    pub net_bps_mean: f64,
    /// Fraction of resolved trades whose 1s markout is >= 0.
    pub hit_rate_1s: f64,
    /// Capture ratio: markout_1s / edge (mean over resolved; < 0 means
    /// adverse selection overran the quoted edge).
    pub capture_ratio: f64,
    /// Per-side split: buys, sells.
    pub n_buys: u64,
    pub n_sells: u64,
    /// Mean |inventory| over resolved rows (lots).
    pub mean_abs_inventory: f64,
    /// Rows with unresolved 1s markout (run ended inside the horizon).
    pub unresolved: u64,
}

impl LedgerSummary {
    /// JSON blob for the analytics API.
    pub fn to_json(&self, equity: f64, sharpe: f64, max_dd: f64) -> String {
        format!(
            "{{\"n_trades\":{},\"notional\":{:.4},\"fees\":{:.6},\"edge_bps\":{:.4},\"fee_bps\":{:.4},\"markout_1s\":{:.4},\"markout_5s\":{:.4},\"markout_60s\":{:.4},\"net_bps\":{:.4},\"hit_rate\":{:.4},\"capture_ratio\":{:.4},\"buys\":{},\"sells\":{},\"mean_abs_inventory\":{:.3},\"unresolved\":{},\"equity\":{:.4},\"sharpe\":{:.4},\"max_dd\":{:.4}}}",
            self.n_trades,
            self.notional,
            self.fees,
            self.edge_bps_mean,
            self.fee_bps_mean,
            self.markout_1s_mean,
            self.markout_5s_mean,
            self.markout_60s_mean,
            self.net_bps_mean,
            self.hit_rate_1s,
            self.capture_ratio,
            self.n_buys,
            self.n_sells,
            self.mean_abs_inventory,
            self.unresolved,
            equity,
            sharpe,
            max_dd
        )
    }
}

/// A pending fill awaiting future mids.
#[derive(Clone, Copy)]
struct Pending {
    row_index: usize,
    due_1s: usize,
    due_5s: usize,
    due_60s: usize,
}

/// The ledger: records fills, resolves markouts, aggregates.
pub struct PerfLedger {
    rows: Vec<TradeRecord>,
    pending: Vec<Pending>,
    dt: f64,
    tick: f64,
    /// Markout horizons in seconds.
    horizons_s: [f64; 3],
    /// Markout measurement uses the venue's true mid at due steps.
    equity_path: Vec<f64>,
}

impl PerfLedger {
    pub fn new(cfg: &EngineConfig) -> PerfLedger {
        PerfLedger {
            rows: Vec::with_capacity(512),
            pending: Vec::with_capacity(512),
            dt: cfg.dt.max(1e-9),
            tick: cfg.tick_size,
            horizons_s: [1.0, 5.0, 60.0],
            equity_path: Vec::with_capacity(1024),
        }
    }

    /// Record one of OUR fills (from `VenueEvent::OurFill`).
    pub fn on_fill(
        &mut self,
        step: usize,
        ts_ns: u64,
        side: Side,
        price: f64,
        filled_lots: u64,
        fee: f64,
        mid: f64,
        lot_size: f64,
        inventory_after: i64,
    ) {
        if mid <= 0.0 || price <= 0.0 {
            return;
        }
        let we_bought = side == Side::Bid;
        // we bought at a price BELOW the mid -> positive captured edge
        let sign = if we_bought { 1.0 } else { -1.0 };
        let edge_bps = sign * (mid - price) / mid * 1.0e4;
        let qty_base = filled_lots as f64 * lot_size;
        let row = TradeRecord {
            ts_ns,
            we_bought,
            price,
            qty_base,
            fee: fee.abs(),
            mid_at_fill: mid,
            edge_bps,
            markout_1s_bps: f64::NAN,
            markout_5s_bps: f64::NAN,
            markout_60s_bps: f64::NAN,
            inventory_after,
        };
        // step offsets for the three horizons
        let h = |secs: f64| (secs / self.dt).round() as usize;
        let row_index = self.rows.len();
        self.rows.push(row);
        self.pending.push(Pending {
            row_index,
            due_1s: step + h(self.horizons_s[0]),
            due_5s: step + h(self.horizons_s[1]),
            due_60s: step + h(self.horizons_s[2]),
        });
        let _ = self.tick;
    }

    /// Advance: resolve due markouts against the current mid.
    pub fn on_step(&mut self, step: usize, mid: f64) {
        let mut i = 0;
        while i < self.pending.len() {
            let p = self.pending[i];
            let row = &mut self.rows[p.row_index];
            let sign = if row.we_bought { 1.0 } else { -1.0 };
            let mut changed = false;
            if row.markout_1s_bps.is_nan() && step >= p.due_1s {
                row.markout_1s_bps = sign * (mid - row.price) / row.price * 1.0e4;
                changed = true;
            }
            if row.markout_5s_bps.is_nan() && step >= p.due_5s {
                row.markout_5s_bps = sign * (mid - row.price) / row.price * 1.0e4;
                changed = true;
            }
            if row.markout_60s_bps.is_nan() && step >= p.due_60s {
                row.markout_60s_bps = sign * (mid - row.price) / row.price * 1.0e4;
                changed = true;
            }
            if changed && row.markout_1s_bps.is_nan() {
                i += 1;
                continue;
            }
            if changed {
                // all three resolved? retain until 60s done
                if row.markout_60s_bps.is_nan() {
                    i += 1;
                    continue;
                }
                // fully resolved — drop from pending
                self.pending.remove(i);
                continue;
            }
            i += 1;
        }
    }

    /// Record the equity path (subsampled by the caller).
    pub fn on_equity(&mut self, eq: f64) {
        self.equity_path.push(eq);
    }

    /// Number of recorded trades.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// All rows (for exports).
    pub fn rows(&self) -> &[TradeRecord] {
        &self.rows
    }

    /// Aggregate summary.
    pub fn summary(&self) -> LedgerSummary {
        let n = self.rows.len();
        let mut s = LedgerSummary::default();
        if n == 0 {
            return s;
        }
        s.n_trades = n as u64;
        let mut edge_sum = 0.0f64;
        let mut fee_sum = 0.0f64;
        let mut m1 = 0.0f64;
        let mut m5 = 0.0f64;
        let mut m60 = 0.0f64;
        let mut m1_n = 0usize;
        let mut m5_n = 0usize;
        let mut m60_n = 0usize;
        let mut hits = 0usize;
        let mut inv_sum = 0.0f64;
        for r in &self.rows {
            edge_sum += r.edge_bps;
            fee_sum += r.fee;
            s.notional += r.price * r.qty_base;
            if r.we_bought {
                s.n_buys += 1;
            } else {
                s.n_sells += 1;
            }
            inv_sum += r.inventory_after.abs() as f64;
            if !r.markout_1s_bps.is_nan() {
                m1 += r.markout_1s_bps;
                m1_n += 1;
                if r.markout_1s_bps >= 0.0 {
                    hits += 1;
                }
            } else {
                s.unresolved += 1;
            }
            if !r.markout_5s_bps.is_nan() {
                m5 += r.markout_5s_bps;
                m5_n += 1;
            }
            if !r.markout_60s_bps.is_nan() {
                m60 += r.markout_60s_bps;
                m60_n += 1;
            }
        }
        s.edge_bps_mean = edge_sum / n as f64;
        s.fees = fee_sum;
        s.notional *= 0.5; // one side counted
        s.fee_bps_mean = if s.notional > 1e-9 { s.fees / s.notional * 1e4 } else { 0.0 };
        s.markout_1s_mean = if m1_n > 0 { m1 / m1_n as f64 } else { f64::NAN };
        s.markout_5s_mean = if m5_n > 0 { m5 / m5_n as f64 } else { f64::NAN };
        s.markout_60s_mean = if m60_n > 0 { m60 / m60_n as f64 } else { f64::NAN };
        s.hit_rate_1s = if m1_n > 0 { hits as f64 / m1_n as f64 } else { f64::NAN };
        s.capture_ratio = if m1_n > 0 { s.markout_1s_mean / s.edge_bps_mean } else { f64::NAN };
        s.net_bps_mean = s.edge_bps_mean + (if s.markout_1s_mean.is_nan() { 0.0 } else { s.markout_1s_mean }) - s.fee_bps_mean;
        s.mean_abs_inventory = inv_sum / n as f64;
        s
    }

    /// Sharpe of the recorded equity path (per hour, consistent with
    /// RunMetrics::sharpe_per_hour).
    pub fn sharpe_per_hour(&self) -> f64 {
        if self.equity_path.len() < 8 {
            return 0.0;
        }
        let rets: Vec<f64> = self.equity_path.windows(2).map(|w| w[1] - w[0]).collect();
        let n = rets.len() as f64;
        let mean = rets.iter().sum::<f64>() / n;
        let var = rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n.max(1.0);
        if var <= 0.0 {
            return 0.0;
        }
        mean / var.sqrt() * (3600.0f64).sqrt() * (60.0f64).sqrt()
    }

    /// Max drawdown of the recorded equity path.
    pub fn max_drawdown(&self) -> f64 {
        let mut peak = f64::NEG_INFINITY;
        let mut dd = 0.0f64;
        for e in &self.equity_path {
            peak = peak.max(*e);
            dd = dd.max(peak - e);
        }
        if self.equity_path.is_empty() {
            0.0
        } else {
            dd
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::EngineConfig;

    fn cfg() -> EngineConfig {
        let mut c = EngineConfig::default();
        c.dt = 0.05; // 20 steps / s
        c.tick_size = 0.5;
        c.lot_size = 0.01;
        c
    }

    #[test]
    fn edge_bps_sign_and_quantity() {
        let mut l = PerfLedger::new(&cfg());
        // we bought at 99.5 with mid 100: edge = (100-99.5)/100*1e4 = 50 bps
        l.on_fill(0, 1_000, Side::Bid, 99.5, 3, 0.01, 100.0, 0.01, 3);
        assert_eq!(l.len(), 1);
        let r = l.rows()[0];
        assert!((r.edge_bps - 50.0).abs() < 1e-9, "edge {}", r.edge_bps);
        assert!((r.qty_base - 0.03).abs() < 1e-9);
        assert!(r.we_bought);
        // we sold at 100.5 with mid 100: edge = (100-100.5)*(-1)/100*1e4 = 50 bps
        l.on_fill(0, 2_000, Side::Ask, 100.5, 2, 0.01, 100.0, 0.01, 1);
        assert!((l.rows()[1].edge_bps - 50.0).abs() < 1e-9);
        assert!(!l.rows()[1].we_bought);
    }

    #[test]
    fn markouts_resolve_at_the_right_steps() {
        let mut l = PerfLedger::new(&cfg()); // 20 steps/s -> 1s = 20, 5s = 100, 60s = 1200
        l.on_fill(0, 0, Side::Bid, 99.5, 1, 0.0, 100.0, 0.01, 1);
        // mid rises to 100.2 -> 1s markout = (100.2-99.5)/99.5*1e4 ≈ 70.4 bps
        for step in 1..=1200 {
            l.on_step(step, 100.2);
        }
        let r = l.rows()[0];
        assert!((r.markout_1s_bps - 70.35).abs() < 0.1, "1s {}", r.markout_1s_bps);
        assert!((r.markout_5s_bps - 70.35).abs() < 0.1);
        assert!((r.markout_60s_bps - 70.35).abs() < 0.1);
        let s = l.summary();
        assert!(s.hit_rate_1s > 0.99);
        assert!((s.capture_ratio - 70.35 / 50.0).abs() < 0.01);
        assert!(s.net_bps_mean > 100.0, "net bps {}", s.net_bps_mean);
    }

    #[test]
    fn adverse_mid_gives_negative_markouts_and_low_capture() {
        let mut l = PerfLedger::new(&cfg());
        for k in 0..40 {
            l.on_fill(k * 5, k as u64 * 1000, Side::Bid, 100.0, 1, 0.0, 100.0, 0.01, k as i64);
            // mid drops right after every buy -> adverse
            l.on_step(k * 5 + 1, 99.7);
            l.on_step(k * 5 + 25, 99.7);
            l.on_step(k * 5 + 130, 99.7);
        }
        let s = l.summary();
        // edge = 0 (filled AT the mid) -> capture ratio negative
        assert!(s.markout_1s_mean < 0.0, "markout {}", s.markout_1s_mean);
        assert!(s.capture_ratio < 0.0);
        assert!(s.hit_rate_1s < 0.05, "hit rate {}", s.hit_rate_1s);
        assert!(s.net_bps_mean < 0.0);
    }

    #[test]
    fn csv_and_json_rows_serialize() {
        let mut l = PerfLedger::new(&cfg());
        l.on_fill(0, 42, Side::Ask, 100.5, 2, 0.03, 100.0, 0.01, -2);
        let r = l.rows()[0];
        let csv = r.csv_row();
        assert!(csv.starts_with("42,sell,100.5000,"));
        assert!(csv.trim_end().split(',').count() == 11);
        let j = r.json_row();
        assert!(j.contains("\"side\":\"sell\""));
        assert!(j.contains("\"markout_1s_bps\":null"));
    }
}
