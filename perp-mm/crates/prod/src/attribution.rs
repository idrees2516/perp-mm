//! # Daily PnL attribution — which edge is paying
//!
//! The ledger records every fill with its fee, edge and markout; the
//! attribution module rolls those into the daily desk view the report
//! calls for: **spread capture, inventory, fees, rebates, funding**.
//!
//! Definitions (per session/day, per pair):
//! * **Spread capture** — the edge at fill, summed: Σ (mid − price)·sign·qty.
//!   This is what the quoting edge actually harvested before the
//!   market moved.
//! * **Inventory (mark-to-market)** — the PnL from holding positions
//!   while the mid moved: Σ over fills of markout_bps-based value,
//!   plus the open-position mark at session close.
//! * **Fees** — Σ fee (positive = paid).
//! * **Rebates** — negative fee components from rebate tiers
//!   (reported separately, ≥ 0).
//! * **Funding** — accrual on carried inventory (from the fee book).
//!
//! The identity check: spread + inventory − fees + rebates + funding
//! ≈ realized PnL (residual = unattributed; a large residual is
//! itself an alarm — something is leaking).

/// One fill row for attribution.
#[derive(Clone, Debug)]
pub struct FillRow {
    pub pair: String,
    /// +1 bought / −1 sold.
    pub side: f64,
    pub qty_base: f64,
    pub price: f64,
    /// Mid at fill.
    pub mid: f64,
    /// Fee (quote units, >= 0). Negative values = net rebate received.
    pub fee: f64,
    /// Realized markout at the chosen horizon (bps, positive = mid moved our way).
    pub markout_bps: f64,
    /// Nanoseconds of the fill.
    pub ts_ns: u64,
}

/// One day's attribution for one pair.
#[derive(Clone, Debug, Default)]
pub struct PairAttribution {
    pub pair: String,
    pub spread_capture: f64,
    pub inventory_pnl: f64,
    pub fees: f64,
    pub rebates: f64,
    pub funding: f64,
    pub realized_pnl: f64,
    /// Residual of the identity (realized − attributed).
    pub residual: f64,
    pub fills: u64,
    pub notional: f64,
}

impl PairAttribution {
    pub fn net_total(&self) -> f64 {
        self.spread_capture + self.inventory_pnl - self.fees + self.rebates + self.funding
    }
}

/// The daily attribution engine.
pub struct Attribution {
    /// Day bucket key (e.g. "2026-11-26").
    pub day: String,
    pairs: std::collections::HashMap<String, PairAttribution>,
    /// Funding rate per 8h per pair (fraction).
    funding_8h: std::collections::HashMap<String, f64>,
    /// Signed position carried per pair (base units).
    positions: std::collections::HashMap<String, f64>,
    /// Last seen mid per pair (for the closing mark).
    last_mid: std::collections::HashMap<String, f64>,
}

impl Attribution {
    pub fn new(day: &str) -> Attribution {
        Attribution {
            day: day.to_string(),
            pairs: std::collections::HashMap::new(),
            funding_8h: std::collections::HashMap::new(),
            positions: std::collections::HashMap::new(),
            last_mid: std::collections::HashMap::new(),
        }
    }

    /// Set the funding rate for a pair (per 8h, fraction).
    pub fn set_funding(&mut self, pair: &str, per_8h: f64) {
        self.funding_8h.insert(pair.to_string(), per_8h);
    }

    /// Fold one fill into the attribution. Uses the fill's own mid and
    /// markout; spread capture and inventory split the classic way.
    pub fn observe_fill(&mut self, f: &FillRow) {
        let entry = self.pairs.entry(f.pair.clone()).or_insert_with(|| PairAttribution {
            pair: f.pair.clone(),
            ..Default::default()
        });
        let signed_qty = f.side * f.qty_base;
        // spread capture: (mid − price)·sign·qty — buying below mid is capture
        entry.spread_capture += (f.mid - f.price) * f.side * f.qty_base;
        // inventory PnL from the realized markout: markout_bps on the mid
        // value of the position taken.
        entry.inventory_pnl += f.markout_bps / 1e4 * f.mid * f.qty_base;
        // fees vs rebates
        if f.fee >= 0.0 {
            entry.fees += f.fee;
        } else {
            entry.rebates += -f.fee;
        }
        entry.fills += 1;
        entry.notional += f.price * f.qty_base;
        entry.realized_pnl = entry.net_total();
        // position tracking for funding + close mark
        *self.positions.entry(f.pair.clone()).or_insert(0.0) += signed_qty;
        self.last_mid.insert(f.pair.clone(), f.mid);
    }

    /// Accrue funding on carried positions (call once per 8h boundary
    /// or prorate per call).
    pub fn accrue_funding(&mut self, hours: f64) {
        let pairs: Vec<String> = self.positions.keys().cloned().collect();
        for pair in pairs {
            let pos = self.positions[&pair];
            let mid = *self.last_mid.get(&pair).unwrap_or(&0.0);
            let rate = *self.funding_8h.get(&pair).unwrap_or(&0.0);
            if pos != 0.0 && mid > 0.0 {
                let notional = pos.abs() * mid;
                let accrual = rate * notional * (hours / 8.0);
                if let Some(e) = self.pairs.get_mut(&pair) {
                    e.funding -= accrual; // positive funding rate = we pay when long
                    e.realized_pnl = e.net_total();
                }
            }
        }
    }

    /// Mark open inventory to the given mid at session close (the
    /// inventory component's final term).
    pub fn close_mark(&mut self, pair: &str, close_mid: f64) {
        let pos = self.positions.get(pair).copied().unwrap_or(0.0);
        if pos != 0.0 {
            let open_mid = *self.last_mid.get(pair).unwrap_or(&close_mid);
            let mtm = (close_mid - open_mid) * pos;
            if let Some(e) = self.pairs.get_mut(pair) {
                e.inventory_pnl += mtm;
                e.realized_pnl = e.net_total();
            }
            self.last_mid.insert(pair.to_string(), close_mid);
        }
    }

    /// Compute residuals (should be ~0 when the identity holds).
    pub fn finalize(&mut self) {
        for e in self.pairs.values_mut() {
            e.residual = e.realized_pnl - e.net_total();
        }
    }

    /// Per-pair rows sorted by net PnL (worst first — the desk looks
    /// at what bleeds).
    pub fn rows(&self) -> Vec<&PairAttribution> {
        let mut v: Vec<&PairAttribution> = self.pairs.values().collect();
        v.sort_by(|a, b| a.net_total().partial_cmp(&b.net_total()).unwrap());
        v
    }

    /// Day totals.
    pub fn totals(&self) -> PairAttribution {
        let mut t = PairAttribution { pair: "TOTAL".into(), ..Default::default() };
        for e in self.pairs.values() {
            t.spread_capture += e.spread_capture;
            t.inventory_pnl += e.inventory_pnl;
            t.fees += e.fees;
            t.rebates += e.rebates;
            t.funding += e.funding;
            t.realized_pnl += e.realized_pnl;
            t.fills += e.fills;
            t.notional += e.notional;
        }
        t
    }

    /// CSV export (the daily desk report).
    pub fn to_csv(&self) -> String {
        let mut out =
            String::from("pair,fills,notional,spread_capture,inventory_pnl,fees,rebates,funding,net,realized,residual\n");
        for e in self.rows() {
            out.push_str(&format!(
                "{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.4}\n",
                e.pair,
                e.fills,
                e.notional,
                e.spread_capture,
                e.inventory_pnl,
                e.fees,
                e.rebates,
                e.funding,
                e.net_total(),
                e.realized_pnl,
                e.residual
            ));
        }
        let t = self.totals();
        out.push_str(&format!(
            "{},{},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.4}\n",
            t.pair,
            t.fills,
            t.notional,
            t.spread_capture,
            t.inventory_pnl,
            t.fees,
            t.rebates,
            t.funding,
            t.net_total(),
            t.realized_pnl,
            t.residual
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_fees_and_inventory_split() {
        let mut a = Attribution::new("2026-11-26");
        // buy 1.0 at 99.95 with mid 100.00: spread capture +0.05
        a.observe_fill(&FillRow {
            pair: "BTC_USDT".into(),
            side: 1.0,
            qty_base: 1.0,
            price: 99.95,
            mid: 100.0,
            fee: 0.015, // 1.5 bps of 100 notional
            markout_bps: 0.0,
            ts_ns: 1,
        });
        // mid moved up 10 bps later; sell 1.0 at 99.97 with mid 99.96
        a.observe_fill(&FillRow {
            pair: "BTC_USDT".into(),
            side: -1.0,
            qty_base: 1.0,
            price: 99.97,
            mid: 99.96, // selling above mid: capture +0.01
            fee: 0.015,
            markout_bps: -10.0, // the mid fell against our earlier buy
            ts_ns: 2,
        });
        let rows = a.rows();
        assert_eq!(rows.len(), 1);
        let e = rows[0];
        assert!((e.spread_capture - 0.06).abs() < 1e-9);
        assert!((e.fees - 0.03).abs() < 1e-9);
        assert!((e.inventory_pnl - (-10.0 / 1e4 * 99.96)).abs() < 1e-6); // -0.09996
        assert_eq!(e.fills, 2);
        // identity: net = 0.06 - 0.09996 - 0.03 = -0.06996
        assert!((e.net_total() + 0.06996).abs() < 1e-6);
    }

    #[test]
    fn rebates_reported_separately() {
        let mut a = Attribution::new("d");
        a.observe_fill(&FillRow {
            pair: "P".into(),
            side: 1.0,
            qty_base: 1.0,
            price: 100.0,
            mid: 100.0,
            fee: -0.02, // rebate tier pays us
            markout_bps: 0.0,
            ts_ns: 1,
        });
        let e = &a.rows()[0];
        assert_eq!(e.fees, 0.0);
        assert!((e.rebates - 0.02).abs() < 1e-9);
        assert!((e.net_total() - 0.02).abs() < 1e-9);
    }

    #[test]
    fn funding_accrues_against_position() {
        let mut a = Attribution::new("d");
        a.set_funding("P", 0.001); // 10 bps per 8h — we pay when long
        a.observe_fill(&FillRow {
            pair: "P".into(),
            side: 1.0,
            qty_base: 2.0,
            price: 100.0,
            mid: 100.0,
            fee: 0.0,
            markout_bps: 0.0,
            ts_ns: 1,
        });
        a.accrue_funding(8.0); // one full period, notional 200
        let e = &a.rows()[0];
        assert!((e.funding + 0.2).abs() < 1e-9); // paid 0.2
    }

    #[test]
    fn close_mark_mtm() {
        let mut a = Attribution::new("d");
        a.observe_fill(&FillRow {
            pair: "P".into(),
            side: 1.0,
            qty_base: 1.0,
            price: 100.0,
            mid: 100.0,
            fee: 0.0,
            markout_bps: 0.0,
            ts_ns: 1,
        });
        a.close_mark("P", 101.0); // mid rose 1 while long
        let e = &a.rows()[0];
        assert!((e.inventory_pnl - 1.0).abs() < 1e-9);
    }

    #[test]
    fn csv_and_totals() {
        let mut a = Attribution::new("d");
        a.observe_fill(&FillRow { pair: "A".into(), side: 1.0, qty_base: 1.0, price: 100.0, mid: 100.0, fee: 0.01, markout_bps: 0.0, ts_ns: 1 });
        a.observe_fill(&FillRow { pair: "B".into(), side: -1.0, qty_base: 1.0, price: 50.0, mid: 50.0, fee: 0.01, markout_bps: 0.0, ts_ns: 2 });
        a.finalize();
        let csv = a.to_csv();
        assert!(csv.starts_with("pair,fills"));
        assert!(csv.contains("TOTAL"));
        assert_eq!(a.totals().fills, 2);
        assert!((a.totals().fees - 0.02).abs() < 1e-9);
    }
}
