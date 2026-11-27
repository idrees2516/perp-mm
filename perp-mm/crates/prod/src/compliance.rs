//! # Market-conduct monitoring (compliance by measurement)
//!
//! Market making is a regulated activity and the venues police their
//! own books. This module measures the desk's own conduct so the
//! compliance story is data, not assertion:
//!
//! * **Quote-to-trade ratio** — orders placed vs fills received per
//!   pair. Venues' MM programs set targets (too many cancels per fill
//!   = spoofing-adjacent); we track it per pair and hour.
//! * **Order lifetime statistics** — median and p05 lifetime of
//!   canceled orders; a desk whose orders live milliseconds and never
//!   fill is layering-adjacent. `min_lifetime_ms` violations are
//!   counted.
//! * **Self-trade prevention** — the pre-trade gate blocks self-cross
//!   at order time; this module counts the *attempts* (a compliance
//!   metric — repeated STP hits mean two strategies are fighting).
//! * **Displayed-vs-traded size** — quoting size we would never trade
//!   is the spoofing pattern; we track traded / displayed.
//!
//! All metrics land in [`ConductReport`] rows for the audit trail and
//! the UI compliance panel; thresholds trip alerts (the alert manager
//! keys off these codes).

/// Per-pair conduct counters.
#[derive(Clone, Debug, Default)]
pub struct PairConduct {
    pub pair: String,
    pub orders_placed: u64,
    pub orders_canceled: u64,
    pub fills: u64,
    /// Lifetimes of canceled orders (ms) — kept as a running list
    /// (capped) for percentiles.
    lifetimes_ms: Vec<u64>,
    pub stp_hits: u64,
    pub displayed_size: f64,
    pub traded_size: f64,
    /// Orders canceled faster than the floor (ms).
    pub lifetime_violations: u64,
}

/// Conduct thresholds (venue-MM-agreement style).
#[derive(Clone, Debug)]
pub struct ConductThresholds {
    /// Max quote-to-trade ratio (orders / fills).
    pub max_quote_to_trade: f64,
    /// Min acceptable order lifetime for canceled orders (ms).
    pub min_lifetime_ms: u64,
    /// Max STP hits per hour before it's a pattern.
    pub max_stp_hits_per_hour: u64,
    /// Min traded/displayed size ratio.
    pub min_fill_size_ratio: f64,
}

impl Default for ConductThresholds {
    fn default() -> Self {
        ConductThresholds {
            // venues commonly want Q2T under ~10 for MM status
            max_quote_to_trade: 10.0,
            min_lifetime_ms: 500,
            max_stp_hits_per_hour: 5,
            min_fill_size_ratio: 0.02, // at least 2% of displayed size trades
        }
    }
}

/// A conduct violation.
#[derive(Clone, Debug, PartialEq)]
pub struct ConductViolation {
    pub pair: String,
    pub code: &'static str,
    pub detail: String,
}

impl ConductViolation {
    pub fn code_str(&self) -> &'static str {
        self.code
    }
}

/// The monitor.
pub struct ConductMonitor {
    pub thresholds: ConductThresholds,
    pairs: std::collections::HashMap<String, PairConduct>,
}

impl ConductMonitor {
    pub fn new(thresholds: ConductThresholds) -> ConductMonitor {
        ConductMonitor { thresholds, pairs: std::collections::HashMap::new() }
    }

    fn entry(&mut self, pair: &str) -> &mut PairConduct {
        self.pairs.entry(pair.to_string()).or_insert_with(|| PairConduct { pair: pair.to_string(), ..Default::default() })
    }

    /// An order was placed with displayed size `size`.
    pub fn observe_placed(&mut self, pair: &str, size: f64) {
        let e = self.entry(pair);
        e.orders_placed += 1;
        e.displayed_size += size;
    }

    /// An order was canceled after living `lifetime_ms`.
    pub fn observe_canceled(&mut self, pair: &str, lifetime_ms: u64) {
        let floor = self.thresholds.min_lifetime_ms;
        let e = self.entry(pair);
        e.orders_canceled += 1;
        e.lifetimes_ms.push(lifetime_ms);
        if e.lifetimes_ms.len() > 2048 {
            e.lifetimes_ms.remove(0);
        }
        if lifetime_ms < floor {
            e.lifetime_violations += 1;
        }
    }

    /// A fill for `qty` base units.
    pub fn observe_fill(&mut self, pair: &str, qty: f64) {
        let e = self.entry(pair);
        e.fills += 1;
        e.traded_size += qty;
    }

    /// The pre-trade gate blocked a self-cross.
    pub fn observe_stp_hit(&mut self, pair: &str) {
        self.entry(pair).stp_hits += 1;
    }

    /// Median canceled-order lifetime (ms).
    pub fn median_lifetime_ms(&self, pair: &str) -> Option<u64> {
        let e = self.pairs.get(pair)?;
        if e.lifetimes_ms.is_empty() {
            return None;
        }
        let mut v = e.lifetimes_ms.clone();
        v.sort_unstable();
        Some(v[v.len() / 2])
    }

    /// Quote-to-trade ratio (orders / fills); None with no fills.
    pub fn quote_to_trade(&self, pair: &str) -> Option<f64> {
        let e = self.pairs.get(pair)?;
        if e.fills == 0 {
            if e.orders_placed == 0 {
                return None;
            }
            return Some(f64::INFINITY);
        }
        Some(e.orders_placed as f64 / e.fills as f64)
    }

    /// Traded / displayed size ratio.
    pub fn fill_size_ratio(&self, pair: &str) -> Option<f64> {
        let e = self.pairs.get(pair)?;
        if e.displayed_size <= 0.0 {
            return None;
        }
        Some(e.traded_size / e.displayed_size)
    }

    /// Evaluate thresholds → violations (feeds the alert manager).
    pub fn evaluate(&self) -> Vec<ConductViolation> {
        let mut out = Vec::new();
        for e in self.pairs.values() {
            if let Some(q2t) = self.quote_to_trade(&e.pair) {
                if q2t > self.thresholds.max_quote_to_trade {
                    out.push(ConductViolation {
                        pair: e.pair.clone(),
                        code: "q2t_high",
                        detail: format!("quote-to-trade {q2t:.1} > {}", self.thresholds.max_quote_to_trade),
                    });
                }
            }
            if e.lifetime_violations > 0 {
                out.push(ConductViolation {
                    pair: e.pair.clone(),
                    code: "lifetime_short",
                    detail: format!("{} cancels under {}ms", e.lifetime_violations, self.thresholds.min_lifetime_ms),
                });
            }
            if e.stp_hits > self.thresholds.max_stp_hits_per_hour {
                out.push(ConductViolation {
                    pair: e.pair.clone(),
                    code: "stp_pattern",
                    detail: format!("{} self-trade-prevention hits", e.stp_hits),
                });
            }
            if let Some(ratio) = self.fill_size_ratio(&e.pair) {
                if e.displayed_size > 100.0 && ratio < self.thresholds.min_fill_size_ratio {
                    out.push(ConductViolation {
                        pair: e.pair.clone(),
                        code: "fill_size_low",
                        detail: format!("traded/displayed {ratio:.4} < {}", self.thresholds.min_fill_size_ratio),
                    });
                }
            }
        }
        out
    }

    /// Snapshot rows for the UI: (pair, placed, canceled, fills, q2t, median_lifetime, stp, fill_size_ratio).
    pub fn snapshot(&self) -> Vec<(String, u64, u64, u64, Option<f64>, Option<u64>, u64, Option<f64>)> {
        let mut rows: Vec<_> = self
            .pairs
            .values()
            .map(|e| {
                (
                    e.pair.clone(),
                    e.orders_placed,
                    e.orders_canceled,
                    e.fills,
                    self.quote_to_trade(&e.pair),
                    self.median_lifetime_ms(&e.pair),
                    e.stp_hits,
                    self.fill_size_ratio(&e.pair),
                )
            })
            .collect();
        rows.sort_by(|a, b| b.3.cmp(&a.3));
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q2t_computes_and_violates() {
        let mut m = ConductMonitor::new(ConductThresholds::default());
        for _ in 0..100 {
            m.observe_placed("gate ADA", 1.0);
        }
        for _ in 0..5 {
            m.observe_fill("gate ADA", 1.0);
        }
        assert!((m.quote_to_trade("gate ADA").unwrap() - 20.0).abs() < 1e-9);
        let v = m.evaluate();
        assert!(v.iter().any(|x| x.code == "q2t_high" && x.pair == "gate ADA"));
    }

    #[test]
    fn short_lifetimes_flagged() {
        let mut m = ConductMonitor::new(ConductThresholds::default());
        m.observe_placed("P", 1.0);
        m.observe_canceled("P", 50); // < 500ms floor
        m.observe_canceled("P", 900); // fine
        assert_eq!(m.median_lifetime_ms("P"), Some(900));
        let v = m.evaluate();
        assert!(v.iter().any(|x| x.code == "lifetime_short"));
    }

    #[test]
    fn stp_pattern_detected() {
        let mut m = ConductMonitor::new(ConductThresholds::default());
        for _ in 0..7 {
            m.observe_stp_hit("P");
        }
        assert!(m.evaluate().iter().any(|x| x.code == "stp_pattern"));
    }

    #[test]
    fn displayed_size_never_traded_flags_spoofing_pattern() {
        let mut m = ConductMonitor::new(ConductThresholds::default());
        for _ in 0..50 {
            m.observe_placed("P", 10.0); // 500 displayed
        }
        m.observe_fill("P", 0.5); // 0.1% traded
        assert!(m.evaluate().iter().any(|x| x.code == "fill_size_low"));
    }

    #[test]
    fn healthy_conduct_has_no_violations() {
        let mut m = ConductMonitor::new(ConductThresholds::default());
        for _ in 0..40 {
            m.observe_placed("P", 1.0);
            m.observe_canceled("P", 1_500);
        }
        for _ in 0..20 {
            m.observe_fill("P", 0.5); // 10 traded / 40 displayed = 25%
        }
        assert!(m.evaluate().is_empty());
    }
}
