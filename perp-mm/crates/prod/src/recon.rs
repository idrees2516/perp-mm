//! # Reconciliation — local journal vs exchange truth
//!
//! The classic silent killer is drift: the desk thinks an order is
//! resting while the venue canceled it (phantom), or the venue holds
//! an order the desk forgot (orphan), or the position disagrees with
//! the sum of fills. This module makes drift **loud**: every
//! reconciliation pass classifies the differences and proposes the
//! safe resolution.
//!
//! * **Phantom orders** — in our journal, not on the venue. Resolution:
//!   mark canceled locally (the venue already killed it; our state was
//!   wrong). Dangerous if quoted against, so they also feed the kill
//!   switch via [`crate::kill::KillTrigger::ReconDrift`].
//! * **Orphan orders** — on the venue, not in our journal. These are
//!   UNKNOWN RISK: resolution is cancel-on-sight (never adopt an order
//!   we cannot attribute — it may be another desk's key).
//! * **Position drift** — venue position vs journal-derived position.
//!   Beyond tolerance, halt and investigate (missing fills = the
//!   journal is incomplete = every downstream number is suspect).
//! * **Balance drift** — venue balance vs expected (PnL + fees +
//!   transfers). Beyond tolerance, alert the accounting path.
//!
//! The reconciler runs **continuously** (every N seconds) and at
//! startup — [`Reconciler::reconcile`] is pure given the two views,
//! so it is trivially testable and journaled.

use crate::orders::{Order, OrderManager, OrderState};

/// What the exchange says (from authenticated account reads).
#[derive(Clone, Debug, Default)]
pub struct ExchangeView {
    /// Open orders as the venue reports them.
    pub open_orders: Vec<ExchangeOrder>,
    /// Position per instrument (base units, signed).
    pub positions: std::collections::HashMap<String, f64>,
    /// Balance per asset (quote units).
    pub balances: std::collections::HashMap<String, f64>,
}

/// One venue-reported open order.
#[derive(Clone, Debug)]
pub struct ExchangeOrder {
    pub venue_order_id: String,
    /// Client order ID if the venue echoes it ("" when not).
    pub coid: String,
    pub instrument: String,
    pub side: crate::orders::Side,
    pub price: f64,
    pub remaining: f64,
}

/// Drift classification.
#[derive(Clone, Debug, PartialEq)]
pub enum Drift {
    /// In our journal, not on the venue (venue already canceled it).
    PhantomOrder { coid: String, venue_order_id: String },
    /// On the venue, not in our journal (unknown risk — cancel it).
    OrphanOrder { venue_order_id: String, coid: String, instrument: String },
    /// Venue order ID differs from our journal (amend raced us).
    OrderIdMismatch { coid: String, ours: String, theirs: String },
    /// Remaining size differs beyond tolerance.
    SizeMismatch { coid: String, ours: f64, theirs: f64 },
    /// Position disagrees beyond tolerance (base units).
    PositionDrift { instrument: String, ours: f64, theirs: f64 },
    /// Balance disagrees beyond tolerance (quote units).
    BalanceDrift { asset: String, ours: f64, theirs: f64 },
}

impl Drift {
    pub fn code(&self) -> &'static str {
        match self {
            Drift::PhantomOrder { .. } => "phantom",
            Drift::OrphanOrder { .. } => "orphan",
            Drift::OrderIdMismatch { .. } => "id_mismatch",
            Drift::SizeMismatch { .. } => "size_mismatch",
            Drift::PositionDrift { .. } => "position_drift",
            Drift::BalanceDrift { .. } => "balance_drift",
        }
    }
    pub fn severity(&self) -> Severity {
        match self {
            Drift::OrphanOrder { .. } | Drift::PositionDrift { .. } => Severity::Critical,
            Drift::PhantomOrder { .. } | Drift::BalanceDrift { .. } | Drift::SizeMismatch { .. }
            | Drift::OrderIdMismatch { .. } => Severity::High,
        }
    }
}

/// Alert severity for drift (feeds the alert manager).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    High,
    Critical,
}

/// The safe resolution the executor should apply.
#[derive(Clone, Debug, PartialEq)]
pub enum Resolution {
    /// Mark the local order canceled (venue truth wins).
    MarkCanceled { coid: String },
    /// Cancel the venue order immediately (unknown risk).
    CancelOnVenue { venue_order_id: String },
    /// Halt quoting on the instrument and investigate.
    HaltInstrument { instrument: String },
    /// Alert accounting; no automatic action.
    AlertAccounting { asset: String },
    /// No action — within tolerance.
    None,
}

/// Reconciliation report.
#[derive(Clone, Debug, Default)]
pub struct ReconReport {
    pub drifts: Vec<Drift>,
    pub resolutions: Vec<Resolution>,
    /// Counts for the kill-switch trigger.
    pub phantoms: usize,
    pub orphans: usize,
    /// True when everything matched.
    pub clean: bool,
}

/// Tolerances.
#[derive(Clone, Debug)]
pub struct ReconTolerances {
    /// Max remaining-size disagreement (base units).
    pub size_tol: f64,
    /// Max position disagreement (base units).
    pub position_tol: f64,
    /// Max balance disagreement (quote units).
    pub balance_tol: f64,
}

impl Default for ReconTolerances {
    fn default() -> Self {
        ReconTolerances { size_tol: 1e-6, position_tol: 1e-6, balance_tol: 0.01 }
    }
}

/// Expected balances input (what our books say we should hold).
pub struct ExpectedBalances(pub std::collections::HashMap<String, f64>);

/// The reconciler.
pub struct Reconciler {
    pub tolerances: ReconTolerances,
    /// Passes run, drifts found (for the UI).
    pub passes: u64,
    pub drift_total: u64,
}

impl Reconciler {
    pub fn new(tolerances: ReconTolerances) -> Reconciler {
        Reconciler { tolerances, passes: 0, drift_total: 0 }
    }

    /// Compare the local journal against the venue view. Pure — the
    /// caller applies the resolutions (which mutate the order manager
    /// and drive venue cancels) and journals both the report and the
    /// applied resolutions.
    pub fn reconcile(
        &mut self,
        local: &OrderManager,
        venue: &str,
        exchange: &ExchangeView,
        expected_balances: &ExpectedBalances,
    ) -> ReconReport {
        self.passes += 1;
        let mut report = ReconReport::default();
        let ours: Vec<&Order> = local.open_orders_for(venue);

        // index venue orders by coid when echoed, else by venue order id
        let mut theirs_by_coid: std::collections::HashMap<&str, &ExchangeOrder> =
            std::collections::HashMap::new();
        let mut theirs_by_vid: std::collections::HashMap<&str, &ExchangeOrder> =
            std::collections::HashMap::new();
        for o in &exchange.open_orders {
            if !o.coid.is_empty() {
                theirs_by_coid.insert(o.coid.as_str(), o);
            }
            theirs_by_vid.insert(o.venue_order_id.as_str(), o);
        }

        // 1. phantom check: every local open order must exist on venue
        for o in &ours {
            let theirs = theirs_by_coid.get(o.coid.as_str()).or_else(|| {
                if o.venue_order_id.is_empty() {
                    None
                } else {
                    theirs_by_vid.get(o.venue_order_id.as_str())
                }
            });
            match theirs {
                None => {
                    // a PendingNew order may legitimately not be on the
                    // venue yet (submit in flight) — only acked orders count
                    if o.state != OrderState::PendingNew {
                        report.drifts.push(Drift::PhantomOrder {
                            coid: o.coid.clone(),
                            venue_order_id: o.venue_order_id.clone(),
                        });
                        report.resolutions.push(Resolution::MarkCanceled { coid: o.coid.clone() });
                        report.phantoms += 1;
                    }
                }
                Some(t) => {
                    if !o.venue_order_id.is_empty()
                        && !t.venue_order_id.is_empty()
                        && o.venue_order_id != t.venue_order_id
                    {
                        report.drifts.push(Drift::OrderIdMismatch {
                            coid: o.coid.clone(),
                            ours: o.venue_order_id.clone(),
                            theirs: t.venue_order_id.clone(),
                        });
                        report.resolutions.push(Resolution::None);
                    }
                    if (o.remaining() - t.remaining).abs() > self.tolerances.size_tol {
                        report.drifts.push(Drift::SizeMismatch {
                            coid: o.coid.clone(),
                            ours: o.remaining(),
                            theirs: t.remaining,
                        });
                        report.resolutions.push(Resolution::HaltInstrument { instrument: o.instrument.clone() });
                    }
                }
            }
        }

        // 2. orphan check: every venue order must be in our journal
        let ours_coids: std::collections::HashSet<&str> =
            ours.iter().map(|o| o.coid.as_str()).collect();
        for t in &exchange.open_orders {
            let known = (!t.coid.is_empty() && ours_coids.contains(t.coid.as_str()))
                || (!t.venue_order_id.is_empty()
                    && ours
                        .iter()
                        .any(|o| o.venue_order_id == t.venue_order_id));
            if !known {
                report.drifts.push(Drift::OrphanOrder {
                    venue_order_id: t.venue_order_id.clone(),
                    coid: t.coid.clone(),
                    instrument: t.instrument.clone(),
                });
                report.resolutions.push(Resolution::CancelOnVenue { venue_order_id: t.venue_order_id.clone() });
                report.orphans += 1;
            }
        }

        // 3. position check (venue per-instrument vs journal fills)
        let local_pos = local.positions();
        let instruments: std::collections::BTreeSet<String> = local_pos
            .keys()
            .chain(exchange.positions.keys())
            .cloned()
            .collect();
        for inst in instruments {
            let a = local_pos.get(&inst).copied().unwrap_or(0.0);
            let b = exchange.positions.get(&inst).copied().unwrap_or(0.0);
            if (a - b).abs() > self.tolerances.position_tol {
                report.drifts.push(Drift::PositionDrift { instrument: inst.clone(), ours: a, theirs: b });
                report.resolutions.push(Resolution::HaltInstrument { instrument: inst });
            }
        }

        // 4. balance check
        for (asset, expected) in &expected_balances.0 {
            let actual = exchange.balances.get(asset).copied().unwrap_or(0.0);
            if (expected - actual).abs() > self.tolerances.balance_tol {
                report.drifts.push(Drift::BalanceDrift {
                    asset: asset.clone(),
                    ours: *expected,
                    theirs: actual,
                });
                report.resolutions.push(Resolution::AlertAccounting { asset: asset.clone() });
            }
        }

        report.clean = report.drifts.is_empty();
        self.drift_total += report.drifts.len() as u64;
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orders::{MemSink, Side};

    fn local_with_open(venue: &str, coid: &str, vid: &str, instrument: &str) -> OrderManager {
        let mut m = OrderManager::new(Box::new(MemSink::default()));
        m.submit(coid, venue, instrument, Side::Buy, 60000.0, 2.0, true, 1).unwrap();
        m.ack(coid, vid, 2).unwrap();
        m.fill(coid, "f1", 1.0, 60000.0, 0.0, 3).unwrap(); // 1 remaining
        m
    }

    fn exch_order(vid: &str, coid: &str, instrument: &str, remaining: f64) -> ExchangeOrder {
        ExchangeOrder {
            venue_order_id: vid.to_string(),
            coid: coid.to_string(),
            instrument: instrument.to_string(),
            side: Side::Buy,
            price: 60000.0,
            remaining,
        }
    }

    #[test]
    fn clean_pass_when_views_agree() {
        let local = local_with_open("gate", "c-1", "v-1", "BTC_USDT");
        let mut positions = std::collections::HashMap::new();
        positions.insert("BTC_USDT".to_string(), 1.0);
        let exchange = ExchangeView {
            open_orders: vec![exch_order("v-1", "c-1", "BTC_USDT", 1.0)],
            positions,
            balances: std::collections::HashMap::new(),
        };
        let mut r = Reconciler::new(ReconTolerances::default());
        let report = r.reconcile(&local, "gate", &exchange, &ExpectedBalances(Default::default()));
        assert!(report.clean);
        assert_eq!(report.drifts.len(), 0);
        assert_eq!(r.passes, 1);
    }

    #[test]
    fn phantom_detected_and_marked_canceled() {
        // local has an order the venue no longer shows
        let local = local_with_open("gate", "c-1", "v-1", "BTC_USDT");
        let exchange = ExchangeView::default(); // venue: nothing open
        let mut r = Reconciler::new(ReconTolerances::default());
        let report = r.reconcile(&local, "gate", &exchange, &ExpectedBalances(Default::default()));
        assert_eq!(report.phantoms, 1);
        assert!(matches!(report.drifts[0], Drift::PhantomOrder { .. }));
        assert!(matches!(&report.resolutions[0], Resolution::MarkCanceled { coid } if coid == "c-1"));
    }

    #[test]
    fn pendingnew_orders_are_not_phantoms() {
        // a submit still in flight (no ack) must not be flagged
        let mut local = OrderManager::new(Box::new(MemSink::default()));
        local.submit("c-inflight", "gate", "BTC_USDT", Side::Buy, 60000.0, 1.0, true, 1).unwrap();
        let exchange = ExchangeView::default();
        let mut r = Reconciler::new(ReconTolerances::default());
        let report = r.reconcile(&local, "gate", &exchange, &ExpectedBalances(Default::default()));
        assert!(report.clean);
    }

    #[test]
    fn orphan_detected_and_cancelled_on_venue() {
        let local = local_with_open("gate", "c-1", "v-1", "BTC_USDT");
        let exchange = ExchangeView {
            open_orders: vec![
                exch_order("v-1", "c-1", "BTC_USDT", 1.0),
                exch_order("v-unknown", "", "ETH_USDT", 5.0), // not ours!
            ],
            ..Default::default()
        };
        let mut r = Reconciler::new(ReconTolerances::default());
        let report = r.reconcile(&local, "gate", &exchange, &ExpectedBalances(Default::default()));
        assert_eq!(report.orphans, 1);
        assert!(report
            .resolutions
            .iter()
            .any(|r| matches!(r, Resolution::CancelOnVenue { venue_order_id } if venue_order_id == "v-unknown")));
        assert!(report.drifts.iter().any(|d| d.code() == "orphan" && d.severity() == Severity::Critical));
    }

    #[test]
    fn size_mismatch_halts_instrument() {
        let local = local_with_open("okx", "c-1", "v-1", "BTC-USDT-SWAP"); // remaining 1
        let exchange = ExchangeView {
            open_orders: vec![exch_order("v-1", "c-1", "BTC-USDT-SWAP", 0.4)],
            ..Default::default()
        };
        let mut r = Reconciler::new(ReconTolerances::default());
        let report = r.reconcile(&local, "okx", &exchange, &ExpectedBalances(Default::default()));
        assert!(report.drifts.iter().any(|d| matches!(d, Drift::SizeMismatch { ours, theirs, .. } if (*ours - 1.0).abs() < 1e-9 && (*theirs - 0.4).abs() < 1e-9)));
        assert!(report.resolutions.iter().any(|r| matches!(r, Resolution::HaltInstrument { .. })));
    }

    #[test]
    fn position_drift_is_critical() {
        let local = local_with_open("gate", "c-1", "v-1", "BTC_USDT"); // journal: +1
        let mut positions = std::collections::HashMap::new();
        positions.insert("BTC_USDT".to_string(), 3.0); // venue: +3 ?!
        let exchange = ExchangeView { positions, ..Default::default() };
        let mut r = Reconciler::new(ReconTolerances::default());
        let report = r.reconcile(&local, "gate", &exchange, &ExpectedBalances(Default::default()));
        let drift = report.drifts.iter().find(|d| matches!(d, Drift::PositionDrift { .. }));
        assert!(drift.is_some());
        assert_eq!(drift.unwrap().severity(), Severity::Critical);
    }

    #[test]
    fn balance_drift_alerts_accounting() {
        let local = OrderManager::new(Box::new(MemSink::default()));
        let exchange = ExchangeView::default(); // balances empty => 0 USDT
        let mut expected = std::collections::HashMap::new();
        expected.insert("USDT".to_string(), 100_000.0);
        let mut r = Reconciler::new(ReconTolerances::default());
        let report = r.reconcile(&local, "gate", &exchange, &ExpectedBalances(expected));
        assert!(report.drifts.iter().any(|d| matches!(d, Drift::BalanceDrift { asset, .. } if asset == "USDT")));
        assert!(report.resolutions.iter().any(|r| matches!(r, Resolution::AlertAccounting { .. })));
    }
}
