//! # Global kill switch
//!
//! The single most important production control: **one latch that
//! stops everything**. When the switch is tripped, every layer above
//! it sees [`KillState::Tripped`] and stands down in this order:
//!
//! 1. **Stop quoting** — no new/amended orders leave the desk (the
//!    order manager is gated, the pre-trade gate is gated).
//! 2. **Cancel all open orders** — the escalation this module
//!    computes; the caller drives the venue cancels through the
//!    rate-limit governor with cancel priority.
//! 3. **(Optional, config-flagged) unwind** — trade out of inventory
//!    via the unwind ladder instead of freezing with exposure. The
//!    report's guidance: the desk trades out, it does not halt with
//!    risk on.
//!
//! ## Trigger sources
//!
//! * **Manual** — the operator key (`arm`). Always allowed, always
//!   journaled, latches until a human clears it.
//! * **Automatic** — drawdown, volatility spike, feed staleness,
//!   markout deterioration (rolling), order-reject spike,
//!   reconciliation drift. Automatic trips latch with the trigger
//!   recorded and **require explicit human re-arm** (`clear`) — the
//!   system never re-enables itself after an automatic halt. That is
//!   the correct asymmetry: re-enabling risk is a human decision.
//!
//! ## Drills
//!
//! A kill switch that was never drilled does not work. [`KillSwitch::
//! begin_drill`] starts a timed drill; the caller executes the
//! pull/cancel path and calls [`KillSwitch::end_drill`]; the recorded
//! duration is graded against the target (5 seconds from trigger to
//! flat quotes, per the phase-1 exit criteria).

/// Why the switch tripped.
#[derive(Clone, Debug, PartialEq)]
pub enum KillTrigger {
    Manual { operator: String },
    DrawdownLimit { pnl: f64, limit: f64 },
    VolSpike { sigma: f64, baseline: f64, mult: f64 },
    FeedStaleness { feed: String, age_ms: u64, max_ms: u64 },
    MarkoutDeterioration { window_bps: f64, threshold_bps: f64 },
    RejectSpike { rejected: u64, accepted: u64, window: u64 },
    ReconDrift { phantoms: usize, orphans: usize },
    CircuitBreaker { venue: String },
}

impl KillTrigger {
    pub fn code(&self) -> &'static str {
        match self {
            KillTrigger::Manual { .. } => "manual",
            KillTrigger::DrawdownLimit { .. } => "drawdown",
            KillTrigger::VolSpike { .. } => "vol_spike",
            KillTrigger::FeedStaleness { .. } => "staleness",
            KillTrigger::MarkoutDeterioration { .. } => "markout",
            KillTrigger::RejectSpike { .. } => "reject_spike",
            KillTrigger::ReconDrift { .. } => "recon_drift",
            KillTrigger::CircuitBreaker { .. } => "circuit_breaker",
        }
    }

    pub fn describe(&self) -> String {
        match self {
            KillTrigger::Manual { operator } => format!("manual kill by {operator}"),
            KillTrigger::DrawdownLimit { pnl, limit } => {
                format!("drawdown {pnl:.0} beyond limit {limit:.0}")
            }
            KillTrigger::VolSpike { sigma, baseline, mult } => {
                format!("vol spike: sigma {sigma:.5} = {mult:.1}x baseline {baseline:.5}")
            }
            KillTrigger::FeedStaleness { feed, age_ms, max_ms } => {
                format!("feed {feed} stale {age_ms}ms > {max_ms}ms")
            }
            KillTrigger::MarkoutDeterioration { window_bps, threshold_bps } => {
                format!("rolling markout {window_bps:.1} bps worse than {threshold_bps:.1} bps")
            }
            KillTrigger::RejectSpike { rejected, accepted, window } => {
                format!("{rejected} rejects vs {accepted} accepts in {window}s")
            }
            KillTrigger::ReconDrift { phantoms, orphans } => {
                format!("reconciliation drift: {phantoms} phantom / {orphans} orphan orders")
            }
            KillTrigger::CircuitBreaker { venue } => format!("circuit breaker open: {venue}"),
        }
    }
}

/// Switch state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KillState {
    /// Armed and healthy — quoting allowed.
    Armed,
    /// Tripped — quoting disabled, cancels demanded.
    Tripped,
}

/// One trip / clear event in the history.
#[derive(Clone, Debug)]
pub struct KillEvent {
    pub ts_ns: u64,
    /// true = tripped, false = cleared.
    pub tripped: bool,
    pub trigger: Option<KillTrigger>,
    pub note: String,
}

/// Automatic-trigger thresholds.
#[derive(Clone, Debug)]
pub struct KillThresholds {
    /// Session PnL below this trips (quote units).
    pub drawdown_limit: f64,
    /// sigma_fast above mult × baseline trips.
    pub vol_spike_mult: f64,
    /// Feed age beyond this trips (ms).
    pub max_feed_age_ms: u64,
    /// Rolling realized markout worse than this trips (bps, negative = adverse).
    pub markout_floor_bps: f64,
    /// Rejects in the window beyond this ratio trips (0..1).
    pub reject_ratio: f64,
    /// Reject-ratio window (s).
    pub reject_window_s: u64,
    /// Recon drift beyond these counts trips.
    pub max_phantom_orders: usize,
    pub max_orphan_orders: usize,
}

impl Default for KillThresholds {
    fn default() -> Self {
        KillThresholds {
            drawdown_limit: -25_000.0,
            vol_spike_mult: 8.0,
            max_feed_age_ms: 5_000,
            markout_floor_bps: -25.0,
            reject_ratio: 0.5,
            reject_window_s: 60,
            max_phantom_orders: 0,
            max_orphan_orders: 0,
        }
    }
}

/// A drill record.
#[derive(Clone, Debug)]
pub struct DrillRecord {
    pub started_ns: u64,
    pub ended_ns: Option<u64>,
    /// trigger-to-flat duration (ms) once ended.
    pub duration_ms: Option<u64>,
    pub passed: Option<bool>,
}

/// The kill switch.
pub struct KillSwitch {
    pub thresholds: KillThresholds,
    state: KillState,
    trigger: Option<KillTrigger>,
    history: Vec<KillEvent>,
    /// Rolling realized markout (bps) — caller pushes each fill's markout.
    markout_window: std::collections::VecDeque<f64>,
    markout_window_len: usize,
    /// Reject/accept counters for the spike detector.
    recent_rejects: std::collections::VecDeque<(u64, bool)>, // (ts_ns, is_reject)
    /// Unwind mode: trip also demands inventory unwind (not just flat quotes).
    pub unwind_on_trip: bool,
    last_drill: Option<DrillRecord>,
    drills_passed: u32,
    drills_total: u32,
}

impl KillSwitch {
    pub fn new(thresholds: KillThresholds) -> KillSwitch {
        KillSwitch {
            thresholds,
            state: KillState::Armed,
            trigger: None,
            history: Vec::new(),
            markout_window: std::collections::VecDeque::new(),
            markout_window_len: 100,
            recent_rejects: std::collections::VecDeque::new(),
            unwind_on_trip: true,
            last_drill: None,
            drills_passed: 0,
            drills_total: 0,
        }
    }

    pub fn state(&self) -> KillState {
        self.state
    }
    pub fn is_tripped(&self) -> bool {
        self.state == KillState::Tripped
    }
    pub fn trigger(&self) -> Option<&KillTrigger> {
        self.trigger.as_ref()
    }
    pub fn history(&self) -> &[KillEvent] {
        &self.history
    }
    pub fn last_drill(&self) -> Option<&DrillRecord> {
        self.last_drill.as_ref()
    }
    pub fn drill_stats(&self) -> (u32, u32) {
        (self.drills_passed, self.drills_total)
    }

    fn trip(&mut self, trigger: KillTrigger, ts_ns: u64) -> bool {
        if self.state == KillState::Tripped {
            return false; // already tripped — first trigger wins (latched)
        }
        self.state = KillState::Tripped;
        self.trigger = Some(trigger.clone());
        self.history.push(KillEvent {
            ts_ns,
            tripped: true,
            trigger: Some(trigger),
            note: String::new(),
        });
        true
    }

    /// Manual arm — always trips, operator recorded.
    pub fn manual_trip(&mut self, operator: &str, ts_ns: u64) {
        self.trip(KillTrigger::Manual { operator: operator.to_string() }, ts_ns);
    }

    /// Manual clear — the ONLY way to leave the tripped state.
    pub fn clear(&mut self, operator: &str, ts_ns: u64) {
        if self.state == KillState::Tripped {
            self.history.push(KillEvent {
                ts_ns,
                tripped: false,
                trigger: self.trigger.take(),
                note: format!("cleared by {operator}"),
            });
            self.state = KillState::Armed;
        }
    }

    // ------------------------------------------------------------------
    // automatic trigger inputs — each returns true if it tripped
    // ------------------------------------------------------------------

    /// Session PnL observation (drawdown trigger).
    pub fn observe_pnl(&mut self, pnl: f64, ts_ns: u64) -> bool {
        if pnl <= self.thresholds.drawdown_limit {
            return self.trip(
                KillTrigger::DrawdownLimit { pnl, limit: self.thresholds.drawdown_limit },
                ts_ns,
            );
        }
        false
    }

    /// Volatility observation (sigma_fast vs baseline).
    pub fn observe_vol(&mut self, sigma: f64, baseline: f64, ts_ns: u64) -> bool {
        if baseline > 0.0 && sigma > self.thresholds.vol_spike_mult * baseline {
            return self.trip(
                KillTrigger::VolSpike { sigma, baseline, mult: self.thresholds.vol_spike_mult },
                ts_ns,
            );
        }
        false
    }

    /// Feed staleness observation (one call per feed heartbeat check).
    pub fn observe_feed_age(&mut self, feed: &str, age_ms: u64, ts_ns: u64) -> bool {
        if age_ms > self.thresholds.max_feed_age_ms {
            return self.trip(
                KillTrigger::FeedStaleness {
                    feed: feed.to_string(),
                    age_ms,
                    max_ms: self.thresholds.max_feed_age_ms,
                },
                ts_ns,
            );
        }
        false
    }

    /// Push one realized markout (bps) into the rolling window.
    pub fn observe_markout(&mut self, markout_bps: f64) {
        self.markout_window.push_back(markout_bps);
        while self.markout_window.len() > self.markout_window_len {
            self.markout_window.pop_front();
        }
    }

    /// Evaluate the rolling markout trigger (call after pushing fills).
    pub fn check_markout(&mut self, ts_ns: u64) -> bool {
        if self.markout_window.len() >= 20 {
            let mean: f64 = self.markout_window.iter().sum::<f64>() / self.markout_window.len() as f64;
            if mean < self.thresholds.markout_floor_bps {
                self.trip(
                    KillTrigger::MarkoutDeterioration {
                        window_bps: mean,
                        threshold_bps: self.thresholds.markout_floor_bps,
                    },
                    ts_ns,
                );
                return true;
            }
        }
        false
    }

    /// Record one pre-trade verdict for the reject-spike trigger.
    pub fn observe_gate_verdict(&mut self, rejected: bool, ts_ns: u64) {
        self.recent_rejects.push_back((ts_ns, rejected));
        let window_start = ts_ns.saturating_sub(self.thresholds.reject_window_s * 1_000_000_000);
        while let Some(&(t, _)) = self.recent_rejects.front() {
            if t < window_start {
                self.recent_rejects.pop_front();
            } else {
                break;
            }
        }
    }

    /// Evaluate the reject-spike trigger.
    pub fn check_reject_spike(&mut self, now_ns: u64) -> bool {
        let total = self.recent_rejects.len();
        if total >= 20 {
            let rejects = self.recent_rejects.iter().filter(|(_, r)| *r).count();
            let ratio = rejects as f64 / total as f64;
            if ratio > self.thresholds.reject_ratio {
                self.trip(
                    KillTrigger::RejectSpike {
                        rejected: rejects as u64,
                        accepted: (total - rejects) as u64,
                        window: self.thresholds.reject_window_s,
                    },
                    now_ns,
                );
                return true;
            }
        }
        false
    }

    /// Reconciliation drift trigger.
    pub fn observe_recon(&mut self, phantoms: usize, orphans: usize, ts_ns: u64) -> bool {
        if phantoms > self.thresholds.max_phantom_orders || orphans > self.thresholds.max_orphan_orders {
            self.trip(KillTrigger::ReconDrift { phantoms, orphans }, ts_ns);
            return true;
        }
        false
    }

    /// A venue circuit breaker opened (circuit.rs calls this).
    pub fn observe_circuit(&mut self, venue: &str, ts_ns: u64) -> bool {
        self.trip(KillTrigger::CircuitBreaker { venue: venue.to_string() }, ts_ns);
        true
    }

    // ------------------------------------------------------------------
    // drills
    // ------------------------------------------------------------------

    /// Start a timed drill. Trips the switch with a Manual trigger
    /// tagged `drill`.
    pub fn begin_drill(&mut self, ts_ns: u64) {
        self.trip(
            KillTrigger::Manual { operator: "DRILL".to_string() },
            ts_ns,
        );
        self.last_drill = Some(DrillRecord { started_ns: ts_ns, ended_ns: None, duration_ms: None, passed: None });
    }

    /// End the drill; grade the trigger-to-flat duration (ms) against
    /// `target_ms` (phase-1 exit criterion: 5000 ms).
    pub fn end_drill(&mut self, ts_ns: u64, target_ms: u64) -> bool {
        let duration_ms = self
            .last_drill
            .as_ref()
            .map(|d| (ts_ns.saturating_sub(d.started_ns)) / 1_000_000)
            .unwrap_or(0);
        let passed = duration_ms <= target_ms;
        self.drills_total += 1;
        if passed {
            self.drills_passed += 1;
        }
        if let Some(d) = self.last_drill.as_mut() {
            d.ended_ns = Some(ts_ns);
            d.duration_ms = Some(duration_ms);
            d.passed = Some(passed);
        }
        // drills clear themselves — a drill is a test of the mechanism
        self.clear("DRILL", ts_ns);
        passed
    }

    /// The escalation list: what the executor must do when tripped.
    pub fn escalation(&self) -> Vec<String> {
        let mut out = vec![
            "STOP: no new or amended orders (order manager gated)".to_string(),
            "CANCEL-ALL: cancel every open order on every venue (cancel priority)".to_string(),
        ];
        if self.unwind_on_trip {
            out.push("UNWIND: work inventory out via the unwind ladder (do not freeze with risk on)".to_string());
        }
        out
    }

    /// JSON snapshot for the UI.
    pub fn snapshot_json(&self) -> String {
        use xconn::json::{Value as V, Value};
        let mut events = Vec::new();
        for e in self.history.iter().rev().take(20) {
            events.push(V::obj(vec![
                ("ts_ns", V::uint(e.ts_ns)),
                ("tripped", V::bool(e.tripped)),
                (
                    "trigger",
                    match &e.trigger {
                        Some(t) => V::obj(vec![
                            ("code", V::str(t.code())),
                            ("desc", V::str(t.describe())),
                        ]),
                        None => Value::Null,
                    },
                ),
                ("note", V::str(e.note.clone())),
            ]));
        }
        let o = V::obj(vec![
            (
                "state",
                V::str(match self.state {
                    KillState::Armed => "armed",
                    KillState::Tripped => "tripped",
                }),
            ),
            (
                "trigger",
                match &self.trigger {
                    Some(t) => V::obj(vec![
                        ("code", V::str(t.code())),
                        ("desc", V::str(t.describe())),
                    ]),
                    None => Value::Null,
                },
            ),
            ("events", V::arr(events)),
            (
                "last_drill",
                match &self.last_drill {
                    Some(d) => V::obj(vec![
                        ("duration_ms", d.duration_ms.map(V::uint).unwrap_or(Value::Null)),
                        ("passed", d.passed.map(V::bool).unwrap_or(Value::Null)),
                    ]),
                    None => Value::Null,
                },
            ),
            ("drills_passed", V::uint(self.drills_passed as u64)),
            ("drills_total", V::uint(self.drills_total as u64)),
            ("escalation", V::arr(self.escalation().into_iter().map(V::str).collect())),
            (
                "thresholds",
                V::obj(vec![
                    ("drawdown_limit", V::num(self.thresholds.drawdown_limit)),
                    ("vol_spike_mult", V::num(self.thresholds.vol_spike_mult)),
                    ("max_feed_age_ms", V::uint(self.thresholds.max_feed_age_ms)),
                    ("markout_floor_bps", V::num(self.thresholds.markout_floor_bps)),
                    ("reject_ratio", V::num(self.thresholds.reject_ratio)),
                ]),
            ),
        ]);
        let mut s = o.to_json();
        s.push_str("");
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manual_trip_latches_and_clear_requires_human() {
        let mut k = KillSwitch::new(KillThresholds::default());
        assert!(!k.is_tripped());
        k.manual_trip("idrees", 1);
        assert!(k.is_tripped());
        // automatic observations while tripped do not change the latch
        assert!(!k.observe_pnl(-1e9, 2));
        k.clear("idrees", 3);
        assert!(!k.is_tripped());
        assert_eq!(k.history().len(), 2); // trip + clear
    }

    #[test]
    fn drawdown_trips() {
        let mut k = KillSwitch::new(KillThresholds::default());
        assert!(k.observe_pnl(-30_000.0, 1));
        match k.trigger() {
            Some(KillTrigger::DrawdownLimit { pnl, .. }) => assert!((pnl + 30_000.0).abs() < 1e-9),
            _ => panic!("expected drawdown trigger"),
        }
    }

    #[test]
    fn vol_spike_trips_on_multiple() {
        let mut k = KillSwitch::new(KillThresholds::default());
        assert!(!k.observe_vol(0.03, 0.02, 1)); // 1.5x — fine
        assert!(k.observe_vol(0.20, 0.02, 2)); // 10x — trip
    }

    #[test]
    fn staleness_trips() {
        let mut k = KillSwitch::new(KillThresholds::default());
        assert!(!k.observe_feed_age("gate:BTC_USDT", 1_000, 1));
        assert!(k.observe_feed_age("gate:BTC_USDT", 6_000, 2));
    }

    #[test]
    fn markout_deterioration_trips_after_enough_fills() {
        let mut k = KillSwitch::new(KillThresholds::default());
        for _ in 0..19 {
            k.observe_markout(-50.0);
            assert!(!k.check_markout(0)); // not enough samples yet
        }
        k.observe_markout(-50.0);
        assert!(k.check_markout(1));
    }

    #[test]
    fn reject_spike_trips() {
        let mut k = KillSwitch::new(KillThresholds::default());
        let t0 = 1_000_000_000u64;
        for i in 0..20 {
            k.observe_gate_verdict(true, t0 + i * 1_000_000);
        }
        assert!(k.check_reject_spike(t0 + 21_000_000));
    }

    #[test]
    fn recon_drift_trips() {
        let mut k = KillSwitch::new(KillThresholds::default());
        assert!(!k.observe_recon(0, 0, 1));
        assert!(k.observe_recon(2, 1, 2));
    }

    #[test]
    fn drill_grades_duration() {
        let mut k = KillSwitch::new(KillThresholds::default());
        k.begin_drill(1_000_000_000);
        assert!(k.is_tripped());
        // trigger-to-flat took 3.2s — under the 5s target
        assert!(k.end_drill(4_200_000_000, 5_000));
        assert!(!k.is_tripped()); // drill auto-clears
        assert_eq!(k.drill_stats(), (1, 1));
        // a slow 9s drill fails the 5s target
        k.begin_drill(10_000_000_000);
        assert!(!k.end_drill(19_000_000_000, 5_000));
        assert_eq!(k.drill_stats(), (1, 2));
    }

    #[test]
    fn escalation_lists_the_three_steps() {
        let k = KillSwitch::new(KillThresholds::default());
        let esc = k.escalation();
        assert!(esc[0].contains("STOP"));
        assert!(esc[1].contains("CANCEL-ALL"));
        assert!(esc[2].contains("UNWIND"));
    }

    #[test]
    fn snapshot_json_has_state_and_events() {
        let mut k = KillSwitch::new(KillThresholds::default());
        k.manual_trip("ops", 42);
        let s = k.snapshot_json();
        assert!(s.contains("\"state\":\"tripped\""));
        assert!(s.contains("manual"));
    }
}
