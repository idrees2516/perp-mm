//! # RL policy registry, walk-forward gate, canary harness
//!
//! The RL layer's deployment safety (P0: shadow mode + walk-forward;
//! P1: registry, rollback, canary). The core idea is that a policy is
//! a **versioned artifact** with a promotion record, never a mutable
//! file:
//!
//! * [`PolicyRegistry`] holds immutable [`PolicyVersion`]s; each pair
//!   is **pinned** to one version; rollback is re-pinning (seconds,
//!   atomic, journaled).
//! * [`WalkForwardGate`] implements the promotion rule from the
//!   report: *promote only after N consecutive passing windows*. A
//!   window result is recorded per pair; one failure resets the
//!   streak. Passing = net PnL > 0 AND Sharpe above floor AND the
//!   supervision head above threshold (regime gate — below it the
//!   neutral ladder takes over, the policy is not allowed to be
//!   brave).
//! * [`CanaryHarness`] encodes the canary phase: one pair, minimum
//!   notional, hard caps, an abort criterion (drift beyond tolerance
//!   or drawdown) and an auto-promotion rule (duration elapsed with
//!   criteria met).
//!
//! The registry never loads weights itself — it tracks identity
//! (hash), metrics and state; the engine resolves a pinned version to
//! whatever artifact store it uses.

/// One policy version (immutable once registered).
#[derive(Clone, Debug)]
pub struct PolicyVersion {
    /// e.g. "ppo-2026-11-26-a".
    pub id: String,
    /// Content hash of the weights (integrity at load).
    pub weights_hash: String,
    /// Capture windows the version was evaluated on.
    pub windows: Vec<String>,
    /// Held-out net PnL per window (quote units), aligned with `windows`.
    pub pnl_per_window: Vec<f64>,
    /// Held-out Sharpe per window.
    pub sharpe_per_window: Vec<f64>,
    pub registered_ns: u64,
}

impl PolicyVersion {
    pub fn mean_pnl(&self) -> f64 {
        if self.pnl_per_window.is_empty() {
            0.0
        } else {
            self.pnl_per_window.iter().sum::<f64>() / self.pnl_per_window.len() as f64
        }
    }
}

/// The registry.
pub struct PolicyRegistry {
    versions: Vec<PolicyVersion>,
    /// pair -> pinned version id.
    pinned: std::collections::HashMap<String, String>,
    /// pair -> previously pinned version id (one-step rollback).
    previous: std::collections::HashMap<String, String>,
    /// The default policy when a pair is unpinned (the neutral ladder).
    pub neutral_policy: String,
}

impl PolicyRegistry {
    pub fn new(neutral_policy: &str) -> PolicyRegistry {
        PolicyRegistry {
            versions: Vec::new(),
            pinned: std::collections::HashMap::new(),
            previous: std::collections::HashMap::new(),
            neutral_policy: neutral_policy.to_string(),
        }
    }

    /// Register a new immutable version.
    pub fn register(&mut self, v: PolicyVersion) {
        self.versions.push(v);
    }

    /// Pin a pair to a version. The old pin is remembered for rollback.
    pub fn pin(&mut self, pair: &str, version_id: &str) -> Result<(), String> {
        if !self.versions.iter().any(|v| v.id == version_id) {
            return Err(format!("unknown policy version {version_id}"));
        }
        if let Some(old) = self.pinned.get(pair) {
            self.previous.insert(pair.to_string(), old.clone());
        }
        self.pinned.insert(pair.to_string(), version_id.to_string());
        Ok(())
    }

    /// Roll a pair back to its previous pin (seconds-fast revert).
    pub fn rollback(&mut self, pair: &str) -> Result<String, String> {
        let prev = self.previous.get(pair).cloned();
        match prev {
            Some(prev) => {
                let current = self.pinned.get(pair).cloned().unwrap_or_default();
                self.pinned.insert(pair.to_string(), prev.clone());
                self.previous.insert(pair.to_string(), current);
                Ok(prev)
            }
            None => Err(format!("no previous pin for {pair}")),
        }
    }

    /// The effective policy for a pair: pinned version or the neutral
    /// fallback (regime gating happens at decision time; an unpinned
    /// pair never runs a learned policy).
    pub fn effective(&self, pair: &str) -> &str {
        self.pinned.get(pair).map(|s| s.as_str()).unwrap_or(self.neutral_policy.as_str())
    }

    pub fn pinned_version(&self, pair: &str) -> Option<&PolicyVersion> {
        self.pinned.get(pair).and_then(|id| self.versions.iter().find(|v| &v.id == id))
    }

    pub fn versions(&self) -> &[PolicyVersion] {
        &self.versions
    }

    pub fn pinned(&self) -> &std::collections::HashMap<String, String> {
        &self.pinned
    }
}

/// Result of one capture window for one pair.
#[derive(Clone, Debug)]
pub struct WindowResult {
    pub window_id: String,
    pub pair: String,
    pub net_pnl: f64,
    pub sharpe: f64,
    /// Supervision head signal (0..1) — the regime gate input.
    pub supervision_head: f64,
    pub fills: u64,
}

impl WindowResult {
    /// The pass rule: profitable, sharp enough, regime-confirmed,
    /// enough fills to be evidence.
    pub fn passes(&self, floor: &GateFloors) -> bool {
        self.net_pnl > floor.min_pnl
            && self.sharpe > floor.min_sharpe
            && self.supervision_head > floor.min_supervision
            && self.fills >= floor.min_fills
    }
}

/// Pass thresholds.
#[derive(Clone, Debug)]
pub struct GateFloors {
    pub min_pnl: f64,
    pub min_sharpe: f64,
    pub min_supervision: f64,
    pub min_fills: u64,
    /// Consecutive passing windows required to promote.
    pub required_streak: u32,
}

impl Default for GateFloors {
    fn default() -> Self {
        // the report's rule: promote only after N consecutive passing
        // windows; 3 windows minimum evidence
        GateFloors { min_pnl: 0.0, min_sharpe: 0.5, min_supervision: 0.55, min_fills: 30, required_streak: 3 }
    }
}

/// Per-pair walk-forward state.
#[derive(Clone, Debug, Default)]
struct PairStreak {
    streak: u32,
    history: Vec<(String, bool)>,
}

/// The walk-forward gate.
pub struct WalkForwardGate {
    pub floors: GateFloors,
    streaks: std::collections::HashMap<String, PairStreak>,
}

impl WalkForwardGate {
    pub fn new(floors: GateFloors) -> WalkForwardGate {
        WalkForwardGate { floors, streaks: std::collections::HashMap::new() }
    }

    /// Record one window result. Returns true when the pair has
    /// reached the promotion streak (fired once per promotion).
    pub fn record(&mut self, r: &WindowResult) -> bool {
        let passed = r.passes(&self.floors);
        let st = self.streaks.entry(r.pair.clone()).or_default();
        st.history.push((r.window_id.clone(), passed));
        if passed {
            st.streak += 1;
        } else {
            st.streak = 0; // one bad window resets — no optimism bias
        }
        if passed && st.streak == self.floors.required_streak {
            return true; // exactly at the threshold: promotion event
        }
        false
    }

    /// Is a pair currently promotable?
    pub fn promotable(&self, pair: &str) -> bool {
        self.streaks.get(pair).map(|s| s.streak >= self.floors.required_streak).unwrap_or(false)
    }

    pub fn streak(&self, pair: &str) -> u32 {
        self.streaks.get(pair).map(|s| s.streak).unwrap_or(0)
    }

    /// The window-by-window pass record for the UI.
    pub fn history(&self, pair: &str) -> &[(String, bool)] {
        static EMPTY: [(String, bool); 0] = [];
        self.streaks.get(pair).map(|s| s.history.as_slice()).unwrap_or(&EMPTY)
    }
}

/// Canary configuration (phase 2).
#[derive(Clone, Debug)]
pub struct CanaryConfig {
    pub pair: String,
    /// Hard cap on notional per order (quote units).
    pub max_order_notional: f64,
    /// Hard cap on total position (base units).
    pub max_position: f64,
    /// Canary duration before promotion is considered (ns).
    pub duration_ns: u64,
    /// Abort if realized drawdown beyond this (quote units).
    pub max_drawdown: f64,
    /// Abort if realized vs replayed markout divergence beyond this ratio.
    pub max_markout_divergence: f64,
}

impl Default for CanaryConfig {
    fn default() -> Self {
        CanaryConfig {
            pair: "AVAX-USDT".into(),
            max_order_notional: 500.0,
            max_position: 2.0,
            duration_ns: 14 * 24 * 3600 * 1_000_000_000, // 2 weeks
            max_drawdown: 250.0,
            max_markout_divergence: 1.5,
        }
    }
}

/// Canary state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanaryState {
    NotStarted,
    Running,
    /// Duration elapsed, criteria met.
    Promoted,
    /// Abort criterion fired (reason recorded).
    Aborted,
}

/// The canary harness verdicts.
#[derive(Clone, Debug, PartialEq)]
pub enum CanaryVerdict {
    Continue,
    Promote,
    Abort { reason: String },
}

/// The canary harness: feed it live-session observations, it decides.
pub struct CanaryHarness {
    pub config: CanaryConfig,
    pub state: CanaryState,
    started_ns: Option<u64>,
    pub realized_pnl: f64,
    pub peak_pnl: f64,
    pub replayed_markout_bps: f64,
    pub realized_markout_bps: f64,
    pub markout_samples: u64,
}

impl CanaryHarness {
    pub fn new(config: CanaryConfig) -> CanaryHarness {
        CanaryHarness {
            config,
            state: CanaryState::NotStarted,
            started_ns: None,
            realized_pnl: 0.0,
            peak_pnl: 0.0,
            replayed_markout_bps: 0.0,
            realized_markout_bps: 0.0,
            markout_samples: 0,
        }
    }

    pub fn start(&mut self, ts_ns: u64) {
        self.started_ns = Some(ts_ns);
        self.state = CanaryState::Running;
    }

    /// Observe session PnL; returns the verdict.
    pub fn observe_pnl(&mut self, pnl: f64, ts_ns: u64) -> CanaryVerdict {
        self.realized_pnl = pnl;
        self.peak_pnl = self.peak_pnl.max(pnl);
        let drawdown = self.peak_pnl - pnl;
        if drawdown > self.config.max_drawdown {
            self.state = CanaryState::Aborted;
            return CanaryVerdict::Abort { reason: format!("drawdown {drawdown:.0} > cap {}", self.config.max_drawdown) };
        }
        self.check_duration(ts_ns)
    }

    /// Observe one markout pair (replayed prediction vs realized).
    pub fn observe_markout(&mut self, replayed_bps: f64, realized_bps: f64, ts_ns: u64) -> CanaryVerdict {
        // exponential blend of the running means
        let n = self.markout_samples as f64;
        self.replayed_markout_bps = (self.replayed_markout_bps * n + replayed_bps) / (n + 1.0);
        self.realized_markout_bps = (self.realized_markout_bps * n + realized_bps) / (n + 1.0);
        self.markout_samples += 1;
        if self.markout_samples >= 20 {
            let diverge = (self.realized_markout_bps - self.replayed_markout_bps).abs()
                / self.replayed_markout_bps.abs().max(1.0);
            if diverge > self.config.max_markout_divergence {
                self.state = CanaryState::Aborted;
                return CanaryVerdict::Abort {
                    reason: format!(
                        "markout divergence {:.2}x > {:.2}x (replayed {:+.1} bps, realized {:+.1} bps)",
                        diverge, self.config.max_markout_divergence, self.replayed_markout_bps, self.realized_markout_bps
                    ),
                };
            }
        }
        self.check_duration(ts_ns)
    }

    fn check_duration(&mut self, ts_ns: u64) -> CanaryVerdict {
        if self.state != CanaryState::Running {
            return CanaryVerdict::Abort { reason: "already finished".into() };
        }
        if let Some(start) = self.started_ns {
            if ts_ns.saturating_sub(start) >= self.config.duration_ns && self.realized_pnl > 0.0 {
                self.state = CanaryState::Promoted;
                return CanaryVerdict::Promote;
            }
        }
        CanaryVerdict::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn version(id: &str, pnl: &[f64], sharpe: &[f64]) -> PolicyVersion {
        PolicyVersion {
            id: id.into(),
            weights_hash: format!("sha-{id}"),
            windows: pnl.iter().map(|i| format!("w-{i}")).collect(),
            pnl_per_window: pnl.to_vec(),
            sharpe_per_window: sharpe.to_vec(),
            registered_ns: 1,
        }
    }

    fn pass_window(pair: &str, id: &str) -> WindowResult {
        WindowResult { window_id: id.into(), pair: pair.into(), net_pnl: 120.0, sharpe: 1.2, supervision_head: 0.7, fills: 60 }
    }

    #[test]
    fn registry_pin_and_rollback() {
        let mut r = PolicyRegistry::new("neutral-ladder");
        r.register(version("ppo-a", &[100.0, 50.0], &[1.0, 0.8]));
        r.register(version("ppo-b", &[80.0], &[0.9]));
        assert_eq!(r.effective("gate ADA"), "neutral-ladder"); // unpinned = neutral
        r.pin("gate ADA", "ppo-a").unwrap();
        assert_eq!(r.effective("gate ADA"), "ppo-a");
        r.pin("gate ADA", "ppo-b").unwrap();
        assert_eq!(r.effective("gate ADA"), "ppo-b");
        let back = r.rollback("gate ADA").unwrap();
        assert_eq!(back, "ppo-a"); // rollback to previous pin
        assert!(r.pin("gate ADA", "nope").is_err());
    }

    #[test]
    fn walk_forward_requires_consecutive_passes() {
        let mut g = WalkForwardGate::new(GateFloors::default());
        // two passes then a fail then three passes
        assert!(!g.record(&pass_window("okx XPDD", "w1")));
        assert!(!g.record(&pass_window("okx XPDD", "w2")));
        assert!(!g.record(&WindowResult { window_id: "w3".into(), pair: "okx XPDD".into(), net_pnl: -50.0, sharpe: -0.5, supervision_head: 0.4, fills: 30 })); // FAIL resets
        assert_eq!(g.streak("okx XPDD"), 0);
        assert!(!g.record(&pass_window("okx XPDD", "w4")));
        assert!(!g.record(&pass_window("okx XPDD", "w5")));
        assert!(g.record(&pass_window("okx XPDD", "w6"))); // 3rd consecutive: promote
        assert!(g.promotable("okx XPDD"));
    }

    #[test]
    fn window_pass_rule_components() {
        let f = GateFloors::default();
        // fails on pnl
        assert!(!WindowResult { window_id: "w".into(), pair: "p".into(), net_pnl: -1.0, sharpe: 2.0, supervision_head: 0.9, fills: 100 }.passes(&f));
        // fails on supervision head (regime gate)
        assert!(!WindowResult { window_id: "w".into(), pair: "p".into(), net_pnl: 50.0, sharpe: 2.0, supervision_head: 0.30, fills: 100 }.passes(&f));
        // fails on thin fills
        assert!(!WindowResult { window_id: "w".into(), pair: "p".into(), net_pnl: 50.0, sharpe: 2.0, supervision_head: 0.9, fills: 5 }.passes(&f));
        // passes all
        assert!(pass_window("p", "w").passes(&f));
    }

    #[test]
    fn canary_aborts_on_drawdown() {
        let mut c = CanaryHarness::new(CanaryConfig { max_drawdown: 100.0, ..Default::default() });
        c.start(0);
        assert_eq!(c.observe_pnl(50.0, 1), CanaryVerdict::Continue);
        let v = c.observe_pnl(-60.0, 2); // 110 drawdown from +50 peak
        assert!(matches!(v, CanaryVerdict::Abort { .. }));
    }

    #[test]
    fn canary_aborts_on_markout_divergence() {
        let mut c = CanaryHarness::new(CanaryConfig { max_markout_divergence: 1.5, ..Default::default() });
        c.start(0);
        let mut verdict = CanaryVerdict::Continue;
        for i in 0..25 {
            // replayed says +5 bps edge, realized says -8 bps (2.6x divergence)
            verdict = c.observe_markout(5.0, -8.0, i as u64);
        }
        assert!(matches!(verdict, CanaryVerdict::Abort { .. }));
    }

    #[test]
    fn canary_promotes_after_duration_when_profitable() {
        let mut c = CanaryHarness::new(CanaryConfig {
            duration_ns: 1_000,
            max_drawdown: 10_000.0,
            max_markout_divergence: 10.0,
            ..Default::default()
        });
        c.start(0);
        assert_eq!(c.observe_pnl(75.0, 500), CanaryVerdict::Continue); // duration not elapsed
        assert_eq!(c.observe_pnl(90.0, 1_500), CanaryVerdict::Promote);
    }
}
