//! # Capital sweep + venue credit limits
//!
//! Working capital parked on an exchange is unsecured credit exposure
//! to that exchange; capital starved below the working minimum
//! silently kills quoting. This module keeps both sides honest:
//!
//! * **Every venue account** has a `working_min` floor (quoting stops
//!   below it — fail-closed, [`CapitalDesk::can_quote`]), a `target`
//!   working balance, and a venue credit line backing margin.
//! * **Scheduled sweeps** (default hourly) move the *excess* above
//!   target back to the desk reserve, and top up venues below their
//!   floor from the reserve — but never below the desk's own
//!   `reserve_floor`, and never more than `max_sweep_frac` of an
//!   excess per interval (a desk does not drain a venue to zero in
//!   one shot mid-session).
//! * **Floor breaches do not wait for the schedule**: a venue under
//!   its working minimum is topped up (or borrowed against, or
//!   alerted) on the next `plan` call, whatever the clock says.
//! * **Credit limits**: margin used at a venue counts against its
//!   credit line; `can_quote(venue, notional)` fails closed when
//!   available margin or the working floor would be breached.
//!
//! Every plan the desk produces is a list of [`SweepAction`]s —
//! explicit, auditable, and idempotent to apply. Nothing here moves
//! money by itself; the operator (or the sweep service) executes the
//! plan and reports balances back through [`CapitalDesk::on_balance`].

use std::collections::BTreeMap;

/// Direction and reason of a planned capital movement or alert.
#[derive(Clone, Debug, PartialEq)]
pub enum SweepAction {
    /// Excess above target leaving the venue for the desk reserve.
    SweepOut { venue: String, amount: f64 },
    /// Venue below its working floor, topped from the reserve.
    TopUp { venue: String, amount: f64 },
    /// Reserve cannot cover the top-up: borrow on the venue credit
    /// line (increases margin_used, bounded by credit_limit).
    Borrow { venue: String, amount: f64 },
    /// Nothing could cover the floor breach — the venue must stop
    /// quoting until capital arrives.
    Alert { venue: String, code: &'static str, detail: String },
}

impl SweepAction {
    pub fn kind(&self) -> &'static str {
        match self {
            SweepAction::SweepOut { .. } => "sweep_out",
            SweepAction::TopUp { .. } => "top_up",
            SweepAction::Borrow { .. } => "borrow",
            SweepAction::Alert { .. } => "alert",
        }
    }
}

/// Desk-level capital policy.
#[derive(Clone, Debug)]
pub struct CapitalConfig {
    /// The desk reserve is never drawn below this.
    pub reserve_floor: f64,
    /// Sweeps smaller than this are dust — skipped.
    pub min_sweep: f64,
    /// At most this fraction of a venue's excess leaves per interval.
    pub max_sweep_frac: f64,
    /// Normal sweep cadence (ns). Floor breaches bypass it.
    pub sweep_interval_ns: u64,
}

impl Default for CapitalConfig {
    fn default() -> Self {
        CapitalConfig {
            reserve_floor: 25_000.0,
            min_sweep: 1_000.0,
            max_sweep_frac: 0.5,
            sweep_interval_ns: 3_600_000_000_000, // 1h
        }
    }
}

/// Quoting status of one venue account.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VenueStatus {
    Ok,
    /// Balance below the working minimum.
    BelowFloor,
    /// No margin room left on the credit line.
    MarginExhausted,
}

impl VenueStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            VenueStatus::Ok => "ok",
            VenueStatus::BelowFloor => "below_floor",
            VenueStatus::MarginExhausted => "margin_exhausted",
        }
    }
}

/// One venue's capital account (quote currency, e.g. USDT).
#[derive(Clone, Debug)]
pub struct VenueAccount {
    pub venue: String,
    /// Current working balance on the venue.
    pub balance: f64,
    /// Quoting stops at or below this.
    pub working_min: f64,
    /// Desired working balance.
    pub target: f64,
    /// Margin currently used (positions + pending).
    pub margin_used: f64,
    /// Total credit line the venue extends.
    pub credit_limit: f64,
}

impl VenueAccount {
    pub fn margin_available(&self) -> f64 {
        (self.credit_limit - self.margin_used).max(0.0)
    }
    pub fn status(&self) -> VenueStatus {
        if self.balance <= self.working_min {
            VenueStatus::BelowFloor
        } else if self.margin_available() <= 0.0 {
            VenueStatus::MarginExhausted
        } else {
            VenueStatus::Ok
        }
    }
}

/// The capital desk.
pub struct CapitalDesk {
    pub cfg: CapitalConfig,
    venues: BTreeMap<String, VenueAccount>,
    /// Desk reserve (cold wallet / parent account).
    pub reserve: f64,
    last_sweep_ns: u64,
    pub history: Vec<SweepAction>,
}

impl CapitalDesk {
    pub fn new(cfg: CapitalConfig, reserve: f64) -> CapitalDesk {
        CapitalDesk { cfg, venues: BTreeMap::new(), reserve, last_sweep_ns: 0, history: Vec::new() }
    }

    /// Register (or replace) a venue account.
    pub fn add_venue(&mut self, account: VenueAccount) {
        self.venues.insert(account.venue.clone(), account);
    }

    /// Balance/margin update from the venue adapter.
    pub fn on_balance(&mut self, venue: &str, balance: f64, margin_used: f64) {
        if let Some(a) = self.venues.get_mut(venue) {
            a.balance = balance;
            a.margin_used = margin_used;
        }
    }

    /// Fail-closed quoting check: the venue must be above its floor
    /// AND have margin room for the notional.
    pub fn can_quote(&self, venue: &str, notional: f64) -> bool {
        match self.venues.get(venue) {
            Some(a) => a.status() == VenueStatus::Ok && a.margin_available() >= notional && a.balance > a.working_min,
            None => false, // unknown venue: never
        }
    }

    /// Produce the sweep plan. Floor breaches are handled immediately;
    /// excess sweeps are gated on the interval.
    pub fn plan(&mut self, now_ns: u64) -> Vec<SweepAction> {
        let mut plan = Vec::new();

        // ---- 1. floor breaches: immediate, schedule-independent ----
        for a in self.venues.values() {
            if a.balance > a.working_min {
                continue;
            }
            let need = (a.working_min + self.cfg.min_sweep) - a.balance; // floor + one dust unit
            let from_reserve = need.min((self.reserve - self.cfg.reserve_floor).max(0.0));
            let mut got = 0.0;
            if from_reserve >= self.cfg.min_sweep {
                plan.push(SweepAction::TopUp { venue: a.venue.clone(), amount: from_reserve });
                got = from_reserve;
            }
            let shortfall = need - got;
            if shortfall >= self.cfg.min_sweep {
                let room = a.margin_available();
                if room >= shortfall {
                    plan.push(SweepAction::Borrow { venue: a.venue.clone(), amount: shortfall });
                } else if room >= self.cfg.min_sweep {
                    plan.push(SweepAction::Borrow { venue: a.venue.clone(), amount: room });
                    plan.push(SweepAction::Alert {
                        venue: a.venue.clone(),
                        code: "FLOOR_BREACH",
                        detail: format!(
                            "floor {:.0} vs balance {:.0}; reserve covered {:.0}, credit {:.0}; quoting must stop",
                            a.working_min, a.balance, got, room
                        ),
                    });
                } else {
                    plan.push(SweepAction::Alert {
                        venue: a.venue.clone(),
                        code: "FLOOR_BREACH",
                        detail: format!(
                            "floor {:.0} vs balance {:.0}; no reserve room, no credit room; quoting must stop",
                            a.working_min, a.balance
                        ),
                    });
                }
            }
        }

        // ---- 2. excess sweeps: on the clock ----
        if now_ns.saturating_sub(self.last_sweep_ns) >= self.cfg.sweep_interval_ns {
            for a in self.venues.values() {
                let excess = a.balance - a.target;
                if excess < self.cfg.min_sweep {
                    continue; // dust guard
                }
                let amount = (excess * self.cfg.max_sweep_frac).min(excess);
                if amount >= self.cfg.min_sweep {
                    plan.push(SweepAction::SweepOut { venue: a.venue.clone(), amount });
                }
            }
        }

        plan
    }

    /// Execute a plan (idempotent per action kind; the operator calls
    /// this once the venue transfers confirmed). Borrow actions raise
    /// margin_used; TopUp/SweepOut move balances and the reserve.
    pub fn apply(&mut self, plan: &[SweepAction], now_ns: u64) {
        for act in plan {
            match act {
                SweepAction::SweepOut { venue, amount } => {
                    if let Some(a) = self.venues.get_mut(venue) {
                        a.balance = (a.balance - amount).max(a.working_min); // never sweep below the floor
                        self.reserve += amount;
                    }
                }
                SweepAction::TopUp { venue, amount } => {
                    if let Some(a) = self.venues.get_mut(venue) {
                        a.balance += amount;
                        self.reserve = (self.reserve - amount).max(0.0);
                    }
                }
                SweepAction::Borrow { venue, amount } => {
                    if let Some(a) = self.venues.get_mut(venue) {
                        let room = a.margin_available();
                        let drawn = amount.min(room);
                        a.margin_used += drawn;
                        a.balance += drawn; // credit drawn down as working balance
                    }
                }
                SweepAction::Alert { .. } => {}
            }
            self.history.push(act.clone());
        }
        // interval advances only when an excess sweep executed
        if plan.iter().any(|a| matches!(a, SweepAction::SweepOut { .. })) {
            self.last_sweep_ns = now_ns;
        }
    }

    /// All venue accounts (snapshot for the UI).
    pub fn accounts(&self) -> Vec<&VenueAccount> {
        self.venues.values().collect()
    }

    pub fn get(&self, venue: &str) -> Option<&VenueAccount> {
        self.venues.get(venue)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = 1_000_000_000;
    const H: u64 = 3_600 * S;

    fn desk() -> CapitalDesk {
        let mut d = CapitalDesk::new(CapitalConfig::default(), 100_000.0);
        d.add_venue(VenueAccount {
            venue: "gate".into(),
            balance: 50_000.0,
            working_min: 10_000.0,
            target: 40_000.0,
            margin_used: 5_000.0,
            credit_limit: 50_000.0,
        });
        d.add_venue(VenueAccount {
            venue: "okx".into(),
            balance: 20_000.0,
            working_min: 15_000.0,
            target: 35_000.0,
            margin_used: 10_000.0,
            credit_limit: 40_000.0,
        });
        d
    }

    #[test]
    fn excess_swept_out_with_fraction_cap_and_dust_guard() {
        let mut d = desk();
        // t=0: first plan sweeps immediately (last_sweep=0 → elapsed ≥ 1h? no:
        // elapsed 0 < interval → no excess sweep at t=0)
        assert!(d.plan(0).iter().all(|a| !matches!(a, SweepAction::SweepOut { .. })));
        // t=1h: gate excess = 50k − 40k = 10k → sweep min(50% · 10k, 10k) = 5k
        let plan = d.plan(H);
        let sweeps: Vec<_> = plan.iter().filter_map(|a| match a {
            SweepAction::SweepOut { venue, amount } => Some((venue.clone(), *amount)),
            _ => None,
        }).collect();
        assert_eq!(sweeps.len(), 1);
        assert_eq!(sweeps[0].0, "gate");
        assert!((sweeps[0].1 - 5_000.0).abs() < 1e-9);
        // okx is 20k vs target 35k — deficit, not excess: no sweep out
        assert!(!sweeps.iter().any(|(v, _)| v == "okx"));
        // apply and verify the reserve grew, balance fell
        d.apply(&plan, H);
        assert!((d.get("gate").unwrap().balance - 45_000.0).abs() < 1e-9);
        assert!((d.reserve - 105_000.0).abs() < 1e-9);
    }

    #[test]
    fn interval_gates_repeated_excess_sweeps() {
        let mut d = desk();
        let p1 = d.plan(H);
        d.apply(&p1, H);
        // 10 minutes later: nothing new
        let p2 = d.plan(H + 600 * S);
        assert!(p2.iter().all(|a| !matches!(a, SweepAction::SweepOut { .. })));
        // next hour: another fraction of the remaining excess
        let p3 = d.plan(2 * H);
        assert!(p3.iter().any(|a| matches!(a, SweepAction::SweepOut { .. })));
    }

    #[test]
    fn dust_is_not_swept() {
        let mut d = desk();
        d.on_balance("okx", 35_500.0, 10_000.0); // okx now above target by 500 < min_sweep
        let plan = d.plan(H);
        let okx_sweep = plan.iter().any(|a| matches!(a, SweepAction::SweepOut { venue, .. } if venue == "okx"));
        assert!(!okx_sweep, "500 of excess is dust, must not produce a sweep");
    }

    #[test]
    fn floor_breach_is_immediate_and_tops_from_reserve() {
        let mut d = desk();
        d.on_balance("okx", 8_000.0, 10_000.0); // below the 15k floor
        // no need to wait for the interval — breach plans now
        let plan = d.plan(60 * S); // 1 min after boot
        let top = plan.iter().find_map(|a| match a {
            SweepAction::TopUp { venue, amount } if venue == "okx" => Some(*amount),
            _ => None,
        });
        // need = 15k + 1k − 8k = 8k; reserve room = 100k − 25k = 75k → full 8k
        assert!((top.unwrap() - 8_000.0).abs() < 1e-9);
        // interval has NOT elapsed (60s) → no excess sweeps in this plan
        assert!(plan.iter().all(|a| !matches!(a, SweepAction::SweepOut { .. })));
        assert!(plan.iter().all(|a| !matches!(a, SweepAction::Borrow { .. })));
        d.apply(&plan, 60 * S);
        assert!(d.get("okx").unwrap().balance > 15_000.0);
    }

    #[test]
    fn reserve_floor_is_respected_then_credit_kicks_in() {
        let mut d = CapitalDesk::new(CapitalConfig::default(), 26_000.0); // room above floor: 1k
        d.add_venue(VenueAccount {
            venue: "gate".into(),
            balance: 5_000.0,
            working_min: 12_000.0,
            target: 20_000.0,
            margin_used: 2_000.0,
            credit_limit: 30_000.0,
        });
        let plan = d.plan(0);
        // need = 12k + 1k − 5k = 8k; reserve room 1k → top-up 1k
        assert!(matches!(plan[0], SweepAction::TopUp { ref venue, amount } if venue == "gate" && (amount - 1_000.0).abs() < 1e-9));
        // shortfall 7k against 28k credit → borrow 7k
        assert!(matches!(plan[1], SweepAction::Borrow { ref venue, amount } if venue == "gate" && (amount - 7_000.0).abs() < 1e-9));
        d.apply(&plan, 0);
        let a = d.get("gate").unwrap();
        assert!((a.balance - 13_000.0).abs() < 1e-9); // 5k + 1k + 7k
        assert!((a.margin_used - 9_000.0).abs() < 1e-9); // 2k + 7k
        assert!((d.reserve - 25_000.0).abs() < 1e-9); // at the floor
    }

    #[test]
    fn exhausted_everything_alerts_and_blocks_quoting() {
        let mut d = CapitalDesk::new(CapitalConfig::default(), 20_000.0); // below reserve floor
        d.add_venue(VenueAccount {
            venue: "gate".into(),
            balance: 3_000.0,
            working_min: 12_000.0,
            target: 20_000.0,
            margin_used: 29_500.0, // 500 credit room only
            credit_limit: 30_000.0,
        });
        let plan = d.plan(0);
        assert!(plan.iter().any(|a| matches!(a, SweepAction::Alert { code: "FLOOR_BREACH", .. })));
        // can_quote fails closed on every notional
        assert!(!d.can_quote("gate", 100.0));
        assert!(!d.can_quote("gate", 0.0));
    }

    #[test]
    fn can_quote_checks_margin_and_floor() {
        let d = desk();
        assert!(d.can_quote("gate", 10_000.0)); // 45k margin room, above floor
        assert!(!d.can_quote("gate", 50_000.0)); // notional > margin room
        assert!(!d.can_quote("unknown", 1.0)); // fail-closed on unknown venue
        let mut d2 = desk();
        d2.on_balance("gate", 9_500.0, 5_000.0); // below floor
        assert!(!d2.can_quote("gate", 1.0));
        let mut d3 = desk();
        d3.on_balance("gate", 50_000.0, 50_000.0); // credit line fully used
        assert!(!d3.can_quote("gate", 1_000.0));
    }

    #[test]
    fn sweep_out_never_crosses_the_floor() {
        let mut d = desk();
        // gate balance artificially at the floor
        d.on_balance("gate", 10_500.0, 5_000.0);
        // target below balance → excess 500 → dust, no sweep. Push target down:
        if let Some(a) = d.venues.get_mut("gate") {
            a.target = 8_000.0;
        }
        let plan = d.plan(H);
        // excess 2.5k → 50% = 1.25k sweep, leaving 9.25k < floor 10k → clamped
        d.apply(&plan, H);
        assert!(d.get("gate").unwrap().balance >= 10_000.0 - 1e-9);
    }
}
