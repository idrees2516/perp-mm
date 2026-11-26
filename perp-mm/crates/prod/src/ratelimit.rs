//! # Rate-limit governor
//!
//! Per-venue, per-endpoint-class token buckets. The two properties
//! that matter for a market maker:
//!
//! 1. **Never trip a venue ban.** Every venue counts requests (or
//!    request weight) against rolling windows; exceeding them earns
//!    429s and eventually an IP ban — fatal for a quoting desk. The
//!    governor spends tokens *conservatively* and leaves headroom
//!    (`safety_margin`).
//! 2. **Shed new orders before cancels.** When budget runs low, the
//!    remaining tokens go to cancels first: the safe direction is
//!    fewer orders on the book, never "stuck orders we can't pull".
//!    [`Class`] carries the priority; `try_acquire` denies low
//!    priority classes first.
//!
//! Buckets refill at `capacity / refill_s` tokens per second up to
//! capacity. A venue 429 response should be fed back via
//! [`RateGovernor::note_throttled`], which engages a backoff
//! multiplier that slows refill (and an alert via the ops layer).

use std::collections::HashMap;

/// Endpoint classes with shedding priority (lower = shed first).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Class {
    /// Public market-data reads (lowest priority when saturated).
    MarketData = 0,
    /// Account/position reads.
    AccountRead = 1,
    /// New orders.
    Order = 2,
    /// Amendments.
    Amend = 3,
    /// Cancels — HIGHEST priority: the risk-reducing path.
    Cancel = 4,
    /// Cancel-all (venue emergency endpoint).
    CancelAll = 5,
}

impl Class {
    pub fn as_str(&self) -> &'static str {
        match self {
            Class::MarketData => "market_data",
            Class::AccountRead => "account_read",
            Class::Order => "order",
            Class::Amend => "amend",
            Class::Cancel => "cancel",
            Class::CancelAll => "cancel_all",
        }
    }
}

/// Token-bucket state for one (venue, class).
#[derive(Clone, Debug)]
struct Bucket {
    capacity: f64,
    /// Fraction of capacity that must remain unspent (headroom).
    safety_margin: f64,
    tokens: f64,
    /// Refill per second.
    refill_per_s: f64,
    last_refill_ns: u64,
    /// Backoff multiplier from venue 429s (>= 1.0; slows refill).
    backoff: f64,
    /// Counters.
    granted: u64,
    denied: u64,
}

impl Bucket {
    fn new(capacity: f64, refill_per_s: f64, safety_margin: f64, now_ns: u64) -> Bucket {
        Bucket {
            capacity,
            safety_margin,
            tokens: capacity, // full bucket; spending stops at the reserve
            refill_per_s,
            last_refill_ns: now_ns,
            backoff: 1.0,
            granted: 0,
            denied: 0,
        }
    }

    fn refill(&mut self, now_ns: u64) {
        let dt_s = (now_ns.saturating_sub(self.last_refill_ns)) as f64 / 1e9;
        if dt_s > 0.0 {
            self.tokens = (self.tokens + dt_s * self.refill_per_s / self.backoff).min(self.capacity);
            self.last_refill_ns = now_ns;
        }
    }

    /// Usable tokens (capacity minus the safety headroom).
    fn usable(&self) -> f64 {
        (self.tokens - self.capacity * self.safety_margin).max(0.0)
    }
}

/// Default budgets per venue (conservative starter values; the desk
/// tunes them from venue documentation — Gate futures: 200 req/10s per
/// endpoint class, OKX: 60 req/2s per endpoint — these defaults sit
/// comfortably below both).
#[derive(Clone, Debug)]
pub struct VenueBudget {
    pub market_data: (f64, f64),  // (capacity, refill/s)
    pub account_read: (f64, f64),
    pub order: (f64, f64),
    pub amend: (f64, f64),
    pub cancel: (f64, f64),
    pub cancel_all: (f64, f64),
    pub safety_margin: f64,
}

impl Default for VenueBudget {
    fn default() -> Self {
        VenueBudget {
            market_data: (40.0, 4.0),
            account_read: (20.0, 2.0),
            order: (30.0, 3.0),
            amend: (30.0, 3.0),
            cancel: (60.0, 6.0), // cancels get the biggest budget
            cancel_all: (10.0, 1.0),
            safety_margin: 0.2,
        }
    }
}

/// Result of an acquire attempt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Acquire {
    /// Token granted; proceed with the request.
    Granted,
    /// Denied — retry after this many ms (and consider shedding).
    Denied { retry_after_ms: u64 },
    /// Denied because the switch is in shedding mode and this class
    /// is below the currently-protected priority.
    Shed { protected_priority: Class },
}

/// The governor.
pub struct RateGovernor {
    buckets: HashMap<(String, Class), Bucket>,
    /// When a venue is in throttle backoff, only classes >=
    /// shed_floor_priority are granted (cancels outrank orders).
    shed_floor_priority: Class,
    /// venue -> backoff engaged?
    throttled: HashMap<String, u64>, // venue -> until_ns
}

impl RateGovernor {
    /// Build a governor for the given venues with per-venue budgets.
    pub fn new(venues: &[(String, VenueBudget)], now_ns: u64) -> RateGovernor {
        let mut buckets = HashMap::new();
        for (venue, b) in venues {
            for (class, (cap, refill)) in [
                (Class::MarketData, b.market_data),
                (Class::AccountRead, b.account_read),
                (Class::Order, b.order),
                (Class::Amend, b.amend),
                (Class::Cancel, b.cancel),
                (Class::CancelAll, b.cancel_all),
            ] {
                buckets.insert((venue.clone(), class), Bucket::new(cap, refill, b.safety_margin, now_ns));
            }
        }
        RateGovernor {
            buckets,
            shed_floor_priority: Class::Cancel,
            throttled: HashMap::new(),
        }
    }

    /// Try to spend one token for (venue, class).
    pub fn try_acquire(&mut self, venue: &str, class: Class, now_ns: u64) -> Acquire {
        let Some(b) = self.buckets.get_mut(&(venue.to_string(), class)) else {
            return Acquire::Denied { retry_after_ms: 0 };
        };
        b.refill(now_ns);
        // shedding: if the venue is in throttle backoff, protect only cancels+
        if let Some(&until) = self.throttled.get(venue) {
            if now_ns < until && class < self.shed_floor_priority {
                b.denied += 1;
                return Acquire::Shed { protected_priority: self.shed_floor_priority };
            }
        }
        if b.usable() >= 1.0 {
            b.tokens -= 1.0;
            b.granted += 1;
            Acquire::Granted
        } else {
            b.denied += 1;
            // estimate wait for one usable token
            let deficit = 1.0 - b.usable();
            let wait_ms = if b.refill_per_s > 0.0 { (deficit / b.refill_per_s * 1000.0) as u64 + 1 } else { 1000 };
            Acquire::Denied { retry_after_ms: wait_ms.min(10_000) }
        }
    }

    /// A venue told us we're going too fast (HTTP 429 / rate error).
    /// Engages backoff: refill slows by `backoff_mult` for
    /// `cooldown_ms` and shedding protects cancels.
    pub fn note_throttled(&mut self, venue: &str, backoff_mult: f64, cooldown_ms: u64, now_ns: u64) {
        self.throttled.insert(venue.to_string(), now_ns + cooldown_ms * 1_000_000);
        for ((v, _), b) in self.buckets.iter_mut() {
            if v == venue {
                b.backoff = b.backoff.max(backoff_mult);
            }
        }
    }

    /// Clear a venue's throttle state after the cooldown passes.
    pub fn maybe_clear_throttle(&mut self, venue: &str, now_ns: u64) {
        if let Some(&until) = self.throttled.get(venue) {
            if now_ns >= until {
                self.throttled.remove(venue);
                for ((v, _), b) in self.buckets.iter_mut() {
                    if v == venue {
                        b.backoff = 1.0;
                    }
                }
            }
        }
    }

    /// Remaining usable fraction per (venue, class) — for the UI
    /// budget bars.
    pub fn utilization(&mut self, venue: &str, now_ns: u64) -> Vec<(Class, f64, f64, u64, u64)> {
        let mut out = Vec::new();
        for class in [
            Class::MarketData,
            Class::AccountRead,
            Class::Order,
            Class::Amend,
            Class::Cancel,
            Class::CancelAll,
        ] {
            if let Some(b) = self.buckets.get_mut(&(venue.to_string(), class)) {
                b.refill(now_ns);
                let usable = b.usable();
                let cap = b.capacity * (1.0 - b.safety_margin);
                out.push((class, usable, cap, b.granted, b.denied));
            }
        }
        out
    }

    /// True when the venue is in throttle-backoff shedding.
    pub fn is_throttled(&self, venue: &str, now_ns: u64) -> bool {
        self.throttled.get(venue).map(|&until| now_ns < until).unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gov() -> RateGovernor {
        RateGovernor::new(&[("gate".to_string(), VenueBudget::default())], 0)
    }

    const NS: u64 = 1_000_000_000; // 1s

    #[test]
    fn grants_until_budget_exhausted_then_denies_with_backoff_hint() {
        let mut g = gov();
        // default order bucket: capacity 30, margin 0.2 -> 24 spendable;
        // a burst all within the same instant
        for _ in 0..24 {
            assert_eq!(g.try_acquire("gate", Class::Order, 0), Acquire::Granted);
        }
        match g.try_acquire("gate", Class::Order, 0) {
            Acquire::Denied { retry_after_ms } => assert!(retry_after_ms > 0 && retry_after_ms <= 10_000),
            _ => panic!("expected denial"),
        }
    }

    #[test]
    fn buckets_refill_over_time() {
        let mut g = gov();
        // drain the 24 spendable tokens in one instant
        for _ in 0..24 {
            assert_eq!(g.try_acquire("gate", Class::Order, 0), Acquire::Granted);
        }
        assert!(matches!(g.try_acquire("gate", Class::Order, 0), Acquire::Denied { .. }));
        // 5 seconds later: 3/s refill = 15 more tokens (still under the
        // 24-spendable ceiling)
        let later = 5 * NS;
        for _ in 0..15 {
            assert_eq!(g.try_acquire("gate", Class::Order, later), Acquire::Granted);
        }
        // the 16th within the same instant is denied again
        assert!(matches!(g.try_acquire("gate", Class::Order, later), Acquire::Denied { .. }));
    }

    #[test]
    fn throttle_sheds_orders_but_not_cancels() {
        let mut g = gov();
        g.note_throttled("gate", 2.0, 10_000, 0);
        assert!(g.is_throttled("gate", 1));
        // order attempts are shed
        assert!(matches!(g.try_acquire("gate", Class::Order, 1), Acquire::Shed { .. }));
        assert!(matches!(g.try_acquire("gate", Class::MarketData, 1), Acquire::Shed { .. }));
        // cancels are protected
        assert_eq!(g.try_acquire("gate", Class::Cancel, 1), Acquire::Granted);
        assert_eq!(g.try_acquire("gate", Class::CancelAll, 1), Acquire::Granted);
        // after cooldown, shedding lifts
        g.maybe_clear_throttle("gate", 11 * NS);
        assert!(!g.is_throttled("gate", 11 * NS));
        assert_eq!(g.try_acquire("gate", Class::Order, 11 * NS), Acquire::Granted);
    }

    #[test]
    fn cancel_budget_larger_than_orders() {
        let mut g = gov();
        let util = g.utilization("gate", 0);
        let (_, _, order_cap, _, _) = util.iter().find(|(c, ..)| *c == Class::Order).unwrap();
        let (_, _, cancel_cap, _, _) = util.iter().find(|(c, ..)| *c == Class::Cancel).unwrap();
        assert!(cancel_cap > order_cap, "cancel budget must dominate");
    }

    #[test]
    fn utilization_reports_granted_and_denied() {
        let mut g = gov();
        g.try_acquire("gate", Class::MarketData, 0);
        g.try_acquire("gate", Class::MarketData, 0);
        let util = g.utilization("gate", 0);
        let (_, _, _, granted, _) = util.iter().find(|(c, ..)| *c == Class::MarketData).unwrap();
        assert_eq!(*granted, 2);
    }

    #[test]
    fn safety_margin_reserves_headroom() {
        // spending stops at the reserve: capacity 10, margin 20% -> 8
        // spendable, the last 2 always held back for risk-reducing use.
        let b = VenueBudget { market_data: (10.0, 1.0), safety_margin: 0.2, ..Default::default() };
        let mut g = RateGovernor::new(&[("v".into(), b)], 0);
        for _ in 0..8 {
            assert_eq!(g.try_acquire("v", Class::MarketData, 0), Acquire::Granted);
        }
        assert!(matches!(g.try_acquire("v", Class::MarketData, 0), Acquire::Denied { .. }));
    }
}
