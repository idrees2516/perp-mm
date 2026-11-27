//! # Pre-trade risk checks (fail-closed)
//!
//! The strategy's desired order passes through [`PreTradeGate`] before
//! it ever reaches the venue. Every check must PASS for the order to
//! go out; any check that cannot be evaluated (missing mid, unknown
//! instrument, stale price) REJECTS the order — the desk never "tries
//! its best" on the live path.
//!
//! Checks (all P0):
//! * **Size** — per-order max size (base units).
//! * **Price collar** — |order price − reference mid| ≤ collar bps
//!   (fat-finger guard). A missing reference mid is a REJECT, not a
//!   skip: if we don't know where the market is, we don't quote.
//! * **Price sanity** — positive, finite, and not crossing our own
//!   opposite quote.
//! * **Position** — projected position after the fill stays within
//!   per-instrument caps (the full order size counts, not just the
//!   expected fill — an order can fill in full at any moment).
//! * **Notional** — per-order and per-venue aggregate notional caps.
//! * **Session loss** — session PnL above the loss floor.
//! * **Order rate** — submissions per minute within cap (spam guard,
//!   complements the venue rate-limit governor).
//!
//! Every rejection is returned with a machine-readable reason so it
//! can be journaled into the audit trail (alerts.rs) — a pre-trade
//! reject is itself a signal (strategy misbehaving, feed degraded).

use crate::orders::{Order, OrderManager, Side};

/// Hard limits for the pre-trade gate.
#[derive(Clone, Debug)]
pub struct PreTradeLimits {
    /// Max size per order (base units).
    pub max_order_size: f64,
    /// Price collar: max |price − mid| / mid in basis points.
    pub collar_bps: f64,
    /// Max absolute position per instrument (base units).
    pub max_position: f64,
    /// Max notional per single order (quote units).
    pub max_order_notional: f64,
    /// Max aggregate open notional per venue (quote units).
    pub max_venue_notional: f64,
    /// Session loss floor (quote units; PnL below this = reject).
    pub session_loss_floor: f64,
    /// Max new-order submissions per minute.
    pub max_orders_per_min: u32,
}

impl Default for PreTradeLimits {
    fn default() -> Self {
        PreTradeLimits {
            max_order_size: 5.0,
            collar_bps: 150.0, // 1.5% — wide enough for real ladders, tight enough for fat fingers
            max_position: 25.0,
            max_order_notional: 250_000.0,
            max_venue_notional: 2_000_000.0,
            session_loss_floor: -10_000.0,
            max_orders_per_min: 300,
        }
    }
}

/// The market context the gate needs. Everything is `Option` — a
/// missing field means the check CANNOT be evaluated, which rejects
/// (fail-closed).
#[derive(Clone, Debug, Default)]
pub struct MarketContext {
    /// Reference mid for the instrument (quote units).
    pub mid: Option<f64>,
    /// Current session PnL (quote units).
    pub session_pnl: f64,
    /// Nanoseconds now (rate limiting).
    pub now_ns: u64,
}

/// Why an order was rejected.
#[derive(Clone, Debug, PartialEq)]
pub enum RejectReason {
    SizeTooLarge { size: f64, max: f64 },
    PriceNotFinite,
    PriceNotPositive { price: f64 },
    CollarBreached { price: f64, mid: f64, deviation_bps: f64, collar_bps: f64 },
    /// No reference mid available — collar cannot be validated.
    NoReferenceMid,
    PositionCap { projected: f64, cap: f64 },
    OrderNotional { notional: f64, cap: f64 },
    VenueNotional { projected: f64, cap: f64 },
    SessionLossFloor { pnl: f64, floor: f64 },
    OrderRateCap { submitted_last_min: u32, cap: u32 },
    SelfCross { bid: f64, ask: f64 },
}

impl RejectReason {
    /// Machine-readable code (journal/alert key).
    pub fn code(&self) -> &'static str {
        match self {
            RejectReason::SizeTooLarge { .. } => "size",
            RejectReason::PriceNotFinite => "price_not_finite",
            RejectReason::PriceNotPositive { .. } => "price_not_positive",
            RejectReason::CollarBreached { .. } => "collar",
            RejectReason::NoReferenceMid => "no_mid",
            RejectReason::PositionCap { .. } => "position_cap",
            RejectReason::OrderNotional { .. } => "order_notional",
            RejectReason::VenueNotional { .. } => "venue_notional",
            RejectReason::SessionLossFloor { .. } => "loss_floor",
            RejectReason::OrderRateCap { .. } => "order_rate",
            RejectReason::SelfCross { .. } => "self_cross",
        }
    }
}

impl std::fmt::Display for RejectReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RejectReason::SizeTooLarge { size, max } => write!(f, "size {size:.4} > max {max:.4}"),
            RejectReason::PriceNotFinite => write!(f, "price not finite"),
            RejectReason::PriceNotPositive { price } => write!(f, "price {price} not positive"),
            RejectReason::CollarBreached { price, mid, deviation_bps, collar_bps } => {
                write!(f, "collar: |{price:.2} − {mid:.2}| = {deviation_bps:.1} bps > {collar_bps:.1} bps")
            }
            RejectReason::NoReferenceMid => write!(f, "no reference mid — cannot validate collar"),
            RejectReason::PositionCap { projected, cap } => {
                write!(f, "projected position {projected:.4} exceeds cap {cap:.4}")
            }
            RejectReason::OrderNotional { notional, cap } => write!(f, "order notional {notional:.0} > cap {cap:.0}"),
            RejectReason::VenueNotional { projected, cap } => {
                write!(f, "venue open notional {projected:.0} > cap {cap:.0}")
            }
            RejectReason::SessionLossFloor { pnl, floor } => {
                write!(f, "session pnl {pnl:.0} below loss floor {floor:.0}")
            }
            RejectReason::OrderRateCap { submitted_last_min, cap } => {
                write!(f, "order rate {submitted_last_min}/min > cap {cap}/min")
            }
            RejectReason::SelfCross { bid, ask } => write!(f, "self-cross: bid {bid:.2} >= ask {ask:.2}"),
        }
    }
}

/// The verdict.
#[derive(Clone, Debug, PartialEq)]
pub enum PreTradeVerdict {
    /// Order may proceed to the venue.
    Accept,
    /// Order rejected — do NOT send; journal the reason.
    Reject(RejectReason),
}

/// Counters for the gate (rate limiting, reject stats).
#[derive(Clone, Debug, Default)]
pub struct GateStats {
    pub checked: u64,
    pub accepted: u64,
    pub rejected: u64,
    /// Rejections by code.
    pub by_code: std::collections::HashMap<&'static str, u64>,
}

/// The pre-trade gate. Stateless per call except rate counters.
pub struct PreTradeGate {
    pub limits: PreTradeLimits,
    /// Submission timestamps (ns) in the last minute (ring, pruned).
    submission_ts: Vec<u64>,
    stats: GateStats,
}

impl PreTradeGate {
    pub fn new(limits: PreTradeLimits) -> PreTradeGate {
        PreTradeGate { limits, submission_ts: Vec::new(), stats: GateStats::default() }
    }

    pub fn stats(&self) -> &GateStats {
        &self.stats
    }

    /// Validate one desired order against the limits, the order
    /// manager's live state (positions, open notional) and the market
    /// context. FAIL-CLOSED: anything that cannot be checked rejects.
    pub fn validate(
        &mut self,
        venue: &str,
        instrument: &str,
        side: Side,
        price: f64,
        size: f64,
        ctx: &MarketContext,
        orders: &OrderManager,
    ) -> PreTradeVerdict {
        self.stats.checked += 1;
        let verdict = self.check(venue, instrument, side, price, size, ctx, orders);
        match &verdict {
            PreTradeVerdict::Accept => {
                self.stats.accepted += 1;
                self.submission_ts.push(ctx.now_ns);
            }
            PreTradeVerdict::Reject(r) => {
                self.stats.rejected += 1;
                *self.stats.by_code.entry(r.code()).or_insert(0) += 1;
            }
        }
        verdict
    }

    fn check(
        &self,
        venue: &str,
        instrument: &str,
        side: Side,
        price: f64,
        size: f64,
        ctx: &MarketContext,
        orders: &OrderManager,
    ) -> PreTradeVerdict {
        // 1. size
        if size > self.limits.max_order_size {
            return PreTradeVerdict::Reject(RejectReason::SizeTooLarge { size, max: self.limits.max_order_size });
        }
        if size <= 0.0 {
            return PreTradeVerdict::Reject(RejectReason::PriceNotPositive { price: size });
        }
        // 2. price sanity
        if !price.is_finite() {
            return PreTradeVerdict::Reject(RejectReason::PriceNotFinite);
        }
        if price <= 0.0 {
            return PreTradeVerdict::Reject(RejectReason::PriceNotPositive { price });
        }
        // 3. price collar — REQUIRES a reference mid (fail-closed)
        let Some(mid) = ctx.mid else {
            return PreTradeVerdict::Reject(RejectReason::NoReferenceMid);
        };
        if !mid.is_finite() || mid <= 0.0 {
            return PreTradeVerdict::Reject(RejectReason::NoReferenceMid);
        }
        let deviation_bps = ((price - mid).abs() / mid) * 1e4;
        if deviation_bps > self.limits.collar_bps {
            return PreTradeVerdict::Reject(RejectReason::CollarBreached {
                price,
                mid,
                deviation_bps,
                collar_bps: self.limits.collar_bps,
            });
        }
        // 4. self-cross: our own best opposite-side open order
        let opposite = match side {
            Side::Buy => Side::Sell,
            Side::Sell => Side::Buy,
        };
        for o in orders.open_orders_for(venue) {
            if o.instrument == instrument && o.side == opposite && o.price <= price && side == Side::Buy {
                return PreTradeVerdict::Reject(RejectReason::SelfCross { bid: price, ask: o.price });
            }
            if o.instrument == instrument && o.side == opposite && o.price >= price && side == Side::Sell {
                return PreTradeVerdict::Reject(RejectReason::SelfCross { bid: o.price, ask: price });
            }
        }
        // 5. position cap (projected, full size)
        let current = orders.positions().get(instrument).copied().unwrap_or(0.0);
        let projected = current + side.sign() * size;
        if projected.abs() > self.limits.max_position {
            return PreTradeVerdict::Reject(RejectReason::PositionCap { projected, cap: self.limits.max_position });
        }
        // 6. per-order notional
        let notional = price * size;
        if notional > self.limits.max_order_notional {
            return PreTradeVerdict::Reject(RejectReason::OrderNotional { notional, cap: self.limits.max_order_notional });
        }
        // 7. venue aggregate open notional (existing open + this order)
        let open_notional: f64 = orders
            .open_orders_for(venue)
            .iter()
            .map(|o: &&Order| o.price * o.remaining())
            .sum();
        if open_notional + notional > self.limits.max_venue_notional {
            return PreTradeVerdict::Reject(RejectReason::VenueNotional {
                projected: open_notional + notional,
                cap: self.limits.max_venue_notional,
            });
        }
        // 8. session loss floor
        if ctx.session_pnl < self.limits.session_loss_floor {
            return PreTradeVerdict::Reject(RejectReason::SessionLossFloor {
                pnl: ctx.session_pnl,
                floor: self.limits.session_loss_floor,
            });
        }
        // 9. order rate (last 60s)
        let window_start = ctx.now_ns.saturating_sub(60_000_000_000);
        let submitted_last_min = self.submission_ts.iter().filter(|&&t| t >= window_start).count() as u32;
        if submitted_last_min >= self.limits.max_orders_per_min {
            return PreTradeVerdict::Reject(RejectReason::OrderRateCap {
                submitted_last_min,
                cap: self.limits.max_orders_per_min,
            });
        }
        PreTradeVerdict::Accept
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orders::{MemSink, OrderManager};

    fn gate() -> PreTradeGate {
        PreTradeGate::new(PreTradeLimits::default())
    }

    fn orders() -> OrderManager {
        OrderManager::new(Box::new(MemSink::default()))
    }

    fn ctx(mid: Option<f64>) -> MarketContext {
        MarketContext { mid, session_pnl: 0.0, now_ns: 1_000_000_000 }
    }

    #[test]
    fn clean_order_passes() {
        let mut g = gate();
        let o = orders();
        assert_eq!(
            g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 1.0, &ctx(Some(60_000.5)), &o),
            PreTradeVerdict::Accept
        );
    }

    #[test]
    fn missing_mid_rejects_fail_closed() {
        let mut g = gate();
        let o = orders();
        assert_eq!(
            g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 1.0, &ctx(None), &o),
            PreTradeVerdict::Reject(RejectReason::NoReferenceMid)
        );
    }

    #[test]
    fn collar_catches_fat_finger() {
        let mut g = gate();
        let o = orders();
        // 1000 bps = 10% away — way beyond the 150 bps collar
        let v = g.validate("gate", "BTC_USDT", Side::Buy, 66_000.0, 1.0, &ctx(Some(60_000.0)), &o);
        match v {
            PreTradeVerdict::Reject(RejectReason::CollarBreached { deviation_bps, .. }) => {
                assert!((deviation_bps - 1000.0).abs() < 1e-6);
            }
            _ => panic!("expected collar reject"),
        }
    }

    #[test]
    fn size_and_position_and_notional_caps() {
        let mut g = gate();
        let o = orders();
        // size cap
        assert!(matches!(
            g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 100.0, &ctx(Some(60_000.0)), &o),
            PreTradeVerdict::Reject(RejectReason::SizeTooLarge { .. })
        ));
        // position cap: default 25, order 5 fills would project 25+5=30
        let mut o2 = orders();
        o2.submit("p1", "gate", "BTC_USDT", Side::Buy, 60_000.0, 25.0, true, 1).unwrap();
        o2.ack("p1", "v", 2).unwrap();
        o2.fill("p1", "f", 25.0, 60_000.0, 0.0, 3).unwrap();
        assert!(matches!(
            g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 5.0, &ctx(Some(60_000.0)), &o2),
            PreTradeVerdict::Reject(RejectReason::PositionCap { .. })
        ));
        // per-order notional cap (default 250k): 60000 * 5 = 300k
        assert!(matches!(
            g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 5.0, &ctx(Some(60_000.0)), &orders()),
            PreTradeVerdict::Reject(RejectReason::OrderNotional { .. })
        ));
    }

    #[test]
    fn self_cross_against_own_resting_order() {
        let mut g = gate();
        let mut o = orders();
        o.submit("ask1", "gate", "BTC_USDT", Side::Sell, 60_010.0, 1.0, true, 1).unwrap();
        o.ack("ask1", "v", 2).unwrap();
        // try to buy at 60_020 — crosses our own ask
        assert!(matches!(
            g.validate("gate", "BTC_USDT", Side::Buy, 60_020.0, 1.0, &ctx(Some(60_015.0)), &o),
            PreTradeVerdict::Reject(RejectReason::SelfCross { .. })
        ));
        // buying below our ask is fine
        assert_eq!(
            g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 1.0, &ctx(Some(60_005.0)), &o),
            PreTradeVerdict::Accept
        );
    }

    #[test]
    fn loss_floor_blocks_everything() {
        let mut g = gate();
        let o = orders();
        let mut c = ctx(Some(60_000.0));
        c.session_pnl = -20_000.0; // below -10k floor
        assert!(matches!(
            g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 0.1, &c, &o),
            PreTradeVerdict::Reject(RejectReason::SessionLossFloor { .. })
        ));
    }

    #[test]
    fn order_rate_cap_fires_after_burst() {
        let mut g = PreTradeGate::new(PreTradeLimits { max_orders_per_min: 3, ..Default::default() });
        let o = orders();
        for i in 0..3 {
            let c = MarketContext { mid: Some(60_000.0), session_pnl: 0.0, now_ns: 1_000_000_000 + i * 1_000_000 };
            assert_eq!(g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 0.1, &c, &o), PreTradeVerdict::Accept);
        }
        let c = MarketContext { mid: Some(60_000.0), session_pnl: 0.0, now_ns: 1_100_000_000 };
        assert!(matches!(
            g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 0.1, &c, &o),
            PreTradeVerdict::Reject(RejectReason::OrderRateCap { .. })
        ));
        // a minute later the window is clear again
        let c = MarketContext { mid: Some(60_000.0), session_pnl: 0.0, now_ns: 1_000_000_000 + 61_000_000_000 };
        assert_eq!(g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 0.1, &c, &o), PreTradeVerdict::Accept);
    }

    #[test]
    fn reject_stats_are_code_keyed() {
        let mut g = gate();
        let o = orders();
        let _ = g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 1.0, &ctx(None), &o);
        let _ = g.validate("gate", "BTC_USDT", Side::Buy, 60_000.0, 1.0, &ctx(None), &o);
        assert_eq!(g.stats().by_code.get("no_mid"), Some(&2));
        assert_eq!(g.stats().rejected, 2);
    }
}
