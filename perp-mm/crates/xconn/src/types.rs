//! Venue-neutral market-data types + the cross-venue fee economics.

/// One book level (price in quote units, size in the venue's native
/// contract/amount units).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    pub price: f64,
    pub size: f64,
}

/// A normalized order-book snapshot (best-first: bids descending,
/// asks ascending).
#[derive(Clone, Debug)]
pub struct BookSnapshot {
    pub instrument: String,
    pub ts_ms: u64,
    pub bids: Vec<Level>,
    pub asks: Vec<Level>,
}

impl BookSnapshot {
    pub fn best_bid(&self) -> Option<Level> {
        self.bids.first().copied()
    }
    pub fn best_ask(&self) -> Option<Level> {
        self.asks.first().copied()
    }
    /// Mid of the touch.
    pub fn mid(&self) -> Option<f64> {
        match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => Some(0.5 * (b.price + a.price)),
            _ => None,
        }
    }
    /// Touch spread.
    pub fn spread(&self) -> Option<f64> {
        match (self.best_bid(), self.best_ask()) {
            (Some(b), Some(a)) => Some(a.price - b.price),
            _ => None,
        }
    }
    /// Top-of-book imbalance in [0, 1] (size-weighted; > 0.5 = bid
    /// pressure). Feeds the estimator stack / RL state.
    pub fn imbalance(&self) -> Option<f64> {
        let (Some(b), Some(a)) = (self.best_bid(), self.best_ask()) else {
            return None;
        };
        let t = b.size + a.size;
        if t > 0.0 {
            Some(b.size / t)
        } else {
            None
        }
    }
}

/// A normalized trade print.
#[derive(Clone, Debug)]
pub struct Trade {
    pub instrument: String,
    pub ts_ms: u64,
    pub price: f64,
    /// Native amount (contracts / base units).
    pub size: f64,
    /// +1 buy-aggressor, -1 sell-aggressor.
    pub side: f64,
}

/// A normalized ticker.
#[derive(Clone, Debug, Default)]
pub struct Ticker {
    pub instrument: String,
    pub ts_ms: u64,
    pub bid: Option<f64>,
    pub bid_size: Option<f64>,
    pub ask: Option<f64>,
    pub ask_size: Option<f64>,
    pub last: Option<f64>,
    pub mark: Option<f64>,
    pub index: Option<f64>,
    /// Funding rate per interval (venue-native sign convention noted
    /// per client; longs pay when > 0 on Deribit/Derive).
    pub funding_rate: Option<f64>,
    pub volume: Option<f64>,
    pub open_interest: Option<f64>,
}

/// A normalized funding point (Deribit: `interest_8h`/`interest_1h`).
#[derive(Clone, Copy, Debug)]
pub struct FundingPoint {
    pub ts_ms: u64,
    /// Per-8h interest (fraction; positive = longs pay).
    pub interest_8h: f64,
    /// Per-1h interest (fraction).
    pub interest_1h: f64,
    /// Underlying index at the time.
    pub index_price: f64,
}

/// Venue fee economics — VERIFIED schedules only (notes carry the
/// verification status; unverified presets are clearly flagged).
///
/// All fee inputs and outputs are in the quote currency:
/// `fee(premium, notional, is_maker)` is uniform across inverse and
/// linear contracts because for inverse contracts the rate applies to
/// the underlying notional, which is `notional_quote / spot` —
/// multiplying back by spot recovers the quote-currency expression
/// `rate x notional_quote`.
#[derive(Clone, Debug)]
pub struct FeeModel {
    /// Maker fraction of notional.
    pub maker: f64,
    /// Taker fraction of notional.
    pub taker: f64,
    /// Flat maker fee (quote ccy; Derive options $0.5-style base fees).
    pub maker_base: f64,
    /// Flat taker fee (quote ccy).
    pub taker_base: f64,
    /// Cap of the fraction part as a fraction of premium (0 = no cap).
    pub premium_cap: f64,
    /// Verification note (surfaced in reports).
    pub note: &'static str,
}

impl FeeModel {
    /// Deribit BTC/ETH perps — verified live via
    /// `public/get_instrument` (maker_commission / taker_commission),
    /// 2026-11-20: maker 0.015%, taker 0.035% of notional.
    pub fn deribit_perp() -> FeeModel {
        FeeModel {
            maker: 0.00015,
            taker: 0.00035,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.0,
            note: "verified live: public/get_instrument BTC-PERPETUAL 2026-11-20",
        }
    }

    /// Deribit BTC/ETH options — verified live: maker/taker 0.0003 of
    /// underlying notional (capped at 12.5% of premium).
    pub fn deribit_option() -> FeeModel {
        FeeModel {
            maker: 0.0003,
            taker: 0.0003,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.125,
            note: "verified live: public/get_instrument BTC options 2026-11-20 (cap from fee schedule, tier discounts ignored)",
        }
    }

    /// Deribit block-trade commission — verified live: 0.025%.
    pub fn deribit_block() -> FeeModel {
        FeeModel {
            maker: 0.00025,
            taker: 0.00025,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.0,
            note: "verified live: block_trade_commission 2026-11-20",
        }
    }

    /// Derive (ex-Lyra) perp — verified live from instrument metadata
    /// (maker_fee_rate 0.0001, taker_fee_rate 0.0003, base_fee 0.01).
    pub fn derive_perp() -> FeeModel {
        FeeModel {
            maker: 0.0001,
            taker: 0.0003,
            maker_base: 0.0,
            taker_base: 0.01,
            premium_cap: 0.0,
            note: "verified live: public/get_all_instruments BTC-PERP metadata 2026-11-20",
        }
    }

    /// Derive options — per docs.derive.xyz trading-fees: taker $0.5 +
    /// min(0.03% notional, 12.5% premium); maker min(0.01% notional,
    /// 12.5% premium).
    pub fn derive_option() -> FeeModel {
        FeeModel {
            maker: 0.0001,
            taker: 0.0003,
            maker_base: 0.0,
            taker_base: 0.5,
            premium_cap: 0.125,
            note: "from docs.derive.xyz trading-fees (verified against instrument metadata fields)",
        }
    }

    /// Aevo options — per aevo.xyz docs: maker 0.03% / taker 0.05% of
    /// index notional, capped at 12.5% of premium.
    pub fn aevo_option() -> FeeModel {
        FeeModel {
            maker: 0.0003,
            taker: 0.0005,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.125,
            note: "from aevo.xyz docs options-fees (2026-11-20)",
        }
    }

    /// Paradigm RFQ maker economics: makers pay zero platform fees
    /// (taker-side venue fees apply at the underlying venue, e.g.
    /// Deribit block commission).
    pub fn paradigm_maker() -> FeeModel {
        FeeModel::deribit_block()
    }

    /// UNVERIFIED placeholder — confirm against the venue fee page
    /// before relying on it in production economics.
    pub fn unverified_placeholder(maker: f64, taker: f64, note: &'static str) -> FeeModel {
        FeeModel {
            maker,
            taker,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.125,
            note,
        }
    }

    /// Fee in quote currency for one fill.
    pub fn fee(&self, premium: f64, notional: f64, is_maker: bool) -> f64 {
        let (frac, base) = if is_maker {
            (self.maker, self.maker_base)
        } else {
            (self.taker, self.taker_base)
        };
        let mut variable = frac * notional.abs();
        if self.premium_cap > 0.0 && premium.abs() > 0.0 {
            variable = variable.min(self.premium_cap * premium.abs());
        }
        (variable + base).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lv(p: f64, s: f64) -> Level {
        Level { price: p, size: s }
    }

    #[test]
    fn book_mid_spread_imbalance() {
        let b = BookSnapshot {
            instrument: "BTC-PERPETUAL".into(),
            ts_ms: 1,
            bids: vec![lv(61997.0, 120.0), lv(61996.5, 30.0)],
            asks: vec![lv(61997.5, 48980.0), lv(61998.0, 10.0)],
        };
        assert_eq!(b.mid().unwrap(), 61997.25);
        assert_eq!(b.spread().unwrap(), 0.5);
        // 120 / (120 + 48980) = 0.002443991...
        assert!((b.imbalance().unwrap() - 120.0 / 49100.0).abs() < 1e-12);
    }

    #[test]
    fn deribit_perp_fee_matches_schedule() {
        let f = FeeModel::deribit_perp();
        // $10,000 notional round trip: maker + taker = 0.05%
        let maker = f.fee(0.0, 10_000.0, true);
        let taker = f.fee(0.0, 10_000.0, false);
        assert!((maker - 1.5).abs() < 1e-9);
        assert!((taker - 3.5).abs() < 1e-9);
    }

    #[test]
    fn option_fee_cap_binds_on_small_premiums() {
        let f = FeeModel::deribit_option();
        // 1 BTC notional, tiny premium: fraction part = 0.0003 * S,
        // capped at 12.5% of premium
        let fee = f.fee(3.0, 62_000.0, true);
        assert!((fee - 0.375).abs() < 1e-9, "{fee}"); // min(18.6, 0.375)
        // big premium: cap does not bind
        let fee2 = f.fee(500.0, 62_000.0, true);
        assert!((fee2 - 18.6).abs() < 1e-9);
    }

    #[test]
    fn derive_option_base_plus_capped_fraction() {
        let f = FeeModel::derive_option();
        let taker = f.fee(10.0, 62_000.0, false);
        // 0.5 base + min(0.03% * 62000 = 18.6, 12.5% * 10 = 1.25) = 1.75
        assert!((taker - 1.75).abs() < 1e-9, "{taker}");
        let maker = f.fee(10.0, 62_000.0, true);
        // min(0.01% * 62000 = 6.2, 1.25) = 1.25
        assert!((maker - 1.25).abs() < 1e-9, "{maker}");
    }

    #[test]
    fn paradigm_maker_pays_block_rate() {
        let f = FeeModel::paradigm_maker();
        assert_eq!(f.maker, 0.00025);
        assert_eq!(f.maker_base, 0.0);
    }
}
