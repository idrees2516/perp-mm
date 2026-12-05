//! # Per-venue fee model — tiers, rebates, funding
//!
//! The fee-tier study (v0.7) re-priced ledgers at six maker tiers;
//! this module formalizes that into the structure the trading path
//! and the reconciliation path share:
//!
//! * [`FeeSchedule`] per venue: a **base tier table** (VIP levels by
//!   volume) and an **MM-program tier** (contractual — the sub-0.5
//!   bps tiers are agreements, not volume milestones), plus funding.
//! * [`FeeBook`] resolves (venue, pair, tier-key) → effective
//!   maker/taker rates and answers the two desk questions: *what does
//!   this order cost* and *what tier does this pair need to be
//!   profitable given its edge*.
//! * The [`FeeBook::breakeven_maker_bps`] helper is the
//!   tier_needed_to_profitable logic from the ladder study, available
//!   at runtime.
//!
//! Tier keys follow the study: "desk" (1.5 bps), "vip1" (1.0), "vip2"
//! (0.5), "vip3" (0.25), "zero" (0.0), "rebate" (−0.5).

use std::collections::HashMap;

/// One venue's fee schedule.
#[derive(Clone, Debug)]
pub struct FeeSchedule {
    pub venue: String,
    /// tier-key → (maker fraction, taker fraction). Fractions of
    /// notional, e.g. 0.0002 = 2 bps.
    pub tiers: Vec<(String, f64, f64)>,
    /// Default tier key when a pair has no explicit pin.
    pub default_tier: String,
    /// Funding accrual per 8h (fraction of notional; may be negative).
    pub funding_8h: f64,
    /// True when the venue settles fees in its own token (in-kind).
    pub rebate_in_kind: bool,
}

impl FeeSchedule {
    /// The study's six-tier schedule for a venue with 2 bps desk taker.
    pub fn study_tiers(venue: &str) -> FeeSchedule {
        FeeSchedule {
            venue: venue.to_string(),
            tiers: vec![
                ("desk".into(), 0.00015, 0.0005),
                ("vip1".into(), 0.00010, 0.0005),
                ("vip2".into(), 0.00005, 0.0005),
                ("vip3".into(), 0.000025, 0.0005),
                ("zero".into(), 0.0, 0.0005),
                ("rebate".into(), -0.00005, 0.0005),
            ],
            default_tier: "desk".into(),
            funding_8h: 0.0001,
            rebate_in_kind: false,
        }
    }

    /// **Lighter** — the zero-fee zk-rollup DEX (verified live
    /// 2026-12-05 against mainnet orderBooks: maker "0.0000" /
    /// taker "0.0000" for Standard Accounts). The single public tier
    /// is the venue's ACTUAL fee — no volume milestone, no MM
    /// agreement needed — so any pair whose edge clears zero is
    /// quotable today. (Opt-in Premium/Advanced accounts pay maker
    /// 4.0 / taker 28.0 bps with LIT-staking discounts — strictly
    /// worse for a resting-quote maker, modeled as the `premium`
    /// tier for reference only.)
    pub fn lighter() -> FeeSchedule {
        FeeSchedule {
            venue: "lighter".into(),
            tiers: vec![
                ("standard".into(), 0.0, 0.0),
                ("premium".into(), 0.00004, 0.00028),
            ],
            default_tier: "standard".into(),
            funding_8h: 0.0,
            rebate_in_kind: false,
        }
    }

    /// **Hyperliquid** — the L1 perp DEX's real ladder (verified
    /// 2026-12-05 from hyperliquid.gitbook.io/trading/fees): maker
    /// 1.5 bps at wood (zero 14d volume) falling with volume to
    /// maker 0.0 at platinum, plus the maker program paying rebates
    /// (−0.1…−0.3 bps at 0.5–3% of 14d maker volume share). HYPE
    /// staking cuts both legs another 5–40% (not modeled per-tier —
    /// applied on top at runtime when the stake is known).
    pub fn hyperliquid() -> FeeSchedule {
        FeeSchedule {
            venue: "hyperliquid".into(),
            tiers: vec![
                // key, maker, taker — ascending volume milestones
                ("wood".into(), 0.00015, 0.00045),      // 0 volume
                ("bronze".into(), 0.00012, 0.00040),    // >$5M 14d
                ("silver".into(), 0.00008, 0.00035),    // >$25M 14d
                ("gold".into(), 0.00004, 0.00030),      // >$100M 14d
                ("platinum".into(), 0.0, 0.00028),      // >$500M 14d
                ("diamond".into(), 0.0, 0.00026),        // >$2B 14d
                ("base_rate".into(), 0.0, 0.00024),     // >$7B 14d
                ("mm_rebate1".into(), -0.00001, 0.00045), // maker program: >0.5% of 14d maker volume
                ("mm_rebate2".into(), -0.00002, 0.00045), // >1.5%
                ("mm_rebate3".into(), -0.00003, 0.00045), // >3.0%
            ],
            default_tier: "wood".into(),
            funding_8h: 0.0001, // hourly funding ≈ 0.01%/8h baseline; live per-coin via metaAndAssetCtxs
            rebate_in_kind: false,
        }
    }

    pub fn rate(&self, tier: &str) -> Option<(f64, f64)> {
        self.tiers
            .iter()
            .find(|(k, _, _)| k == tier)
            .map(|(_, m, t)| (*m, *t))
            .or_else(|| self.rate(&self.default_tier))
    }
}

/// Effective fee for an order.
#[derive(Clone, Copy, Debug)]
pub struct EffectiveFee {
    /// Fee in quote units (negative = rebate received).
    pub fee: f64,
    pub maker_fraction: f64,
    pub taker_fraction: f64,
    pub tier: &'static str,
}

/// The book of schedules + per-pair tier pins.
pub struct FeeBook {
    schedules: HashMap<String, FeeSchedule>,
    /// (venue, pair) → tier key override.
    pins: HashMap<(String, String), String>,
}

impl FeeBook {
    pub fn new() -> FeeBook {
        FeeBook { schedules: HashMap::new(), pins: HashMap::new() }
    }

    /// Register a venue schedule.
    pub fn add_schedule(&mut self, s: FeeSchedule) {
        self.schedules.insert(s.venue.clone(), s);
    }

    /// Pin a pair to a tier (the "lower fee tier for pairs/assets"
    /// control — a desk decision per pair, typically after the ladder
    /// study says the pair needs it).
    pub fn pin_tier(&mut self, venue: &str, pair: &str, tier: &str) -> Result<(), String> {
        let sched = self
            .schedules
            .get(venue)
            .ok_or_else(|| format!("no schedule for venue {venue}"))?;
        if !sched.tiers.iter().any(|(k, _, _)| k == tier) {
            return Err(format!("unknown tier {tier} for {venue}"));
        }
        self.pins.insert((venue.to_string(), pair.to_string()), tier.to_string());
        Ok(())
    }

    /// The tier key that applies to (venue, pair).
    pub fn tier_for(&self, venue: &str, pair: &str) -> &str {
        self.pins
            .get(&(venue.to_string(), pair.to_string()))
            .map(|s| s.as_str())
            .unwrap_or_else(|| {
                self.schedules
                    .get(venue)
                    .map(|s| s.default_tier.as_str())
                    .unwrap_or("desk")
            })
    }

    /// Fee for a maker order of `notional` (quote units). Negative
    /// when the tier pays a rebate.
    pub fn maker_fee(&self, venue: &str, pair: &str, notional: f64) -> Option<f64> {
        let tier = self.tier_for(venue, pair);
        let sched = self.schedules.get(venue)?;
        let (maker, _) = sched.rate(tier)?;
        Some(maker * notional)
    }

    /// Fee for a taker order.
    pub fn taker_fee(&self, venue: &str, pair: &str, notional: f64) -> Option<f64> {
        let tier = self.tier_for(venue, pair);
        let sched = self.schedules.get(venue)?;
        let (_, taker) = sched.rate(tier)?;
        Some(taker * notional)
    }

    /// Funding cost for holding `notional` for `hours` (can be
    /// negative = we receive).
    pub fn funding_cost(&self, venue: &str, notional: f64, hours: f64) -> Option<f64> {
        let sched = self.schedules.get(venue)?;
        Some(sched.funding_8h * notional * (hours / 8.0))
    }

    /// Round-trip maker fee in bps (both legs maker).
    pub fn roundtrip_maker_bps(&self, venue: &str, pair: &str) -> Option<f64> {
        let tier = self.tier_for(venue, pair);
        let sched = self.schedules.get(venue)?;
        let (maker, _) = sched.rate(tier)?;
        Some(maker * 2.0 * 1e4)
    }

    /// The desk question answered at runtime: given a pair's quoted
    /// 2σ edge in bps, what maker tier does it need to be profitable
    /// (edge > round-trip fees)? Returns the best (lowest-fee) tier
    /// that does NOT already satisfy (i.e. the tier you must reach),
    /// or None if even the rebate tier is not enough — the pair is
    /// unquotable at any tier and should stay gated.
    pub fn tier_needed_for_edge(&self, venue: &str, _pair: &str, edge_bps: f64) -> Option<String> {
        let sched = self.schedules.get(venue)?;
        // the FIRST (highest-fee, cheapest-to-obtain) tier whose
        // round-trip still fits the edge is the tier you must reach
        for (key, maker, _) in &sched.tiers {
            let rt_bps = maker * 2.0 * 1e4;
            // strict inequality: breakeven is not profitable
            if rt_bps < edge_bps {
                return Some(key.clone());
            }
        }
        None
    }

    /// All schedules (UI).
    pub fn schedules(&self) -> impl Iterator<Item = &FeeSchedule> {
        self.schedules.values()
    }

    /// Pinned pairs (UI).
    pub fn pins(&self) -> &HashMap<(String, String), String> {
        &self.pins
    }
}

impl Default for FeeBook {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book() -> FeeBook {
        let mut b = FeeBook::new();
        b.add_schedule(FeeSchedule::study_tiers("gate"));
        b.add_schedule(FeeSchedule::study_tiers("okx"));
        b
    }

    #[test]
    fn default_tier_is_desk_and_fees_compute() {
        let b = book();
        assert_eq!(b.tier_for("gate", "BTC_USDT"), "desk");
        // 100k notional at 1.5 bps maker = 15
        assert!((b.maker_fee("gate", "BTC_USDT", 100_000.0).unwrap() - 15.0).abs() < 1e-9);
        // taker 5 bps = 50
        assert!((b.taker_fee("gate", "BTC_USDT", 100_000.0).unwrap() - 50.0).abs() < 1e-9);
        assert!((b.roundtrip_maker_bps("gate", "BTC_USDT").unwrap() - 3.0).abs() < 1e-9);
    }

    #[test]
    fn per_pair_tier_pins_lower_fees() {
        let mut b = book();
        b.pin_tier("gate", "AVAX_USDT", "vip2").unwrap();
        assert_eq!(b.tier_for("gate", "AVAX_USDT"), "vip2");
        assert_eq!(b.tier_for("gate", "BTC_USDT"), "desk"); // others unchanged
        // vip2 maker = 0.5 bps → 100k notional = 5
        assert!((b.maker_fee("gate", "AVAX_USDT", 100_000.0).unwrap() - 5.0).abs() < 1e-9);
        // unknown tier rejected
        assert!(b.pin_tier("gate", "BTC_USDT", "vip99").is_err());
        assert!(b.pin_tier("nowhere", "X", "vip2").is_err());
    }

    #[test]
    fn rebate_tier_pays_us() {
        let mut b = book();
        b.pin_tier("okx", "XPDD-USDT", "rebate").unwrap();
        let fee = b.maker_fee("okx", "XPDD-USDT", 100_000.0).unwrap();
        assert!(fee < 0.0, "rebate tier must pay: {fee}");
    }

    #[test]
    fn funding_costs_prorate() {
        let b = book();
        // 0.0001 per 8h on 100k for 4h = 5
        assert!((b.funding_cost("gate", 100_000.0, 4.0).unwrap() - 5.0).abs() < 1e-9);
    }

    #[test]
    fn tier_needed_for_edge_matches_ladder_study() {
        let b = book();
        // 3.1 bps edge fits the desk tier (3.0 bps round-trip)
        assert_eq!(b.tier_needed_for_edge("gate", "p", 3.1).unwrap(), "desk");
        // 2.0 bps edge needs vip2 (1.0 bps round-trip) — desk/vip1 too rich
        assert_eq!(b.tier_needed_for_edge("gate", "p", 2.0).unwrap(), "vip2");
        // 0.8 bps edge: vip3 round-trip 0.5 bps still profitable
        assert_eq!(b.tier_needed_for_edge("gate", "p", 0.8).unwrap(), "vip3");
        // 0.3 bps edge needs the zero tier (0.0 round-trip)
        assert_eq!(b.tier_needed_for_edge("gate", "p", 0.3).unwrap(), "zero");
        // negative edge: unquotable at any tier
        assert!(b.tier_needed_for_edge("gate", "p", -1.0).is_none());
    }
}
