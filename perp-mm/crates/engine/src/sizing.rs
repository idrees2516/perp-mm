//! Dynamic quote sizing — how many lots to display at each price level.
//!
//! Fixed sizes are the classic desk mistake: a 5-lot quote is twice the
//! risk at 2x volatility, half the margin headroom at 80% utilization,
//! and the wrong side to lean on when inventory is already heavy. The
//! research this engine implements dictates that size must breathe with
//! the state:
//!
//! * **Volatility** — per-lot inventory risk is `(gamma/2) sigma^2` per
//!   unit (Avellaneda-Stoikov 2008; Guant 2017). Equalizing the risk
//!   budget per quote makes displayed size scale `~ 1/sigma_H^2`
//!   (clamped so a vol crush cannot blow the order into venue caps).
//! * **Inventory** — the AS reservation skew and the GLFT ladder both
//!   fade the *adding* side and lean the *unwind* side: long inventory
//!   tapers the bid size and boosts the ask size (and vice versa).
//! * **Per-side toxicity** — Albers et al. (2025): the optimal response
//!   to adverse selection is BOTH wider AND smaller on the toxic side;
//!   price is the first-order control (already implemented as the
//!   spread multiplier), size the second-order one
//!   (`1 / mult^{nu}`, `nu < 1`).
//! * **Funding carry** — Le (2025) funding-aware MM: expected funding
//!   payments over the quoting horizon are a per-lot carry cost on the
//!   side whose post-fill position pays the funding.
//! * **Margin utilization** — SFPM portfolio margin: available capital
//!   throttles new risk linearly between `util_ref` (full size) and
//!   `util_hard` (the risk engine's freeze threshold; sizing floors out
//!   just above zero there so the unwind path keeps depth).
//! * **Queue position** — a displayed lot at a level with a deep queue
//!   ahead has lower fill probability; queue-aware display shrinks the
//!   join size (Whether-or-not the level is crowded is read from the
//!   venue ladder at the touch).
//! * **Ladder depth** — geometric growth of size with level index
//!   (Bergault-Guant pricing ladders).
//!
//! The size is the product of the (clamped) scalars above, rounded to
//! the venue lot conventions (`lot_step`, `min_lots`, `max_lots`).

/// Tunable desk policy for the dynamic sizer.
#[derive(Clone, Debug)]
pub struct SizePolicy {
    /// Desk base size in lots (the risk-budget anchor at reference
    /// conditions: sigma = sigma_ref, flat, clean flow, idle margin).
    pub base_lots: f64,
    /// FIXED desk reference sigma (price units per sqrt(second)) — the
    /// vol the desk sized `base_lots` for. Deliberately NOT the live
    /// process/config sigma: when realized vol doubles against the
    /// desk's chosen risk appetite, size must halve (squared) regardless
    /// of what the simulator's process happens to be.
    pub sigma_ref_per_sec: f64,
    /// Clamp for the volatility scalar (both ends).
    pub vol_clamp: (f64, f64),
    /// Fraction of `q_taper` at which the adding side has fully tapered
    /// to its floor (taper strength).
    pub taper_strength: f64,
    /// Floor for the adding side's inventory scalar.
    pub taper_floor: f64,
    /// Boost ceiling for the unwind side's inventory scalar.
    pub unwind_boost: f64,
    /// Exponent of the toxicity size response (`1/mult^nu`).
    pub tox_exp: f64,
    /// Floor for the toxicity scalar.
    pub tox_floor: f64,
    /// Carry weight: size haircut per unit of adverse expected-funding
    /// fraction over the horizon.
    pub carry_weight: f64,
    /// Floor for the carry scalar.
    pub carry_floor: f64,
    /// Margin utilization with full size / fully throttled.
    pub util_ref: f64,
    pub util_hard: f64,
    /// Floor for the margin scalar (unwind depth stays alive).
    pub margin_floor: f64,
    /// Queue reference in lots (queue ahead equal to this halves size).
    /// Calibrated to the venue's typical touch size (~40 lots resting
    /// at the join level in these books): the scalar then measures
    /// crowding RELATIVE to normal, not a permanent floor.
    pub queue_ref: f64,
    /// Floor for the queue scalar.
    pub queue_floor: f64,
    /// Geometric ladder growth per level index.
    pub depth_growth: f64,
    /// Venue lot conventions.
    pub lot_step: u64,
    pub min_lots: u64,
    pub max_lots: u64,
}

impl Default for SizePolicy {
    fn default() -> SizePolicy {
        SizePolicy {
            base_lots: 5.0,
            sigma_ref_per_sec: 0.02,
            vol_clamp: (0.25, 4.0),
            taper_strength: 0.8,
            taper_floor: 0.15,
            unwind_boost: 2.5,
            tox_exp: 0.7,
            tox_floor: 0.2,
            carry_weight: 400.0,
            carry_floor: 0.3,
            util_ref: 0.5,
            util_hard: 0.9,
            margin_floor: 0.1,
            queue_ref: 20.0,
            queue_floor: 0.25,
            depth_growth: 0.5,
            lot_step: 1,
            min_lots: 1,
            max_lots: 50,
        }
    }
}

/// Live state feeding the sizer (one snapshot per requote).
#[derive(Clone, Debug)]
pub struct SizeInputs {
    /// Horizon-scaled sigma actually used for quoting (price units).
    pub sigma_h: f64,
    /// Horizon-scaled reference sigma (config/venue base).
    pub sigma_ref: f64,
    /// Unhedged combined inventory (signed lots; + long).
    pub q: f64,
    /// Inventory scale at which the taper saturates (lots).
    pub q_taper: f64,
    /// Toxicity spread multiplier on the bid side (1 = clean).
    pub tox_bid: f64,
    /// Toxicity spread multiplier on the ask side (1 = clean).
    pub tox_ask: f64,
    /// Signed funding rate per interval (longs pay when > 0).
    pub funding_rate: f64,
    /// Funding interval (seconds).
    pub funding_interval: f64,
    /// Quoting horizon (seconds).
    pub horizon: f64,
    /// Portfolio-margin utilization in [0, 1].
    pub margin_util: f64,
    /// Queue ahead at the touch join level (lots).
    pub queue_ahead: f64,
}

/// Per-side multiplier decomposition (for observability/UI).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SizeBreakdown {
    pub vol: f64,
    pub inventory: f64,
    pub toxicity: f64,
    pub carry: f64,
    pub margin: f64,
    pub queue: f64,
    pub depth: f64,
    /// Final displayed lots (pre-rounding value).
    pub raw: f64,
    /// Final displayed lots (venue-convention rounded).
    pub lots: u64,
}

/// Which side the size is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SizeSide {
    Bid,
    Ask,
}

impl SizeSide {
    /// +1 for bid (a bid fill buys inventory), -1 for ask.
    fn sign(self) -> f64 {
        match self {
            SizeSide::Bid => 1.0,
            SizeSide::Ask => -1.0,
        }
    }
}

fn clampf(x: f64, lo: f64, hi: f64) -> f64 {
    x.clamp(lo, hi)
}

/// Volatility scalar: equal risk budget per quote (AS per-lot risk
/// `(gamma/2) sigma^2`), so size `~ 1/sigma_h^2`, clamped.
pub fn vol_scalar(sigma_h: f64, sigma_ref: f64, clamp: (f64, f64)) -> f64 {
    let s = sigma_h.max(1e-9);
    let r = sigma_ref.max(1e-9);
    clampf((r / s) * (r / s), clamp.0, clamp.1)
}

/// Inventory scalar for one side: the *adding* side tapers (linear in
/// `|q|/q_taper` down to `taper_floor`), the *unwind* side leans in
/// (up to `unwind_boost`). AS reservation skew / GLFT ladder taper.
pub fn inventory_scalar(
    q: f64,
    q_taper: f64,
    side: SizeSide,
    pol: &SizePolicy,
) -> f64 {
    let scale = q_taper.max(1.0);
    let x = clampf(q.abs() / scale, 0.0, 1.5);
    // this side ADDS inventory when its sign agrees with the position
    // direction the fill would push us toward: a bid fill pushes +q,
    // an ask fill pushes -q.
    let adding = (side.sign() * q) > 0.0;
    if adding {
        clampf(1.0 - pol.taper_strength * x, pol.taper_floor, 1.0)
    } else {
        clampf(1.0 + x, 1.0, pol.unwind_boost)
    }
}

/// Toxicity scalar (Albers 2025): smaller size on the toxic side,
/// `1 / mult^{nu}` floored. Clean side is untouched (mult <= 1 -> 1).
pub fn toxicity_scalar(mult: f64, pol: &SizePolicy) -> f64 {
    let m = mult.max(1.0);
    clampf(m.powf(-pol.tox_exp), pol.tox_floor, 1.0)
}

/// Funding-carry scalar (Le 2025): expected funding paid over the
/// quoting horizon by the position this side would ADD. A bid fill adds
/// a long lot; if longs pay (rate > 0) the bid size is haircut, and
/// symmetrically for asks when shorts pay.
pub fn carry_scalar(
    side: SizeSide,
    funding_rate: f64,
    funding_interval: f64,
    horizon: f64,
    pol: &SizePolicy,
) -> f64 {
    let interval = funding_interval.max(1.0);
    // expected funding fraction accrued over the quoting horizon
    let frac = funding_rate * clampf(horizon / interval, 0.0, 1.0);
    // adverse when the side's post-fill position pays the funding
    let adverse = (side.sign() * funding_rate) > 0.0;
    if adverse {
        clampf(1.0 - pol.carry_weight * frac.abs(), pol.carry_floor, 1.0)
    } else {
        1.0
    }
}

/// Margin scalar: full size below `util_ref`, linear throttle to
/// `margin_floor` at `util_hard` (where the risk engine takes over
/// gating entirely). The floor keeps unwind-side depth alive.
pub fn margin_scalar(util: f64, pol: &SizePolicy) -> f64 {
    let u = clampf(util, 0.0, 1.0);
    let span = (pol.util_hard - pol.util_ref).max(1e-6);
    clampf((pol.util_hard - u) / span, pol.margin_floor, 1.0)
}

/// Queue scalar: the marginal displayed lot at a level with `ahead`
/// lots queued before it fills with probability shrinking in `ahead`;
/// display shrinks proportionally (`q_ref / (q_ref + ahead)`), floored.
pub fn queue_scalar(ahead: f64, pol: &SizePolicy) -> f64 {
    let a = ahead.max(0.0);
    clampf(pol.queue_ref / (pol.queue_ref + a), pol.queue_floor, 1.0)
}

/// Round to the venue lot conventions.
pub fn round_lots(raw: f64, pol: &SizePolicy) -> u64 {
    let step = pol.lot_step.max(1) as f64;
    let min = (pol.min_lots.max(pol.lot_step)) as f64;
    let max = if pol.max_lots >= pol.min_lots.max(pol.lot_step) {
        pol.max_lots as f64
    } else {
        min
    };
    let stepped = (raw.max(0.0) / step).round() * step;
    let clamped = clampf(stepped, min, max);
    clamped as u64
}

/// Full dynamic size for one side and ladder level. Returns the
/// displayed lots and the multiplier decomposition.
pub fn dynamic_size(
    inp: &SizeInputs,
    pol: &SizePolicy,
    side: SizeSide,
    level: usize,
) -> (u64, SizeBreakdown) {
    let vol = vol_scalar(inp.sigma_h, inp.sigma_ref, pol.vol_clamp);
    let inv = inventory_scalar(inp.q, inp.q_taper, side, pol);
    let tox = toxicity_scalar(if side == SizeSide::Bid { inp.tox_bid } else { inp.tox_ask }, pol);
    let car = carry_scalar(side, inp.funding_rate, inp.funding_interval, inp.horizon, pol);
    let mgn = margin_scalar(inp.margin_util, pol);
    // queue awareness applies at the touch (level 0); deeper levels
    // sit away from the crowd and are quoted at full display.
    let que = if level == 0 {
        queue_scalar(inp.queue_ahead, pol)
    } else {
        1.0
    };
    let dep = 1.0 + pol.depth_growth * level as f64;
    let raw = pol.base_lots * vol * inv * tox * car * mgn * que * dep;
    let lots = round_lots(raw, pol);
    (
        lots,
        SizeBreakdown {
            vol,
            inventory: inv,
            toxicity: tox,
            carry: car,
            margin: mgn,
            queue: que,
            depth: dep,
            raw,
            lots,
        },
    )
}

/// Convenience: dynamic size for a single-level quote pair.
pub fn dynamic_pair(
    inp: &SizeInputs,
    pol: &SizePolicy,
) -> (u64, SizeBreakdown, u64, SizeBreakdown) {
    let (b, bb) = dynamic_size(inp, pol, SizeSide::Bid, 0);
    let (a, ba) = dynamic_size(inp, pol, SizeSide::Ask, 0);
    (b, bb, a, ba)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_inputs() -> SizeInputs {
        SizeInputs {
            sigma_h: 1.0,
            sigma_ref: 1.0,
            q: 0.0,
            q_taper: 10.0,
            tox_bid: 1.0,
            tox_ask: 1.0,
            funding_rate: 0.0,
            funding_interval: 28_800.0,
            horizon: 60.0,
            margin_util: 0.0,
            queue_ahead: 0.0,
        }
    }

    #[test]
    fn flat_clean_idle_matches_base() {
        let (b, bb) = dynamic_size(&base_inputs(), &SizePolicy::default(), SizeSide::Bid, 0);
        assert_eq!(b, 5);
        assert!((bb.raw - 5.0).abs() < 1e-9);
    }

    #[test]
    fn vol_doubles_size_at_half_sigma_only_quadratically_clamped() {
        let mut i = base_inputs();
        i.sigma_h = 0.5; // half the vol -> 4x size (1/sigma^2)
        let (s, _) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Bid, 0);
        assert_eq!(s, 20);
        i.sigma_h = 0.25; // 16x raw -> clamped at 4x
        let (s, bb) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Bid, 0);
        assert_eq!(s, 20);
        assert!((bb.vol - 4.0).abs() < 1e-9);
        i.sigma_h = 3.0; // 9x smaller -> clamped at 0.25
        let (s, bb) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Bid, 0);
        assert_eq!(s, 1); // 5 * 0.25 = 1.25 -> rounds to 1
        assert!((bb.vol - 0.25).abs() < 1e-9);
    }

    #[test]
    fn inventory_tapers_adding_side_boosts_unwind_side() {
        let mut i = base_inputs();
        i.q = 8.0; // long 8 of 10 taper lots
        let (bid, bb) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Bid, 0);
        let (ask, ba) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Ask, 0);
        // adding side (bid, since q>0): 1 - 0.8*0.8 = 0.36
        assert!((bb.inventory - 0.36).abs() < 1e-9, "{}", bb.inventory);
        assert_eq!(bid, 2); // 5 * 0.36 = 1.8 -> 2
                            // unwind side (ask): 1 + 0.8 = 1.8
        assert!((ba.inventory - 1.8).abs() < 1e-9, "{}", ba.inventory);
        assert_eq!(ask, 9); // 5 * 1.8 = 9
                            // reversed position flips the roles
        i.q = -8.0;
        let (bid2, bb2) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Bid, 0);
        let (ask2, ba2) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Ask, 0);
        assert!((bb2.inventory - 1.8).abs() < 1e-9);
        assert!((ba2.inventory - 0.36).abs() < 1e-9);
        assert_eq!(bid2, 9);
        assert_eq!(ask2, 2);
    }

    #[test]
    fn toxicity_shrinks_only_the_toxic_side() {
        let mut i = base_inputs();
        i.tox_ask = 2.0; // ask flow toxic (mult 2)
        let (_, bb) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Bid, 0);
        let (_, ba) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Ask, 0);
        assert!((bb.toxicity - 1.0).abs() < 1e-9);
        // 2^{-0.7} = 0.615...
        assert!((ba.toxicity - 2.0f64.powf(-0.7)).abs() < 1e-9);
        assert_eq!(ba.lots, 3); // 5 * 0.615 = 3.08 -> 3
                                // extreme toxicity floors at 0.2
        i.tox_ask = 100.0;
        let (_, ba) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Ask, 0);
        assert!((ba.toxicity - 0.2).abs() < 1e-9);
    }

    #[test]
    fn funding_carry_haircuts_the_paying_side() {
        let mut i = base_inputs();
        // funding interval == horizon: full rate accrues over the horizon
        i.funding_interval = i.horizon;
        i.funding_rate = 0.0005; // longs pay 5bp/interval
        let (_, bb) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Bid, 0);
        let (_, ba) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Ask, 0);
        // bid adds a long lot which pays: 1 - 400*0.0005 = 0.8
        assert!((bb.carry - 0.8).abs() < 1e-9, "{}", bb.carry);
        assert!((ba.carry - 1.0).abs() < 1e-9);
        // negative rate (shorts pay) flips the side
        i.funding_rate = -0.0005;
        let (_, bb) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Bid, 0);
        let (_, ba) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Ask, 0);
        assert!((bb.carry - 1.0).abs() < 1e-9);
        assert!((ba.carry - 0.8).abs() < 1e-9);
        // huge rate floors at 0.3
        i.funding_rate = 0.05;
        let (_, bb) = dynamic_size(&i, &SizePolicy::default(), SizeSide::Bid, 0);
        assert!((bb.carry - 0.3).abs() < 1e-9);
    }

    #[test]
    fn margin_throttles_between_ref_and_hard() {
        let pol = SizePolicy::default();
        let mut i = base_inputs();
        i.margin_util = 0.3;
        assert!((margin_scalar(0.3, &pol) - 1.0).abs() < 1e-9);
        i.margin_util = 0.7;
        // (0.9-0.7)/(0.9-0.5) = 0.5
        assert!((margin_scalar(0.7, &pol) - 0.5).abs() < 1e-9);
        i.margin_util = 0.95;
        assert!((margin_scalar(0.95, &pol) - pol.margin_floor).abs() < 1e-9);
        let (s, bm) = dynamic_size(&i, &pol, SizeSide::Bid, 0);
        assert_eq!(s, 1); // 5 * 0.1 = 0.5 -> floor min_lots=1
        assert!((bm.margin - 0.1).abs() < 1e-9);
    }

    #[test]
    fn queue_shrinks_display_at_crowded_touch() {
        let pol = SizePolicy::default();
        assert_eq!(pol.queue_ref, 20.0);
        let mut i = base_inputs();
        i.queue_ahead = 20.0; // queue_ref ahead -> half
        assert!((queue_scalar(20.0, &pol) - 0.5).abs() < 1e-9);
        let (s, bq) = dynamic_size(&i, &pol, SizeSide::Bid, 0);
        assert_eq!(s, 3); // 5 * 0.5 = 2.5 -> rounds to 3
        assert!((bq.queue - 0.5).abs() < 1e-9);
        // deep queue floors at 0.25; deeper ladder levels ignore queue
        i.queue_ahead = 1000.0;
        let (s0, bq0) = dynamic_size(&i, &pol, SizeSide::Bid, 0);
        let (s2, bq2) = dynamic_size(&i, &pol, SizeSide::Bid, 2);
        assert_eq!(s0, 1); // 5*0.25=1.25 -> 1
        assert!((bq0.queue - 0.25).abs() < 1e-9);
        assert!((bq2.queue - 1.0).abs() < 1e-9);
        assert_eq!(s2, 10); // 5 * (1+0.5*2) = 10
    }

    #[test]
    fn ladder_depth_grows_geometrically() {
        let i = base_inputs();
        let pol = SizePolicy::default();
        let sizes: Vec<u64> = (0..4)
            .map(|l| dynamic_size(&i, &pol, SizeSide::Bid, l).0)
            .collect();
        assert_eq!(sizes, vec![5, 8, 10, 13]); // 5, 7.5, 10, 12.5 rounded
    }

    #[test]
    fn lot_conventions_round_and_clamp() {
        let mut pol = SizePolicy::default();
        pol.lot_step = 5;
        pol.min_lots = 5;
        pol.max_lots = 40;
        assert_eq!(round_lots(12.0, &pol), 10);
        assert_eq!(round_lots(3.0, &pol), 5); // min floor
        assert_eq!(round_lots(100.0, &pol), 40); // max cap
        pol.lot_step = 10;
        assert_eq!(round_lots(14.0, &pol), 10);
        assert_eq!(round_lots(16.0, &pol), 20);
    }

    #[test]
    fn combined_stress_shrinks_hard_but_never_dies() {
        // vol triple, full inventory, toxic flow, hot margin, crowded
        // touch — all adverse at once: size collapses toward min but
        // never zero (the unwind path keeps depth alive).
        let mut i = base_inputs();
        i.sigma_h = 2.0;
        i.q = 9.0;
        i.tox_bid = 3.0;
        i.funding_rate = 0.002;
        i.funding_interval = i.horizon;
        i.margin_util = 0.88;
        i.queue_ahead = 20.0;
        let pol = SizePolicy::default();
        let (bid, bb) = dynamic_size(&i, &pol, SizeSide::Bid, 0);
        assert_eq!(bid, 1);
        assert!(bb.raw < 1.0);
        // and the unwind side keeps its inventory boost visible (the
        // scalars never zero: displayed size floors at min_lots = 1,
        // so the unwind path always retains depth)
        let (ask, ba) = dynamic_size(&i, &pol, SizeSide::Ask, 0);
        assert!(ask >= 1, "unwind ask {}", ask);
        assert!(ba.inventory > 1.0);
        assert!(ba.carry >= 1.0 - 1e-9); // ask shorts receive funding here
        assert!(ba.raw > bb.raw);
    }

    #[test]
    fn pair_helper_returns_both_sides() {
        let i = base_inputs();
        let pol = SizePolicy::default();
        let (b, bb, a, ba) = dynamic_pair(&i, &pol);
        assert_eq!(b, 5);
        assert_eq!(a, 5);
        assert!((bb.raw - 5.0).abs() < 1e-9);
        assert!((ba.raw - 5.0).abs() < 1e-9);
    }
}
