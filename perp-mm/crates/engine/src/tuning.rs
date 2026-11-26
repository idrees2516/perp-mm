//! RL tuning scalars — the control surface the `rl` crate's PPO
//! agent acts on.
//!
//! The agent does NOT re-quote raw prices (research-grounded choice:
//! arXiv:2510.26438's impulse-control framing and the JaxMARL-HFT
//! result that learned MMs act on a decision clock, not every event).
//! It tunes the quoting stack's three multipliers around the safe
//! Avellaneda–Stoikov/GLFT reference already computed by the
//! strategies:
//!
//! * `spread` — multiplies the spread widening channel
//!   (`ctx.markout_mult`, which every strategy already applies).
//! * `skew` — amplifies the inventory signal the strategies use for
//!   the reservation skew and the GLFT taper (`ctx.inventory` /
//!   `unhedged`), not the raw position (risk gating keeps the raw
//!   inventory).
//! * `size` — multiplies the dynamic sizer's `base_lots`.
//!
//! Safety layer: all three are clamped to [`TuningScalars::LIMITS`]
//! (0.5..2.0) at construction AND on every set — the agent physically
//! cannot quote a degenerate book (the constrained-RL "action
//! masking by clamping" of arXiv:2510.04569's recipe, in the
//! multiplicative-parameter space).

/// Tuning multipliers applied by the RL agent (all default 1.0).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuningScalars {
    /// Spread multiplier (clamped 0.5..2.0).
    pub spread: f64,
    /// Inventory-skew amplifier (clamped 0.5..2.0).
    pub skew: f64,
    /// Displayed-size multiplier on `base_lots` (clamped 0.5..2.0).
    pub size: f64,
}

impl TuningScalars {
    /// Hard clamp bounds for every scalar (the safety layer).
    pub const LIMITS: (f64, f64) = (0.5, 2.0);

    pub const NEUTRAL: TuningScalars = TuningScalars { spread: 1.0, skew: 1.0, size: 1.0 };

    pub fn new(spread: f64, skew: f64, size: f64) -> TuningScalars {
        TuningScalars {
            spread: spread.clamp(Self::LIMITS.0, Self::LIMITS.1),
            skew: skew.clamp(Self::LIMITS.0, Self::LIMITS.1),
            size: size.clamp(Self::LIMITS.0, Self::LIMITS.1),
        }
    }

    /// Multiplicative update with clamping (the agent's action effect).
    pub fn scaled(self, spread: f64, skew: f64, size: f64) -> TuningScalars {
        TuningScalars::new(self.spread * spread, self.skew * skew, self.size * size)
    }

    /// Clamp in place (defensive on every set).
    pub fn clamped(&mut self) {
        self.spread = self.spread.clamp(Self::LIMITS.0, Self::LIMITS.1);
        self.skew = self.skew.clamp(Self::LIMITS.0, Self::LIMITS.1);
        self.size = self.size.clamp(Self::LIMITS.0, Self::LIMITS.1);
    }
}

impl Default for TuningScalars {
    fn default() -> Self {
        Self::NEUTRAL
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_on_construction_and_update() {
        let t = TuningScalars::new(10.0, 0.1, 1.0);
        assert_eq!(t.spread, 2.0);
        assert_eq!(t.skew, 0.5);
        // update clamps too
        let t2 = t.scaled(2.0, 2.0, 0.25);
        assert_eq!(t2.spread, 2.0); // would be 4 -> clamped
        assert_eq!(t2.skew, 1.0); // 0.5 (clamped from 0.1) * 2
        assert_eq!(t2.size, 0.5);
    }
}
