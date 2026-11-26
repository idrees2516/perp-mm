#![forbid(unsafe_code)]
//! # rl — reinforcement-learning tuning for the market-making engine
//!
//! A from-scratch PPO stack (zero dependencies, same discipline as the
//! rest of the workspace) implementing the current research recipe
//! for RL-tuned market making (survey: 2024-26 arXiv line — see
//! RESEARCH.md for the paper-to-code map):
//!
//! 1. **PPO with a discrete action space over parameter multipliers**
//!    (spread/skew/size deltas around the safe AS/GLFT reference),
//!    acting on a **decision clock** every N venue steps, not per event
//!    (impulse-control framing, arXiv:2510.26438).
//! 2. **State = the estimator stack's own features** (vol regime,
//!    imbalance, inventory, spread, OFI, micro-price displacement,
//!    jump flag, time left) — the venue-driven state that matters, not
//!    raw prices.
//! 3. **Reward = ΔPnL − ζ·(I/q_max)² − η·(I_T/q_max)²·1_terminal**
//!    (the consensus quadratic-inventory + terminal-liquidation
//!    objective, arXiv:2510.25929; configurable).
//! 4. **Safety layer = hard clamped multipliers** (0.5..2.0) — the
//!    agent physically cannot quote a degenerate book; plus the risk
//!    engine's own inventory gates keep operating on the RAW position.
//! 5. **GAE(λ) advantages, clipped objective (0.2), entropy bonus,
//!    value head, Adam with global-norm grad clipping** — the
//!    standard stable setup.
//!
//! The trainer lives in [`ppo`], the net in [`mlp`] (manual backprop
//! through the affine layers in [`mat`]), the environment in
//! [`env`] (`TuneEnv` wraps the engine's own `MarketMaker`).
//!
//! Example: `cargo run --release -p rl --example train_mm` — trains on
//! a venue calibrated to REAL Deribit BTC-PERPETUAL data (realized
//! vol from 80,000 live trades, real funding rates, verified fee
//! schedule) and evaluates on held-out seeds + a rough-vol stress
//! regime.
//!
//! Laya-guided training: `cargo run --release -p rl --example
//! laya_guided` (the System-1 decision model wired into the loop).
//!
//! Tape execution: `cargo run --release -p rl --example rl_execution` —
//! PPO+/guided/SAC tuned ON the real tape, gated on held-out PnL, then
//! taking trades with the full per-trade ledger.

pub mod mat;
pub mod mlp;
pub mod ppo;
pub mod env;
pub mod guided;
pub mod taps;
pub mod sac;
pub mod exec;

pub use env::{action_effect, EpisodeStats, Env, RewardCfg, TuneEnv, N_ACTIONS};
pub use exec::{ExecRunStats, TapeExecCfg, TapeExecEnv, TapeFeatures};
pub use guided::{GuidedCfg, GuidedStats, LayaGuidedEnv};
pub use mlp::{ActorCritic, Fwd, Nets};
pub use ppo::{gae, IterStat, PpoConfig, PpoTrainer};
pub use taps::{
    argmax_pnl, continual_on_taps, hindsight_action_pnls, ladder_quote_fills, load_perp_bars,
    samples_from_tape, train_on_taps, Bar, ContinualCfg, ContinualOutcome, HindsightCfg,
    HindsightPnl, TapDataset, TapSample, TapTrainCfg, TapTrainOutcome,
};
pub use sac::{Replay, SacConfig, SacStat, SacTrainer};

#[cfg(test)]
mod tests {
    use super::*;
    use micro::Rng;

    /// End-to-end sanity: PPO improves returns on a toy env where the
    /// optimal action depends on the observation (validate the whole
    /// trainer/net/backprop stack before trusting it on the MM env).
    #[test]
    fn ppo_learns_a_state_dependent_policy() {
        // Env: obs = [t] in [0,1); 3 actions; reward = 1 if action
        // matches round(2*t) else 0; episode = 16 steps.
        struct ToyEnv { t: f64, steps: usize }
        impl Env for ToyEnv {
            fn obs_dim(&self) -> usize { 1 }
            fn n_actions(&self) -> usize { 3 }
            fn reset(&mut self, rng: &mut Rng) -> Vec<f64> {
                self.t = rng.uniform();
                self.steps = 0;
                vec![self.t]
            }
            fn step(&mut self, action: usize, rng: &mut Rng) -> (Vec<f64>, f64, bool) {
                let target = (self.t * 2.999) as usize;
                let r = if action == target { 1.0 } else { -0.2 };
                self.t = rng.uniform();
                self.steps += 1;
                (vec![self.t], r, self.steps >= 16)
            }
        }
        let mut rng = Rng::new(1234);
        let ac = ActorCritic::new(Nets { obs: 1, hidden: 16, actions: 3 }, &mut rng);
        let cfg = PpoConfig { lr: 8.0e-3, ent_coef: 0.02, epochs: 4, minibatch: 32, kl_target: 0.3, anneal_lr_frac: 1.0, anneal_ent_frac: 1.0, ..Default::default() };
        let mut tr = PpoTrainer::new(ac, cfg);
        let mut env = ToyEnv { t: 0.5, steps: 0 };
        let stats = tr.train(&mut env, &mut rng, 25, 8);
        // mean episode return must rise substantially (max = 16)
        let first = stats[0].mean_return;
        let last = stats[stats.len() - 1].mean_return;
        assert!(
            last > first + 3.0,
            "PPO should learn the state-dependent mapping: first={first:.2} last={last:.2}"
        );
        assert!(last > 5.0, "should approach the optimum (>=5 of 16): {last:.2}");
        // policy should now be decisive on a probe observation
        let f = tr.ac.forward(&[0.05]);
        assert!(f.probs[0] > 0.6, "probe t=0.05 should pick action 0: {:?}", f.probs);
        let f2 = tr.ac.forward(&[0.95]);
        assert!(f2.probs[2] > 0.6, "probe t=0.95 should pick action 2: {:?}", f2.probs);
    }
}
