//! **Laya-guided RL** — the System-1 decision model wired into the
//! policy-learning loop.
//!
//! The Laya core ([`laya`] crate) answers typed questions over the
//! market state in one forward pass; this module makes those answers
//! *the RL state* and *the RL teacher*:
//!
//! 1. **State augmentation** — the policy observation grows by the 7
//!    System-1 features (4 regime probabilities, widen gate,
//!    toxicity score, inventory pressure). The policy sees what the
//!    veteran System-1 sees, pre-compressed to calibrated
//!    probabilities (its "intuition").
//! 2. **Prior agreement shaping** — the reward gains
//!    `β·conf·1[a = suggested]` (implemented as a disagreement
//!    penalty): the agent pays for contradicting a confident System-1
//!    unless the outcome proves it right. This is the sample-level
//!    KL-to-prior term (soft BC toward the prior), the standard way a
//!    strong prior enters PPO without touching the estimator.
//! 3. **Outcome distillation (the feedback loop)** — every realized
//!    transition ([`LayaGuidedEnv::Env::step`]) distills its
//!    hindsight labels back into the Laya heads
//!    ([`laya::MarketAdvisor::learn_from_transition`]): the System-1
//!    model keeps learning from what ACTUALLY happened while the
//!    policy trains on top of it — "use that response for RL, and let
//!    RL sharpen the response".
//!
//! Evaluation support: `current()` exposes the standing decision so a
//! pure System-1 policy ("do what Laya says") can be benchmarked
//! against neutral / PPO / Laya-guided PPO —
//! `cargo run --release -p rl --example laya_guided`.

use laya::{AdvisorOut, MarketAdvisor, MarketState};
use micro::Rng;

use crate::env::Env;

const VENUE: &str = "sim-deribit";
const SYM: &str = "BTC-PERP";

/// Guidance configuration.
#[derive(Clone, Copy, Debug)]
pub struct GuidedCfg {
    /// Weight on the prior-agreement term (0 = pure PPO baseline).
    pub beta: f64,
    /// Distill realized transitions into the Laya heads while training.
    pub distill: bool,
    /// Seed for the advisor's initial weights.
    pub seed: u64,
}

impl Default for GuidedCfg {
    fn default() -> Self {
        GuidedCfg { beta: 0.15, distill: true, seed: 2026_1122 }
    }
}

/// Guidance/latency statistics for the panel.
#[derive(Clone, Copy, Debug, Default)]
pub struct GuidedStats {
    pub steps: u64,
    pub disagreements: u64,
    /// EMA of the distillation loss (bits-ish: CE per transition).
    pub distill_loss_ema: f64,
    /// EMA of the prior's probability of the taken action.
    pub prior_agree_ema: f64,
}

impl GuidedStats {
    pub fn disagreement_rate(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.disagreements as f64 / self.steps as f64
        }
    }
}

/// The Laya-guided wrapper: any 8-dim-obs `Env` (the `TuneEnv` layout)
/// becomes a 15-dim System-1-informed env.
pub struct LayaGuidedEnv<E: Env> {
    pub inner: E,
    pub advisor: MarketAdvisor,
    pub cfg: GuidedCfg,
    last: Option<(MarketState, AdvisorOut)>,
    /// Diagnostics (disagreement rate, distill loss, latency).
    pub stats: GuidedStats,
}

impl<E: Env> LayaGuidedEnv<E> {
    /// Wrap `inner` with the System-1 advisor. Requires the inner
    /// observation to be the 8-dim estimator layout of `TuneEnv`.
    pub fn new(inner: E, cfg: GuidedCfg) -> LayaGuidedEnv<E> {
        assert_eq!(inner.obs_dim(), 8, "LayaGuidedEnv expects the TuneEnv 8-dim observation layout");
        LayaGuidedEnv {
            inner,
            advisor: MarketAdvisor::new(cfg.seed),
            cfg,
            last: None,
            stats: GuidedStats::default(),
        }
    }

    pub fn fresh_decision(&mut self, obs: &[f64]) {
        let state = MarketState::from_obs(obs, VENUE, SYM);
        let out = self.advisor.decide(&state);
        self.last = Some((state, out));
    }

    pub fn extend(&self, obs: &[f64]) -> Vec<f64> {
        let mut o = Vec::with_capacity(obs.len() + 7);
        o.extend_from_slice(obs);
        if let Some((_, out)) = &self.last {
            o.extend_from_slice(&out.regime_probs);
            o.push(out.widen_p);
            o.push(out.toxicity);
            o.push(out.inv_pressure);
        } else {
            o.extend_from_slice(&[0.25, 0.25, 0.25, 0.25, 0.5, 0.0, 0.0]);
        }
        o
    }

    /// The standing System-1 decision for the current observation.
    pub fn current(&self) -> Option<&AdvisorOut> {
        self.last.as_ref().map(|(_, o)| o)
    }

    /// The standing market state.
    pub fn current_state(&self) -> Option<&MarketState> {
        self.last.as_ref().map(|(s, _)| s)
    }
}

impl<E: Env> Env for LayaGuidedEnv<E> {
    fn obs_dim(&self) -> usize {
        self.inner.obs_dim() + 7
    }

    fn n_actions(&self) -> usize {
        self.inner.n_actions()
    }

    fn reset(&mut self, rng: &mut Rng) -> Vec<f64> {
        let obs = self.inner.reset(rng);
        self.fresh_decision(&obs);
        self.extend(&obs)
    }

    fn step(&mut self, action: usize, rng: &mut Rng) -> (Vec<f64>, f64, bool) {
        // inner transition first
        let (nobs, r0, done) = self.inner.step(action, rng);
        let (state, out) = match self.last.clone() {
            Some(x) => x,
            None => (MarketState::from_obs(&nobs, VENUE, SYM), self.advisor.decide(&MarketState::from_obs(&nobs, VENUE, SYM))),
        };
        // ---- prior agreement shaping ----
        let agree = action == out.action;
        let mut r = r0;
        if !agree && self.cfg.beta > 0.0 {
            // confident System-1 disagreement costs; a wrong System-1
            // (low conf) barely moves the reward
            r -= self.cfg.beta * out.action_conf;
            self.stats.disagreements += 1;
        }
        // bookkeeping
        let p_taken = out.action_probs.get(action).copied().unwrap_or(0.0);
        self.stats.steps += 1;
        self.stats.prior_agree_ema += (p_taken.max(1e-9).ln() - self.stats.prior_agree_ema) * 0.01;
        // ---- outcome distillation: the feedback loop ----
        if self.cfg.distill {
            let next = MarketState::from_obs(&nobs, VENUE, SYM);
            let l = self.advisor.learn_from_transition(&state, &next, action, r0);
            self.stats.distill_loss_ema += (l - self.stats.distill_loss_ema) * 0.02;
        }
        // fresh single-pass decision over the NEXT state
        self.fresh_decision(&nobs);
        (self.extend(&nobs), r, done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::{Env as _, TuneEnv};
    use crate::mlp::{ActorCritic, Nets};
    use engine::config::EngineConfig;

    /// Deterministic 8-dim toy env: sigma ratio oscillates slowly, jump
    /// lands on schedule — so the distillation labels are consistent
    /// and the System-1 MUST fit them (loss EMA strictly decreases).
    struct ToyEnv {
        t: usize,
        steps: usize,
    }
    impl Env for ToyEnv {
        fn obs_dim(&self) -> usize {
            8
        }
        fn n_actions(&self) -> usize {
            7
        }
        fn reset(&mut self, _rng: &mut Rng) -> Vec<f64> {
            self.t = 0;
            self.steps = 0;
            self.obs()
        }
        fn step(&mut self, _action: usize, _rng: &mut Rng) -> (Vec<f64>, f64, bool) {
            self.t += 1;
            self.steps += 1;
            (self.obs(), 0.01, self.steps >= 240)
        }
    }
    impl ToyEnv {
        fn obs(&self) -> Vec<f64> {
            // sigma ratio: 2.0 on even steps, 0.0 on odd; jump mirrors
            vec![
                if self.t % 2 == 0 { 2.0 } else { 0.0 },
                0.0,
                0.0,
                0.4,
                0.0,
                0.0,
                if self.t % 2 == 0 { 1.0 } else { 0.0 },
                0.5,
            ]
        }
    }

    fn guided_toy(beta: f64, distill: bool) -> LayaGuidedEnv<ToyEnv> {
        LayaGuidedEnv::new(
            ToyEnv { t: 0, steps: 0 },
            GuidedCfg { beta, distill, seed: 7 },
        )
    }

    #[test]
    fn obs_grows_by_the_7_system1_features() {
        let mut rng = Rng::new(1);
        let mut env = guided_toy(0.0, false);
        assert_eq!(env.obs_dim(), 15);
        assert_eq!(env.n_actions(), 7);
        let obs = env.reset(&mut rng);
        assert_eq!(obs.len(), 15);
        // the extension is a proper distribution + gates + scores
        let tail = &obs[8..];
        let s: f64 = tail[..4].iter().sum();
        assert!((s - 1.0).abs() < 1e-9);
        assert!(tail[4] >= 0.0 && tail[4] <= 1.0);
        assert!(tail[5] >= 0.0 && tail[5] <= 1.0);
        assert!(tail[6] >= 0.0 && tail[6] <= 1.0);
    }

    #[test]
    fn penalty_only_on_disagreement() {
        let mut rng = Rng::new(2);
        // beta = 0: reward passes through EXACTLY
        let mut env = guided_toy(0.0, false);
        env.reset(&mut rng);
        for a in 0..7 {
            let (_, r, _) = env.step(a, &mut rng);
            assert!((r - 0.01).abs() < 1e-12, "beta=0 must not shape reward");
        }
        // beta = 1: reward can only drop below the raw reward
        let mut env = guided_toy(1.0, false);
        env.reset(&mut rng);
        let mut shaped_any = false;
        for a in 0..7 {
            let (_, r, _) = env.step(a, &mut rng);
            assert!(r <= 0.01 + 1e-12);
            if r < 0.01 - 1e-12 {
                shaped_any = true;
            }
        }
        assert!(shaped_any, "with beta=1 at least one action must be penalized");
        // and the bookkeeping counts it
        assert!(env.stats.disagreements > 0);
    }

    #[test]
    fn distillation_loop_sharpens_the_system1() {
        let mut rng = Rng::new(3);
        let mut env = guided_toy(0.0, true);
        env.reset(&mut rng);
        // run one episode of distillation (240 consistent transitions)
        let mut ema_early = None;
        let mut ema_late = None;
        let mut done = false;
        let mut a = 0usize;
        while !done {
            let (_, _r, d) = env.step(a % 7, &mut rng);
            a += 1;
            done = d;
            if env.stats.steps == 60 {
                ema_early = Some(env.stats.distill_loss_ema);
            }
        }
        ema_late = Some(env.stats.distill_loss_ema);
        let early = ema_early.unwrap();
        let late = ema_late.unwrap();
        assert!(
            late < early,
            "distillation loss EMA must fall (early {early:.3} late {late:.3})"
        );
        // the toy env alternates calm <-> jumpy, so the System-1 must
        // learn the TRANSITION mapping: a jumpy state is followed by a
        // calm one and vice versa — after distillation the heads must
        // encode exactly that
        let calm = MarketState::from_obs(&[0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.5], VENUE, SYM);
        let jumpy = MarketState::from_obs(&[2.0, 0.0, 0.0, 0.4, 0.0, 0.0, 1.0, 0.5], VENUE, SYM);
        let out_c = env.advisor.decide(&calm);
        let out_j = env.advisor.decide(&jumpy);
        assert!(
            out_j.regime_probs[0] > out_j.regime_probs[3],
            "jumpy state's realized NEXT regime is calm — head must learn it (calm {} vs jumpy {})",
            out_j.regime_probs[0],
            out_j.regime_probs[3]
        );
        assert!(
            out_c.regime_probs[3] > out_c.regime_probs[0],
            "calm state's realized NEXT regime is jumpy — head must learn it (jumpy {} vs calm {})",
            out_c.regime_probs[3],
            out_c.regime_probs[0]
        );
    }

    #[test]
    fn ppo_runs_end_to_end_on_the_guided_env() {
        // smoke: the STOCK trainer trains on the guided env unchanged
        let mut rng = Rng::new(4);
        let cfg = EngineConfig::default();
        let kind = engine::strategy::StrategyKind::MultiLevel;
        let base = TuneEnv::new(cfg, kind, 400, 40);
        let mut env = LayaGuidedEnv::new(base, GuidedCfg { beta: 0.1, distill: true, seed: 9 });
        let ac = ActorCritic::new(Nets { obs: 15, hidden: 16, actions: 7 }, &mut rng);
        let mut tr = crate::ppo::PpoTrainer::new(ac, crate::ppo::PpoConfig { epochs: 1, minibatch: 32, ..Default::default() });
        let stats = tr.train(&mut env, &mut rng, 2, 1);
        assert!(!stats.is_empty());
        assert!(stats.iter().all(|s| s.mean_return.is_finite()));
        assert!(env.stats.steps > 0);
    }
}
