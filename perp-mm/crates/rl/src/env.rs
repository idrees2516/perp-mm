//! Gym-style environment + the market-making tuning environment.
//!
//! The environment wraps the engine's own `MarketMaker` (simulated
//! venue, estimator stack, risk engine, dynamic sizing, strategies) —
//! the agent's decision clock is every `decision_every` venue steps
//! (impulse-control style, not per-event: arXiv:2510.26438), acting on
//! the [`engine::tuning::TuningScalars`] control surface.
//!
//! Observation (8 dims, clipped to [-3, 3]): estimator-stack features
//! that the 2024-26 literature flags as the state that matters — vol
//! regime (sigma ratio), book imbalance, normalized inventory, spread,
//! OFI, micro-price displacement, jump flag, time left. The action
//! space is 7 discrete adjustments (hold / spread ±/ skew ±/ size ±),
//! each a clamped multiplicative nudge on the AS/GLFT reference —
//! the "deltas around a safe reference" parametrization.
//!
//! Reward (the consensus 2025-26 objective): `Δequity − ζ(I/q_max)²
//! − η·1_terminal·(I_T/q_max)²` (quadratic inventory penalty +
//! terminal liquidation penalty — arXiv:2510.25929's `PnL − IP + C
//! − ER` shape).

use engine::mm::MarketMaker;
use engine::strategy::StrategyKind;
use engine::tuning::TuningScalars;
use micro::Rng;

/// Gym-style environment interface.
pub trait Env {
    fn obs_dim(&self) -> usize;
    fn n_actions(&self) -> usize;
    fn reset(&mut self, rng: &mut Rng) -> Vec<f64>;
    fn step(&mut self, action: usize, rng: &mut Rng) -> (Vec<f64>, f64, bool);
}

/// The 7 discrete tuning actions (multiplier nudges).
pub const N_ACTIONS: usize = 7;

/// Action effects on (spread, skew, size): KEEP / +12% / -11% etc.
pub fn action_effect(action: usize) -> (f64, f64, f64) {
    match action {
        1 => (1.12, 1.0, 1.0),  // widen spreads
        2 => (0.89, 1.0, 1.0),  // tighten spreads
        3 => (1.0, 1.12, 1.0),  // amplify inventory skew
        4 => (1.0, 0.89, 1.0),  // dampen inventory skew
        5 => (1.0, 1.0, 1.15),  // size up
        6 => (1.0, 1.0, 0.87),  // size down
        _ => (1.0, 1.0, 1.0),   // 0 = keep
    }
}

/// Inventory-penalty configuration for the reward.
#[derive(Clone, Copy, Debug)]
pub struct RewardCfg {
    /// Quadratic inventory penalty weight per decision step.
    pub zeta: f64,
    /// Terminal inventory penalty weight.
    pub eta: f64,
}

impl Default for RewardCfg {
    fn default() -> Self {
        RewardCfg { zeta: 1.0, eta: 0.5 }
    }
}

/// Episode diagnostics (for eval/reporting).
#[derive(Clone, Debug, Default)]
pub struct EpisodeStats {
    pub final_equity: f64,
    pub mean_inventory: f64,
    pub max_inventory: f64,
    pub fills: u64,
    pub max_drawdown: f64,
    pub decisions: usize,
}

/// The market-making tuning environment.
pub struct TuneEnv {
    pub cfg: engine::EngineConfig,
    pub kind: StrategyKind,
    /// Venue steps per episode.
    pub episode_steps: usize,
    /// Venue steps between agent actions (the decision clock).
    pub decision_every: usize,
    /// Reward shaping.
    pub reward: RewardCfg,
    /// Normalizing sigma for the vol-ratio observation (the desk's
    /// reference sigma the sizer uses).
    pub sigma_ref: f64,
    mm: Option<MarketMaker>,
    steps: usize,
    decisions: usize,
    last_equity: f64,
    pub seed_base: u64,
    episode: u64,
    /// Rolling episode stats.
    pub stats: EpisodeStats,
}

impl TuneEnv {
    pub fn new(
        cfg: engine::EngineConfig,
        kind: StrategyKind,
        episode_steps: usize,
        decision_every: usize,
    ) -> TuneEnv {
        TuneEnv {
            cfg,
            kind,
            episode_steps,
            decision_every: decision_every.max(1),
            reward: RewardCfg::default(),
            sigma_ref: 0.02,
            mm: None,
            steps: 0,
            decisions: 0,
            last_equity: 0.0,
            seed_base: 1234,
            episode: 0,
            stats: EpisodeStats::default(),
        }
    }

    /// Current tuning scalars (observability).
    pub fn tuning(&self) -> TuningScalars {
        self.mm.as_ref().map(|m| m.tuning).unwrap_or_default()
    }

    /// Venue internals for diagnostics: (our_fills, taker_fills,
    /// inventory, cash, fees).
    pub fn venue_state(&self) -> (u64, u64, i64, f64, f64) {
        self.mm
            .as_ref()
            .map(|m| {
                (m.venue.our_fills, m.venue.taker_fills, m.venue.inventory, m.venue.cash, m.venue.fees_paid)
            })
            .unwrap_or((0, 0, 0, 0.0, 0.0))
    }

    /// Greedy (argmax) episode runner for evaluation.
    pub fn run_greedy_episode(
        &mut self,
        ac: &mut crate::mlp::ActorCritic,
        seed: u64,
    ) -> EpisodeStats {
        let mut rng = Rng::new(seed ^ 0xA5A5_5A5A);
        let mut obs = self.reset_seed(seed);
        loop {
            let _ = ac.forward(&obs);
            let action = ac.argmax();
            let (nobs, _r, done) = self.step(action, &mut rng);
            obs = nobs;
            if done {
                break;
            }
        }
        self.stats.clone()
    }

    /// Neutral-policy episode (tuning = 1,1,1) for baseline comparison.
    pub fn run_neutral_episode(&mut self, seed: u64) -> EpisodeStats {
        let mut rng = Rng::new(seed ^ 0xA5A5_5A5A);
        let mut obs = self.reset_seed(seed);
        loop {
            // keep action 0 (neutral multipliers) every decision
            let (nobs, _r, done) = self.step(0, &mut rng);
            obs = nobs;
            if done {
                break;
            }
        }
        self.stats.clone()
    }

    fn reset_seed(&mut self, seed: u64) -> Vec<f64> {
        self.episode += 1;
        let mm = MarketMaker::new(self.cfg.clone(), self.kind, seed);
        self.last_equity = mm.equity();
        self.steps = 0;
        self.decisions = 0;
        self.stats = EpisodeStats::default();
        self.mm = Some(mm);
        self.observe()
    }

    fn observe(&mut self) -> Vec<f64> {
        let Some(mm) = self.mm.as_mut() else {
            return vec![0.0; 8];
        };
        let st = mm.state();
        let clip = |v: f64| v.clamp(-3.0, 3.0);
        let q_max = self.cfg.max_inventory.max(1) as f64;
        let inv = mm.venue.inventory as f64;
        vec![
            clip(st.sigma_fast / self.sigma_ref.max(1e-9) - 1.0),
            2.0 * st.imbalance - 1.0,
            clip(inv / q_max),
            clip(st.spread / (self.cfg.tick_size * 10.0)),
            clip(st.ofi / 20.0),
            clip((st.micro_price - st.mid) / (self.cfg.tick_size * 5.0)),
            if st.jump_flag { 1.0 } else { 0.0 },
            (self.episode_steps as f64 - self.steps as f64) / self.episode_steps as f64,
        ]
    }
}

impl Env for TuneEnv {
    fn obs_dim(&self) -> usize {
        8
    }

    fn n_actions(&self) -> usize {
        N_ACTIONS
    }

    fn reset(&mut self, rng: &mut Rng) -> Vec<f64> {
        // episode seeds are fresh randomness from the trainer's rng
        let seed = rng.next_u64();
        self.reset_seed(seed)
    }

    fn step(&mut self, action: usize, rng: &mut Rng) -> (Vec<f64>, f64, bool) {
        // 1) apply the action to the control surface (clamped inside)
        let (ds, dk, dq) = action_effect(action);
        let mut inv_sq_sum: f64 = 0.0;
        let mut inv_n: f64 = 0.0;
        let (equity, inv_now, _done0) = {
            let Some(mm) = self.mm.as_mut() else {
                return (vec![0.0; 8], 0.0, true);
            };
            mm.tuning = mm.tuning.scaled(ds, dk, dq);
            // 2) advance the decision window
            for _ in 0..self.decision_every {
                mm.step(rng);
                let inv = mm.venue.inventory as f64;
                inv_sq_sum += inv * inv;
                inv_n += 1.0;
            }
            (mm.equity(), mm.venue.inventory as f64, false)
        };
        self.steps += self.decision_every;
        self.decisions += 1;
        let done = self.steps >= self.episode_steps;
        // 3) reward: risk-adjusted PnL (quadratic inventory penalty)
        let d_eq = equity - self.last_equity;
        self.last_equity = equity;
        let q_max = self.cfg.max_inventory.max(1) as f64;
        let mean_inv_sq = (inv_sq_sum / inv_n.max(1.0)) / (q_max * q_max);
        let terminal = if done {
            let inv_t = inv_now / q_max;
            self.reward.eta * inv_t * inv_t
        } else {
            0.0
        };
        let reward = d_eq - self.reward.zeta * mean_inv_sq - terminal;
        // 4) episode stats
        self.stats.final_equity = equity;
        let n = self.decisions as f64;
        self.stats.mean_inventory =
            self.stats.mean_inventory * ((n - 1.0) / n) + inv_now.abs() / n;
        self.stats.max_inventory = self.stats.max_inventory.max(inv_now.abs());
        if let Some(mm) = self.mm.as_ref() {
            self.stats.fills = mm.venue.our_fills;
            self.stats.max_drawdown = mm.venue.max_drawdown;
        }
        self.stats.decisions = self.decisions;
        let obs = self.observe();
        (obs, reward, done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::config::EngineConfig;

    fn small_cfg() -> EngineConfig {
        let mut c = EngineConfig::default();
        c.horizon = 600.0; // 600s
        c.dt = 0.05;
        c.max_inventory = 10;
        c
    }

    #[test]
    fn tune_env_runs_and_reports() {
        let mut env = TuneEnv::new(small_cfg(), StrategyKind::UnifiedAs, 800, 40);
        let mut rng = Rng::new(42);
        let obs = env.reset(&mut rng);
        assert_eq!(obs.len(), 8);
        assert!(obs.iter().all(|v| v.is_finite()));
        let mut total = 0.0;
        let mut done = false;
        while !done {
            let (o, r, d) = env.step(0, &mut rng);
            total += r;
            done = d;
            assert!(o.iter().all(|v| v.is_finite()));
        }
        assert!(env.stats.decisions >= 19);
        assert!(env.stats.fills >= 0);
        assert!(total.is_finite());
    }

    #[test]
    fn action_effects_apply_and_clamp() {
        let mut env = TuneEnv::new(small_cfg(), StrategyKind::MultiLevel, 400, 40);
        let mut rng = Rng::new(7);
        let _ = env.reset(&mut rng);
        // hammer the widen action — spread multiplier clamps at 2.0
        for _ in 0..40 {
            let _ = env.step(1, &mut rng);
        }
        assert!((env.tuning().spread - 2.0).abs() < 1e-9);
        // hammer size-down — clamps at 0.5
        for _ in 0..60 {
            let _ = env.step(6, &mut rng);
        }
        assert!((env.tuning().size - 0.5).abs() < 1e-9);
    }

    #[test]
    fn neutral_and_greedy_runners_produce_stats() {
        let mut env = TuneEnv::new(small_cfg(), StrategyKind::UnifiedAs, 400, 40);
        let s = env.run_neutral_episode(11);
        assert!(s.final_equity.is_finite());
        assert!(s.decisions >= 9);
        let mut ac = crate::mlp::ActorCritic::new(
            crate::mlp::Nets { obs: 8, hidden: 16, actions: N_ACTIONS },
            &mut Rng::new(3),
        );
        let s2 = env.run_greedy_episode(&mut ac, 12);
        assert!(s2.final_equity.is_finite());
    }
}
