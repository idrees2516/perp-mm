//! **SAC (Soft Actor-Critic) for discrete action spaces** — the second,
//! off-policy engine of the RL stack.
//!
//! Why SAC beside PPO: the on-policy PPO discards every rollout after
//! its update; SAC keeps a replay buffer and re-mines old transitions
//! (`updates_per_step` gradient steps per environment step), which on
//! this stack's expensive venue simulation is a direct sample-efficiency
//! win — the same wall-clock buys several× more gradient signal. The
//! 2024-25 MM-RL literature (see RESEARCH.md) consistently reports
//! off-policy DDPG/SAC/TD3-family learners matching or beating PPO
//! sample-efficiency on quote-tuning tasks.
//!
//! Implementation (Christodoulou 2019, "SAC for discrete control",
//! adapted to this workspace's manual-backprop discipline — zero deps):
//!
//! - **Gaussian-free discrete policy**: softmax over K=7 tuning actions.
//! - **Twin Q critics** Q1, Q2 over (state, action) with the min-of-two
//!   in the target (the conservative pessimism that damps Q
//!   overestimation).
//! - **Target critics** with Polyak averaging (τ = 0.005).
//! - **Entropy temperature α auto-tuned** to hold
//!   H(π) ≈ target_entropy = frac · ln K (exploration that decays only
//!   when the returns say so, not on a clock).
//! - **V-target** = E_{a'~π}[minQ_t(s',a') − α·logπ(a')] — the
//!   expectation form (exact for discrete actions, not a sampled
//!   approximation).
//! - **Exact discrete policy gradient**:
//!   `dz_i = α·p_i(log p_i + H) + p_i·(EQ − Q_i)` — the true gradient of
//!   `L = −α·H(π) − E_{a~π}[Q_min(a)]` w.r.t. the logits, with
//!   stop-gradient through the critics (policy loss never touches
//!   critic weights).
//!
//! The trainer runs on any [`Env`], including the guided env — SAC also
//! trains behind the Laya System-1 (`power_suite` benchmark).

use crate::mat::{Adam, Affine};
use crate::env::Env;
use micro::Rng;

/// SAC hyperparameters.
#[derive(Clone, Copy, Debug)]
pub struct SacConfig {
    pub lr: f64,
    pub lr_alpha: f64,
    pub gamma: f64,
    /// Polyak averaging coefficient.
    pub tau: f64,
    pub alpha_init: f64,
    /// Target entropy as a fraction of ln(K) (0.98 = Christodoulou's
    /// standard "slightly below max").
    pub target_entropy_frac: f64,
    /// Replay capacity (transitions).
    pub replay_cap: usize,
    /// Gradient updates per environment step.
    pub updates_per_step: usize,
    /// Minimum replay fill before the first update.
    pub warmup: usize,
    pub batch: usize,
    pub max_grad_norm: f64,
    pub max_ep_steps: usize,
}

impl Default for SacConfig {
    fn default() -> Self {
        SacConfig {
            lr: 3.0e-4,
            lr_alpha: 3.0e-4,
            gamma: 0.99,
            tau: 0.005,
            alpha_init: 0.2,
            target_entropy_frac: 0.98,
            replay_cap: 60_000,
            updates_per_step: 1,
            warmup: 500,
            batch: 64,
            max_grad_norm: 1.0,
            max_ep_steps: 20_000,
        }
    }
}

/// Per-iteration training statistics (for curves / the UI).
#[derive(Clone, Copy, Debug, Default)]
pub struct SacStat {
    pub iteration: usize,
    pub mean_return: f64,
    pub std_return: f64,
    /// Mean critic-Q over the sampled batch.
    pub mean_q: f64,
    /// Policy entropy (nats).
    pub entropy: f64,
    /// Entropy temperature in force.
    pub alpha: f64,
    pub replay: usize,
}

// ---------------------------------------------------------------------------
// networks
// ---------------------------------------------------------------------------

/// The softmax policy net: obs -> tanh trunk -> K logits.
pub struct SacPolicy {
    l1: Affine,
    l2: Affine,
    pol: Affine,
    actions: usize,
    // caches
    x: Vec<f64>,
    h1: Vec<f64>,
    h2: Vec<f64>,
    probs: Vec<f64>,
}

impl SacPolicy {
    pub fn new(obs: usize, actions: usize, rng: &mut Rng) -> SacPolicy {
        let hidden = 64;
        SacPolicy {
            l1: Affine::new(obs, hidden, rng),
            l2: Affine::new(hidden, hidden, rng),
            pol: Affine::new(hidden, actions, rng),
            actions,
            x: Vec::new(),
            h1: Vec::new(),
            h2: Vec::new(),
            probs: Vec::new(),
        }
    }

    pub fn actions(&self) -> usize {
        self.actions
    }

    pub fn forward(&mut self, x: &[f64]) -> Vec<f64> {
        let z1 = self.l1.forward(x);
        self.h1 = z1.iter().map(|v| v.tanh()).collect();
        let z2 = self.l2.forward(&self.h1);
        self.h2 = z2.iter().map(|v| v.tanh()).collect();
        let logits = self.pol.forward(&self.h2);
        let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
        let z: f64 = exps.iter().sum();
        let probs: Vec<f64> = exps.iter().map(|e| e / z).collect();
        self.x = x.to_vec();
        self.probs = probs.clone();
        probs
    }

    pub fn entropy(&self) -> f64 {
        -self.probs.iter().map(|p| p * p.max(1e-12).ln()).sum::<f64>()
    }

    pub fn sample(&self, rng: &mut Rng) -> usize {
        let u = rng.uniform();
        let mut acc = 0.0;
        for (i, p) in self.probs.iter().enumerate() {
            acc += p;
            if u < acc {
                return i;
            }
        }
        self.probs.len() - 1
    }

    pub fn argmax(&self) -> usize {
        let mut best = 0;
        let mut bp = f64::NEG_INFINITY;
        for (i, p) in self.probs.iter().enumerate() {
            if *p > bp {
                bp = *p;
                best = i;
            }
        }
        best
    }

    /// Policy-loss backward (exact discrete gradient — see module docs).
    /// `q_min`: min(Q1, Q2) values over actions AT THIS STATE.
    /// Returns the pre-update loss for stats.
    pub fn backward_policy(&mut self, alpha: f64, q_min: &[f64]) -> f64 {
        let p = self.probs.clone();
        let h = self.entropy();
        let eq: f64 = p.iter().zip(q_min.iter()).map(|(a, q)| a * q).sum();
        // loss = −α·H − EQ (to MINIMIZE)
        let loss = -alpha * h - eq;
        let mut dz = vec![0.0; self.actions];
        for i in 0..self.actions {
            let logp = p[i].max(1e-12).ln();
            dz[i] = alpha * p[i] * (logp + h) + p[i] * (eq - q_min[i]);
        }
        let dh2 = self.pol.backward(&dz);
        let dz2: Vec<f64> = dh2.iter().zip(self.h2.iter()).map(|(d, hh)| d * (1.0 - hh * hh)).collect();
        let dh1 = self.l2.backward(&dz2);
        let dz1: Vec<f64> = dh1.iter().zip(self.h1.iter()).map(|(d, hh)| d * (1.0 - hh * hh)).collect();
        let _ = self.l1.backward(&dz1);
        loss
    }

    fn layers(&mut self) -> [&mut Affine; 3] {
        [&mut self.l1, &mut self.l2, &mut self.pol]
    }

    fn zero_grads(&mut self) {
        for l in self.layers() {
            l.zero_grad();
        }
    }

    fn scale_grads(&mut self, k: f64) {
        for l in self.layers() {
            crate::mat::Affine::scale_grads_pub(l, k);
        }
    }

    fn step(&mut self, opt: &mut Adam, max_norm: f64) {
        let mut ls = self.layers();
        opt.step(&mut ls, max_norm);
    }
}

/// One twin-Q critic: obs -> tanh trunk -> per-action Q heads.
pub struct SacCritic {
    c1: Affine,
    c2: Affine,
    q1: Affine,
    q2: Affine,
    actions: usize,
    // caches
    x: Vec<f64>,
    h1: Vec<f64>,
    h2: Vec<f64>,
    q1v: Vec<f64>,
    q2v: Vec<f64>,
}

impl SacCritic {
    pub fn new(obs: usize, actions: usize, rng: &mut Rng) -> SacCritic {
        let hidden = 64;
        SacCritic {
            c1: Affine::new(obs, hidden, rng),
            c2: Affine::new(hidden, hidden, rng),
            q1: Affine::new(hidden, actions, rng),
            q2: Affine::new(hidden, actions, rng),
            actions,
            x: Vec::new(),
            h1: Vec::new(),
            h2: Vec::new(),
            q1v: Vec::new(),
            q2v: Vec::new(),
        }
    }

    /// Forward: (Q1 over A, Q2 over A).
    pub fn forward(&mut self, x: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let z1 = self.c1.forward(x);
        self.h1 = z1.iter().map(|v| v.tanh()).collect();
        let z2 = self.c2.forward(&self.h1);
        self.h2 = z2.iter().map(|v| v.tanh()).collect();
        let q1 = self.q1.forward(&self.h2);
        let q2 = self.q2.forward(&self.h2);
        self.x = x.to_vec();
        self.q1v = q1.clone();
        self.q2v = q2.clone();
        (q1, q2)
    }

    /// Critic loss backward for one sample at action `a` with target `y`.
    /// Loss = 0.5[(Q1[s,a] − y)² + (Q2[s,a] − y)²].
    /// NOTE: call forward(s) first.
    pub fn backward_critic(&mut self, a: usize, y: f64) -> f64 {
        let mut dq1 = vec![0.0; self.actions];
        let mut dq2 = vec![0.0; self.actions];
        dq1[a] = self.q1v[a] - y;
        dq2[a] = self.q2v[a] - y;
        let loss = 0.5 * (dq1[a] * dq1[a] + dq2[a] * dq2[a]);
        let mut dh2 = self.q1.backward(&dq1);
        let dh2b = self.q2.backward(&dq2);
        for (a, b) in dh2.iter_mut().zip(dh2b.iter()) {
            *a += b;
        }
        let dz2: Vec<f64> = dh2.iter().zip(self.h2.iter()).map(|(d, hh)| d * (1.0 - hh * hh)).collect();
        let dh1 = self.c2.backward(&dz2);
        let dz1: Vec<f64> = dh1.iter().zip(self.h1.iter()).map(|(d, hh)| d * (1.0 - hh * hh)).collect();
        let _ = self.c1.backward(&dz1);
        loss
    }

    fn layers(&mut self) -> [&mut Affine; 4] {
        [&mut self.c1, &mut self.c2, &mut self.q1, &mut self.q2]
    }

    fn zero_grads(&mut self) {
        for l in self.layers() {
            l.zero_grad();
        }
    }

    fn scale_grads(&mut self, k: f64) {
        for l in self.layers() {
            crate::mat::Affine::scale_grads_pub(l, k);
        }
    }

    fn step(&mut self, opt: &mut Adam, max_norm: f64) {
        let mut ls = self.layers();
        opt.step(&mut ls, max_norm);
    }

    /// Soft copy INTO a target critic (Polyak): tgt ← (1−τ)·tgt + τ·src.
    pub fn polyak_into(&self, tgt: &mut SacCritic, tau: f64) {
        let mix = |src: &Vec<Vec<f64>>, dst: &mut Vec<Vec<f64>>| {
            for (srow, drow) in src.iter().zip(dst.iter_mut()) {
                for (s, d) in srow.iter().zip(drow.iter_mut()) {
                    *d = (1.0 - tau) * *d + tau * s;
                }
            }
        };
        let mix_b = |src: &Vec<f64>, dst: &mut Vec<f64>| {
            for (s, d) in src.iter().zip(dst.iter_mut()) {
                *d = (1.0 - tau) * *d + tau * s;
            }
        };
        mix(&self.c1.w, &mut tgt.c1.w);
        mix_b(&self.c1.b, &mut tgt.c1.b);
        mix(&self.c2.w, &mut tgt.c2.w);
        mix_b(&self.c2.b, &mut tgt.c2.b);
        mix(&self.q1.w, &mut tgt.q1.w);
        mix_b(&self.q1.b, &mut tgt.q1.b);
        mix(&self.q2.w, &mut tgt.q2.w);
        mix_b(&self.q2.b, &mut tgt.q2.b);
    }

    /// Hard copy (init).
    pub fn hard_copy_into(&self, tgt: &mut SacCritic) {
        tgt.c1.w = self.c1.w.clone();
        tgt.c1.b = self.c1.b.clone();
        tgt.c2.w = self.c2.w.clone();
        tgt.c2.b = self.c2.b.clone();
        tgt.q1.w = self.q1.w.clone();
        tgt.q1.b = self.q1.b.clone();
        tgt.q2.w = self.q2.w.clone();
        tgt.q2.b = self.q2.b.clone();
    }
}

// ---------------------------------------------------------------------------
// replay buffer
// ---------------------------------------------------------------------------

/// The replayed transition bundle — `(obs, action, reward, next_obs,
/// done)` — the shape SAC's update consumes.
/// type alias keeps the trainer signatures readable.
pub type Transition = (Vec<f64>, usize, f64, Vec<f64>, bool);

/// One replayed transition.
#[derive(Clone)]
struct ReplayItem {
    obs: Vec<f64>,
    action: usize,
    reward: f64,
    next_obs: Vec<f64>,
    done: bool,
}

/// Ring replay buffer.
pub struct Replay {
    items: Vec<ReplayItem>,
    cap: usize,
    pos: usize,
}

impl Replay {
    pub fn new(cap: usize) -> Replay {
        Replay { items: Vec::with_capacity(cap), cap, pos: 0 }
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn push(&mut self, obs: Vec<f64>, action: usize, reward: f64, next_obs: Vec<f64>, done: bool) {
        let it = ReplayItem { obs, action, reward, next_obs, done };
        if self.items.len() < self.cap {
            self.items.push(it);
        } else {
            self.items[self.pos] = it;
            self.pos = (self.pos + 1) % self.cap;
        }
    }

    /// Sample a minibatch (with replacement — the SAC standard).
    fn sample(&self, n: usize, rng: &mut Rng) -> Vec<&ReplayItem> {
        let n = n.min(self.items.len().max(1));
        (0..n).map(|_| &self.items[rng.below(self.items.len() as u64) as usize]).collect()
    }
}

// ---------------------------------------------------------------------------
// trainer
// ---------------------------------------------------------------------------

/// The SAC trainer.
pub struct SacTrainer {
    pub policy: SacPolicy,
    pub critic: SacCritic,
    target: SacCritic,
    pub cfg: SacConfig,
    pub alpha: f64,
    opt_pol: Adam,
    opt_critic: Adam,
    pub replay: Replay,
    pub target_entropy: f64,
    /// Diagnostics from the last gradient batch.
    pub last_q: f64,
    pub last_critic_loss: f64,
    pub last_policy_loss: f64,
    pub last_mean_logp: f64,
    pub last_entropy: f64,
}

impl SacTrainer {
    pub fn new(obs: usize, actions: usize, cfg: SacConfig, rng: &mut Rng) -> SacTrainer {
        let policy = SacPolicy::new(obs, actions, rng);
        let critic = SacCritic::new(obs, actions, rng);
        let mut target = SacCritic::new(obs, actions, rng);
        critic.hard_copy_into(&mut target);
        let opt_pol = Adam::new(&[&policy.l1, &policy.l2, &policy.pol], cfg.lr);
        let opt_critic = Adam::new(&[&critic.c1, &critic.c2, &critic.q1, &critic.q2], cfg.lr);
        let target_entropy = cfg.target_entropy_frac * (actions as f64).ln();
        SacTrainer {
            policy,
            critic,
            target,
            cfg,
            alpha: cfg.alpha_init,
            opt_pol,
            opt_critic,
            replay: Replay::new(cfg.replay_cap),
            target_entropy,
            last_q: 0.0,
            last_critic_loss: 0.0,
            last_policy_loss: 0.0,
            last_mean_logp: 0.0,
            last_entropy: 0.0,
        }
    }

    /// Greedy action for evaluation.
    pub fn act(&mut self, obs: &[f64]) -> usize {
        let _ = self.policy.forward(obs);
        self.policy.argmax()
    }

    /// One environment step + (optionally) gradient updates.
    fn env_step<E: Env>(&mut self, env: &mut E, obs: Vec<f64>, rng: &mut Rng, learn: bool) -> (Vec<f64>, f64, bool) {
        let probs = self.policy.forward(&obs);
        let a = self.policy.sample(rng);
        let (nobs, r, done) = env.step(a, rng);
        self.replay.push(obs.clone(), a, r, nobs.clone(), done);
        if learn && self.replay.len() >= self.cfg.warmup {
            for _ in 0..self.cfg.updates_per_step {
                self.update(rng);
            }
        }
        let _ = probs;
        (nobs, r, done)
    }

    /// One SAC gradient step over a sampled minibatch.
    fn update(&mut self, rng: &mut Rng) {
        let batch = self.replay.sample(self.cfg.batch, rng);
        let n = batch.len().max(1) as f64;
        // ---- critics ----
        let mut c_loss = 0.0f64;
        self.critic.zero_grads();
        let mut q_sum = 0.0f64;
        let mut logp_sum = 0.0f64;
        let mut h_sum = 0.0f64;
        // precompute target values for the batch first (needs policy and
        // target-critic forwards, which cache state — do it OUTSIDE the
        // critic's cached forward loop)
        let mut ys: Vec<f64> = Vec::with_capacity(batch.len());
        for it in batch.iter() {
            let probs_next = self.policy.forward(&it.next_obs);
            let (tq1, tq2) = self.target.forward(&it.next_obs);
            let mut v = 0.0f64;
            for i in 0..probs_next.len() {
                let q = tq1[i].min(tq2[i]);
                v += probs_next[i] * (q - self.alpha * probs_next[i].max(1e-12).ln());
            }
            let y = it.reward + self.cfg.gamma * (1.0 - it.done as i64 as f64) * v;
            ys.push(y);
        }
        for (it, y) in batch.iter().zip(ys.iter()) {
            let (_q1, _q2) = self.critic.forward(&it.obs);
            c_loss += self.critic.backward_critic(it.action, *y);
            q_sum += self.critic.q1v[it.action];
        }
        self.critic.scale_grads(1.0 / n);
        let tau = self.cfg.tau;
        self.critic.step(&mut self.opt_critic, self.cfg.max_grad_norm);
        // ---- policy ----
        self.policy.zero_grads();
        let mut p_loss = 0.0f64;
        for it in batch.iter() {
            let _probs = self.policy.forward(&it.obs);
            let h = self.policy.entropy();
            h_sum += h;
            logp_sum += _probs[it.action].max(1e-12).ln();
            let (q1, q2) = self.critic.forward(&it.obs);
            let q_min: Vec<f64> = q1.iter().zip(q2.iter()).map(|(a, b)| a.min(*b)).collect();
            p_loss += self.policy.backward_policy(self.alpha, &q_min);
        }
        self.policy.scale_grads(1.0 / n);
        self.policy.step(&mut self.opt_pol, self.cfg.max_grad_norm);
        // ---- temperature ----
        // J(α) = E[−α logπ(a)] − α·H*; dJ/dα = H − H* (batch mean entropy)
        let mean_h = h_sum / n;
        self.alpha = (self.alpha - self.cfg.lr_alpha * (mean_h - self.target_entropy)).max(1e-4);
        // ---- Polyak targets ----
        self.critic.polyak_into(&mut self.target, tau);
        self.last_q = q_sum / n;
        self.last_critic_loss = c_loss / n;
        self.last_policy_loss = p_loss / n;
        self.last_mean_logp = logp_sum / n;
        self.last_entropy = mean_h;
    }

    /// Train: `iterations` rounds of `episodes_per_iter` episodes.
    pub fn train<E: Env>(
        &mut self,
        env: &mut E,
        rng: &mut Rng,
        iterations: usize,
        episodes_per_iter: usize,
    ) -> Vec<SacStat> {
        let mut stats = Vec::new();
        let mut obs = env.reset(rng);
        for it in 0..iterations {
            let mut returns = Vec::new();
            for _ in 0..episodes_per_iter {
                obs = env.reset(rng);
                let mut ep_ret = 0.0;
                let mut steps = 0usize;
                loop {
                    let (nobs, r, done) = self.env_step(env, obs, rng, true);
                    obs = nobs;
                    ep_ret += r;
                    steps += 1;
                    if done || steps >= self.cfg.max_ep_steps {
                        break;
                    }
                }
                returns.push(ep_ret);
            }
            let n = returns.len().max(1) as f64;
            let mean = returns.iter().sum::<f64>() / n;
            let std = (returns.iter().map(|r| (r - mean) * (r - mean)).sum::<f64>() / n).sqrt();
            stats.push(SacStat {
                iteration: it,
                mean_return: mean,
                std_return: std,
                mean_q: self.last_q,
                entropy: self.last_entropy,
                alpha: self.alpha,
                replay: self.replay.len(),
            });
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bandit env: one state, action 2 pays +1, others 0.
    struct Bandit {
        n: usize,
    }
    impl Env for Bandit {
        fn obs_dim(&self) -> usize {
            1
        }
        fn n_actions(&self) -> usize {
            4
        }
        fn reset(&mut self, _rng: &mut Rng) -> Vec<f64> {
            self.n += 1;
            vec![0.5]
        }
        fn step(&mut self, action: usize, _rng: &mut Rng) -> (Vec<f64>, f64, bool) {
            let r = if action == 2 { 1.0 } else { 0.0 };
            (vec![0.5], r, true)
        }
    }

    #[test]
    fn sac_learns_the_bandit_and_tunes_alpha() {
        let mut rng = Rng::new(7);
        let cfg = SacConfig {
            lr: 3.0e-3,
            lr_alpha: 1.0e-3,
            warmup: 64,
            batch: 32,
            updates_per_step: 2,
            target_entropy_frac: 0.45,
            ..Default::default()
        };
        let mut tr = SacTrainer::new(1, 4, cfg, &mut rng);
        let mut env = Bandit { n: 0 };
        let _ = tr.train(&mut env, &mut rng, 40, 8);
        // policy concentrates on the paying action
        let probs = tr.policy.forward(&[0.5]);
        assert!(
            probs[2] > 0.8,
            "SAC must learn the paying action: {:?}",
            probs
        );
        // alpha stayed positive and moved (auto-temperature is alive)
        assert!(tr.alpha > 1e-4 && tr.alpha < 10.0);
        // Q learned the expected values (undiscounted: done bandit)
        let (q1, _q2) = tr.critic.forward(&[0.5]);
        assert!((q1[2] - 1.0).abs() < 0.15, "Q[best] {} should approach 1", q1[2]);
        // the twin critics agree (no runaway pessimism on this env)
        let (_a, q2) = tr.critic.forward(&[0.5]);
        assert!((q2[2] - 1.0).abs() < 0.2, "Q2[best] {} too far off", q2[2]);
    }

    #[test]
    fn replay_ring_overwrites_in_order() {
        let mut r = Replay::new(4);
        for i in 0..6 {
            r.push(vec![i as f64], 0, 0.0, vec![], true);
        }
        assert_eq!(r.len(), 4);
        // ring semantics: pushes 4 and 5 replaced slots 0 and 1
        let obs: Vec<f64> = r.items.iter().map(|it| it.obs[0]).collect();
        assert_eq!(obs, vec![4.0, 5.0, 2.0, 3.0]);
        let s = r.sample(3, &mut Rng::new(1));
        assert_eq!(s.len(), 3);
    }

    #[test]
    fn polyak_and_hard_copy() {
        let mut rng = Rng::new(11);
        let mut c = SacCritic::new(3, 4, &mut rng);
        let mut t = SacCritic::new(3, 4, &mut rng);
        // hard copy: identical
        c.hard_copy_into(&mut t);
        let (a1, a2) = c.forward(&[0.1, 0.2, 0.3]);
        let (b1, b2) = t.forward(&[0.1, 0.2, 0.3]);
        for (x, y) in a1.iter().zip(b1.iter()) {
            assert!((x - y).abs() < 1e-12);
        }
        for (x, y) in a2.iter().zip(b2.iter()) {
            assert!((x - y).abs() < 1e-12);
        }
        // polyak with tau=1 == hard copy; with tau=0 nothing moves
        let before = t.c1.w.clone();
        c.polyak_into(&mut t, 0.0);
        assert!((before[0][0] - t.c1.w[0][0]).abs() < 1e-12);
        // tau=1 pulls the target fully to the critic
        c.polyak_into(&mut t, 1.0);
        for (row, rowb) in c.c1.w.iter().zip(t.c1.w.iter()) {
            for (x, y) in row.iter().zip(rowb.iter()) {
                assert!((x - y).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn sac_runs_on_the_tuning_env_smoke() {
        use crate::env::TuneEnv;
        use engine::config::EngineConfig;
        use engine::strategy::StrategyKind;
        let mut rng = Rng::new(3);
        let mut c = EngineConfig::default();
        c.horizon = 300.0;
        c.dt = 0.05;
        c.max_inventory = 8;
        let mut env = TuneEnv::new(c, StrategyKind::MultiLevel, 400, 40);
        let cfg = SacConfig {
            warmup: 200,
            batch: 32,
            updates_per_step: 1,
            replay_cap: 8_000,
            ..Default::default()
        };
        let mut tr = SacTrainer::new(env.obs_dim(), env.n_actions(), cfg, &mut rng);
        let stats = tr.train(&mut env, &mut rng, 3, 2);
        assert_eq!(stats.len(), 3);
        assert!(stats.iter().all(|s| s.mean_return.is_finite() && s.alpha > 0.0));
        assert!(tr.replay.len() > 0);
    }
}
