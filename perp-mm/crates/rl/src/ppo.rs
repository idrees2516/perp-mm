//! PPO trainer (clipped objective, GAE advantages, minibatch epochs).

use micro::Rng;

use crate::mlp::ActorCritic;

/// PPO hyperparameters (the research-standard recipe defaults).
#[derive(Clone, Copy, Debug)]
pub struct PpoConfig {
    pub lr: f64,
    pub clip: f64,
    pub ent_coef: f64,
    pub vf_coef: f64,
    pub gamma: f64,
    pub lambda: f64,
    pub epochs: usize,
    pub minibatch: usize,
    pub max_grad_norm: f64,
    /// Hard cap on steps per episode (safety).
    pub max_ep_steps: usize,
    // ---- PPO+ upgrades (v0.4) ----
    /// Clipped value loss radius (0 = off). PPO-2's value clipping
    /// stabilizes late training when the value head starts chasing
    /// off-policy returns.
    pub value_clip: f64,
    /// Early-stop the inner epochs when the policy moves more than this
    /// (approx KL, nats) — the trust region of the batch.
    pub kl_target: f64,
    /// Final LR as a fraction of `lr` (linear anneal over the run).
    pub anneal_lr_frac: f64,
    /// Final entropy coefficient as a fraction of `ent_coef` (linear
    /// anneal — exploration decays as the policy commits).
    pub anneal_ent_frac: f64,
    /// CVaR tail fraction for the spectral-risk advantage weighting
    /// (0 = off; e.g. 0.15 = optimize the worst 15% of outcomes with
    /// weight `cvar_lambda`).
    pub cvar_alpha: f64,
    /// Mix weight of the CVar spectral weighting (0..1).
    pub cvar_lambda: f64,
}

impl Default for PpoConfig {
    fn default() -> Self {
        PpoConfig {
            lr: 3.0e-4,
            clip: 0.2,
            ent_coef: 0.01,
            vf_coef: 0.5,
            gamma: 0.99,
            lambda: 0.95,
            epochs: 3,
            minibatch: 64,
            max_grad_norm: 0.5,
            max_ep_steps: 20_000,
            value_clip: 0.2,
            kl_target: 0.03,
            anneal_lr_frac: 0.1,
            anneal_ent_frac: 0.25,
            cvar_alpha: 0.0,
            cvar_lambda: 0.5,
        }
    }
}

/// Per-iteration statistics.
#[derive(Clone, Copy, Debug, Default)]
pub struct IterStat {
    pub iteration: usize,
    pub mean_return: f64,
    pub std_return: f64,
    pub mean_entropy: f64,
    pub clip_frac: f64,
    pub mean_adv: f64,
    /// Approx KL (nats) at the END of the update — the trust-region
    /// diagnostic that drives early stopping.
    pub approx_kl: f64,
    /// Effective LR after annealing (diagnostics).
    pub lr: f64,
}

/// One transition of the rollout.
struct Sample {
    obs: Vec<f64>,
    action: usize,
    logp: f64,
    value: f64,
    reward: f64,
    done: bool,
    /// The full behavior-policy distribution (for the approx-KL early
    /// stop — PPO+ upgrade).
    probs_old: Vec<f64>,
}

/// **Spectral-risk (CVaR) advantage weighting**: reweight the batch's
/// advantages toward the worst `alpha`-tail of outcomes — the
/// distributional-risk objective from the 2024-26 MM-RL line (risk-aware
/// market makers optimize tail PnL, not mean PnL).
///
/// * `alpha` — tail fraction (e.g. 0.15 = worst 15% of samples).
/// * `lambda` — mixing weight: `w = (1−λ)·1 + λ·CVaR(worst-tail)`,
///   with the tail weight `1/alpha` normalized so the mean weight is 1.
/// Returns the weighted advantages (mean re-centered to 0).
pub fn spectral_cvar(adv: &[f64], alpha: f64, lambda: f64) -> Vec<f64> {
    let n = adv.len();
    if n == 0 || alpha <= 0.0 || alpha >= 1.0 || lambda <= 0.0 {
        return adv.to_vec();
    }
    // rank the samples by advantage (worst first)
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| adv[a].partial_cmp(&adv[b]).unwrap_or(std::cmp::Ordering::Equal));
    let k = ((alpha * n as f64).ceil() as usize).clamp(1, n);
    let tail: std::collections::HashSet<usize> = idx[..k].iter().copied().collect();
    // weights: (1−λ) everywhere + λ·(1/alpha) in the tail; rescale so the
    // mean weight is exactly 1 (keeps the update scale comparable)
    let tail_w = 1.0 / alpha;
    let mean_raw = (1.0 - lambda) + lambda * tail_w * (k as f64 / n as f64);
    let mean_raw = mean_raw.max(1e-9);
    let out: Vec<f64> = adv
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let w = if tail.contains(&i) {
                (1.0 - lambda) + lambda * tail_w
            } else {
                1.0 - lambda
            };
            w * a / mean_raw
        })
        .collect();
    // re-center
    let m = out.iter().sum::<f64>() / n as f64;
    out.into_iter().map(|v| v - m).collect()
}

/// GAE-lambda advantages + value targets over a flat batch with
/// `done` flags marking episode boundaries.
pub fn gae(batch_rewards: &[f64], values: &[f64], dones: &[bool], gamma: f64, lambda: f64) -> (Vec<f64>, Vec<f64>) {
    let n = batch_rewards.len();
    let mut adv = vec![0.0f64; n];
    let mut g = 0.0;
    for t in (0..n).rev() {
        let next_v = if t + 1 < n { values[t + 1] } else { 0.0 };
        let nonterm = if dones[t] { 0.0 } else { 1.0 };
        let delta = batch_rewards[t] + gamma * next_v * nonterm - values[t];
        g = delta + gamma * lambda * nonterm * g;
        adv[t] = g;
    }
    let ret: Vec<f64> = adv.iter().zip(values.iter()).map(|(a, v)| a + v).collect();
    (adv, ret)
}

/// The PPO trainer.
pub struct PpoTrainer {
    pub ac: ActorCritic,
    pub cfg: PpoConfig,
    opt: crate::mat::Adam,
    /// Last minibatch approx-KL (diagnostics; drives the early stop).
    pub last_kl: f64,
}

impl PpoTrainer {
    pub fn new(ac: ActorCritic, cfg: PpoConfig) -> PpoTrainer {
        let opt = ac.optimizer(cfg.lr);
        PpoTrainer { ac, cfg, opt, last_kl: 0.0 }
    }

    /// Train for `iterations` rounds of `episodes_per_iter` episodes.
    ///
    /// PPO+ (v0.4): value-clipped loss, KL-trust-region early stop of
    /// the inner epochs, linear LR + entropy annealing over the run, and
    /// optional CVaR spectral-risk advantage weighting.
    pub fn train<E: crate::env::Env>(
        &mut self,
        env: &mut E,
        rng: &mut Rng,
        iterations: usize,
        episodes_per_iter: usize,
    ) -> Vec<IterStat> {
        let lr0 = self.cfg.lr;
        let ent0 = self.cfg.ent_coef;
        let mut stats = Vec::new();
        for it in 0..iterations {
            // ---- annealing (linear over the run) ----
            let frac = iterations.max(1) as f64 - 1.0;
            let t = it as f64 / frac.max(1.0);
            let lr_t = lr0 * (1.0 - (1.0 - self.cfg.anneal_lr_frac) * t);
            let ent_t = ent0 * (1.0 - (1.0 - self.cfg.anneal_ent_frac) * t);
            self.opt.lr = lr_t;
            // ---- rollout ----
            let mut batch: Vec<Sample> = Vec::new();
            let mut returns = Vec::new();
            let mut entropies = Vec::new();
            for _ in 0..episodes_per_iter {
                let mut obs = env.reset(rng);
                let mut ep_ret = 0.0;
                let mut steps = 0usize;
                loop {
                    let f = self.ac.forward(&obs);
                    entropies.push(f.entropy);
                    let action = self.ac.sample(rng);
                    let logp = f.probs[action].max(1e-12).ln();
                    let (nobs, reward, done) = env.step(action, rng);
                    batch.push(Sample {
                        obs,
                        action,
                        logp,
                        value: f.value,
                        reward,
                        done,
                        probs_old: f.probs.clone(),
                    });
                    ep_ret += reward;
                    obs = nobs;
                    steps += 1;
                    if done || steps >= self.cfg.max_ep_steps {
                        break;
                    }
                }
                returns.push(ep_ret);
            }
            // ---- GAE ----
            let rewards: Vec<f64> = batch.iter().map(|s| s.reward).collect();
            let values: Vec<f64> = batch.iter().map(|s| s.value).collect();
            let dones: Vec<bool> = batch.iter().map(|s| s.done).collect();
            let (mut adv, ret) = gae(&rewards, &values, &dones, self.cfg.gamma, self.cfg.lambda);
            // ---- spectral-risk (CVaR) weighting BEFORE normalization ----
            if self.cfg.cvar_alpha > 0.0 {
                adv = spectral_cvar(&adv, self.cfg.cvar_alpha, self.cfg.cvar_lambda);
            }
            // advantage normalization (batch-level)
            let mean = adv.iter().sum::<f64>() / adv.len().max(1) as f64;
            let var = adv.iter().map(|a| (a - mean) * (a - mean)).sum::<f64>()
                / adv.len().max(1) as f64;
            let std = var.sqrt().max(1e-8);
            for a in adv.iter_mut() {
                *a = (*a - mean) / std;
            }
            // ---- epochs of minibatch updates (with KL early stop) ----
            let n = batch.len();
            let mut clip_events = 0usize;
            let mut fwd_count = 0usize;
            'epochs: for _ in 0..self.cfg.epochs {
                let mut order: Vec<usize> = (0..n).collect();
                // Fisher-Yates shuffle
                for i in (1..order.len()).rev() {
                    let j = rng.below((i + 1) as u64) as usize;
                    order.swap(i, j);
                }
                for chunk in order.chunks(self.cfg.minibatch.max(1)) {
                    self.ac.zero_grads();
                    let mut clip_hits = 0.0f64;
                    for &i in chunk {
                        let s = &batch[i];
                        let f = self.ac.forward(&s.obs);
                        let _ = f;
                        let (c, _ratio) = self.ac.backward_ppo(
                            s.action,
                            s.logp,
                            adv[i],
                            ret[i],
                            self.cfg.clip,
                            ent_t,
                            self.cfg.vf_coef,
                            s.value,
                            self.cfg.value_clip,
                        );
                        clip_hits += c;
                    }
                    clip_events += clip_hits as usize;
                    fwd_count += chunk.len();
                    // batch mean grads then optimizer step
                    let k = 1.0 / chunk.len() as f64;
                    self.ac.scale_grads(k);
                    self.ac.step(&mut self.opt, self.cfg.max_grad_norm);
                    // ---- KL trust region (measured on this minibatch) ----
                    if self.cfg.kl_target > 0.0 {
                        let mut kl = 0.0f64;
                        for &i in chunk {
                            let f = self.ac.forward(&batch[i].obs);
                            for (pn, po) in f.probs.iter().zip(batch[i].probs_old.iter()) {
                                kl += po.max(1e-12).ln() * (po.max(1e-12) - pn.max(1e-12));
                            }
                        }
                        kl /= chunk.len().max(1) as f64;
                        self.last_kl = kl;
                        if kl > self.cfg.kl_target {
                            break 'epochs;
                        }
                    }
                }
            }
            // final KL diagnostic over the whole batch
            let mut kl_final = 0.0f64;
            for s in batch.iter() {
                let f = self.ac.forward(&s.obs);
                for (pn, po) in f.probs.iter().zip(s.probs_old.iter()) {
                    kl_final += po.max(1e-12).ln() * (po.max(1e-12) - pn.max(1e-12));
                }
            }
            kl_final /= n.max(1) as f64;
            let mean_r = returns.iter().sum::<f64>() / returns.len() as f64;
            let std_r = (returns.iter().map(|r| (r - mean_r) * (r - mean_r)).sum::<f64>()
                / returns.len() as f64)
                .sqrt();
            stats.push(IterStat {
                iteration: it,
                mean_return: mean_r,
                std_return: std_r,
                mean_entropy: entropies.iter().sum::<f64>() / entropies.len().max(1) as f64,
                clip_frac: clip_events as f64 / fwd_count.max(1) as f64,
                mean_adv: adv.iter().sum::<f64>() / adv.len().max(1) as f64,
                approx_kl: kl_final,
                lr: lr_t,
            });
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gae_terminal_boundaries() {
        // two episodes: [1, 1, done], [2, done]
        let (adv, ret) = gae(
            &[1.0, 1.0, 1.0, 2.0, 1.0],
            &[0.5, 0.5, 0.5, 0.5, 0.5],
            &[false, false, true, false, true],
            0.9,
            0.95,
        );
        // finite everywhere, terminal advantages absorb the last reward
        assert!(adv.iter().all(|a| a.is_finite()));
        assert!(ret.iter().all(|r| r.is_finite()));
        // at a done step with no successor: delta = r - v, adv = delta
        let idx_done = 2;
        let expect = 1.0 - 0.5;
        assert!((adv[idx_done] - expect).abs() < 1e-12);
    }

    #[test]
    fn spectral_cvar_weights_the_worst_tail() {
        // 10 advantages; the worst 2 (indices 3, 7) must get the largest
        // weight in the output
        let adv = vec![1.0, 0.5, 2.0, -5.0, 0.8, 1.2, 0.4, -4.0, 1.5, 0.9];
        let out = spectral_cvar(&adv, 0.2, 1.0); // pure CVaR, worst 20%
        // tail samples stay the most negative / are preserved as the tail
        assert!(out[3] < out[0] && out[7] < out[0], "worst tail must stay downweighted into the objective: {:?}", out);
        // mean re-centered to zero
        let m: f64 = out.iter().sum::<f64>() / out.len() as f64;
        assert!(m.abs() < 1e-9, "mean {}", m);
        // disabled variants pass through exactly
        let off = spectral_cvar(&adv, 0.0, 1.0);
        assert_eq!(off, adv);
        let off2 = spectral_cvar(&adv, 0.2, 0.0);
        assert_eq!(off2, adv);
    }

    #[test]
    fn orthogonal_init_starts_near_uniform_and_runs() {
        use crate::mlp::{ActorCritic, Nets};
        let mut rng = Rng::new(21);
        let mut ac = ActorCritic::new_orthogonal(Nets { obs: 6, hidden: 16, actions: 7 }, &mut rng);
        let f = ac.forward(&[0.1; 6]);
        // the 0.01-gain policy head means a nearly-uniform initial policy
        let spread = f.probs.iter().cloned().fold(f64::MIN, f64::max)
            - f.probs.iter().cloned().fold(f64::MAX, f64::min);
        assert!(spread.abs() < 0.02, "initial policy nearly uniform (spread {})", spread);
        assert!(f.value.abs() < 0.5);
        // and one backward pass runs through it
        let (c, _) = ac.backward_ppo(2, f.probs[2].ln(), 1.0, 0.5, 0.2, 0.01, 0.5, f.value, 0.2);
        assert!(c >= 0.0);
    }
}
