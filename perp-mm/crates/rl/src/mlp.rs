//! Actor-critic MLP (policy + value heads) with a manual PPO-clip
//! backward pass.

use crate::mat::{Adam, Affine};
use micro::Rng;

/// Network dims.
#[derive(Clone, Copy, Debug)]
pub struct Nets {
    pub obs: usize,
    pub hidden: usize,
    pub actions: usize,
}

/// Forward-pass outputs.
pub struct Fwd {
    pub probs: Vec<f64>,
    pub value: f64,
    pub entropy: f64,
}

struct Cache {
    x: Vec<f64>,
    h1: Vec<f64>,
    h2: Vec<f64>,
    probs: Vec<f64>,
    value: f64,
}

/// Gram-Schmidt orthogonal rows scaled by `gain` (the deep-RL
/// "orthogonal init" — variance-preserving for the tanh trunk, tiny
/// for the policy head).
fn orthogonal_rows(w: &mut [Vec<f64>], gain: f64, rng: &mut Rng) {
    if w.is_empty() {
        return;
    }
    let d = w[0].len();
    for row in w.iter_mut() {
        for v in row.iter_mut() {
            *v = rng.normal();
        }
    }
    // Gram-Schmidt on the rows
    for i in 0..w.len() {
        for j in 0..i {
            let dot: f64 = w[i].iter().zip(w[j].iter()).map(|(a, b)| a * b).sum();
            for k in 0..d {
                w[i][k] -= dot * w[j][k];
            }
        }
        let norm: f64 = w[i].iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-9);
        for v in w[i].iter_mut() {
            *v *= gain / norm;
        }
    }
}

/// The actor-critic: obs -> tanh(32) -> tanh(32) -> {softmax(actions), value}.
pub struct ActorCritic {
    l1: Affine,
    l2: Affine,
    pol: Affine,
    val: Affine,
    nets: Nets,
    cache: Option<Cache>,
}

impl ActorCritic {
    pub fn new(nets: Nets, rng: &mut Rng) -> ActorCritic {
        ActorCritic {
            l1: Affine::new(nets.obs, nets.hidden, rng),
            l2: Affine::new(nets.hidden, nets.hidden, rng),
            pol: Affine::new(nets.hidden, nets.actions, rng),
            val: Affine::new(nets.hidden, 1, rng),
            nets,
            cache: None,
        }
    }

    /// Orthogonal initialization (IMPALA-style gains) — the standard
    /// for deep RL policy nets: true orthonormal rows via Gram-Schmidt,
    /// scaled by √2 for the tanh trunk, 0.01 for the policy head (nearly
    /// uniform initial policy), 1.0 for the value head.
    pub fn new_orthogonal(nets: Nets, rng: &mut Rng) -> ActorCritic {
        let mut ac = ActorCritic::new(nets, rng);
        orthogonal_rows(&mut ac.l1.w, (2.0f64).sqrt(), rng);
        orthogonal_rows(&mut ac.l2.w, (2.0f64).sqrt(), rng);
        orthogonal_rows(&mut ac.pol.w, 0.01, rng);
        orthogonal_rows(&mut ac.val.w, 1.0, rng);
        for b in ac.l1.b.iter_mut() {
            *b = 0.0;
        }
        for b in ac.l2.b.iter_mut() {
            *b = 0.0;
        }
        for b in ac.pol.b.iter_mut() {
            *b = 0.0;
        }
        for b in ac.val.b.iter_mut() {
            *b = 0.0;
        }
        ac
    }

    pub fn nets(&self) -> Nets {
        self.nets
    }

    pub fn forward(&mut self, x: &[f64]) -> Fwd {
        let z1 = self.l1.forward(x);
        let h1: Vec<f64> = z1.iter().map(|v| v.tanh()).collect();
        let z2 = self.l2.forward(&h1);
        let h2: Vec<f64> = z2.iter().map(|v| v.tanh()).collect();
        let logits = self.pol.forward(&h2);
        let value = self.val.forward(&h2)[0];
        // numerically stable softmax
        let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|l| (l - m).exp()).collect();
        let z: f64 = exps.iter().sum();
        let probs: Vec<f64> = exps.iter().map(|e| e / z).collect();
        let entropy = -probs.iter().map(|p| p * p.max(1e-12).ln()).sum::<f64>();
        self.cache = Some(Cache { x: x.to_vec(), h1, h2, probs: probs.clone(), value });
        Fwd { probs, value, entropy }
    }

    /// Sample an action from the current forward probs.
    pub fn sample(&self, rng: &mut Rng) -> usize {
        let u = rng.uniform();
        let mut acc = 0.0;
        for (i, p) in self.cache.as_ref().unwrap().probs.iter().enumerate() {
            acc += p;
            if u < acc {
                return i;
            }
        }
        self.cache.as_ref().unwrap().probs.len() - 1
    }

    /// Greedy action (evaluation).
    pub fn argmax(&self) -> usize {
        let probs = &self.cache.as_ref().unwrap().probs;
        let mut best = 0;
        let mut bp = f64::NEG_INFINITY;
        for (i, p) in probs.iter().enumerate() {
            if *p > bp {
                bp = *p;
                best = i;
            }
        }
        best
    }

    /// One-sample PPO backward pass: accumulates gradients into the
    /// layers (caller divides by the minibatch count before stepping).
    ///
    /// * `action` — the sampled action index
    /// * `logp_old` — log prob under the behavior policy
    /// * `adv` — the GAE advantage (normalized)
    /// * `ret` — the value target
    /// * `clip` — PPO clip parameter
    /// * `ent_coef`, `vf_coef` — entropy bonus / value coefficients
    /// * `v_old` — behavior-policy value (for the clipped value loss)
    /// * `v_clip` — value-clip radius (0 disables clipping)
    pub fn backward_ppo(
        &mut self,
        action: usize,
        logp_old: f64,
        adv: f64,
        ret: f64,
        clip: f64,
        ent_coef: f64,
        vf_coef: f64,
        v_old: f64,
        v_clip: f64,
    ) -> (f64, f64) {
        let cache = self.cache.as_ref().expect("forward before backward");
        let logp_new = cache.probs[action].max(1e-12).ln();
        let ratio = (logp_new - logp_old).exp();
        // which branch of min(ratio*A, clip(ratio)*A) is active?
        let clipped = if adv >= 0.0 {
            ratio > 1.0 + clip
        } else {
            ratio < 1.0 - clip
        };
        let coef = if clipped { 0.0 } else { -adv * ratio };

        // policy-head logits gradient:
        //   d(-surr)/dz_i = coef * (onehot_i - p_i)
        //   entropy bonus: d(-ent_coef * H)/dz_i = ent_coef * p_i (logp_i + H)
        let entropy = -cache
            .probs
            .iter()
            .map(|p| p * p.max(1e-12).ln())
            .sum::<f64>();
        let mut dz_pol = vec![0.0; self.nets.actions];
        for (i, p) in cache.probs.iter().enumerate() {
            let onehot = if i == action { 1.0 } else { 0.0 };
            dz_pol[i] = coef * (onehot - p) + ent_coef * p * (p.max(1e-12).ln() + entropy);
        }
        // value-head gradient with the PPO-2 clipped target:
        //   v* = v_old + clip(v − v_old, ±ε); take whichever of (v, v*)
        //   is FARTHER from ret (max of the two squared losses)
        let v = cache.value;
        let v_star = v_old + (v - v_old).clamp(-v_clip.max(0.0), v_clip.max(0.0));
        let v_use = if (v_star - ret).abs() > (v - ret).abs() { v_star } else { v };
        let dz_val = [vf_coef * (v_use - ret)];

        // heads backward (both feed the shared trunk h2)
        let mut dh2 = self.pol.backward(&dz_pol);
        let dh2_val = self.val.backward(&dz_val);
        for (a, b) in dh2.iter_mut().zip(dh2_val.iter()) {
            *a += b;
        }
        // tanh'
        let dz2: Vec<f64> = dh2
            .iter()
            .zip(cache.h2.iter())
            .map(|(d, h)| d * (1.0 - h * h))
            .collect();
        let dh1 = self.l2.backward(&dz2);
        let dz1: Vec<f64> = dh1
            .iter()
            .zip(cache.h1.iter())
            .map(|(d, h)| d * (1.0 - h * h))
            .collect();
        self.l1.backward(&dz1);
        (((ratio - 1.0).abs() > clip) as u64 as f64, ratio)
    }

    /// Build the Adam optimizer over this net's layers.
    pub fn optimizer(&self, lr: f64) -> Adam {
        Adam::new(&[&self.l1, &self.l2, &self.pol, &self.val], lr)
    }

    /// One optimizer step (grads must already be the batch mean).
    pub fn step(&mut self, opt: &mut Adam, max_grad_norm: f64) {
        let mut layers = [&mut self.l1, &mut self.l2, &mut self.pol, &mut self.val];
        opt.step(&mut layers, max_grad_norm);
    }

    pub fn zero_grads(&mut self) {
        self.l1.zero_grad();
        self.l2.zero_grad();
        self.pol.zero_grad();
        self.val.zero_grad();
    }

    /// Scale all layer grads (to form the batch mean).
    pub fn scale_grads(&mut self, k: f64) {
        self.l1.scale_grads(k);
        self.l2.scale_grads(k);
        self.pol.scale_grads(k);
        self.val.scale_grads(k);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_is_a_distribution_and_backprop_runs() {
        let mut rng = Rng::new(3);
        let mut ac = ActorCritic::new(Nets { obs: 5, hidden: 8, actions: 3 }, &mut rng);
        let f = ac.forward(&[0.1, -0.2, 0.3, 0.0, 1.0]);
        assert!(f.probs.iter().sum::<f64>() > 0.999);
        assert!(f.probs.iter().all(|p| p > &0.0));
        assert!(f.entropy > 0.0);
        let a = ac.sample(&mut rng);
        let (cf, _r) = ac.backward_ppo(a, (f.probs[a]).ln(), 0.5, 1.0, 0.2, 0.01, 0.5, f.value, 0.2);
        assert!(cf >= 0.0);
        ac.zero_grads();
    }

    /// Gradient sanity: the policy loss decreases when moving in the
    /// negative-gradient direction (finite-difference check on the
    /// chosen action's log prob).
    #[test]
    fn policy_gradient_pushes_probability_of_good_actions_up() {
        let mut rng = Rng::new(5);
        let mut ac = ActorCritic::new(Nets { obs: 2, hidden: 8, actions: 4 }, &mut rng);
        let x = [0.5, -0.5];
        let f = ac.forward(&x);
        // action 2 was "good" with adv = +2
        let a = 2;
        let _ = ac.backward_ppo(a, f.probs[a].ln(), 2.0, 0.0, 0.2, 0.0, 0.0, f.value, 0.2);
        // apply the raw gradient as a descent step (lr=0.1, no adam)
        let lr = 0.5;
        for (o, row) in ac.l1.gw.iter().enumerate() {
            for (i, g) in row.iter().enumerate() {
                ac.l1.w[o][i] -= lr * g;
            }
        }
        for (o, g) in ac.l1.gb.iter().enumerate() {
            ac.l1.b[o] -= lr * g;
        }
        for (o, row) in ac.l2.gw.iter().enumerate() {
            for (i, g) in row.iter().enumerate() {
                ac.l2.w[o][i] -= lr * g;
            }
        }
        for (o, g) in ac.l2.gb.iter().enumerate() {
            ac.l2.b[o] -= lr * g;
        }
        for (o, row) in ac.pol.gw.iter().enumerate() {
            for (i, g) in row.iter().enumerate() {
                ac.pol.w[o][i] -= lr * g;
            }
        }
        for (o, g) in ac.pol.gb.iter().enumerate() {
            ac.pol.b[o] -= lr * g;
        }
        let f2 = ac.forward(&x);
        assert!(
            f2.probs[a] > f.probs[a],
            "prob of the advantaged action should rise: {} -> {}",
            f.probs[a],
            f2.probs[a]
        );
    }
}
