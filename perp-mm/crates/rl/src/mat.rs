//! Dense affine layer with manual backward pass (zero-dependency ML).

use micro::Rng;

/// `y = W x + b` with cached input for backprop.
pub struct Affine {
    /// `w[out][in]`
    pub w: Vec<Vec<f64>>,
    pub b: Vec<f64>,
    /// Gradient accumulators (`gw[out][in]`, `gb[out]`).
    pub gw: Vec<Vec<f64>>,
    pub gb: Vec<f64>,
    x_cache: Vec<f64>,
    out_dim: usize,
    in_dim: usize,
}

impl Affine {
    /// Xavier/He-style init: N(0, 1/sqrt(fan_in)).
    pub fn new(fan_in: usize, fan_out: usize, rng: &mut Rng) -> Affine {
        let std = 1.0 / (fan_in as f64).sqrt();
        let w = (0..fan_out)
            .map(|_| (0..fan_in).map(|_| rng.normal() * std).collect())
            .collect();
        let gw = (0..fan_out).map(|_| vec![0.0; fan_in]).collect();
        Affine {
            w,
            b: vec![0.0; fan_out],
            gw,
            gb: vec![0.0; fan_out],
            x_cache: vec![0.0; fan_in],
            out_dim: fan_out,
            in_dim: fan_in,
        }
    }

    pub fn forward(&mut self, x: &[f64]) -> Vec<f64> {
        debug_assert_eq!(x.len(), self.in_dim);
        self.x_cache = x.to_vec();
        let mut y = self.b.clone();
        for (o, wo) in self.w.iter().enumerate() {
            let mut s = self.b[o];
            for (i, xi) in x.iter().enumerate() {
                s += wo[i] * xi;
            }
            y[o] = s;
        }
        y
    }

    /// `dx = W^T dy`; accumulates `gw += dy x^T`, `gb += dy`.
    pub fn backward(&mut self, dy: &[f64]) -> Vec<f64> {
        debug_assert_eq!(dy.len(), self.out_dim);
        let mut dx = vec![0.0; self.in_dim];
        for (o, d) in dy.iter().enumerate() {
            self.gb[o] += d;
            let gwo = &mut self.gw[o];
            for (i, xi) in self.x_cache.iter().enumerate() {
                gwo[i] += d * xi;
                dx[i] += self.w[o][i] * d;
            }
        }
        dx
    }

    /// Public scale hook for sibling modules in this workspace.
    pub fn scale_grads_pub(&mut self, k: f64) {
        self.scale_grads(k)
    }

    pub fn zero_grad(&mut self) {
        for row in self.gw.iter_mut() {
            for v in row.iter_mut() {
                *v = 0.0;
            }
        }
        for v in self.gb.iter_mut() {
            *v = 0.0;
        }
    }

    /// Global-norm clip of this layer's grads; returns squared norm.
    pub(crate) fn grad_sq_norm(&self) -> f64 {
        let mut s = 0.0;
        for row in self.gw.iter() {
            for v in row.iter() {
                s += v * v;
            }
        }
        for v in self.gb.iter() {
            s += v * v;
        }
        s
    }

    pub(crate) fn scale_grads(&mut self, k: f64) {
        for row in self.gw.iter_mut() {
            for v in row.iter_mut() {
                *v *= k;
            }
        }
        for v in self.gb.iter_mut() {
            *v *= k;
        }
    }
}

/// Adam optimizer over the layers of an `ActorCritic`.
pub struct Adam {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    t: u64,
    /// per-layer (mw, mb, vw, vb) moments, flattened layer index order.
    m: Vec<(Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>, Vec<f64>)>,
}

impl Adam {
    pub fn new(layers: &[&Affine], lr: f64) -> Adam {
        let m = layers
            .iter()
            .map(|l| {
                (
                    vec![vec![0.0; l.in_dim]; l.out_dim],
                    vec![0.0; l.out_dim],
                    vec![vec![0.0; l.in_dim]; l.out_dim],
                    vec![0.0; l.out_dim],
                )
            })
            .collect();
        Adam { lr, beta1: 0.9, beta2: 0.999, eps: 1e-8, t: 0, m }
    }

    /// One Adam step across all layers (grads are consumed; grads must
    /// already be the batch mean). Applies global-norm clipping.
    pub fn step(&mut self, layers: &mut [&mut Affine], max_grad_norm: f64) {
        self.t += 1;
        // global norm across layers
        let mut sq = 0.0;
        for l in layers.iter() {
            sq += l.grad_sq_norm();
        }
        let norm = sq.sqrt();
        if max_grad_norm > 0.0 && norm > max_grad_norm {
            let k = max_grad_norm / (norm + 1e-12);
            for l in layers.iter_mut() {
                l.scale_grads(k);
            }
        }
        let (b1, b2) = (self.beta1, self.beta2);
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        for (li, l) in layers.iter_mut().enumerate() {
            let (mw, mb, vw, vb) = &mut self.m[li];
            for o in 0..l.out_dim {
                mb[o] = b1 * mb[o] + (1.0 - b1) * l.gb[o];
                vb[o] = b2 * vb[o] + (1.0 - b2) * l.gb[o] * l.gb[o];
                l.b[o] -= self.lr * (mb[o] / bc1) / ((vb[o] / bc2).sqrt() + self.eps);
                for i in 0..l.in_dim {
                    mw[o][i] = b1 * mw[o][i] + (1.0 - b1) * l.gw[o][i];
                    vw[o][i] = b2 * vw[o][i] + (1.0 - b2) * l.gw[o][i] * l.gw[o][i];
                    l.w[o][i] -= self.lr
                        * (mw[o][i] / bc1)
                        / ((vw[o][i] / bc2).sqrt() + self.eps);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_backward_matches_manual_small_case() {
        let mut rng = Rng::new(7);
        let mut l = Affine::new(2, 3, &mut rng);
        // fixed weights for a hand-check
        l.w = vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]];
        l.b = vec![0.5, -0.5, 0.0];
        let y = l.forward(&[1.0, 1.0]);
        assert_eq!(y, vec![3.5, 6.5, 11.0]);
        let dx = l.backward(&[1.0, 0.0, 0.0]);
        // dx = W^T dy = [1*1+3*0+5*0, 2*1+4*0+6*0] = [1, 2]
        assert_eq!(dx, vec![1.0, 2.0]);
        // gw[0] = dy (1,0,0 row 0) x^T = [1,1]
        assert_eq!(l.gw[0], vec![1.0, 1.0]);
        assert_eq!(l.gb[0], 1.0);
    }

    #[test]
    fn adam_converges_on_quadratic() {
        // minimize (w-3)^2 via manual grads on a 1->1 layer
        let mut rng = Rng::new(11);
        let mut l = Affine::new(1, 1, &mut rng);
        l.w = vec![vec![0.0]];
        l.b = vec![3.0]; // target: b -> 0 by grad 2*b... let's train w->3 with x=1
        let mut opt = Adam::new(&[&l], 0.05);
        for _ in 0..200 {
            l.zero_grad();
            let _ = l.forward(&[1.0]);
            // d/dw (w-3)^2 = 2(w-3)
            let g = 2.0 * (l.w[0][0] - 3.0);
            l.gw[0][0] += g;
            let mut ls = [&mut l];
            opt.step(&mut ls, 0.0);
        }
        assert!((l.w[0][0] - 3.0).abs() < 0.05, "{}", l.w[0][0]);
    }
}
