//! Dense affine block (weights + bias + parallel grads), tanh/sigmoid/softmax
//! helpers and a flat-block Adam — the whole crate is `#![forbid(unsafe_code)]`
//! with zero external dependencies, matching the workspace discipline.

use micro::Rng;

/// An affine block: `y = W·x + b`, row-major `w` (r rows × c cols).
pub struct Affine {
    pub r: usize,
    pub c: usize,
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub gw: Vec<f64>,
    pub gb: Vec<f64>,
}

impl Affine {
    /// New affine with scaled uniform init.
    pub fn new(r: usize, c: usize, scale: f64, rng: &mut Rng) -> Affine {
        let w = (0..r * c).map(|_| (rng.uniform() * 2.0 - 1.0) * scale).collect();
        Affine {
            r,
            c,
            w,
            b: vec![0.0; r],
            gw: vec![0.0; r * c],
            gb: vec![0.0; r],
        }
    }

    /// `y = W·x + b` (no activation).
    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        let mut y = self.b.clone();
        for (i, yi) in y.iter_mut().enumerate() {
            let row = &self.w[i * self.c..(i + 1) * self.c];
            let mut acc = *yi;
            for (wv, xv) in row.iter().zip(x.iter()) {
                acc += wv * xv;
            }
            *yi = acc;
        }
        y
    }

    /// Accumulate grads from `dy` (input `x`); returns `dx`.
    pub fn backward(&mut self, dy: &[f64], x: &[f64]) -> Vec<f64> {
        let mut dx = vec![0.0; self.c];
        for (i, d) in dy.iter().enumerate() {
            if *d == 0.0 {
                continue;
            }
            self.gb[i] += d;
            let base = i * self.c;
            for j in 0..self.c {
                self.gw[base + j] += d * x[j];
                dx[j] += self.w[base + j] * d;
            }
        }
        dx
    }

    pub fn zero_grads(&mut self) {
        for g in self.gw.iter_mut() {
            *g = 0.0;
        }
        for g in self.gb.iter_mut() {
            *g = 0.0;
        }
    }
}

/// A scalar parameter with a parallel gradient (temperatures etc.).
#[derive(Clone, Copy, Debug)]
pub struct Scalar {
    pub v: f64,
    pub g: f64,
}

impl Scalar {
    pub const fn new(v: f64) -> Scalar {
        Scalar { v, g: 0.0 }
    }
}

/// Numerically stable softmax.
pub fn softmax(z: &[f64]) -> Vec<f64> {
    let m = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = z.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    let s = if s <= 1e-12 { 1.0 } else { s };
    e.into_iter().map(|v| v / s).collect()
}

/// Numerically stable sigmoid.
pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Natural log clamped away from 0.
pub fn logsafe(p: f64) -> f64 {
    p.max(1e-12).ln()
}

/// Flat-block Adam: one optimizer instance owns `m`/`v` for the whole
/// parameter vector; blocks are stepped in a fixed order via
/// [`Adam::block`], and [`Adam::finish_pass`] resets the cursor.
pub struct Adam {
    m: Vec<f64>,
    v: Vec<f64>,
    t: u64,
    pub lr: f64,
    b1: f64,
    b2: f64,
    eps: f64,
    cursor: usize,
}

impl Adam {
    pub fn new(total: usize, lr: f64) -> Adam {
        Adam {
            m: vec![0.0; total],
            v: vec![0.0; total],
            t: 0,
            lr,
            b1: 0.9,
            b2: 0.999,
            eps: 1e-8,
            cursor: 0,
        }
    }

    /// Step one parameter block (`w` paired with its grads `g`), in the
    /// fixed construction order. Bias correction uses `t+1` so the very
    /// first pass divides by `1−β¹` (not zero).
    pub fn block(&mut self, w: &mut [f64], g: &[f64]) {
        debug_assert_eq!(w.len(), g.len(), "param/grad block length mismatch");
        let t = self.t + 1;
        for (i, (wi, gi)) in w.iter_mut().zip(g.iter()).enumerate() {
            let idx = self.cursor + i;
            if idx >= self.m.len() {
                break;
            }
            self.m[idx] = self.b1 * self.m[idx] + (1.0 - self.b1) * gi;
            self.v[idx] = self.b2 * self.v[idx] + (1.0 - self.b2) * gi * gi;
            let mhat = self.m[idx] / (1.0 - self.b1.powi(t as i32));
            let vhat = self.v[idx] / (1.0 - self.b2.powi(t as i32));
            *wi -= self.lr * mhat / (vhat.sqrt() + self.eps);
        }
        self.cursor += w.len();
    }

    /// End of a full parameter pass: bump `t`, check the cursor.
    pub fn finish_pass(&mut self) -> bool {
        self.t += 1;
        let ok = self.cursor == self.m.len();
        self.cursor = 0;
        ok
    }
}

/// Weighted index sample (for rollout sampling from any distribution).
pub fn sample_from(probs: &[f64], u: f64) -> usize {
    let mut acc = 0.0;
    for (i, p) in probs.iter().enumerate() {
        acc += p;
        if u < acc {
            return i;
        }
    }
    probs.len().saturating_sub(1)
}
