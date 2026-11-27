//! Typed decision heads — the answer-producing side of Laya.
//!
//! Each registered question owns one head over the shared
//! representation `r` (H) concatenated with the question's learned
//! embedding (Q): a **choice head** is a K-way softmax, a **score head**
//! is a single sigmoid. Both are temperature-calibrated (see
//! [`crate::calib`]); both are trained by distillation
//! ([`crate::laya::Laya::learn`]) with cross-entropy / binary-CE — no
//! autoregression anywhere, one matrix-vector per head.

use micro::Rng;

use crate::net::{sigmoid, softmax, Affine};
use crate::types::{Answer, Kind, Question};

/// One head (per registered question).
pub struct Head {
    pub q: Question,
    /// Head weights over [r | qemb] (K × D).
    pub w: Affine,
    /// Calibration temperature (learned by the calibration controller,
    /// not by gradient — stable by construction).
    pub tau: f64,
    /// Last forward's loss (diagnostics).
    pub last_loss: f64,
}

impl Head {
    pub fn new(q: Question, rng: &mut Rng) -> Head {
        let k = q.k();
        let d = crate::encoder::H + crate::encoder::Q;
        let scale = (2.0 / d as f64).sqrt() * 0.5;
        Head {
            q,
            w: Affine::new(k, d, scale, rng),
            tau: 1.0,
            last_loss: 0.0,
        }
    }

    pub fn k(&self) -> usize {
        self.q.k()
    }

    /// Forward: `probs` over the K labels (score heads: single sigmoid).
    pub fn forward(&self, r: &[f64], qemb: &[f64]) -> Vec<f64> {
        let mut y = Vec::with_capacity(r.len() + qemb.len());
        y.extend_from_slice(r);
        y.extend_from_slice(qemb);
        let z = self.w.forward(&y);
        let zc: Vec<f64> = z.iter().map(|v| v / self.tau.max(1e-3)).collect();
        match self.q.kind {
            Kind::Score => vec![sigmoid(zc[0])],
            _ => softmax(&zc),
        }
    }

    /// Backward: accumulate head grads + return grads on `[r | qemb]`
    /// given a target distribution `t` (CE / BCE loss).
    pub fn backward(&mut self, r: &[f64], qemb: &[f64], t: &[f64]) -> Vec<f64> {
        let probs = self.forward(r, qemb);
        let k = self.k();
        let mut y = Vec::with_capacity(r.len() + qemb.len());
        y.extend_from_slice(r);
        y.extend_from_slice(qemb);
        // dL/dz[k] = (p[k] − t[k]) / τ  (softmax-CE and sigmoid-BCE
        // share this form; τ is the temperature actually applied)
        let mut dz: Vec<f64> = Vec::with_capacity(k);
        let mut loss = 0.0;
        for kk in 0..k {
            let p = probs.get(kk).copied().unwrap_or(0.0);
            let tk = t.get(kk).copied().unwrap_or(0.0);
            loss -= tk * crate::net::logsafe(p);
            dz.push((p - tk) / self.tau.max(1e-3));
        }
        let dy = self.w.backward(&dz, &y);
        let (dr, dq) = dy.split_at(r.len());
        // hand grads back through the split caller (concat layout)
        // — we return them packed; `Laya::learn` unpacks into encoder
        // and qemb grads.
        let mut packed = Vec::with_capacity(dr.len() + dq.len());
        packed.extend_from_slice(dr);
        packed.extend_from_slice(dq);
        self.last_loss = loss;
        packed
    }

    /// Build the Answer record from probs.
    pub fn answer(&self, probs: Vec<f64>) -> Answer {
        let chosen = match self.q.kind {
            Kind::Score => {
                let p = probs[0];
                if p >= 0.5 {
                    1
                } else {
                    0
                }
            }
            _ => {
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
        };
        let confidence = match self.q.kind {
            Kind::Score => (2.0 * probs[0] - 1.0).abs(),
            _ => probs[chosen],
        };
        Answer {
            qid: self.q.id,
            kind: self.q.kind,
            probs,
            chosen,
            confidence,
        }
    }
}
