//! The shared state encoder — the "read the state once" part of Laya.
//!
//! Laya's encoder is a ModernBERT backbone; our distilled core keeps the
//! structural property that matters for the decision loop:
//!
//! 1. numeric features are **projected** (`W_num·x + b`),
//! 2. state tokens are **hashed into an embedding bag** (FNV-1a → row of
//!    `W_tok`, mean-pooled — the token path of the encoder),
//! 3. both fuse into one hidden layer, then one shared representation
//!    `r` — every typed head reads the SAME `r` (single pass, no decoding
//!    loop, no autoregression).

use micro::Rng;

use crate::net::Affine;

/// FNV-1a 64 over bytes — the hashing trick for the token bag.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Token-bucket vocabulary size (hashing trick — collisions are benign
/// noise for a mean-pooled bag, exactly why the trick scales).
pub const TOK_BUCKETS: usize = 256;

/// Hidden geometry (fixed — the distilled core is deliberately tiny;
/// the whole net is O(10³) parameters so a full question-set pass costs
/// microseconds).
pub const H1: usize = 24; // fusion layer
pub const H: usize = 16; // shared representation
pub const Q: usize = 8; // per-question embedding

/// The state encoder.
pub struct Encoder {
    /// Numeric projection (H1 × n_in).
    pub w_num: Affine,
    /// Token embedding bag (H1 × TOK_BUCKETS).
    pub w_tok: Affine,
    /// Fusion → shared representation (H × H1).
    pub w2: Affine,
}

impl Encoder {
    /// New encoder for `n_in` numeric features.
    pub fn new(n_in: usize, rng: &mut Rng) -> Encoder {
        let s1 = (2.0 / n_in.max(1) as f64).sqrt();
        let s2 = (2.0 / H1 as f64).sqrt();
        let st = (2.0 / TOK_BUCKETS as f64).sqrt() * 0.25; // small: bag path starts quiet
        Encoder {
            w_num: Affine::new(H1, n_in, s1, rng),
            w_tok: Affine::new(H1, TOK_BUCKETS, st, rng),
            w2: Affine::new(H, H1, s2, rng),
        }
    }

    /// Forward: the ONE state read per decision. Returns `(h0, r)` —
    /// `r` is the shared representation every head consumes.
    pub fn forward(&self, x: &[f64], tokens: &[String]) -> (Vec<f64>, Vec<f64>) {
        // numeric projection
        let mut u = self.w_num.forward(x);
        // hashed token bag → mean-pooled embedding, added into the same
        // fusion units (both paths see the same hidden state)
        let n_tok = tokens.len().max(1) as f64;
        for (i, ui) in u.iter_mut().enumerate() {
            let mut acc = 0.0;
            for tok in tokens {
                let bucket = (fnv1a(tok.as_bytes()) % TOK_BUCKETS as u64) as usize;
                acc += self.w_tok.w[i * TOK_BUCKETS + bucket];
            }
            *ui += acc / n_tok;
        }
        let h0: Vec<f64> = u.iter().map(|v| v.tanh()).collect();
        let r = self.w2.forward(&h0);
        let r: Vec<f64> = r.iter().map(|v| v.tanh()).collect();
        (h0, r)
    }

    /// Backward given the gradient on the shared representation `r`.
    /// Returns the gradient on the numeric input (unused by heads, but
    /// kept for API completeness / diagnostics).
    pub fn backward(&mut self, x: &[f64], tokens: &[String], h0: &[f64], r: &[f64], dr: &[f64]) -> Vec<f64> {
        // r = tanh(w2·h0 + b2)
        let dz2: Vec<f64> = dr.iter().zip(r.iter()).map(|(d, v)| d * (1.0 - v * v)).collect();
        // dz2 -> grads on w2, dh0
        let dh0 = self.w2.backward(&dz2, h0);
        // h0 = tanh(u);  u = W_num·x + b + tokenbag
        let du: Vec<f64> = dh0.iter().zip(h0.iter()).map(|(d, v)| d * (1.0 - v * v)).collect();
        let dx = self.w_num.backward(&du, x);
        // token bag: mean-pool grads spread over the tokens' buckets
        let n_tok = tokens.len().max(1) as f64;
        for (i, dui) in du.iter().enumerate() {
            if *dui == 0.0 {
                continue;
            }
            let g = dui / n_tok;
            for tok in tokens {
                let bucket = (fnv1a(tok.as_bytes()) % TOK_BUCKETS as u64) as usize;
                self.w_tok.gw[i * TOK_BUCKETS + bucket] += g;
            }
        }
        dx
    }

    pub fn zero_grads(&mut self) {
        self.w_num.zero_grads();
        self.w_tok.zero_grads();
        self.w2.zero_grads();
    }
}

/// Per-question learned embedding (the question's "address" in the
/// shared representation — Laya encodes the question text; we learn the
/// embedding directly, one vector per registered question).
#[derive(Clone)]
pub struct QEmb {
    pub v: Vec<f64>,  // Q
    pub g: Vec<f64>,  // Q grads
}

impl QEmb {
    pub fn new(rng: &mut Rng) -> QEmb {
        let v = (0..Q).map(|_| rng.uniform() * 0.2 - 0.1).collect();
        QEmb { v, g: vec![0.0; Q] }
    }

    pub fn zero_grads(&mut self) {
        for g in self.g.iter_mut() {
            *g = 0.0;
        }
    }
}
