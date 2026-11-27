//! The Laya decision engine — one state read, every typed question
//! answered in the same forward pass, online-distilled from outcomes.
//!
//! This is the distilled core of the Laya System-1 model
//! (convaiinnovations/NandhaKishorM, Apache-2.0): a **shared encoder**
//! over the state + **typed decision heads** (choice / score / bool),
//! **non-autoregressive** (no decoding loop — the answer IS the head
//! output), **calibrated** (per-head temperature + reliability
//! diagram), **routed** by question schema ([`crate::router`]), and
//! **trainable online** ([`Laya::learn`]) — which is the property the
//! RL loop exploits: the System-1 model reads the market, its answers
//! guide the policy, and realized outcomes distill back into it.

use std::time::Instant;

use micro::Rng;

use crate::calib::Calib;
use crate::encoder::{Encoder, QEmb};
use crate::heads::Head;
use crate::net::{sigmoid, softmax, Adam};
use crate::router::Router;
use crate::types::{Answer, Kind, Question, Request, StateView, Target};

/// A full decision record (answers + calibration + latency).
#[derive(Clone, Debug)]
pub struct Decision {
    pub answers: Vec<Answer>,
    /// Wall-clock latency of the single forward pass, microseconds.
    pub latency_us: f64,
    /// Per-question ECE (post-calibration).
    pub ece: Vec<f64>,
    /// Per-question rolling accuracy (soft for scores).
    pub accuracy: Vec<f64>,
    /// Per-question temperature in force.
    pub tau: Vec<f64>,
}

/// Engine-level stats for the panel / TUI.
#[derive(Clone, Copy, Debug, Default)]
pub struct LayaStats {
    pub decisions: u64,
    pub learn_steps: u64,
    pub mean_latency_us: f64,
    pub max_latency_us: f64,
}

impl LayaStats {
    fn observe(&mut self, us: f64) {
        self.decisions += 1;
        let n = self.decisions as f64;
        self.mean_latency_us += (us - self.mean_latency_us) / n;
        if us > self.max_latency_us {
            self.max_latency_us = us;
        }
    }
}

/// The engine.
pub struct Laya {
    pub enc: Encoder,
    /// One learned embedding per registered question.
    pub qemb: Vec<QEmb>,
    pub heads: Vec<Head>,
    pub router: Router,
    /// Per-head calibration (parallel to `heads`).
    pub calib: Vec<Calib>,
    pub stats: LayaStats,
    opt: Adam,
}

impl Laya {
    /// Build the engine for `n_in` numeric state features and a fixed
    /// question set.
    pub fn new(n_in: usize, questions: &[Question], rng: &mut Rng) -> Laya {
        let enc = Encoder::new(n_in, rng);
        let mut qemb = Vec::with_capacity(questions.len());
        let mut heads = Vec::with_capacity(questions.len());
        for q in questions {
            qemb.push(QEmb::new(rng));
            heads.push(Head::new(q.clone(), rng));
        }
        let total = {
            use crate::encoder::{H1, TOK_BUCKETS, Q as QD, H};
            let mut t = 0usize;
            t += enc.w_num.w.len() + enc.w_num.b.len();
            t += enc.w_tok.w.len(); // token table has no bias in force
            t += enc.w2.w.len() + enc.w2.b.len();
            t += questions.len() * QD;
            for h in &heads {
                t += h.w.w.len() + h.w.b.len();
            }
            let _ = (H1, TOK_BUCKETS, H);
            t
        };
        Laya {
            enc,
            qemb,
            heads,
            router: Router::new(),
            calib: (0..questions.len()).map(|_| Calib::new()).collect(),
            stats: LayaStats::default(),
            opt: Adam::new(total, 1.0e-3),
        }
    }

    /// Number of numeric input features.
    pub fn n_in(&self) -> usize {
        self.enc.w_num.c
    }

    /// The question set (in registration order).
    pub fn questions(&self) -> Vec<Question> {
        self.heads.iter().map(|h| h.q.clone()).collect()
    }

    /// **Decide**: read the state ONCE, answer every registered question
    /// in the same pass. Non-autoregressive by construction — there is
    /// no second forward, no sampling, no decode.
    pub fn decide(&mut self, state: &StateView) -> Decision {
        let t0 = Instant::now();
        let (_h0, r) = self.enc.forward(&state.x, &state.tokens);
        let answers = self.answer_all(&r);
        let us = t0.elapsed().as_secs_f64() * 1.0e6;
        self.stats.observe(us);
        Decision {
            answers,
            latency_us: us,
            ece: self.calib.iter().map(|c| c.ece()).collect(),
            accuracy: self.calib.iter().map(|c| c.accuracy()).collect(),
            tau: self.heads.iter().map(|h| h.tau).collect(),
        }
    }

    /// Batch predict: one state encoding per request (regardless of how
    /// many questions the request carries — the Laya batch-sharing
    /// semantics). Answers returned in input order.
    pub fn predict_batch(&mut self, reqs: &[Request]) -> Vec<Vec<Answer>> {
        let mut out = Vec::with_capacity(reqs.len());
        let t0 = Instant::now();
        for req in reqs {
            let (_h0, r) = self.enc.forward(&req.state.x, &req.state.tokens);
            // route this request's questions, answer each from the
            // shared representation
            let mut answers = Vec::with_capacity(req.questions.len());
            for q in &req.questions {
                if let Some(hi) = self.router.route(&self.heads, q.id) {
                    let probs = self.heads[hi].forward(&r, &self.qemb[hi].v);
                    answers.push(self.heads[hi].answer(probs));
                }
            }
            out.push(answers);
        }
        let us = t0.elapsed().as_secs_f64() * 1.0e6;
        self.stats.observe(us);
        out
    }

    fn answer_all(&self, r: &[f64]) -> Vec<Answer> {
        self.heads
            .iter()
            .zip(self.qemb.iter())
            .map(|(h, qe)| {
                let probs = h.forward(r, &qe.v);
                h.answer(probs)
            })
            .collect()
    }

    /// Answer a subset of questions (used by advisors that only need
    /// part of the set on a fast path). Still one encoding.
    pub fn decide_subset(&mut self, state: &StateView, qids: &[&str]) -> Vec<Answer> {
        let t0 = Instant::now();
        let (_h0, r) = self.enc.forward(&state.x, &state.tokens);
        let mut answers = Vec::with_capacity(qids.len());
        for qid in qids {
            if let Some(hi) = self.router.route(&self.heads, qid) {
                let probs = self.heads[hi].forward(&r, &self.qemb[hi].v);
                answers.push(self.heads[hi].answer(probs));
            }
        }
        let us = t0.elapsed().as_secs_f64() * 1.0e6;
        self.stats.observe(us);
        answers
    }

    /// **Learn** (online distillation): one state read, every target's
    /// gradient accumulated, ONE optimizer step. Returns the summed loss.
    pub fn learn(&mut self, state: &StateView, targets: &[(usize, Target)]) -> f64 {
        self.zero_grads();
        let loss = self.accumulate(state, targets);
        self.opt_step();
        self.stats.learn_steps += 1;
        loss
    }

    /// **Fit** a batch of examples (offline distillation): accumulate
    /// the batch mean gradient, one step per epoch. Returns per-epoch
    /// losses.
    pub fn fit(&mut self, examples: &[(StateView, Vec<(usize, Target)>)], epochs: usize) -> Vec<f64> {
        let mut losses = Vec::with_capacity(epochs);
        for _ in 0..epochs {
            self.zero_grads();
            let mut l = 0.0;
            for (state, targets) in examples {
                l += self.accumulate(state, targets);
            }
            let n = examples.len().max(1) as f64;
            self.scale_grads(1.0 / n);
            self.opt_step();
            self.stats.learn_steps += 1;
            losses.push(l / n);
        }
        losses
    }

    /// **Fit with shuffled minibatches** (offline distillation, SGD):
    /// per epoch the examples are shuffled and consumed in `batch`-sized
    /// chunks — one Adam step per chunk on the chunk-mean gradient.
    /// Converges materially faster than full-batch `fit` on tap-sized
    /// datasets (thousands of rows), at the same per-row cost. Returns
    /// per-epoch mean losses (in example units).
    pub fn fit_minibatch(
        &mut self,
        examples: &[(StateView, Vec<(usize, Target)>)],
        batch: usize,
        epochs: usize,
        rng: &mut Rng,
    ) -> Vec<f64> {
        let mut losses = Vec::with_capacity(epochs);
        let n = examples.len();
        let batch = batch.max(1).min(n.max(1));
        for _ in 0..epochs {
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..order.len()).rev() {
                let j = rng.below((i + 1) as u64) as usize;
                order.swap(i, j);
            }
            let mut ep_loss = 0.0f64;
            let mut chunks = 0usize;
            for chunk in order.chunks(batch) {
                self.zero_grads();
                let mut l = 0.0;
                for &i in chunk {
                    let (state, targets) = &examples[i];
                    l += self.accumulate(state, targets);
                }
                let k = chunk.len().max(1) as f64;
                ep_loss += l / k;
                chunks += 1;
                self.scale_grads(1.0 / k);
                self.opt_step();
                self.stats.learn_steps += 1;
            }
            losses.push(if chunks > 0 { ep_loss / chunks as f64 } else { 0.0 });
        }
        losses
    }

    /// Set the distillation learning rate (Adam) — the tap-training
    /// harness tunes this separately from online learning.
    pub fn set_lr(&mut self, lr: f64) {
        self.opt.lr = lr;
    }

    /// Encode once, backward through every target into the grad stores,
    /// and update the calibration reliability diagrams. Returns the
    /// summed loss.
    fn accumulate(&mut self, state: &StateView, targets: &[(usize, Target)]) -> f64 {
        let (h0, r) = self.enc.forward(&state.x, &state.tokens);
        let mut loss = 0.0;
        let mut dr = vec![0.0; crate::encoder::H];
        for (hi, target) in targets {
            let k = self.heads[*hi].k();
            let t = target.dist(k);
            // head backward (grads accumulate in the head's store)
            let qe_v = self.qemb[*hi].v.clone(); // 8 floats — cheap
            let packed = self.heads[*hi].backward(&r, &qe_v, &t);
            loss += self.heads[*hi].last_loss;
            // unpack [dr | dq]
            for (i, g) in packed.iter().take(crate::encoder::H).enumerate() {
                dr[i] += g;
            }
            for (i, g) in packed.iter().skip(crate::encoder::H).enumerate() {
                self.qemb[*hi].g[i] += g;
            }
            // calibration bookkeeping on the trained example
            let probs = self.heads[*hi].forward(&r, &self.qemb[*hi].v);
            match self.heads[*hi].q.kind {
                Kind::Score => {
                    let p = probs[0];
                    let correct = 1.0 - (p - t[0]).abs();
                    self.calib[*hi].record((2.0 * p - 1.0).abs(), correct);
                }
                _ => {
                    let chosen = probs
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                        .map(|(i, _)| i)
                        .unwrap_or(0);
                    let conf = probs[chosen];
                    let correct = t[chosen.min(t.len() - 1)];
                    self.calib[*hi].record(conf, correct);
                }
            }
            // keep the head's temperature locked to its controller
            self.heads[*hi].tau = self.calib[*hi].tau;
        }
        // encoder backward once for all heads (shared representation!)
        self.enc.backward(&state.x, &state.tokens, &h0, &r, &dr);
        loss
    }

    fn zero_grads(&mut self) {
        self.enc.zero_grads();
        for qe in self.qemb.iter_mut() {
            qe.zero_grads();
        }
        for h in self.heads.iter_mut() {
            h.w.zero_grads();
        }
    }

    fn scale_grads(&mut self, k: f64) {
        for g in self.enc.w_num.gw.iter_mut() {
            *g *= k;
        }
        for g in self.enc.w_num.gb.iter_mut() {
            *g *= k;
        }
        for g in self.enc.w_tok.gw.iter_mut() {
            *g *= k;
        }
        for g in self.enc.w2.gw.iter_mut() {
            *g *= k;
        }
        for g in self.enc.w2.gb.iter_mut() {
            *g *= k;
        }
        for qe in self.qemb.iter_mut() {
            for g in qe.g.iter_mut() {
                *g *= k;
            }
        }
        for h in self.heads.iter_mut() {
            for g in h.w.gw.iter_mut() {
                *g *= k;
            }
            for g in h.w.gb.iter_mut() {
                *g *= k;
            }
        }
    }

    /// One Adam pass over every trainable block, in construction order
    /// (w_num, w_tok, w2, question embeddings, head weights). The
    /// optimizer is swapped out for the pass so the parameter blocks
    /// can be borrowed directly.
    fn opt_step(&mut self) {
        let lr = self.opt.lr;
        let mut opt = std::mem::replace(&mut self.opt, Adam::new(0, lr));
        opt.block(&mut self.enc.w_num.w, &self.enc.w_num.gw);
        opt.block(&mut self.enc.w_num.b, &self.enc.w_num.gb);
        opt.block(&mut self.enc.w_tok.w, &self.enc.w_tok.gw);
        opt.block(&mut self.enc.w2.w, &self.enc.w2.gw);
        opt.block(&mut self.enc.w2.b, &self.enc.w2.gb);
        for qe in self.qemb.iter_mut() {
            opt.block(&mut qe.v, &qe.g);
        }
        for h in self.heads.iter_mut() {
            opt.block(&mut h.w.w, &h.w.gw);
            opt.block(&mut h.w.b, &h.w.gb);
        }
        opt.finish_pass();
        self.opt = opt;
    }

    /// Head index for a question id (convenience for advisors).
    pub fn head_index(&self, qid: &str) -> Option<usize> {
        self.heads.iter().position(|h| h.q.id == qid)
    }

    /// A raw choice-head distribution (post-calibration) for a question
    /// — used by the RL integration to read the action prior.
    pub fn choice_probs(&mut self, state: &StateView, qid: &str) -> Option<Vec<f64>> {
        let hi = self.head_index(qid)?;
        let (_h0, r) = self.enc.forward(&state.x, &state.tokens);
        Some(self.heads[hi].forward(&r, &self.qemb[hi].v))
    }

    /// Serialize all trainable parameters (checkpoint format
    /// `LAYA1`): every head weight, embedding and the encoder.
    pub fn save_bytes(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(8192);
        o.extend_from_slice(b"LAYA1");
        let put = |o: &mut Vec<u8>, v: &f64| {
            o.extend_from_slice(&v.to_le_bytes());
        };
        let mut hdr = Vec::new();
        hdr.extend_from_slice(&(self.n_in() as u32).to_le_bytes());
        hdr.extend_from_slice(&(self.heads.len() as u32).to_le_bytes());
        o.extend_from_slice(&hdr);
        for arr in [&self.enc.w_num.w, &self.enc.w_num.b, &self.enc.w_tok.w, &self.enc.w2.w, &self.enc.w2.b] {
            for v in arr.iter() {
                put(&mut o, v);
            }
        }
        for qe in &self.qemb {
            for v in qe.v.iter() {
                put(&mut o, v);
            }
        }
        for h in &self.heads {
            for v in h.w.w.iter() {
                put(&mut o, v);
            }
            for v in h.w.b.iter() {
                put(&mut o, v);
            }
            put(&mut o, &h.tau);
        }
        o
    }

    /// Load parameters written by [`Laya::save_bytes`] (same question
    /// set + input width required; mismatch is an error, not UB).
    pub fn load_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        if bytes.len() < 5 || &bytes[..5] != b"LAYA1" {
            return Err("bad magic".into());
        }
        let mut p = 5usize;
        let rd_f = |p: &mut usize| -> Result<f64, String> {
            if *p + 8 > bytes.len() {
                return Err("truncated".into());
            }
            let mut b = [0u8; 8];
            b.copy_from_slice(&bytes[*p..*p + 8]);
            *p += 8;
            Ok(f64::from_le_bytes(b))
        };
        let rd_u32 = |p: &mut usize| -> Result<u32, String> {
            if *p + 4 > bytes.len() {
                return Err("truncated".into());
            }
            let mut b = [0u8; 4];
            b.copy_from_slice(&bytes[*p..*p + 4]);
            *p += 4;
            Ok(u32::from_le_bytes(b))
        };
        let n_in = rd_u32(&mut p)? as usize;
        let n_heads = rd_u32(&mut p)? as usize;
        if n_in != self.n_in() || n_heads != self.heads.len() {
            return Err(format!("schema mismatch: n_in {n_in} vs {}, heads {n_heads} vs {}", self.n_in(), self.heads.len()));
        }
        for arr in [
            &mut self.enc.w_num.w,
            &mut self.enc.w_num.b,
            &mut self.enc.w_tok.w,
            &mut self.enc.w2.w,
            &mut self.enc.w2.b,
        ] {
            for v in arr.iter_mut() {
                *v = rd_f(&mut p)?;
            }
        }
        for qe in self.qemb.iter_mut() {
            for v in qe.v.iter_mut() {
                *v = rd_f(&mut p)?;
            }
        }
        for h in self.heads.iter_mut() {
            for v in h.w.w.iter_mut() {
                *v = rd_f(&mut p)?;
            }
            for v in h.w.b.iter_mut() {
                *v = rd_f(&mut p)?;
            }
            h.tau = rd_f(&mut p)?;
        }
        Ok(())
    }

    /// Softmax over a choice head's logits WITH temperature — exposed so
    /// callers (RL) can inspect what the head saw pre-calibration.
    pub fn choice_logprobs(&self, probs: &[f64]) -> Vec<f64> {
        probs.iter().map(|p| crate::net::logsafe(*p)).collect()
    }
}

/// Helpers re-exported for the advisor / RL layers.
pub fn stable_softmax(z: &[f64]) -> Vec<f64> {
    softmax(z)
}

pub fn stable_sigmoid(z: f64) -> f64 {
    sigmoid(z)
}
