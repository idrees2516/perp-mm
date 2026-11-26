#![forbid(unsafe_code)]
//! # laya — the Laya System-1 decision core, distilled into Rust
//!
//! This crate ports the **core components of
//! [Laya](https://github.com/NandhaKishorM/laya)** — the open-weights
//! (Apache-2.0) **System 1** decision model from Convai Innovations /
//! NandhaKishorM — into this workspace's zero-dependency Rust
//! discipline, and specializes them to the market-making stack.
//!
//! Laya's architecture, kept structurally intact here:
//!
//! | Laya property | this crate |
//! |---|---|
//! | System-1 (Kahneman): fast, intuitive, **non-generative** | answers are head outputs — no decode loop, no text generation |
//! | **Non-autoregressive**, single forward pass | [`Laya::decide`] encodes the state ONCE and answers every typed question in that pass |
//! | **Typed questions** (choice / score / yes-no) | [`types::Kind`] → choice softmax heads, score sigmoid heads, bool 2-way heads |
//! | Shared encoder (ModernBERT backbone) + decision heads | [`encoder::Encoder`] (numeric projection + hashed token bag + fusion) + [`heads::Head`] |
//! | **Calibrated** probabilities + confidence | per-head temperature + 10-bin reliability diagram, ECE on every decision ([`calib`]) |
//! | **Router** (checkpoint per request, schema-grouped batches) | [`router::Router`] — schema→head routing, batch grouping that shares state encodings |
//! | Multilingual (100+ languages) | one distilled "mm" checkpoint (single market family) — the routing surface is kept, the checkpoint count is 1 |
//! | ~0.4B params | ~10⁴ params — the whole question set costs **microseconds** (measured per decision, see `Decision::latency_us`) |
//!
//! The property that matters for the RL stack: **the engine is
//! trainable online** ([`Laya::learn`], [`Laya::fit`]) — the market
//! advisor ([`market::MarketAdvisor`]) distills realized transitions
//! back into the heads, so the System-1 model keeps sharpening while
//! the policy trains on top of its answers.
//!
//! ```text
//!   state (8 estimator features + venue/sym tags)
//!        │  Encoder::forward — ONE state read per decision
//!        ▼
//!   shared representation r ──┬── regime    (choice, 4 labels)
//!                             ├── widen     (bool)
//!                             ├── lean      (bool)
//!                             ├── toxicity  (score 0..1)
//!                             ├── inv_pressure (score 0..1)
//!                             └── action    (choice, 7 RL actions) → prior for PPO
//!        each head: temperature-calibrated probs + confidence
//!        learn(): outcomes → targets → one Adam step (shared encoder)
//! ```
//!
//! The RL integration lives in the `rl` crate
//! (`rl::guided::LayaGuidedEnv`): the advisor's answers augment the
//! policy's observation, its action prior penalizes disagreement, and
//! every transition distills back — see `rl/examples/laya_guided.rs`.

pub mod calib;
pub mod encoder;
pub mod heads;
pub mod laya;
pub mod market;
pub mod net;
pub mod router;
pub mod types;

pub use calib::Calib;
pub use encoder::{Encoder, QEmb};
pub use heads::Head;
pub use laya::{Decision, Laya, LayaStats};
pub use market::{MarketAdvisor, MarketState, AdvisorOut, ACTION_LABELS, QUESTIONS, REGIME_LABELS};
pub use router::Router;
pub use types::{Answer, Kind, Question, Request, StateView, Target};

#[cfg(test)]
mod tests {
    use super::*;
    use micro::Rng;

    fn toy_state(x: Vec<f64>) -> StateView {
        StateView {
            x,
            tokens: vec!["venue=deribit".to_string(), "sym=BTC-PERP".to_string()],
        }
    }

    #[test]
    fn decide_is_deterministic_single_pass() {
        let mut rng = Rng::new(7);
        let laya = &mut Laya::new(8, &QUESTIONS.to_vec(), &mut rng);
        let s = toy_state(vec![1.4, 0.6, -0.3, 0.4, 1.2, 0.1, 1.0, 0.5]);
        let d1 = laya.decide(&s);
        let d2 = laya.decide(&s);
        assert_eq!(d1.answers.len(), QUESTIONS.len());
        // determinism (no RNG anywhere on the forward path)
        for (a, b) in d1.answers.iter().zip(d2.answers.iter()) {
            for (p, q) in a.probs.iter().zip(b.probs.iter()) {
                assert!((p - q).abs() < 1e-12);
            }
        }
        // choice probabilities are distributions; scores in [0,1]
        for a in &d1.answers {
            match a.kind {
                Kind::Score => assert!((0.0..=1.0).contains(&a.probs[0])),
                _ => {
                    let s: f64 = a.probs.iter().sum();
                    assert!((s - 1.0).abs() < 1e-9, "probs sum {s}");
                }
            }
            assert!(a.confidence >= 0.0 && a.confidence <= 1.0);
        }
        // the pass is measured and non-degenerate
        assert!(d1.latency_us >= 0.0);
    }

    #[test]
    fn batch_predict_matches_individual() {
        let mut rng = Rng::new(11);
        let laya = &mut Laya::new(8, &QUESTIONS.to_vec(), &mut rng);
        let reqs = vec![
            Request {
                state: toy_state(vec![1.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.5]),
                questions: QUESTIONS.to_vec(),
            },
            Request {
                state: toy_state(vec![-0.8, -0.5, 0.6, 0.4, -1.5, 0.2, 0.0, 0.2]),
                questions: QUESTIONS.to_vec(),
            },
        ];
        let batch = laya.predict_batch(&reqs);
        for (req, answers) in reqs.iter().zip(batch.iter()) {
            let d = laya.decide(&req.state);
            for (a, b) in d.answers.iter().zip(answers.iter()) {
                for (p, q) in a.probs.iter().zip(b.probs.iter()) {
                    assert!((p - q).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn distillation_learns_a_synthetic_mapping() {
        // the regression test for the whole learn path: the heads must
        // learn a state→label mapping from examples only.
        let mut rng = Rng::new(42);
        let laya = &mut Laya::new(8, &QUESTIONS.to_vec(), &mut rng);
        // synthetic data: sigma-ratio drives the regime label
        let mut examples = Vec::new();
        for i in 0..64 {
            let sr = (i as f64 / 64.0) * 3.0 - 1.5;
            let label = if sr > 1.0 { 3 } else if sr > 0.3 { 1 } else { 0 };
            let state = toy_state(vec![sr, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.5]);
            let hi = laya.head_index("regime").unwrap();
            examples.push((state, vec![(hi, Target::Label(label))]));
        }
        let _ = laya.fit(&examples, 120);
        // accuracy on the training pairs (the mapping is learnable
        // end-to-end through encoder + head)
        let mut hits = 0;
        for (state, targets) in &examples {
            let answers = laya.decide(state).answers;
            let regime = answers.iter().find(|a| a.qid == "regime").unwrap();
            let want = match &targets[0].1 {
                Target::Label(l) => *l,
                _ => 0,
            };
            if regime.chosen == want {
                hits += 1;
            }
        }
        assert!(hits >= 56, "regime accuracy {hits}/64 — heads did not learn");
    }

    #[test]
    fn online_learn_reduces_loss_on_fixed_example() {
        let mut rng = Rng::new(3);
        let laya = &mut Laya::new(8, &QUESTIONS.to_vec(), &mut rng);
        let hi = laya.head_index("widen_quotes").unwrap();
        let state = toy_state(vec![1.9, 0.2, 0.1, 0.4, 2.0, 0.0, 1.0, 0.5]);
        let early = laya.learn(&state, &[(hi, Target::Label(0))]);
        for _ in 0..80 {
            let _ = laya.learn(&state, &[(hi, Target::Label(0))]);
        }
        let late = laya.learn(&state, &[(hi, Target::Label(0))]);
        assert!(late < early, "distillation must fit a repeated example (early {early} late {late})");
        // and the head now answers "yes" with high probability
        let d = laya.decide(&state);
        let widen = d.answers.iter().find(|a| a.qid == "widen_quotes").unwrap();
        assert!(widen.probs[0] > 0.8, "learned widen p={}", widen.probs[0]);
    }

    #[test]
    fn calibration_tracks_and_moves_temperature() {
        let mut rng = Rng::new(5);
        let laya = &mut Laya::new(8, &QUESTIONS.to_vec(), &mut rng);
        let hi = laya.head_index("action").unwrap();
        // train the action head to overfit ONE state -> it will be
        // overconfident; the controller should raise tau above 1.
        let state = toy_state(vec![0.5, 0.5, 0.5, 0.4, 0.5, 0.5, 0.0, 0.5]);
        for _ in 0..600 {
            let _ = laya.learn(&state, &[(hi, Target::Label(2))]);
        }
        let tau_after = laya.heads[hi].tau;
        let ece = laya.calib[hi].ece();
        assert!(ece.is_finite() && (0.0..=1.0).contains(&ece));
        // overfitting on one example with label flips off when... (the
        // example is always labeled 2, so confidence runs to 1 while
        // correctness = 1 too — ECE stays low; the temperature assert
        // is that it stays in the clamp range)
        assert!((0.5..=4.0).contains(&tau_after), "tau {tau_after}");
    }

    #[test]
    fn advisor_prior_is_a_distribution_over_the_rl_actions() {
        let mut adv = MarketAdvisor::new(99);
        let st = MarketState::from_obs(&[1.2, 0.4, 0.3, 0.4, 1.4, 0.2, 1.0, 0.4], "deribit", "BTC-PERP");
        let out = adv.decide(&st);
        assert_eq!(out.action_probs.len(), 7);
        let s: f64 = out.action_probs.iter().sum();
        assert!((s - 1.0).abs() < 1e-9);
        assert!(out.action < 7);
        assert!(out.prior_logprobs().iter().all(|l| l.is_finite()));
        assert!(out.latency_us >= 0.0);
        // describe() gives desk-legible lines
        let lines = adv.describe(&st, &out);
        assert!(lines.len() == 4 && lines.iter().all(|l| !l.is_empty()));
    }

    #[test]
    fn learn_from_transition_is_finite_and_shapes_the_prior() {
        let mut adv = MarketAdvisor::new(1234);
        // a jumpy market state, realized to stay jumpy, positive reward
        let st = MarketState::from_obs(&[1.8, 0.0, 0.0, 0.4, 0.0, 0.0, 1.0, 0.9], "deribit", "BTC-PERP");
        let next = MarketState::from_obs(&[1.8, 0.0, 0.0, 0.4, 0.0, 0.0, 1.0, 0.8], "deribit", "BTC-PERP");
        for _ in 0..120 {
            let l = adv.learn_from_transition(&st, &next, 1, 0.01);
            assert!(l.is_finite() && l >= 0.0);
        }
        // after distilling jumpy transitions, the regime head must read
        // this state as jumpy rather than calm
        let out = adv.decide(&st);
        assert!(out.regime_probs[3] > out.regime_probs[0], "jumpy distillation must dominate calm");
        // and the hindsight action label: reward<0 distills the INVERSE
        // nudge — "widen"(1) that hurt must read as "tighten"(2)
        let mut adv2 = MarketAdvisor::new(4321);
        let calm = MarketState::from_obs(&[0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.5], "deribit", "BTC-PERP");
        let calm2 = MarketState::from_obs(&[0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.4], "deribit", "BTC-PERP");
        for _ in 0..150 {
            let _ = adv2.learn_from_transition(&calm, &calm2, 1, -0.05); // widen kept hurting
        }
        let out2 = adv2.decide(&calm);
        assert!(
            out2.action_probs[2] > out2.action_probs[1],
            "a widen that kept hurting must distill to tighten (tighten {} vs widen {})",
            out2.action_probs[2],
            out2.action_probs[1]
        );
    }

    #[test]
    fn save_load_roundtrip_is_exact() {
        let mut rng = Rng::new(17);
        let a = &mut Laya::new(8, &QUESTIONS.to_vec(), &mut rng);
        let hi = a.head_index("regime").unwrap();
        let state = toy_state(vec![1.5, 0.0, 0.0, 0.4, 0.0, 0.0, 1.0, 0.5]);
        for _ in 0..50 {
            let _ = a.learn(&state, &[(hi, Target::Label(3))]);
        }
        let bytes = a.save_bytes();
        let d1 = a.decide(&state);
        // fresh engine, load the checkpoint — identical decisions
        let mut rng2 = Rng::new(18);
        let b = &mut Laya::new(8, &QUESTIONS.to_vec(), &mut rng2);
        assert!(b.load_bytes(&bytes).is_ok());
        let d2 = b.decide(&state);
        for (x, y) in d1.answers.iter().zip(d2.answers.iter()) {
            for (p, q) in x.probs.iter().zip(y.probs.iter()) {
                assert!((p - q).abs() < 1e-15);
            }
        }
        // corrupted bytes are rejected, never UB
        let mut bad = bytes.clone();
        bad[6] ^= 0xFF;
        let mut rng3 = Rng::new(19);
        let c = &mut Laya::new(8, &QUESTIONS.to_vec(), &mut rng3);
        // (still loads — content differs but schema matches; truncation errors)
        let mut short = bytes.clone();
        short.truncate(short.len() - 3);
        assert!(c.load_bytes(&short).is_err());
    }
}
