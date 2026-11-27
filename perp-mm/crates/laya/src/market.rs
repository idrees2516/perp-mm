//! `MarketAdvisor` — the market-domain Laya deployment.
//!
//! One fixed question set over the estimator-stack state (the same
//! 8-dim features the RL environment exposes): regime choice,
//! widen/pull gates, toxicity & inventory-pressure scores, and an
//! **action prior** over the 7 RL tuning actions. Every decision is a
//! single forward pass; every transition distills back into the heads
//! ([`MarketAdvisor::learn_from_transition`]) — the System-1 ↔ RL
//! feedback loop of the stack.

use micro::Rng;

use crate::laya::{Decision, Laya};
use crate::types::{Kind, Question, StateView, Target};

/// Regime labels for the `regime` question.
pub static REGIME_LABELS: &[&str] = &["calm", "chop", "trend", "jumpy"];

/// Tuning-action labels — EXACTLY the RL action semantics
/// (`rl::env::action_effect`: 1 widen, 2 tighten, 3 skew+, 4 skew−,
/// 5 size+, 6 size−, 0 keep), so the System-1 prior speaks the
/// policy's language with zero translation.
pub static ACTION_LABELS: &[&str] = &["keep", "widen", "tighten", "skew+", "skew-", "size+", "size-"];

static BOOL_LABELS: &[&str] = &["yes", "no"];

/// The question set (Laya: give a state, ask typed questions).
pub const QUESTIONS: [Question; 6] = [
    Question {
        id: "regime",
        prompt: "Which microstructure regime is this market in?",
        kind: Kind::Choice,
        labels: REGIME_LABELS,
    },
    Question {
        id: "widen_quotes",
        prompt: "Should quotes be wider than the reference right now?",
        kind: Kind::Bool,
        labels: BOOL_LABELS,
    },
    Question {
        id: "lean_passive",
        prompt: "Should we lean passive (pull size / wait out the flow)?",
        kind: Kind::Bool,
        labels: BOOL_LABELS,
    },
    Question {
        id: "toxicity",
        prompt: "How toxic is the current order flow (adverse-selection risk)?",
        kind: Kind::Score,
        labels: &[""],
    },
    Question {
        id: "inv_pressure",
        prompt: "How much inventory pressure is on the book?",
        kind: Kind::Score,
        labels: &[""],
    },
    Question {
        id: "action",
        prompt: "Which tuning adjustment should the policy take?",
        kind: Kind::Choice,
        labels: ACTION_LABELS,
    },
];

/// The market state the advisor reads (mirrors `rl::env::TuneEnv`'s
/// observation vector, field-named for legibility).
#[derive(Clone, Debug)]
pub struct MarketState {
    /// Vol regime: σ_fast/σ_ref − 1.
    pub sigma_ratio: f64,
    /// Book imbalance in [−1, 1].
    pub imbalance: f64,
    /// Inventory / q_max.
    pub inv_norm: f64,
    /// Spread / (10·tick).
    pub spread: f64,
    /// Order-flow imbalance.
    pub ofi: f64,
    /// Micro-price displacement.
    pub micro_disp: f64,
    /// Jump flag.
    pub jump: bool,
    /// Time left in the episode/decision window.
    pub t_left: f64,
    /// State tags (the "text" side of the state view).
    pub venue: String,
    pub sym: String,
}

impl MarketState {
    /// Build from the RL observation vector (8 dims, order fixed by
    /// `rl::env::TuneEnv::observe`).
    pub fn from_obs(obs: &[f64], venue: &str, sym: &str) -> MarketState {
        let g = |i: usize| obs.get(i).copied().unwrap_or(0.0);
        MarketState {
            sigma_ratio: g(0),
            imbalance: g(1),
            inv_norm: g(2),
            spread: g(3),
            ofi: g(4),
            micro_disp: g(5),
            jump: g(6) >= 0.5,
            t_left: g(7),
            venue: venue.to_string(),
            sym: sym.to_string(),
        }
    }

    /// The `StateView` Laya encodes (numeric path + hashed tags).
    pub fn view(&self) -> StateView {
        StateView {
            x: vec![
                self.sigma_ratio,
                self.imbalance,
                self.inv_norm,
                self.spread,
                self.ofi,
                self.micro_disp,
                if self.jump { 1.0 } else { 0.0 },
                self.t_left,
            ],
            tokens: vec![
                format!("venue={}", self.venue),
                format!("sym={}", self.sym),
                "family=perp".to_string(),
            ],
        }
    }
}

/// The advisor's full answer set (what the RL layer and the UI consume).
#[derive(Clone, Debug)]
pub struct AdvisorOut {
    pub regime: usize,
    pub regime_probs: Vec<f64>,
    pub widen: bool,
    pub widen_p: f64,
    pub lean: bool,
    pub lean_p: f64,
    pub toxicity: f64,
    pub inv_pressure: f64,
    /// Suggested action index (0..6, RL semantics).
    pub action: usize,
    pub action_probs: Vec<f64>,
    pub action_conf: f64,
    pub latency_us: f64,
    /// The raw answers, for the UI.
    pub answers: Vec<crate::types::Answer>,
}

impl AdvisorOut {
    /// The action prior as log-probabilities (the RL integration's
    /// guidance signal).
    pub fn prior_logprobs(&self) -> Vec<f64> {
        self.action_probs.iter().map(|p| crate::net::logsafe(*p)).collect()
    }
}

/// The inverse of a multiplicative tuning nudge (widen↔tighten,
/// skew±, size±; keep maps to keep) — the hindsight counterpart of a
/// nudge that hurt.
pub fn inverse_action(a: usize) -> usize {
    match a {
        1 => 2,
        2 => 1,
        3 => 4,
        4 => 3,
        5 => 6,
        6 => 5,
        _ => 0,
    }
}

/// The advisor.
pub struct MarketAdvisor {
    pub laya: Laya,
    hi_regime: usize,
    hi_widen: usize,
    hi_lean: usize,
    hi_tox: usize,
    hi_inv: usize,
    hi_action: usize,
}

impl MarketAdvisor {
    pub fn new(seed: u64) -> MarketAdvisor {
        let mut rng = Rng::new(seed);
        let qs = QUESTIONS.to_vec();
        let laya = Laya::new(8, &qs, &mut rng);
        let idx = |id: &str| laya.head_index(id).expect("question registered");
        MarketAdvisor {
            hi_regime: idx("regime"),
            hi_widen: idx("widen_quotes"),
            hi_lean: idx("lean_passive"),
            hi_tox: idx("toxicity"),
            hi_inv: idx("inv_pressure"),
            hi_action: idx("action"),
            laya,
        }
    }

    /// One decision: single forward pass over the whole question set.
    pub fn decide(&mut self, state: &MarketState) -> AdvisorOut {
        let view = state.view();
        let d: Decision = self.laya.decide(&view);
        self.pack(d, &view)
    }

    /// Batch decisions (one encoding per state — the Laya batch path).
    pub fn decide_batch(&mut self, states: &[MarketState]) -> Vec<AdvisorOut> {
        let reqs: Vec<crate::types::Request> = states
            .iter()
            .map(|s| crate::types::Request {
                state: s.view(),
                questions: QUESTIONS.to_vec(),
            })
            .collect();
        let batches = self.laya.predict_batch(&reqs);
        let views: Vec<StateView> = states.iter().map(|s| s.view()).collect();
        batches
            .into_iter()
            .zip(views.iter())
            .map(|(answers, view)| {
                let d = Decision {
                    answers,
                    latency_us: 0.0,
                    ece: self.laya.calib.iter().map(|c| c.ece()).collect(),
                    accuracy: self.laya.calib.iter().map(|c| c.accuracy()).collect(),
                    tau: self.laya.heads.iter().map(|h| h.tau).collect(),
                };
                self.pack(d, view)
            })
            .collect()
    }

    fn pack(&self, d: Decision, _view: &StateView) -> AdvisorOut {
        let get = |id: &str| d.answers.iter().find(|a| a.qid == id);
        let regime_a = get("regime").expect("regime answered");
        let widen_a = get("widen_quotes").expect("widen answered");
        let lean_a = get("lean_passive").expect("lean answered");
        let tox_a = get("toxicity").expect("toxicity answered");
        let inv_a = get("inv_pressure").expect("inv_pressure answered");
        let act_a = get("action").expect("action answered");
        AdvisorOut {
            regime: regime_a.chosen,
            regime_probs: regime_a.probs.clone(),
            widen: widen_a.yes(),
            widen_p: widen_a.probs.first().copied().unwrap_or(0.5),
            lean: lean_a.yes(),
            lean_p: lean_a.probs.first().copied().unwrap_or(0.5),
            toxicity: tox_a.score(),
            inv_pressure: inv_a.score(),
            action: act_a.chosen.min(6),
            action_probs: act_a.probs.clone(),
            action_conf: act_a.confidence,
            latency_us: d.latency_us,
            answers: d.answers,
        }
    }

    /// **Distill a realized transition back into the System-1 heads.**
    ///
    /// Labels are built from what ACTUALLY happened next (the Laya
    /// self-training signal, in-market):
    /// - `regime` — from the realized next state (vol ratio, jump,
    ///   directional imbalance),
    /// - `widen_quotes` — yes iff the vol regime materially moved or a
    ///   jump landed (quotes should have been wider),
    /// - `lean_passive` — yes iff aggressive flow followed (|OFI| or
    ///   micro-price displacement spiked),
    /// - `toxicity` — realized |OFI| (clamped 0..1),
    /// - `inv_pressure` — realized |inventory|,
    /// - `action` — the taken action when the step paid; else its
    ///   **inverse** (the multiplicative nudges come in
    ///   widen↔tighten / skew± / size± pairs, so a nudge that hurt
    ///   points at its opposite — the hindsight rule that keeps the
    ///   prior informative instead of collapsing it to "keep").
    ///
    /// One `laya.learn` call — one state read, one optimizer step.
    pub fn learn_from_transition(&mut self, prev: &MarketState, next: &MarketState, action_taken: usize, reward: f64) -> f64 {
        // regime label from the realized next state
        let regime_label = if next.jump || next.sigma_ratio > 1.6 {
            3 // jumpy
        } else if next.sigma_ratio.abs() < 0.35 && next.ofi.abs() < 0.8 {
            0 // calm
        } else if next.imbalance.abs() > 0.55 {
            2 // trend (directional book)
        } else {
            1 // chop
        };
        // widen iff vol materially moved or a jump landed
        let widen_label = ((next.sigma_ratio - prev.sigma_ratio).abs() > 0.25 || next.jump) as usize;
        // lean passive iff aggressive flow followed
        let lean_label = (next.ofi.abs() > 1.0 || next.micro_disp.abs() > 1.0) as usize;
        // scores from realized magnitudes
        let tox_label = (next.ofi.abs() / 2.0).clamp(0.0, 1.0);
        let inv_label = next.inv_norm.abs().clamp(0.0, 1.0);
        // action: hindsight rule (inverse nudge when it hurt)
        let action_label = if reward >= 0.0 { action_taken.min(6) } else { inverse_action(action_taken) };
        let targets = vec![
            (self.hi_regime, Target::Label(regime_label)),
            (self.hi_widen, Target::Label(widen_label)),
            (self.hi_lean, Target::Label(lean_label)),
            (self.hi_tox, Target::Value(tox_label)),
            (self.hi_inv, Target::Value(inv_label)),
            (self.hi_action, Target::Label(action_label)),
        ];
        let view = prev.view();
        self.laya.learn(&view, &targets)
    }

    /// Human-legible decision lines (TUI / UI / logs — System-1
    /// decisions must survive desk review).
    pub fn describe(&self, state: &MarketState, out: &AdvisorOut) -> Vec<String> {
        vec![
            format!(
                "regime: {} ({:.0}%) — σ-ratio {:+.2}, imbalance {:+.2}, jump {}",
                REGIME_LABELS[out.regime],
                100.0 * out.regime_probs[out.regime],
                state.sigma_ratio,
                state.imbalance,
                state.jump
            ),
            format!(
                "widen quotes: {} (p={:.2})  ·  lean passive: {} (p={:.2})",
                if out.widen { "yes" } else { "no" },
                out.widen_p,
                if out.lean { "yes" } else { "no" },
                out.lean_p
            ),
            format!("toxicity {:.2} · inv-pressure {:.2}", out.toxicity, out.inv_pressure),
            format!(
                "action prior: {} ({:.0}% conf) · {:.0} µs single pass",
                ACTION_LABELS[out.action],
                100.0 * out.action_conf,
                out.latency_us
            ),
        ]
    }
}
