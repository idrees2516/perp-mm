//! Typed questions, answers and states — the Laya surface types.
//!
//! Laya (the open Apache-2.0 System-1 decision model, convaiinnovations/
//! NandhaKishorM) answers **typed questions over a state in one forward
//! pass**: a *choice* between labeled options, a *score* in [0,1], or a
//! *yes/no*. This module keeps that surface; the numerics live in
//! [`crate::laya`].

/// Question kind — the type of the answer, fixed at build time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Choice between K labeled options (softmax head).
    Choice,
    /// Score in [0,1] (sigmoid head).
    Score,
    /// Yes / no — a two-way choice.
    Bool,
}

/// One typed question (immutable once registered).
#[derive(Clone, Debug)]
pub struct Question {
    /// Stable question id ("regime", "action", …).
    pub id: &'static str,
    /// Human phrasing shown in the UI/TUI.
    pub prompt: &'static str,
    pub kind: Kind,
    /// Label set for `Choice` (single-element label set for `Score`).
    pub labels: &'static [&'static str],
}

impl Question {
    /// Number of outcomes of the head (K for choice, 1 for score).
    pub fn k(&self) -> usize {
        match self.kind {
            Kind::Choice => self.labels.len(),
            Kind::Bool => 2,
            Kind::Score => 1,
        }
    }
}

/// A training target for one question (distillation signal).
#[derive(Clone, Debug)]
pub enum Target {
    /// Hard label index (one-hot target).
    Label(usize),
    /// Soft target distribution over the K labels.
    Soft(Vec<f64>),
    /// Regression target in [0,1] for `Score` questions (or `Bool`,
    /// where >= 0.5 means yes).
    Value(f64),
}

impl Target {
    /// Expand into a distribution over K outcomes.
    pub fn dist(&self, k: usize) -> Vec<f64> {
        match self {
            Target::Label(i) => {
                let mut d = vec![0.0; k];
                if *i < k {
                    d[*i] = 1.0;
                }
                d
            }
            Target::Soft(d) => {
                let mut o = vec![0.0; k];
                for (i, v) in d.iter().enumerate().take(k) {
                    o[i] = *v;
                }
                // renormalize defensively
                let s: f64 = o.iter().sum();
                if s > 1e-12 {
                    for v in o.iter_mut() {
                        *v /= s;
                    }
                }
                o
            }
            Target::Value(v) => vec![v.clamp(0.0, 1.0)],
        }
    }
}

/// The state Laya reads once per decision: a numeric feature vector plus
/// short textual tags (venue, symbol, family). Laya's encoder is
/// text-first; our port feeds the numeric market state and hashes the
/// tags through the same embedding path.
#[derive(Clone, Debug, Default)]
pub struct StateView {
    /// Numeric features (already clipped/scaled by the caller).
    pub x: Vec<f64>,
    /// Short tokens ("venue=deribit", "family=perp").
    pub tokens: Vec<String>,
}

/// One answered question — Laya's response record.
#[derive(Clone, Debug)]
pub struct Answer {
    pub qid: &'static str,
    pub kind: Kind,
    /// Calibrated probabilities over the label set (len K; single
    /// element = the score in [0,1]).
    pub probs: Vec<f64>,
    /// Argmax label index (the decision).
    pub chosen: usize,
    /// Confidence = max prob (scores: |2p−1|).
    pub confidence: f64,
}

impl Answer {
    /// The decided label as text.
    pub fn label(&self, q: &Question) -> &'static str {
        match q.kind {
            Kind::Score => {
                if self.chosen == 0 {
                    "low"
                } else {
                    "high"
                }
            }
            _ => q.labels[self.chosen.min(q.labels.len() - 1)],
        }
    }

    /// Yes/no answer for Bool questions (p = P[yes]).
    pub fn yes(&self) -> bool {
        self.chosen == 0
    }

    /// Score value in [0,1] for Score questions.
    pub fn score(&self) -> f64 {
        self.probs.first().copied().unwrap_or(0.0)
    }
}

/// A decision request: one state + the questions to answer over it.
#[derive(Clone, Debug)]
pub struct Request {
    pub state: StateView,
    pub questions: Vec<Question>,
}
