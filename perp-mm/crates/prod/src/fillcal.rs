//! # Fill-probability calibration
//!
//! The shadow engine ([`crate::shadow`]) already measures the single
//! most important number a quoting policy needs and every backtest
//! quietly assumes: **P(fill | touch)** — the probability that a quote
//! the tape has reached actually fills, after latency, queue position
//! and bar-close frictions. The replay model assumes it is 1; the
//! conservative track is the ground truth. This module turns the gap
//! into a calibrated model:
//!
//! * **Input** — touch observations from shadow mode (and later, live
//!   canary fills — same shape): distance of the quote to the bar mid
//!   (bps), the volume-at-touch ÷ queue-depth ratio, side.
//! * **Model** — a tiny logistic regression on
//!   `[1, ln(1 + dist_bps), ln(1 + vol_ratio)]`, fit by deterministic
//!   batch gradient descent with L2 regularization (no RNG, no
//!   external crates; the same data always fits the same model).
//! * **Report** — per-pair and pooled: empirical fill rate, the naive
//!   constant-probability Brier score (the bar any model must clear),
//!   the model's Brier score, and a reliability curve over predicted-
//!   probability buckets.
//!
//! ## Fail-closed calibration
//!
//! A model fit on too little data is worse than no model: below
//! `MIN_SAMPLES` the calibrator reports [`Status::Thin`] and `predict`
//! returns the **empirical base rate** (a constant), never an
//! undertrained slope. With zero observations it reports
//! [`Status::NoData`] and predicts 0 — the replay-optimism assumption
//! inverted into maximum pessimism, so downstream sizing never
//! manufactures edge from missing evidence.
//!
//! ## Where it plugs in
//!
//! `FillCalibrator::predict` is the multiplier the sizing layer and
//! the shadow verdicts should use instead of the tape-crossing
//! assumption: expected fills per hour = touches × P(fill | touch,
//! distance, queue) with the calibrated surface, and the walk-forward
//! gate can then compare *calibrated* expectation against realized
//! canary fills rather than replay against reality.

use std::collections::BTreeMap;

use crate::shadow::TouchObs;

/// Below this many pooled observations the model refuses to slope.
pub const MIN_SAMPLES: usize = 200;

/// One calibration sample (a touch with its conservative outcome).
#[derive(Clone, Debug)]
pub struct Sample {
    pub pair: String,
    pub is_bid: bool,
    pub dist_bps: f64,
    pub vol_ratio: f64,
    pub filled: bool,
}

impl From<&TouchObs> for Sample {
    fn from(o: &TouchObs) -> Sample {
        Sample {
            pair: o.pair.clone(),
            is_bid: o.is_bid,
            dist_bps: o.dist_bps,
            vol_ratio: o.vol_ratio,
            filled: o.filled,
        }
    }
}

/// Calibration verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Model fit, beats (or ties) the naive baseline.
    Calibrated,
    /// Enough data but the model does not beat a constant — the
    /// honest answer is the base rate.
    Flat,
    /// Fewer than MIN_SAMPLES observations.
    Thin,
    /// No observations at all.
    NoData,
}

impl Status {
    pub fn as_str(&self) -> &'static str {
        match self {
            Status::Calibrated => "CALIBRATED",
            Status::Flat => "FLAT_BASE_RATE",
            Status::Thin => "THIN",
            Status::NoData => "NO_DATA",
        }
    }
}

/// One point of the reliability curve: all samples whose predicted
/// probability fell in `[lo, hi)` pooled, with the empirical fill
/// rate among them.
#[derive(Clone, Debug)]
pub struct Bucket {
    pub lo: f64,
    pub hi: f64,
    pub n: u64,
    pub predicted_mean: f64,
    pub empirical: f64,
}

/// The fitted model (also the report).
#[derive(Clone, Debug)]
pub struct Calibration {
    pub status: Status,
    pub samples: u64,
    pub fills: u64,
    /// Empirical P(fill | touch) over all samples.
    pub base_rate: f64,
    /// Brier score of the constant base-rate predictor.
    pub brier_naive: f64,
    /// Brier score of the fitted model (in-sample; the L2 term and
    /// the two-feature capacity keep overfitting marginal).
    pub brier_model: f64,
    /// [intercept, w_dist, w_vol] of the logistic model.
    pub weights: [f64; 3],
    /// Reliability buckets (predicted-probability deciles).
    pub buckets: Vec<Bucket>,
}

impl Calibration {
    /// P(fill | touch) under the fitted model — or the base rate /
    /// zero under Thin / NoData (fail-closed, see module docs).
    pub fn predict(&self, dist_bps: f64, vol_ratio: f64) -> f64 {
        match self.status {
            Status::Calibrated => {
                let z = self.weights[0]
                    + self.weights[1] * (1.0 + dist_bps.max(0.0)).ln()
                    + self.weights[2] * (1.0 + vol_ratio.max(0.0)).ln();
                1.0 / (1.0 + (-z).exp())
            }
            Status::Flat | Status::Thin => self.base_rate,
            Status::NoData => 0.0,
        }
    }
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Brier score = mean((p − y)²).
fn brier(ps: &[f64], ys: &[bool]) -> f64 {
    if ps.is_empty() {
        return f64::NAN;
    }
    ps.iter()
        .zip(ys.iter())
        .map(|(p, y)| {
            let y = if *y { 1.0 } else { 0.0 };
            (p - y) * (p - y)
        })
        .sum::<f64>()
        / ps.len() as f64
}

/// Fit the calibration on pooled observations.
///
/// Deterministic: batch gradient descent from zero weights, fixed
/// learning rate and epochs, L2 λ = 1e-3. Features are log-scaled so
/// bps distances (0.1…100) and volume ratios (0…10) live on the same
/// axis; the side is deliberately NOT a feature — per-side base rates
/// differ by microstructure regime, and a side coefficient fit on one
/// week of one pair's tape would be noise (the per-pair report still
/// splits by pair for exactly this inspection).
pub fn fit(samples: &[Sample]) -> Calibration {
    let n = samples.len();
    let fills = samples.iter().filter(|s| s.filled).count();
    let base_rate = if n > 0 { fills as f64 / n as f64 } else { 0.0 };
    if n == 0 {
        return Calibration {
            status: Status::NoData,
            samples: 0,
            fills: 0,
            base_rate: 0.0,
            brier_naive: f64::NAN,
            brier_model: f64::NAN,
            weights: [0.0; 3],
            buckets: Vec::new(),
        };
    }

    // feature matrix (n × 3) + outcomes
    let xs: Vec<[f64; 3]> = samples
        .iter()
        .map(|s| {
            [
                1.0,
                (1.0 + s.dist_bps.max(0.0)).ln(),
                (1.0 + s.vol_ratio.max(0.0)).ln(),
            ]
        })
        .collect();
    let ys: Vec<bool> = samples.iter().map(|s| s.filled).collect();

    // naive baseline: constant base rate
    let naive_ps: Vec<f64> = vec![base_rate; n];
    let brier_naive = brier(&naive_ps, &ys);

    // gradient descent
    let lr = 0.15;
    let l2 = 1e-3;
    let epochs = 800;
    let mut w = [0.0f64; 3];
    for _ in 0..epochs {
        let mut grad = [0.0f64; 3];
        for (x, y) in xs.iter().zip(ys.iter()) {
            let p = sigmoid(w[0] * x[0] + w[1] * x[1] + w[2] * x[2]);
            let err = p - if *y { 1.0 } else { 0.0 };
            grad[0] += err * x[0];
            grad[1] += err * x[1];
            grad[2] += err * x[2];
        }
        for j in 0..3 {
            w[j] -= lr * (grad[j] / n as f64 + l2 * w[j]);
        }
    }

    let model_ps: Vec<f64> = xs
        .iter()
        .map(|x| sigmoid(w[0] * x[0] + w[1] * x[1] + w[2] * x[2]))
        .collect();
    let brier_model = brier(&model_ps, &ys);

    // reliability buckets over predicted-probability deciles
    let mut paired: Vec<(f64, bool)> = model_ps.iter().copied().zip(ys.iter().copied()).collect();
    paired.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut buckets = Vec::new();
    let chunk = (paired.len() / 5).max(1);
    for (bi, group) in paired.chunks(chunk).enumerate() {
        if group.is_empty() {
            continue;
        }
        let lo = group.first().map(|g| g.0).unwrap_or(0.0);
        let hi = group.last().map(|g| g.0).unwrap_or(1.0);
        let mean = group.iter().map(|g| g.0).sum::<f64>() / group.len() as f64;
        let emp = group.iter().filter(|g| g.1).count() as f64 / group.len() as f64;
        buckets.push(Bucket {
            lo,
            hi: if bi == 4 { 1.0 } else { hi },
            n: group.len() as u64,
            predicted_mean: mean,
            empirical: emp,
        });
    }

    let status = if n < MIN_SAMPLES {
        Status::Thin
    } else if brier_model <= brier_naive + 1e-12 {
        Status::Calibrated
    } else {
        Status::Flat
    };

    Calibration {
        status,
        samples: n as u64,
        fills: fills as u64,
        base_rate,
        brier_naive,
        brier_model,
        weights: w,
        buckets,
    }
}

/// Per-pair breakdown for the report: each pair's own base rate and
/// Brier deltas, pooled model applied per pair.
pub struct PairRow {
    pub pair: String,
    pub samples: u64,
    pub fills: u64,
    pub base_rate: f64,
    pub brier_naive: f64,
    pub brier_pooled_model: f64,
}

pub fn per_pair(cal: &Calibration, samples: &[Sample]) -> Vec<PairRow> {
    let mut by: BTreeMap<String, Vec<&Sample>> = BTreeMap::new();
    for s in samples {
        by.entry(s.pair.clone()).or_default().push(s);
    }
    by.iter()
        .map(|(pair, ss)| {
            let fills = ss.iter().filter(|s| s.filled).count();
            let rate = fills as f64 / ss.len() as f64;
            let naive: Vec<f64> = vec![rate; ss.len()];
            let ys: Vec<bool> = ss.iter().map(|s| s.filled).collect();
            let model: Vec<f64> = ss
                .iter()
                .map(|s| cal.predict(s.dist_bps, s.vol_ratio))
                .collect();
            PairRow {
                pair: pair.clone(),
                samples: ss.len() as u64,
                fills: fills as u64,
                base_rate: rate,
                brier_naive: brier(&naive, &ys),
                brier_pooled_model: brier(&model, &ys),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic synthetic generator: P(fill) falls with distance
    /// and rises with volume ratio — the structure the model should
    /// recover. Simple LCG so no external RNG.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // top 31 bits → uniform [0, 1)
            ((self.0 >> 33) as f64) / ((1u64 << 31) as f64)
        }
    }

    fn synthetic(n: usize, seed: u64) -> Vec<Sample> {
        let mut rng = Lcg(seed);
        (0..n)
            .map(|_| {
                let dist = rng.next() * 40.0; // 0..40 bps
                let vol = rng.next() * 10.0; // 0..10 queue ratios
                // logit decreasing in dist, increasing in vol
                let z = 1.2 - 0.09 * (1.0 + dist).ln() * 6.0 + 0.8 * (1.0 + vol).ln();
                let p = sigmoid(z);
                Sample {
                    pair: "SYN".to_string(),
                    is_bid: rng.next() < 0.5,
                    dist_bps: dist,
                    vol_ratio: vol,
                    filled: rng.next() < p,
                }
            })
            .collect()
    }

    #[test]
    fn no_data_predicts_zero() {
        let c = fit(&[]);
        assert_eq!(c.status, Status::NoData);
        assert_eq!(c.predict(5.0, 1.0), 0.0);
        assert!(c.brier_naive.is_nan());
    }

    #[test]
    fn thin_guard_returns_base_rate() {
        let samples = synthetic(50, 7);
        let c = fit(&samples);
        assert_eq!(c.status, Status::Thin);
        // constant prediction, independent of features
        let a = c.predict(1.0, 0.1);
        let b = c.predict(30.0, 9.0);
        assert!((a - b).abs() < 1e-12);
        assert!((a - c.base_rate).abs() < 1e-12);
        assert!(c.base_rate > 0.0 && c.base_rate < 1.0);
    }

    #[test]
    fn model_recovers_distance_and_volume_structure() {
        let samples = synthetic(4000, 42);
        let c = fit(&samples);
        assert_eq!(c.status, Status::Calibrated, "status {:?}", c.status);
        // near + deep volume beats far + shallow, decisively
        let near_deep = c.predict(1.0, 8.0);
        let far_shallow = c.predict(35.0, 0.2);
        assert!(
            near_deep > far_shallow + 0.10,
            "near/deep {near_deep:.3} must beat far/shallow {far_shallow:.3}"
        );
        // the model must beat the constant baseline
        assert!(c.brier_model < c.brier_naive, "model {} vs naive {}", c.brier_model, c.brier_naive);
        // both directions of the marginal effect
        assert!(c.predict(5.0, 5.0) > c.predict(25.0, 5.0), "distance must reduce p");
        assert!(c.predict(10.0, 6.0) > c.predict(10.0, 0.5), "volume must raise p");
    }

    #[test]
    fn reliability_buckets_are_populated_and_sane() {
        let samples = synthetic(2000, 3);
        let c = fit(&samples);
        assert!(c.buckets.len() >= 4);
        let total: u64 = c.buckets.iter().map(|b| b.n).sum();
        assert_eq!(total, 2000);
        // buckets are ordered by predicted probability
        for w in c.buckets.windows(2) {
            assert!(w[0].lo <= w[1].lo);
        }
    }

    #[test]
    fn fit_is_deterministic() {
        let samples = synthetic(600, 9);
        let a = fit(&samples);
        let b = fit(&samples);
        assert_eq!(a.weights, b.weights);
        assert!((a.brier_model - b.brier_model).abs() < 1e-15);
    }

    #[test]
    fn per_pair_report_splits_and_scores() {
        let mut samples = synthetic(300, 11);
        for (i, s) in samples.iter_mut().enumerate() {
            if i % 2 == 0 {
                s.pair = "AAA".to_string();
            } else {
                s.pair = "BBB".to_string();
            }
        }
        let c = fit(&samples);
        let rows = per_pair(&c, &samples);
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|r| r.samples == 150));
        assert!(rows.iter().all(|r| r.base_rate > 0.0 && r.base_rate < 1.0));
    }

    #[test]
    fn touch_obs_converts_to_sample() {
        let o = TouchObs {
            pair: "BTC_USDT".to_string(),
            is_bid: true,
            dist_bps: 3.2,
            vol_ratio: 1.7,
            filled: true,
        };
        let s: Sample = (&o).into();
        assert_eq!(s.pair, "BTC_USDT");
        assert!(s.is_bid && s.filled);
        assert!((s.dist_bps - 3.2).abs() < 1e-12);
    }

    #[test]
    fn flat_data_reports_honestly() {
        // outcome independent of features → model cannot beat naive
        let mut rng = Lcg(5);
        let samples: Vec<Sample> = (0..600)
            .map(|_| Sample {
                pair: "FLAT".to_string(),
                is_bid: false,
                dist_bps: rng.next() * 30.0,
                vol_ratio: rng.next() * 5.0,
                filled: rng.next() < 0.5, // feature-independent
            })
            .collect();
        let c = fit(&samples);
        // either Flat, or Calibrated with a negligible edge — both are
        // honest; the assertion is it never claims a large improvement
        let gain = c.brier_naive - c.brier_model;
        assert!(gain < 0.005, "no spurious edge: gain {gain}");
    }
}
