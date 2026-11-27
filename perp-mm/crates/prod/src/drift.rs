//! # Drift monitoring — realized vs replayed
//!
//! The replay (tape-crossing) fill model is optimistic — the report
//! says so plainly, and every positive replay number is an upper
//! bound. Drift monitoring is how the desk *measures* the gap instead
//! of hoping about it:
//!
//! * **Markout drift**: the distribution of realized markouts (live
//!   canary fills) vs the replayed prediction for the same
//!   distances/regime. We track mean shift and a simple distribution
//!   overlap (histogram intersection) — when overlap collapses, the
//!   regime changed under the policy.
//! * **Fill-ratio drift**: realized fills per quote-touch vs the
//!   replayed expectation, per distance bucket (0.5σ, 1σ, 2σ).
//!   Persistent shortfall = the latency/queue penalty the replay
//!   ignores; the calibration feeds back into the replay pricer.
//!
//! Beyond tolerance, the verdict is [`DriftVerdict::PullPolicy`] —
//! the policy comes off and the neutral ladder takes over (regime
//! gating), while the alert manager raises the drift alarm.

/// Distance buckets for fill-ratio drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Bucket {
    HalfSigma,
    OneSigma,
    TwoSigma,
}

impl Bucket {
    fn idx(&self) -> usize {
        match self {
            Bucket::HalfSigma => 0,
            Bucket::OneSigma => 1,
            Bucket::TwoSigma => 2,
        }
    }
    pub fn label(&self) -> &'static str {
        match self {
            Bucket::HalfSigma => "0.5σ",
            Bucket::OneSigma => "1σ",
            Bucket::TwoSigma => "2σ",
        }
    }
}

/// One observed (predicted, realized) pair.
#[derive(Clone, Copy, Debug)]
pub struct Observation {
    pub predicted: f64,
    pub realized: f64,
}

/// Verdict after an evaluation pass.
#[derive(Clone, Debug, PartialEq)]
pub enum DriftVerdict {
    /// Within tolerance.
    Ok,
    /// Diverging but inside the warning band (alert, keep running).
    Warn { metric: String, ratio: f64 },
    /// Beyond tolerance — pull the policy, fall back to neutral.
    PullPolicy { metric: String, ratio: f64 },
}

/// Drift monitor state.
pub struct DriftMonitor {
    /// Warn when divergence ratio exceeds this.
    pub warn_ratio: f64,
    /// Pull the policy when divergence ratio exceeds this.
    pub pull_ratio: f64,
    /// Minimum samples before verdicts are trustworthy.
    pub min_samples: usize,
    markouts: Vec<Observation>,
    fills: [Vec<Observation>; 3], // per bucket
}

impl DriftMonitor {
    pub fn new() -> DriftMonitor {
        DriftMonitor { warn_ratio: 1.25, pull_ratio: 1.5, min_samples: 30, markouts: Vec::new(), fills: [Vec::new(), Vec::new(), Vec::new()] }
    }

    /// Record one markout observation (replayed prediction, realized).
    pub fn observe_markout(&mut self, predicted_bps: f64, realized_bps: f64) {
        self.markouts.push(Observation { predicted: predicted_bps, realized: realized_bps });
        if self.markouts.len() > 500 {
            self.markouts.remove(0);
        }
    }

    /// Record one fill-ratio observation for a distance bucket
    /// (predicted fills per touch, realized fills per touch).
    pub fn observe_fill_ratio(&mut self, bucket: Bucket, predicted: f64, realized: f64) {
        let v = &mut self.fills[bucket.idx()];
        v.push(Observation { predicted, realized });
        if v.len() > 500 {
            v.remove(0);
        }
    }

    /// Mean-shift ratio for an observation set: |mean(realized) −
    /// mean(predicted)| / |mean(predicted)| (guarded at a small floor).
    fn divergence(obs: &[Observation]) -> Option<f64> {
        if obs.len() < 3 {
            return None;
        }
        let n = obs.len() as f64;
        let mp: f64 = obs.iter().map(|o| o.predicted).sum::<f64>() / n;
        let mr: f64 = obs.iter().map(|o| o.realized).sum::<f64>() / n;
        Some((mr - mp).abs() / mp.abs().max(0.5))
    }

    /// Ratio divergence ("how many times off"): max(r, 1/r) with
    /// r = mean(realized) / mean(predicted). 4x off = 4.0 — the right
    /// metric for fill ratios where the shortfall is multiplicative.
    fn ratio_divergence(obs: &[Observation]) -> Option<f64> {
        if obs.len() < 3 {
            return None;
        }
        let n = obs.len() as f64;
        let mp: f64 = obs.iter().map(|o| o.predicted).sum::<f64>() / n;
        let mr: f64 = obs.iter().map(|o| o.realized).sum::<f64>() / n;
        if mp.abs() < 1e-9 {
            return None;
        }
        let r = mr / mp;
        Some(if r >= 1.0 { r } else { 1.0 / r })
    }

    /// Histogram intersection (0..1; 1 = identical distributions).
    fn overlap(obs: &[Observation], bins: usize, width: f64) -> f64 {
        if obs.len() < 3 {
            return 1.0;
        }
        let mid = obs.len() / 2;
        let (a, b) = (&obs[..mid], &obs[mid..]);
        let mut ha = vec![0u32; bins];
        let mut hb = vec![0u32; bins];
        for (h, set) in [(&mut ha, a), (&mut hb, b)] {
            for o in set.iter() {
                let bin = ((o.realized / width).round() as i64 + bins as i64 / 2).clamp(0, bins as i64 - 1) as usize;
                h[bin] += 1;
            }
        }
        let ca: u32 = ha.iter().sum();
        let cb: u32 = hb.iter().sum();
        if ca == 0 || cb == 0 {
            return 1.0;
        }
        let inter: f64 = ha
            .iter()
            .zip(hb.iter())
            .map(|(&x, &y)| (x as f64 / ca as f64).min(y as f64 / cb as f64))
            .sum();
        inter
    }

    /// Evaluate all metrics; returns the worst verdict.
    pub fn evaluate(&self) -> DriftVerdict {
        let mut worst: Option<(String, f64)> = None;
        let consider = |name: &str, ratio: Option<f64>, worst: &mut Option<(String, f64)>| {
            if let Some(r) = ratio {
                if worst.as_ref().map(|(_, w)| r > *w).unwrap_or(true) {
                    *worst = Some((name.to_string(), r));
                }
            }
        };
        consider("markout_mean_shift", Self::divergence(&self.markouts), &mut worst);
        for (i, bucket) in [Bucket::HalfSigma, Bucket::OneSigma, Bucket::TwoSigma].iter().enumerate() {
            consider(
                &format!("fill_ratio_{}", bucket.label()),
                Self::ratio_divergence(&self.fills[i]),
                &mut worst,
            );
        }
        // distribution collapse check on markouts (regime change signal)
        let overlap = Self::overlap(&self.markouts, 12, 10.0);
        if self.markouts.len() >= self.min_samples && overlap < 0.35 {
            let name = "markout_distribution_collapse".to_string();
            let ratio = (1.0 - overlap) * 2.0; // scale so 0.25 overlap ≈ 1.5
            if worst.as_ref().map(|(_, w)| ratio > *w).unwrap_or(true) {
                worst = Some((name, ratio));
            }
        }
        match worst {
            None => DriftVerdict::Ok,
            Some((_metric, _ratio)) if self.markouts.len() < self.min_samples && self.fills.iter().all(|f| f.len() < self.min_samples) => {
                DriftVerdict::Ok // not enough evidence yet — do not act on noise
            }
            Some((metric, ratio)) => {
                if ratio > self.pull_ratio {
                    DriftVerdict::PullPolicy { metric, ratio }
                } else if ratio > self.warn_ratio {
                    DriftVerdict::Warn { metric, ratio }
                } else {
                    DriftVerdict::Ok
                }
            }
        }
    }

    /// Snapshot rows for the UI: (metric, n, predicted_mean, realized_mean, divergence).
    pub fn snapshot(&self) -> Vec<(String, usize, f64, f64, f64)> {
        let mut out = Vec::new();
        if let Some(d) = Self::divergence(&self.markouts) {
            let n = self.markouts.len();
            let mp = self.markouts.iter().map(|o| o.predicted).sum::<f64>() / n as f64;
            let mr = self.markouts.iter().map(|o| o.realized).sum::<f64>() / n as f64;
            out.push(("markout_bps".into(), n, mp, mr, d));
        }
        for (i, bucket) in [Bucket::HalfSigma, Bucket::OneSigma, Bucket::TwoSigma].iter().enumerate() {
            let obs = &self.fills[i];
            if let Some(d) = Self::ratio_divergence(obs) {
                let n = obs.len();
                let mp = obs.iter().map(|o| o.predicted).sum::<f64>() / n as f64;
                let mr = obs.iter().map(|o| o.realized).sum::<f64>() / n as f64;
                out.push((format!("fills_per_touch_{}", bucket.label()), n, mp, mr, d));
            }
        }
        out
    }
}

impl Default for DriftMonitor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_verdict_before_min_samples() {
        let mut d = DriftMonitor::new();
        for i in 0..10 {
            d.observe_markout(5.0, -20.0); // wild divergence but few samples
            d.observe_fill_ratio(Bucket::OneSigma, 0.5, 0.1);
            let _ = i;
        }
        assert_eq!(d.evaluate(), DriftVerdict::Ok);
    }

    #[test]
    fn moderate_divergence_warns() {
        let mut d = DriftMonitor::new();
        for _ in 0..60 {
            // predicted +8 bps edge, realized +4 bps → 0.5/0.5 ratio = 1.0? no:
            // |4-8|/8 = 0.5 → below warn. Use predicted 8 realized 3 → 5/8 = 0.625.
            d.observe_markout(8.0, 3.0);
        }
        // need min_samples for collapse check too; mean shift 0.625 < 1.25 → Ok
        assert_eq!(d.evaluate(), DriftVerdict::Ok);
        // now a real warn: predicted 4, realized 9 → |5|/4 = 1.25+ 
        let mut d2 = DriftMonitor::new();
        for _ in 0..60 {
            d2.observe_markout(4.0, 9.2);
        }
        match d2.evaluate() {
            v @ (DriftVerdict::Warn { .. } | DriftVerdict::PullPolicy { .. }) => {
                assert!(matches!(v, DriftVerdict::Warn { .. }), "expected warn, got {v:?}");
            }
            DriftVerdict::Ok => panic!("expected warn"),
        }
    }

    #[test]
    fn severe_divergence_pulls_policy() {
        let mut d = DriftMonitor::new();
        for _ in 0..60 {
            d.observe_markout(6.0, -12.0); // realized flipped sign: ratio 18/6 = 3.0
        }
        match d.evaluate() {
            DriftVerdict::PullPolicy { metric, ratio } => {
                assert!(metric.contains("markout"));
                assert!(ratio > 1.5);
            }
            other => panic!("expected pull, got {other:?}"),
        }
    }

    #[test]
    fn fill_ratio_drift_per_bucket() {
        let mut d = DriftMonitor::new();
        for _ in 0..40 {
            d.observe_fill_ratio(Bucket::HalfSigma, 0.80, 0.20); // replay optimism: 4x off
            d.observe_fill_ratio(Bucket::TwoSigma, 0.30, 0.28); // fine
        }
        match d.evaluate() {
            DriftVerdict::PullPolicy { metric, .. } => assert!(metric.contains("0.5σ")),
            other => panic!("expected pull from 0.5σ bucket, got {other:?}"),
        }
        let snap = d.snapshot();
        assert!(snap.iter().any(|(m, ..)| m.contains("0.5σ")));
    }

    #[test]
    fn overlap_detects_distribution_collapse() {
        let mut d = DriftMonitor::new();
        // first half: tight around +10 bps; second half: tight around −10
        for _ in 0..25 {
            d.observe_markout(10.0, 10.0);
        }
        for _ in 0..25 {
            d.observe_markout(10.0, -10.0);
        }
        match d.evaluate() {
            DriftVerdict::PullPolicy { metric, .. } => assert!(metric.contains("collapse")),
            other => panic!("expected collapse pull, got {other:?}"),
        }
    }
}
