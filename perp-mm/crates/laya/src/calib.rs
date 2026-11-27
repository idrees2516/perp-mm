//! Calibration — Laya's answer probabilities are calibrated, and the
//! core component is cheap to keep honest online: per-head temperature
//! control driven by a 10-bin reliability diagram, with ECE exposed on
//! every decision.

/// Per-head calibration state (reliability diagram + temperature).
#[derive(Clone, Debug)]
pub struct Calib {
    /// Per confidence-bin (n, sum_conf, sum_correct): 10 bins of width 0.1.
    /// `sum_correct` is soft for score heads (1 − |p − t|).
    bins: [(u32, f64, f64); 10],
    /// Temperature applied by the head (moved by the quiet controller).
    pub tau: f64,
    /// Examples seen by this head's controller.
    pub n: u64,
}

impl Calib {
    pub fn new() -> Calib {
        Calib {
            bins: [(0, 0.0, 0.0); 10],
            tau: 1.0,
            n: 0,
        }
    }

    /// Record one outcome: top-confidence and correctness in [0,1]
    /// (soft for score heads). Updates the reliability diagram and the
    /// temperature controller.
    pub fn record(&mut self, conf: f64, correct: f64) {
        let conf = conf.clamp(0.0, 1.0);
        let correct = correct.clamp(0.0, 1.0);
        let b = (conf * 10.0).floor().clamp(0.0, 9.0) as usize;
        self.bins[b].0 += 1;
        self.bins[b].1 += conf;
        self.bins[b].2 += correct;
        self.n += 1;
        // Quiet temperature controller, every 128 examples: over the
        // decision-mass bins (conf ≥ 0.5), if average confidence
        // outruns average correctness raise τ (flatten); if it trails,
        // lower τ (sharpen). ±0.05 per adjustment, τ clamped to
        // [0.5, 4.0] — the control loop cannot run away.
        if self.n >= 128 && self.n % 128 == 0 {
            let mut n = 0u32;
            let mut cf = 0.0;
            let mut cc = 0.0;
            for (c, s, k) in self.bins.iter().skip(5) {
                n += *c;
                cf += s;
                cc += k;
            }
            if n >= 32 {
                let err = cf / n as f64 - cc / n as f64;
                if err.abs() > 0.05 {
                    self.tau = (self.tau + 0.05 * err.signum()).clamp(0.5, 4.0);
                }
            }
        }
    }

    /// Expected calibration error over the reliability diagram.
    pub fn ece(&self) -> f64 {
        let total: u64 = self.bins.iter().map(|(n, _, _)| *n as u64).sum();
        if total == 0 {
            return 0.0;
        }
        let mut ece = 0.0;
        for (n, s, k) in self.bins.iter() {
            if *n == 0 {
                continue;
            }
            let acc = k / *n as f64;
            let conf = s / *n as f64;
            ece += (*n as f64 / total as f64) * (acc - conf).abs();
        }
        ece
    }

    /// Rolling top-1 accuracy (soft for score heads).
    pub fn accuracy(&self) -> f64 {
        let (n, k) = self.bins.iter().fold((0u64, 0.0), |(n, k), (c, _, s)| (n + *c as u64, k + s));
        if n == 0 {
            0.0
        } else {
            k / n as f64
        }
    }

    /// The reliability diagram (bin → (n, avg_conf, avg_acc)) for the UI.
    pub fn reliability(&self) -> Vec<(f64, f64, f64)> {
        (0..10)
            .map(|b| {
                let (n, s, k) = self.bins[b];
                if n == 0 {
                    ((b as f64 + 0.5) / 10.0, 0.0, 0.0)
                } else {
                    ((b as f64 + 0.5) / 10.0, s / n as f64, k / n as f64)
                }
            })
            .collect()
    }
}

impl Default for Calib {
    fn default() -> Self {
        Self::new()
    }
}
