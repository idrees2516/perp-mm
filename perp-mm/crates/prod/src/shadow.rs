//! # Shadow mode — paper quotes against the live book, zero risk
//!
//! The P0 RL-safety step between replay and canary: the **policy
//! engine quotes against the live book but no orders leave the
//! desk**. Two bookkeeping tracks result:
//!
//! * **Predicted fills** — the replay (tape-crossing) model: a quote
//!   fills when the observed tape crosses its price. This is what
//!   every backtest number in the system rests on.
//! * **Conservative fills** — the same quotes with the two live
//!   frictions the replay ignores: **latency** (the quote is only
//!   live `latency_ms` after the decision — the tape can cross and
//!   uncross inside that window, cancelling the touch) and **queue
//!   position** (a touch only fills if the traded volume at the
//!   touch exceeds a `queue_depth` estimate, not merely reaches the
//!   price).
//!
//! The gap between the two tracks, per pair, per distance bucket, is
//! the **fill-model calibration data** the canary phase collects —
//! except here we start collecting it during shadow mode, before a
//! single live order. When shadow evidence says the conservative
//! track is still profitable, the pair is a canary candidate.
//!
//! This module consumes the normalized trade tape (price, size,
//! side, ts) — the same shape `data/live_pairs` captures — plus a
//! policy quote feed (the strategy's desired ladder per bar), and
//! produces [`ShadowReport`].

/// One bar's tape data (the captured trades within the bar).
#[derive(Clone, Debug)]
pub struct Bar {
    /// Trade prices in the bar (chronological).
    pub prices: Vec<f64>,
    /// Trade sizes (base units), aligned with prices.
    pub sizes: Vec<f64>,
    /// High / low of the bar.
    pub high: f64,
    pub low: f64,
    /// Bar-close mid estimate.
    pub mid: f64,
}

/// The quotes the policy wants for this bar (already risk-gated).
#[derive(Clone, Debug)]
pub struct ShadowQuotes {
    pub bid_price: f64,
    pub bid_size: f64,
    pub ask_price: f64,
    pub ask_size: f64,
}

/// Shadow-mode parameters.
#[derive(Clone, Debug)]
pub struct ShadowParams {
    /// Decision→live latency (ms): a quote is only live for bars at
    /// least this far after the decision.
    pub latency_ms: u64,
    /// Bar duration (ms) — for the latency shift.
    pub bar_ms: u64,
    /// Estimated queue depth ahead of us at the touch (base units):
    /// a touch fills only if traded volume at the price exceeds it.
    pub queue_depth: f64,
    /// Maker fee fraction (for the conservative net).
    pub maker_fee: f64,
}

impl Default for ShadowParams {
    fn default() -> Self {
        ShadowParams { latency_ms: 250, bar_ms: 1000, queue_depth: 0.0, maker_fee: 0.00015 }
    }
}

/// One observed touch of a live quote — the raw material of
/// fill-probability calibration ([`crate::fillcal`]). Recorded only
/// when the predicted track touched (the tape reached the price);
/// `filled` is the conservative outcome after latency, queue and
/// bar-close frictions. The population "quote was touched" is exactly
/// the population a fill-probability model must score.
#[derive(Clone, Debug)]
pub struct TouchObs {
    pub pair: String,
    /// True = bid side, false = ask side.
    pub is_bid: bool,
    /// |quote − bar mid| / mid × 1e4 — the distance the tape had to
    /// travel (adverse-selection-adjusted; negative distances mean the
    /// quote was crossed at decision time, clamped to 0).
    pub dist_bps: f64,
    /// Volume traded at/beyond the touch ÷ queue depth (capped at 10);
    /// > 1 means the touch cleared the estimated queue.
    pub vol_ratio: f64,
    /// Did the conservative track fill?
    pub filled: bool,
}

/// Fill record (one track).
#[derive(Clone, Copy, Debug, Default)]
pub struct FillTrack {
    pub fills: u64,
    pub buy_qty: f64,
    pub sell_qty: f64,
    /// Gross edge (quote units): Σ (mid − price)·sign·qty.
    pub gross_edge: f64,
    /// Fees paid.
    pub fees: f64,
}

impl FillTrack {
    pub fn net(&self) -> f64 {
        self.gross_edge - self.fees
    }
    pub fn touches(&self) -> f64 {
        (self.buy_qty + self.sell_qty).max(1e-12)
    }
}

/// Per-pair shadow statistics.
#[derive(Clone, Debug, Default)]
pub struct PairShadow {
    pub pair: String,
    pub predicted: FillTrack,
    pub conservative: FillTrack,
    pub bars: u64,
    /// Last seen mid (marking).
    pub last_mid: f64,
    /// Signed conservative position (base units).
    pub position: f64,
    /// Inventory mark-to-market at the end.
    pub inventory_pnl: f64,
}

impl PairShadow {
    /// The fill-ratio gap: conservative / predicted fills.
    pub fn fill_ratio(&self) -> f64 {
        if self.predicted.fills == 0 {
            f64::NAN
        } else {
            self.conservative.fills as f64 / self.predicted.fills as f64
        }
    }
    /// The conservative track's net (edge − fees + inventory).
    pub fn conservative_net(&self) -> f64 {
        self.conservative.net() + self.inventory_pnl
    }
    /// Verdict for the canary candidacy question.
    pub fn verdict(&self) -> &'static str {
        if self.bars < 500 {
            "SHADOW_THIN"
        } else if self.conservative_net() > 0.0 && self.conservative.fills >= 30 {
            "CANARY_CANDIDATE"
        } else if self.predicted.net() > 0.0 {
            "REPLAY_ONLY"
        } else {
            "SHADOW_FAIL"
        }
    }
}

/// The shadow engine.
pub struct ShadowBook {
    pub params: ShadowParams,
    pairs: std::collections::HashMap<String, PairShadow>,
    /// Pending quotes delayed by latency: (pair, quotes, live_at_bar).
    pending: Vec<(String, ShadowQuotes, u64)>,
    bar_index: u64,
    /// When true, every predicted-track touch also appends a
    /// [`TouchObs`] (fill-calibration data). Off by default — the
    /// research loops keep their allocation profile.
    record_obs: bool,
    obs: Vec<TouchObs>,
}

impl ShadowBook {
    pub fn new(params: ShadowParams) -> ShadowBook {
        ShadowBook {
            params,
            pairs: std::collections::HashMap::new(),
            pending: Vec::new(),
            bar_index: 0,
            record_obs: false,
            obs: Vec::new(),
        }
    }

    /// Enable per-touch observation recording (fill calibration).
    pub fn with_recording(mut self) -> ShadowBook {
        self.record_obs = true;
        self
    }

    /// The recorded touch observations (empty unless recording was
    /// enabled before the bars were fed).
    pub fn observations(&self) -> &[TouchObs] {
        &self.obs
    }

    /// Process one bar: submit this bar's desired quotes, evaluate
    /// last bar's live quotes against this bar's tape.
    ///
    /// *Predicted* track: the quotes that were live at the START of
    /// this bar (submitted latency_bars ago) fill when the bar's
    /// high/low crosses them (tape-crossing).
    ///
    /// *Conservative* track: same quotes, but a fill additionally
    /// requires the bar's traded volume AT the touch price to exceed
    /// the queue depth, and the edge is marked at the bar close (an
    /// adverse-selected touch that the tape immediately leaves does
    /// not count).
    pub fn on_bar(&mut self, pair: &str, bar: &Bar, quotes: &ShadowQuotes) {
        self.bar_index += 1;
        let entry = self.pairs.entry(pair.to_string()).or_insert_with(|| PairShadow {
            pair: pair.to_string(),
            ..Default::default()
        });
        entry.bars += 1;
        let prev_mid = entry.last_mid;
        entry.last_mid = bar.mid;

        // latency delay: quotes become live after latency_ms / bar_ms bars
        let delay_bars = ((self.params.latency_ms + self.params.bar_ms - 1) / self.params.bar_ms).max(1);
        self.pending.push((pair.to_string(), quotes.clone(), self.bar_index + delay_bars));

        // move pending quotes that are now live into an active set
        let mut active: Vec<(String, ShadowQuotes)> = Vec::new();
        self.pending.retain(|(p, q, live_at)| {
            if *live_at <= self.bar_index {
                active.push((p.clone(), q.clone()));
                false
            } else {
                true
            }
        });

        for (p, q) in active {
            let Some(stat) = self.pairs.get_mut(&p) else { continue };
            // ---- predicted track: tape crossing ----
            let mut bid_touched = false;
            let mut ask_touched = false;
            if bar.low <= q.bid_price {
                bid_touched = true;
                let mid = bar.mid;
                stat.predicted.fills += 1;
                stat.predicted.buy_qty += q.bid_size;
                stat.predicted.gross_edge += (mid - q.bid_price) * q.bid_size;
            }
            if bar.high >= q.ask_price {
                ask_touched = true;
                let mid = bar.mid;
                stat.predicted.fills += 1;
                stat.predicted.sell_qty += q.ask_size;
                stat.predicted.gross_edge += (q.ask_price - mid) * q.ask_size;
            }
            // ---- conservative track: queue + uncross check ----
            // volume traded at/below our bid price (aggressor sells)
            let vol_at_bid: f64 = bar
                .prices
                .iter()
                .zip(bar.sizes.iter())
                .filter(|(px, _)| **px <= q.bid_price)
                .map(|(_, sz)| *sz)
                .sum();
            if bar.low <= q.bid_price && vol_at_bid > self.params.queue_depth {
                // adverse check: the bar must CLOSE at/above our bid —
                // a touch the tape immediately fell through is toxic
                if bar.mid >= q.bid_price {
                    stat.conservative.fills += 1;
                    stat.conservative.buy_qty += q.bid_size;
                    stat.conservative.gross_edge += (bar.mid - q.bid_price) * q.bid_size;
                }
            }
            let vol_at_ask: f64 = bar
                .prices
                .iter()
                .zip(bar.sizes.iter())
                .filter(|(px, _)| **px >= q.ask_price)
                .map(|(_, sz)| *sz)
                .sum();
            if bar.high >= q.ask_price && vol_at_ask > self.params.queue_depth {
                if bar.mid <= q.ask_price {
                    stat.conservative.fills += 1;
                    stat.conservative.sell_qty += q.ask_size;
                    stat.conservative.gross_edge += (q.ask_price - bar.mid) * q.ask_size;
                }
            }
            // fees on both tracks
            if bar.low <= q.bid_price {
                stat.predicted.fees += q.bid_price * q.bid_size * self.params.maker_fee;
            }
            if bar.high >= q.ask_price {
                stat.predicted.fees += q.ask_price * q.ask_size * self.params.maker_fee;
            }
            if bar.low <= q.bid_price && vol_at_bid > self.params.queue_depth && bar.mid >= q.bid_price {
                stat.conservative.fees += q.bid_price * q.bid_size * self.params.maker_fee;
                stat.position += q.bid_size;
            }
            if bar.high >= q.ask_price && vol_at_ask > self.params.queue_depth && bar.mid <= q.ask_price {
                stat.conservative.fees += q.ask_price * q.ask_size * self.params.maker_fee;
                stat.position -= q.ask_size;
            }

            // ---- fill-calibration observations ----
            // Every predicted touch yields one observation whose outcome
            // is the conservative verdict. vol_ratio: traded volume at
            // the touch over the queue estimate, capped to keep the
            // logistic feature finite (a zero-queue config records a
            // saturated 10× whenever any volume traded).
            if self.record_obs {
                let cap = |v: f64| (v / (self.params.queue_depth + 1e-9)).min(10.0);
                if bid_touched {
                    let vol_ratio = if self.params.queue_depth <= 0.0 {
                        if vol_at_bid > 0.0 { 10.0 } else { 0.0 }
                    } else {
                        cap(vol_at_bid)
                    };
                    let filled = vol_at_bid > self.params.queue_depth && bar.mid >= q.bid_price;
                    self.obs.push(TouchObs {
                        pair: p.clone(),
                        is_bid: true,
                        dist_bps: ((bar.mid - q.bid_price) / bar.mid * 1e4).max(0.0),
                        vol_ratio,
                        filled,
                    });
                }
                if ask_touched {
                    let vol_ratio = if self.params.queue_depth <= 0.0 {
                        if vol_at_ask > 0.0 { 10.0 } else { 0.0 }
                    } else {
                        cap(vol_at_ask)
                    };
                    let filled = vol_at_ask > self.params.queue_depth && bar.mid <= q.ask_price;
                    self.obs.push(TouchObs {
                        pair: p.clone(),
                        is_bid: false,
                        dist_bps: ((q.ask_price - bar.mid) / bar.mid * 1e4).max(0.0),
                        vol_ratio,
                        filled,
                    });
                }
            }
        }

        // inventory mark for the conservative position
        if let Some(stat) = self.pairs.get_mut(pair) {
            if prev_mid > 0.0 {
                stat.inventory_pnl += (bar.mid - prev_mid) * stat.position;
            }
        }
    }

    /// All pair statistics.
    pub fn report(&self) -> Vec<&PairShadow> {
        let mut v: Vec<&PairShadow> = self.pairs.values().collect();
        v.sort_by(|a, b| b.conservative_net().partial_cmp(&a.conservative_net()).unwrap());
        v
    }

    pub fn get(&self, pair: &str) -> Option<&PairShadow> {
        self.pairs.get(pair)
    }

    pub fn bars(&self) -> u64 {
        self.bar_index
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bar(prices: Vec<f64>, sizes: Vec<f64>, mid: f64) -> Bar {
        let high = prices.iter().cloned().fold(f64::MIN, f64::max);
        let low = prices.iter().cloned().fold(f64::MAX, f64::min);
        Bar { prices, sizes, high, low, mid }
    }

    fn quotes_around(mid: f64, half_spread: f64) -> ShadowQuotes {
        ShadowQuotes {
            bid_price: mid - half_spread,
            bid_size: 1.0,
            ask_price: mid + half_spread,
            ask_size: 1.0,
        }
    }

    #[test]
    fn predicted_fills_on_touch_conservative_needs_volume_and_close() {
        let mut s = ShadowBook::new(ShadowParams {
            latency_ms: 1000,
            bar_ms: 1000,
            queue_depth: 2.0,
            ..Default::default()
        });
        // bar 1: submit quotes around mid 100 (they go live at bar 2)
        s.on_bar("P", &bar(vec![100.0], vec![5.0], 100.0), &quotes_around(100.0, 0.5));
        assert_eq!(s.get("P").unwrap().bars, 1);

        // bar 2: the tape touches our bid at 99.5 with only 1.0 volume
        // (queue 2.0 not exceeded) — predicted fills, conservative does not
        s.on_bar("P", &bar(vec![99.6, 99.5], vec![0.5, 0.5], 99.8), &quotes_around(99.8, 0.5));
        let stat = s.get("P").unwrap();
        assert_eq!(stat.predicted.fills, 1);
        assert_eq!(stat.conservative.fills, 0);

        // bar 3: a deep sweep through the bid (volume at/below 99.3 is
        // 3.0 > queue 2.0) and the bar closes above the bid (99.7):
        // conservative fills too
        s.on_bar("P", &bar(vec![99.4, 99.3, 99.2], vec![1.0, 1.5, 1.5], 99.7), &quotes_around(99.7, 0.5));
        let stat = s.get("P").unwrap();
        assert_eq!(stat.predicted.fills, 2);
        assert_eq!(stat.conservative.fills, 1);
    }

    #[test]
    fn latency_delays_quotes_one_bar() {
        let mut s = ShadowBook::new(ShadowParams {
            latency_ms: 1500, // 1.5 bars -> 2 bars delay
            bar_ms: 1000,
            queue_depth: 0.0,
            ..Default::default()
        });
        // bar 1 submit: live at bar 1 + 2 = 3
        s.on_bar("P", &bar(vec![100.0], vec![5.0], 100.0), &quotes_around(100.0, 0.5));
        // bar 2 sweeps through where the quotes WOULD be — but they are
        // not live yet: nothing fills
        s.on_bar("P", &bar(vec![99.0], vec![5.0], 99.2), &quotes_around(99.2, 0.5));
        assert_eq!(s.get("P").unwrap().predicted.fills, 0);
        // bar 3 sweeps again — now live
        s.on_bar("P", &bar(vec![98.9], vec![5.0], 99.1), &quotes_around(99.1, 0.5));
        assert!(s.get("P").unwrap().predicted.fills >= 1);
    }

    #[test]
    fn adverse_touch_does_not_count_conservatively() {
        let mut s = ShadowBook::new(ShadowParams { latency_ms: 1000, bar_ms: 1000, queue_depth: 0.0, ..Default::default() });
        s.on_bar("P", &bar(vec![100.0], vec![5.0], 100.0), &quotes_around(100.0, 0.5));
        // bar 2: sweeps the bid with volume, but CLOSES well below it —
        // toxic touch: predicted fills, conservative rejects
        s.on_bar("P", &bar(vec![99.5, 99.0, 98.5], vec![2.0, 2.0, 2.0], 98.7), &quotes_around(98.7, 0.5));
        let stat = s.get("P").unwrap();
        assert_eq!(stat.predicted.fills, 1);
        assert_eq!(stat.conservative.fills, 0);
    }

    #[test]
    fn fees_apply_on_both_tracks() {
        let mut s = ShadowBook::new(ShadowParams { latency_ms: 1000, bar_ms: 1000, queue_depth: 0.0, maker_fee: 0.001 });
        s.on_bar("P", &bar(vec![100.0], vec![5.0], 100.0), &quotes_around(100.0, 0.5));
        // bar 2: clean touch both sides
        s.on_bar("P", &bar(vec![99.4, 100.6], vec![1.0, 1.0], 100.0), &quotes_around(100.0, 0.5));
        let stat = s.get("P").unwrap();
        // predicted: bid+ask fills, each 1.0 * ~100 * 0.001 = ~0.1 fee
        assert!(stat.predicted.fees > 0.19 && stat.predicted.fees < 0.21);
        // conservative filled the ask side only (bid volume 1.0 > queue 0)
        // both sides actually (queue 0): both fill
        assert!(stat.conservative.fees > 0.19);
        // gross edge: (100 − 99.5) + (100.5 − 100) = 1.0
        assert!((stat.predicted.gross_edge - 1.0).abs() < 1e-9);
    }

    #[test]
    fn verdicts_classify_pairs() {
        let mut s = ShadowBook::new(ShadowParams { latency_ms: 1000, bar_ms: 1000, queue_depth: 0.0, maker_fee: 0.0 });
        // wide-edge quotes that keep filling: canary candidate after 500 bars
        for i in 0..600u64 {
            let mid = 100.0 + (i % 7) as f64 * 0.1;
            let q = ShadowQuotes {
                bid_price: mid - 1.0,
                bid_size: 1.0,
                ask_price: mid + 1.0,
                ask_size: 1.0,
            };
            // every 3rd bar sweeps both sides
            let (prices, sizes) = if i % 3 == 0 {
                (vec![mid - 1.5, mid + 1.5], vec![2.0, 2.0])
            } else {
                (vec![mid], vec![1.0])
            };
            s.on_bar("P", &bar(prices, sizes, mid), &q);
        }
        let stat = s.get("P").unwrap();
        assert_eq!(stat.verdict(), "CANARY_CANDIDATE");
        // thin pair
        let mut s2 = ShadowBook::new(ShadowParams::default());
        s2.on_bar("THIN", &bar(vec![100.0], vec![1.0], 100.0), &quotes_around(100.0, 0.5));
        assert_eq!(s2.get("THIN").unwrap().verdict(), "SHADOW_THIN");
    }

    #[test]
    fn inventory_mark_accumulates() {
        let mut s = ShadowBook::new(ShadowParams { latency_ms: 1000, bar_ms: 1000, queue_depth: 0.0, maker_fee: 0.0 });
        // accumulate a long position over several filling bars while mid rises
        for i in 0..6u64 {
            let mid = 100.0 + i as f64;
            let q = quotes_around(mid, 0.5);
            // deep sweeps that cross the PREVIOUS bar's live bid
            // (previous mid - 0.5) even as the mid rises
            let (prices, sizes) = if i >= 1 {
                (vec![mid - 1.8], vec![2.0])
            } else {
                (vec![mid], vec![1.0])
            };
            s.on_bar("P", &bar(prices, sizes, mid), &q);
        }
        let stat = s.get("P").unwrap();
        assert!(stat.position > 0.0);
        // mid rose 100 -> 105 while long: inventory PnL positive
        assert!(stat.inventory_pnl > 0.0);
    }
}
