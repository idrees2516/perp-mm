//! # Market-data fail-safe (the feed watchdog)
//!
//! A stale book is worse than no book: quoting against a price that
//! stopped updating means quoting blind while the world moved. The
//! watchdog enforces the report's rule — **a stale feed pulls quotes,
//! it never quotes blind**:
//!
//! * **Staleness**: every book/trade update stamps its feed. On each
//!   check, feeds older than `max_age_ms` (per feed, per class) are
//!   marked stale and demand [`FeedAction::PullQuotes`].
//! * **Sequence gaps**: venue feeds carry sequence numbers; a jump
//!   means lost deltas — the local book is WRONG until resnapshotted.
//!   Gap detection returns [`FeedAction::Resnapshot`] and pulls
//!   quotes in the meantime.
//! * **Heartbeats**: venues send application-level pings; a silent
//!   heartbeat channel trips even when the transport looks alive.
//!
//! ## Latency histograms
//!
//! The same module carries the P1 latency instrumentation the fill
//! model needs: tick-to-quote (market event → our requote), 
//! quote-to-ack (order sent → venue ack), fill lag (fill → our
//! processing). Fixed-size ring buffers, P50/P95/P99 without
//! allocation on the hot path.

/// Action demanded by the watchdog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FeedAction {
    /// Everything healthy — keep quoting.
    None,
    /// Quotes must come off this feed's instruments NOW.
    PullQuotes { feed: String, reason: &'static str },
    /// The book is inconsistent — resnapshot from the venue REST
    /// endpoint before resuming (implies PullQuotes while in flight).
    Resnapshot { feed: String, gap_from: u64, gap_to: u64 },
}

/// Per-feed state.
#[derive(Clone, Debug)]
struct FeedState {
    /// Last sequence number seen.
    last_seq: Option<u64>,
    /// Last update timestamp (ns).
    last_update_ns: u64,
    /// Last heartbeat (ns).
    last_heartbeat_ns: u64,
    /// Consecutive sequence gaps seen (for alert severity).
    gaps: u32,
    /// True once marked stale (latched until an update arrives).
    stale: bool,
}

/// Watchdog configuration.
#[derive(Clone, Debug)]
pub struct WatchdogConfig {
    /// Max age of the newest book event before the feed is stale.
    pub max_book_age_ms: u64,
    /// Max age of trade prints (trade feeds tick slower than books).
    pub max_trade_age_ms: u64,
    /// Max heartbeat silence.
    pub max_heartbeat_silence_ms: u64,
}

impl Default for WatchdogConfig {
    fn default() -> Self {
        WatchdogConfig { max_book_age_ms: 3_000, max_trade_age_ms: 30_000, max_heartbeat_silence_ms: 10_000 }
    }
}

/// The watchdog.
pub struct FeedWatchdog {
    pub config: WatchdogConfig,
    feeds: std::collections::HashMap<String, FeedState>,
    /// Number of staleness events fired (total, for the audit trail).
    staleness_events: u64,
    resnapshot_events: u64,
}

impl FeedWatchdog {
    pub fn new(config: WatchdogConfig) -> FeedWatchdog {
        FeedWatchdog { config, feeds: std::collections::HashMap::new(), staleness_events: 0, resnapshot_events: 0 }
    }

    /// Register/refresh a book update on a feed.
    pub fn observe_book(&mut self, feed: &str, seq: Option<u64>, now_ns: u64) -> FeedAction {
        let st = self.feeds.entry(feed.to_string()).or_insert_with(|| FeedState {
            last_seq: None,
            last_update_ns: now_ns,
            last_heartbeat_ns: now_ns,
            gaps: 0,
            stale: false,
        });
        st.last_update_ns = now_ns;
        st.last_heartbeat_ns = now_ns;
        st.stale = false;
        if let Some(s) = seq {
            if let Some(prev) = st.last_seq {
                if s > prev + 1 {
                    st.gaps += 1;
                    self.resnapshot_events += 1;
                    let action = FeedAction::Resnapshot { feed: feed.to_string(), gap_from: prev, gap_to: s };
                    st.last_seq = Some(s);
                    return action;
                }
            }
            st.last_seq = Some(s);
        }
        FeedAction::None
    }

    /// Register a trade print (lighter staleness budget).
    pub fn observe_trade(&mut self, feed: &str, now_ns: u64) {
        let st = self.feeds.entry(feed.to_string()).or_insert_with(|| FeedState {
            last_seq: None,
            last_update_ns: now_ns,
            last_heartbeat_ns: now_ns,
            gaps: 0,
            stale: false,
        });
        st.last_update_ns = now_ns;
        st.stale = false;
    }

    /// Register a venue heartbeat (application-level ping).
    pub fn observe_heartbeat(&mut self, feed: &str, now_ns: u64) {
        if let Some(st) = self.feeds.get_mut(feed) {
            st.last_heartbeat_ns = now_ns;
        }
    }

    /// A feed is stale: age of newest event beyond the budget.
    pub fn is_stale(&self, feed: &str, now_ns: u64, trade_only: bool) -> bool {
        let budget_ns = if trade_only { self.config.max_trade_age_ms } else { self.config.max_book_age_ms } * 1_000_000;
        match self.feeds.get(feed) {
            Some(st) => now_ns.saturating_sub(st.last_update_ns) > budget_ns,
            None => false, // unknown feeds are not judged until first update
        }
    }

    /// Check all feeds; returns the actions the executor must take.
    /// Feeds whose book-class staleness or heartbeat silence exceeds
    /// budget demand PullQuotes (and count a staleness event).
    pub fn check(&mut self, now_ns: u64) -> Vec<FeedAction> {
        let mut actions = Vec::new();
        let feeds: Vec<String> = self.feeds.keys().cloned().collect();
        for feed in feeds {
            let (age_ns, hb_age_ns) = {
                let st = &self.feeds[&feed];
                (now_ns.saturating_sub(st.last_update_ns), now_ns.saturating_sub(st.last_heartbeat_ns))
            };
            let book_budget = self.config.max_book_age_ms * 1_000_000;
            let hb_budget = self.config.max_heartbeat_silence_ms * 1_000_000;
            if age_ns > book_budget || hb_age_ns > hb_budget {
                let st = self.feeds.get_mut(&feed).unwrap();
                if !st.stale {
                    st.stale = true;
                    self.staleness_events += 1;
                }
                let reason = if hb_age_ns > hb_budget { "heartbeat silence" } else { "book staleness" };
                actions.push(FeedAction::PullQuotes { feed, reason });
            }
        }
        actions
    }

    /// Stats for the UI.
    pub fn stats(&self) -> (u64, u64, usize) {
        (self.staleness_events, self.resnapshot_events, self.feeds.len())
    }

    /// Per-feed snapshot rows for the UI: (feed, age_ms, stale).
    pub fn snapshot(&self, now_ns: u64) -> Vec<(String, u64, bool)> {
        self.feeds
            .iter()
            .map(|(name, st)| (name.clone(), now_ns.saturating_sub(st.last_update_ns) / 1_000_000, st.stale))
            .collect()
    }
}

// ----------------------------------------------------------------------
// latency histograms
// ----------------------------------------------------------------------

/// Fixed-size latency ring (ns), no allocation on record.
pub struct LatencyRing {
    buf: Box<[u64]>,
    idx: usize,
    len: usize,
    label: &'static str,
}

impl LatencyRing {
    pub fn new(label: &'static str, capacity: usize) -> LatencyRing {
        LatencyRing { buf: vec![0; capacity].into_boxed_slice(), idx: 0, len: 0, label }
    }

    /// Record one latency (ns).
    pub fn record(&mut self, ns: u64) {
        self.buf[self.idx] = ns;
        self.idx = (self.idx + 1) % self.buf.len();
        if self.len < self.buf.len() {
            self.len += 1;
        }
    }

    pub fn label(&self) -> &'static str {
        self.label
    }

    pub fn count(&self) -> usize {
        self.len
    }

    /// Percentile (0..100). None until samples exist.
    pub fn percentile(&self, p: f64) -> Option<u64> {
        if self.len == 0 {
            return None;
        }
        let mut sorted: Vec<u64> = self.buf[..self.len].to_vec();
        sorted.sort_unstable();
        let rank = ((p / 100.0) * (self.len as f64 - 1.0)).round() as usize;
        Some(sorted[rank.min(self.len - 1)])
    }

    pub fn p50(&self) -> Option<u64> {
        self.percentile(50.0)
    }
    pub fn p95(&self) -> Option<u64> {
        self.percentile(95.0)
    }
    pub fn p99(&self) -> Option<u64> {
        self.percentile(99.0)
    }
}

/// The three latencies production cares about, in one struct.
pub struct LatencyMonitor {
    /// Market event → our quote update out.
    pub tick_to_quote: LatencyRing,
    /// Order sent → venue ack received.
    pub quote_to_ack: LatencyRing,
    /// Fill happened on venue → we processed it.
    pub fill_lag: LatencyRing,
}

impl LatencyMonitor {
    pub fn new(capacity: usize) -> LatencyMonitor {
        LatencyMonitor {
            tick_to_quote: LatencyRing::new("tick_to_quote", capacity),
            quote_to_ack: LatencyRing::new("quote_to_ack", capacity),
            fill_lag: LatencyRing::new("fill_lag", capacity),
        }
    }

    /// JSON snapshot (µs) for the UI.
    pub fn snapshot_json(&self) -> String {
        use xconn::json::{Value as V, Value};
        let ring = |r: &LatencyRing| {
            V::obj(vec![
                ("label", V::str(r.label())),
                ("n", V::uint(r.count() as u64)),
                ("p50_us", r.p50().map(|n| V::num(n as f64 / 1000.0)).unwrap_or(Value::Null)),
                ("p95_us", r.p95().map(|n| V::num(n as f64 / 1000.0)).unwrap_or(Value::Null)),
                ("p99_us", r.p99().map(|n| V::num(n as f64 / 1000.0)).unwrap_or(Value::Null)),
            ])
        };
        V::arr(vec![ring(&self.tick_to_quote), ring(&self.quote_to_ack), ring(&self.fill_lag)]).to_json()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = 1_000_000_000;
    const MS: u64 = 1_000_000;

    #[test]
    fn sequence_gap_demands_resnapshot() {
        let mut w = FeedWatchdog::new(WatchdogConfig::default());
        assert_eq!(w.observe_book("gate:BTC_USDT", Some(100), 0), FeedAction::None);
        assert_eq!(w.observe_book("gate:BTC_USDT", Some(101), S), FeedAction::None);
        // gap: 101 -> 105 lost 3 deltas
        assert_eq!(
            w.observe_book("gate:BTC_USDT", Some(105), 2 * S),
            FeedAction::Resnapshot { feed: "gate:BTC_USDT".into(), gap_from: 101, gap_to: 105 }
        );
        // after the gap the sequence continues normally
        assert_eq!(w.observe_book("gate:BTC_USDT", Some(106), 3 * S), FeedAction::None);
        let (_, resnaps, _) = w.stats();
        assert_eq!(resnaps, 1);
    }

    #[test]
    fn staleness_pulls_quotes_after_budget() {
        let mut w = FeedWatchdog::new(WatchdogConfig::default());
        w.observe_book("okx:BTC-USDT-SWAP", Some(1), 0);
        // 1s later: fine
        assert!(w.check(S).is_empty());
        // 4s later (budget 3s): stale → pull quotes
        let actions = w.check(4 * S);
        assert_eq!(actions.len(), 1);
        assert!(matches!(&actions[0], FeedAction::PullQuotes { feed, reason } if feed == "okx:BTC-USDT-SWAP" && *reason == "book staleness"));
        let (stale_events, _, _) = w.stats();
        assert_eq!(stale_events, 1);
        // a fresh update clears staleness
        w.observe_book("okx:BTC-USDT-SWAP", Some(2), 5 * S);
        assert!(w.check(5 * S + MS).is_empty());
    }

    #[test]
    fn heartbeat_silence_pulls_quotes_even_with_fresh_trades() {
        let mut w = FeedWatchdog::new(WatchdogConfig::default());
        w.observe_book("gate:ETH_USDT", Some(1), 0);
        // trades keep arriving (trade budget is 30s)…
        w.observe_trade("gate:ETH_USDT", 8 * S);
        w.observe_trade("gate:ETH_USDT", 12 * S);
        // …but the heartbeat channel went silent at t=0 (budget 10s)
        let actions = w.check(12 * S);
        assert_eq!(actions.len(), 1);
        assert!(matches!(&actions[0], FeedAction::PullQuotes { reason, .. } if *reason == "heartbeat silence"));
    }

    #[test]
    fn unknown_feeds_are_not_judged() {
        let mut w = FeedWatchdog::new(WatchdogConfig::default());
        assert!(!w.is_stale("never-seen", 10 * S, false));
        assert!(w.check(10 * S).is_empty());
    }

    #[test]
    fn latency_ring_percentiles() {
        let mut r = LatencyRing::new("test", 8);
        for i in 1..=8u64 {
            r.record(i * 100); // 100..800
        }
        assert_eq!(r.p50(), Some(500));
        assert_eq!(r.p95(), Some(800));
        assert_eq!(r.p99(), Some(800));
        // ring wraps: record 8 more, now the window is the newest 8
        for i in 1..=8u64 {
            r.record(1000 + i * 100);
        }
        assert_eq!(r.count(), 8);
        assert_eq!(r.p50(), Some(1500));
    }

    #[test]
    fn empty_ring_percentiles_are_none() {
        let r = LatencyRing::new("t", 4);
        assert_eq!(r.p50(), None);
    }

    #[test]
    fn latency_snapshot_json_valid() {
        let mut m = LatencyMonitor::new(64);
        m.tick_to_quote.record(250_000);
        m.quote_to_ack.record(1_200_000);
        let s = m.snapshot_json();
        assert!(s.contains("tick_to_quote"));
        assert!(s.contains("p99_us"));
    }
}
