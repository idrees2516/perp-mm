//! # Venue circuit breakers
//!
//! Exchanges do go down for minutes, and cancel endpoints fail
//! precisely when they are needed most. The circuit breaker wraps
//! each venue's order path with a failure-state machine:
//!
//! ```text
//!  Closed ──(N consecutive errors)──▶ Open
//!     ▲                                 │  quotes pulled for the venue,
//!     │                                 │  kill switch observes the venue
//!     │                          (cooldown elapses)
//!     └────(probe succeeds)──── Half-open ──(probe fails)──▶ Open
//! ```
//!
//! * **Closed** — normal operation; consecutive errors counted, reset
//!   on any success.
//! * **Open** — the venue is treated as down: no orders sent, quotes
//!   pulled (the watchdog handles the book side), the global kill
//!   switch observes the breaker ([`crate::kill::KillSwitch::
//!   observe_circuit`]) and the escalation may trip globally if the
//!   desk cannot operate safely with the venue dark.
//! * **Half-open** — after the cooldown, ONE probe request (a cheap
//!   read) decides: success closes the breaker, failure re-opens it.
//!
//! What counts as an error: transport failures, timeouts, 5xx and
//! 429-family responses (rate bans), and order-path rejects that
//! indicate venue-side trouble (not our own bad orders — those are
//! pre-trade rejections that never reach the venue).

/// Breaker state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BreakerState {
    Closed,
    Open,
    HalfOpen,
}

impl BreakerState {
    pub fn as_str(&self) -> &'static str {
        match self {
            BreakerState::Closed => "closed",
            BreakerState::Open => "open",
            BreakerState::HalfOpen => "half_open",
        }
    }
}

/// Why a breaker transitioned (for the audit trail).
#[derive(Clone, Debug, PartialEq)]
pub enum BreakerEvent {
    Opened { venue: String, consecutive_errors: u32, last_error: String },
    ProbeStarted { venue: String },
    Closed { venue: String },
}

/// One venue's breaker.
#[derive(Clone, Debug)]
pub struct CircuitBreaker {
    pub venue: String,
    pub state: BreakerState,
    /// Consecutive errors before opening.
    pub threshold: u32,
    /// Cooldown before probing (ns).
    pub cooldown_ns: u64,
    consecutive_errors: u32,
    opened_at_ns: Option<u64>,
    pub events: Vec<BreakerEvent>,
}

impl CircuitBreaker {
    pub fn new(venue: &str, threshold: u32, cooldown_ns: u64) -> CircuitBreaker {
        CircuitBreaker {
            venue: venue.to_string(),
            state: BreakerState::Closed,
            threshold,
            cooldown_ns,
            consecutive_errors: 0,
            opened_at_ns: None,
            events: Vec::new(),
        }
    }

    /// Record a successful request.
    pub fn success(&mut self) {
        self.consecutive_errors = 0;
        if self.state == BreakerState::HalfOpen {
            self.state = BreakerState::Closed;
            self.events.push(BreakerEvent::Closed { venue: self.venue.clone() });
        }
    }

    /// Record a failed request (transport/timeout/5xx/429).
    pub fn failure(&mut self, error: &str, now_ns: u64) -> bool {
        self.consecutive_errors += 1;
        match self.state {
            BreakerState::Closed => {
                if self.consecutive_errors >= self.threshold {
                    self.state = BreakerState::Open;
                    self.opened_at_ns = Some(now_ns);
                    self.events.push(BreakerEvent::Opened {
                        venue: self.venue.clone(),
                        consecutive_errors: self.consecutive_errors,
                        last_error: error.to_string(),
                    });
                    return true; // just opened
                }
            }
            BreakerState::HalfOpen => {
                self.state = BreakerState::Open;
                self.opened_at_ns = Some(now_ns);
                self.events.push(BreakerEvent::Opened {
                    venue: self.venue.clone(),
                    consecutive_errors: self.consecutive_errors,
                    last_error: error.to_string(),
                });
                return true;
            }
            BreakerState::Open => {}
        }
        false
    }

    /// Is the order path usable for this venue right now?
    pub fn allows_traffic(&self, _now_ns: u64) -> bool {
        match self.state {
            BreakerState::Closed => true,
            BreakerState::Open => false,
            BreakerState::HalfOpen => true, // probe traffic only — the caller sends one cheap read
        }
    }

    /// Time-based transition Open → HalfOpen. Returns true when the
    /// probe phase just started (caller should send exactly one probe).
    pub fn tick(&mut self, now_ns: u64) -> bool {
        if self.state == BreakerState::Open {
            if let Some(opened) = self.opened_at_ns {
                if now_ns.saturating_sub(opened) >= self.cooldown_ns {
                    self.state = BreakerState::HalfOpen;
                    self.consecutive_errors = 0;
                    self.events.push(BreakerEvent::ProbeStarted { venue: self.venue.clone() });
                    return true;
                }
            }
        }
        false
    }
}

/// The desk's breakers (one per venue) + policy.
pub struct BreakerPanel {
    pub breakers: Vec<CircuitBreaker>,
}

impl BreakerPanel {
    /// Standard panel: threshold 5 consecutive errors, 30s cooldown.
    pub fn standard(venues: &[&str]) -> BreakerPanel {
        BreakerPanel {
            breakers: venues
                .iter()
                .map(|v| CircuitBreaker::new(v, 5, 30_000_000_000))
                .collect(),
        }
    }

    pub fn get(&mut self, venue: &str) -> Option<&mut CircuitBreaker> {
        self.breakers.iter_mut().find(|b| b.venue == venue)
    }

    /// Can we send order-path traffic to this venue?
    pub fn allows(&mut self, venue: &str, now_ns: u64) -> bool {
        // tick first (Open → HalfOpen transitions)
        if let Some(b) = self.get(venue) {
            b.tick(now_ns);
            return b.allows_traffic(now_ns);
        }
        false // unknown venue: no traffic (fail-closed)
    }

    /// Report venues whose breaker just opened (for the kill switch).
    pub fn venues_open(&self) -> Vec<&str> {
        self.breakers
            .iter()
            .filter(|b| b.state == BreakerState::Open)
            .map(|b| b.venue.as_str())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = 1_000_000_000;

    #[test]
    fn opens_after_consecutive_failures() {
        let mut b = CircuitBreaker::new("gate", 3, 30 * S);
        assert!(!b.failure("timeout", 0));
        assert!(!b.failure("timeout", S));
        assert!(b.failure("5xx", 2 * S)); // 3rd consecutive: open
        assert!(!b.allows_traffic(3 * S));
        assert!(matches!(b.events.last(), Some(BreakerEvent::Opened { .. })));
    }

    #[test]
    fn success_resets_the_consecutive_count() {
        let mut b = CircuitBreaker::new("okx", 3, 30 * S);
        b.failure("t", 0);
        b.failure("t", S);
        b.success(); // reset
        assert!(!b.failure("t", 2 * S));
        assert!(b.allows_traffic(3 * S), "still closed after 1 of 3");
    }

    #[test]
    fn cooldown_moves_to_halfopen_then_closes_on_probe() {
        let mut b = CircuitBreaker::new("gate", 1, 30 * S);
        b.failure("timeout", 0);
        assert!(!b.allows_traffic(S)); // open
        assert!(!b.tick(10 * S)); // cooldown not elapsed
        assert!(b.tick(31 * S)); // half-open: probe time
        assert!(b.allows_traffic(31 * S)); // probe traffic allowed
        b.success(); // probe succeeded
        assert_eq!(b.state, BreakerState::Closed);
    }

    #[test]
    fn failed_probe_reopens() {
        let mut b = CircuitBreaker::new("gate", 1, 10 * S);
        b.failure("timeout", 0);
        b.tick(11 * S); // half-open
        assert!(b.failure("timeout", 12 * S)); // probe failed → open again
        assert_eq!(b.state, BreakerState::Open);
    }

    #[test]
    fn panel_denies_unknown_venues_and_reports_open() {
        let mut p = BreakerPanel::standard(&["gate", "okx"]);
        assert!(p.allows("gate", 0));
        assert!(!p.allows("unknown", 0)); // fail-closed
        for i in 0..5 {
            if let Some(b) = p.get("okx") {
                b.failure("timeout", i * S);
            }
        }
        assert!(!p.allows("okx", 10 * S));
        assert_eq!(p.venues_open(), vec!["okx"]);
    }
}
