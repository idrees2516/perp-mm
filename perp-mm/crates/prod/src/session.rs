//! # Multi-venue session manager + failover
//!
//! When two venues list the same pair the desk should quote **the
//! better book** — and when that venue darkens (breaker open, feed
//! stale, quality collapsed) it should fail over to the second
//! without a human in the loop, and back again only when the first
//! venue has *demonstrably* recovered. This module owns that decision:
//!
//! ```text
//!   per-pair venue scores ──▶  ┌────────────────────────────┐
//!   (spread/depth/latency/     │ SessionManager             │
//!    fees, live from feeds)    │  · active venue per pair   │
//!                              │  · forced failover (now)   │
//!   breaker open / stale feed  │  · graded switch (margin   │
//!   ─────────────────────────▶ │    + dwell + failback N)   │
//!                              │  · desk-level position     │
//!   no eligible venue ───────▶ │  · quotes pulled           │
//!                              └────────────────────────────┘
//! ```
//!
//! ## Score
//!
//! `score = w_s·spread + w_d·depth + w_l·latency + w_f·fees` — each
//! term normalized to [0, 1] against per-desk caps, weights summing
//! to 1. A venue is **eligible** only when its breaker is closed, its
//! feed is fresh and its score clears `score_floor`; an ineligible
//! venue can never be Active, whatever its history.
//!
//! ## Failover discipline
//!
//! * **Forced** (safety): the Active venue goes ineligible → switch
//!   to the best eligible venue **immediately** — dwell limits never
//!   delay a safety exit. The failed venue keeps its position (the
//!   desk is still long/short it there); `desk_position` is the net
//!   across venues, which is what the risk layer must gate on.
//! * **Graded** (economics): a challenger that beats the incumbent by
//!   `switch_margin` may take over only after the incumbent has held
//!   the role for `min_dwell_ns` — this kills flapping between two
//!   similar books.
//! * **Failback**: after a *forced* exit the recovered venue must
//!   lead the incumbent by the margin for `failback_ticks`
//!   consecutive health updates before it is trusted again —
//!   promotion back is earned, not assumed.
//! * **Fail-closed**: every venue ineligible → no Active venue →
//!   `QuotesPulled`; quoting blind is not an option the manager has.
//!
//! Every transition lands in `events` for the audit trail.

use std::collections::HashMap;

/// Live health of one venue's book for one pair (all fields fed by
/// the venue adapter; the manager only reads them).
#[derive(Clone, Debug, Default)]
pub struct VenueHealth {
    /// Quoted spread of the book (bps of mid).
    pub spread_bps: f64,
    /// Resting depth within the touch (base units).
    pub depth_base: f64,
    /// Feed round-trip / tick-to-quote latency (ms).
    pub latency_ms: f64,
    /// Effective maker fee (bps; negative = rebate).
    pub fee_bps: f64,
    /// Age of the last book update (ms).
    pub feed_age_ms: u64,
    /// The venue's circuit breaker is open.
    pub breaker_open: bool,
    /// The global kill switch has this venue latched dark.
    pub kill_latched: bool,
}

impl VenueHealth {
    fn eligible(&self, cfg: &SessionConfig) -> bool {
        !self.breaker_open && !self.kill_latched && self.feed_age_ms <= cfg.max_feed_age_ms
    }
}

/// Role of a venue within its pair session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Active,
    Standby,
    /// Failed over away from (ineligible or demoted).
    Failed,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::Active => "active",
            Role::Standby => "standby",
            Role::Failed => "failed",
        }
    }
}

/// Session policy.
#[derive(Clone, Debug)]
pub struct SessionConfig {
    /// Score components: (spread, depth, latency, fees) weights.
    pub weights: [f64; 4],
    /// A book worse than this (bps) scores zero on spread.
    pub spread_cap_bps: f64,
    /// Depth that scores full marks (base units).
    pub depth_ref: f64,
    /// Latency that scores zero (ms).
    pub latency_cap_ms: f64,
    /// Maker fee that scores zero (bps, positive = pay).
    pub fee_cap_bps: f64,
    /// Minimum eligible score — below this a venue cannot be Active.
    pub score_floor: f64,
    /// Feed older than this (ms) = ineligible.
    pub max_feed_age_ms: u64,
    /// Graded challenger must beat the incumbent by this score margin.
    pub switch_margin: f64,
    /// Minimum time the incumbent keeps the role against graded
    /// challenges (ns).
    pub min_dwell_ns: u64,
    /// Consecutive health ticks a recovered venue must lead before
    /// failback promotion.
    pub failback_ticks: u32,
}

impl Default for SessionConfig {
    fn default() -> Self {
        SessionConfig {
            weights: [0.40, 0.20, 0.15, 0.25],
            spread_cap_bps: 20.0,
            depth_ref: 50.0,
            latency_cap_ms: 500.0,
            fee_cap_bps: 10.0,
            score_floor: 0.35,
            max_feed_age_ms: 5_000,
            switch_margin: 0.10,
            min_dwell_ns: 120_000_000_000, // 2 minutes
            failback_ticks: 6,
        }
    }
}

/// Why a transition happened (audit).
#[derive(Clone, Debug, PartialEq)]
pub enum SessionEvent {
    /// Initial Active chosen for a pair.
    Activated { pair: String, venue: String, score: f64 },
    /// Safety exit: the Active venue went ineligible.
    FailedOver { pair: String, from: String, to: String, reason: String },
    /// Economics: a challenger beat the incumbent by the margin
    /// (dwell respected).
    Switched { pair: String, from: String, to: String, margin: f64 },
    /// A previously failed venue earned its way back.
    Failback { pair: String, to: String, streak: u32 },
    /// Every venue ineligible — quoting is down for the pair.
    QuotesPulled { pair: String, reason: String },
}

impl SessionEvent {
    pub fn kind(&self) -> &'static str {
        match self {
            SessionEvent::Activated { .. } => "activated",
            SessionEvent::FailedOver { .. } => "failed_over",
            SessionEvent::Switched { .. } => "switched",
            SessionEvent::Failback { .. } => "failback",
            SessionEvent::QuotesPulled { .. } => "quotes_pulled",
        }
    }
}

struct VenueSession {
    venue: String,
    health: VenueHealth,
    role: Role,
    score: f64,
    /// When the current role was taken (ns).
    since_ns: u64,
    /// Position resting at THIS venue (base units, signed).
    position: f64,
    /// After a forced failover FROM this venue: consecutive ticks it
    /// has led the incumbent while recovered.
    failback_streak: u32,
}

/// The manager: one session (set of venues + an Active) per pair.
pub struct SessionManager {
    cfg: SessionConfig,
    sessions: HashMap<String, Vec<VenueSession>>,
    pub events: Vec<SessionEvent>,
}

fn score(h: &VenueHealth, cfg: &SessionConfig) -> f64 {
    let [ws, wd, wl, wf] = cfg.weights;
    let s = ((cfg.spread_cap_bps - h.spread_bps.max(0.0)) / cfg.spread_cap_bps).clamp(0.0, 1.0);
    let d = (h.depth_base / cfg.depth_ref).clamp(0.0, 1.0);
    let l = ((cfg.latency_cap_ms - h.latency_ms.max(0.0)) / cfg.latency_cap_ms).clamp(0.0, 1.0);
    let f = ((cfg.fee_cap_bps - h.fee_bps) / cfg.fee_cap_bps).clamp(0.0, 1.0);
    ws * s + wd * d + wl * l + wf * f
}

impl SessionManager {
    pub fn new(cfg: SessionConfig) -> SessionManager {
        SessionManager { cfg, sessions: HashMap::new(), events: Vec::new() }
    }

    /// Register a venue that lists `pair`. The first eligible venue
    /// becomes Active immediately; otherwise it waits as Standby.
    pub fn register(&mut self, pair: &str, venue: &str, health: VenueHealth, now_ns: u64) {
        let cfg = self.cfg.clone();
        let events = &mut self.events;
        let entry = self.sessions.entry(pair.to_string()).or_default();
        if entry.iter().any(|v| v.venue == venue) {
            return; // idempotent
        }
        let sc = score(&health, &cfg);
        let eligible = health.eligible(&cfg) && sc >= cfg.score_floor;
        let has_active = entry.iter().any(|v| v.role == Role::Active);
        let role = if eligible && !has_active { Role::Active } else { Role::Standby };
        if role == Role::Active {
            events.push(SessionEvent::Activated {
                pair: pair.to_string(),
                venue: venue.to_string(),
                score: sc,
            });
        }
        entry.push(VenueSession {
            venue: venue.to_string(),
            health,
            role,
            score: sc,
            since_ns: now_ns,
            position: 0.0,
            failback_streak: 0,
        });
    }

    /// Feed one health update; returns the events emitted this tick.
    pub fn on_health(&mut self, pair: &str, venue: &str, health: VenueHealth, now_ns: u64) -> Vec<SessionEvent> {
        let mut emitted = Vec::new();
        let Some(sess) = self.sessions.get_mut(pair) else { return emitted };
        let Some(vi) = sess.iter().position(|x| x.venue == venue) else { return emitted };

        // update the reporting venue's health + score
        sess[vi].health = health.clone();
        sess[vi].score = score(&health, &self.cfg);

        // helper: promote the best eligible standby to Active
        let promote_best_standby = |sess: &mut Vec<VenueSession>, now_ns: u64| -> Option<String> {
            let best = sess
                .iter()
                .enumerate()
                .filter(|(_, o)| {
                    o.role == Role::Standby && o.health.eligible(&self.cfg) && o.score >= self.cfg.score_floor
                })
                .max_by(|a, b| a.1.score.partial_cmp(&b.1.score).unwrap())
                .map(|(i, o)| (i, o.venue.clone()));
            if let Some((bi, ref bvenue)) = best {
                sess[bi].role = Role::Active;
                sess[bi].since_ns = now_ns;
                Some(bvenue.clone())
            } else {
                None
            }
        };

        // ---- 1. forced exit: the Active venue is ineligible ----
        if sess[vi].role == Role::Active && !sess[vi].health.eligible(&self.cfg) {
            let reason = if sess[vi].health.breaker_open {
                "breaker_open".to_string()
            } else if sess[vi].health.kill_latched {
                "kill_latched".to_string()
            } else {
                format!("feed_stale_{}ms", sess[vi].health.feed_age_ms)
            };
            sess[vi].role = Role::Failed;
            sess[vi].failback_streak = 0;
            match promote_best_standby(sess, now_ns) {
                Some(to) => emitted.push(SessionEvent::FailedOver {
                    pair: pair.to_string(),
                    from: venue.to_string(),
                    to,
                    reason,
                }),
                None => emitted.push(SessionEvent::QuotesPulled {
                    pair: pair.to_string(),
                    reason: format!("active_{reason}_no_eligible_standby"),
                }),
            }
            self.events.extend(emitted.clone());
            return emitted;
        }

        // ---- 2. no Active at all (previous full pull): promote now ----
        let incumbent = sess.iter().enumerate().find(|(_, x)| x.role == Role::Active).map(|(i, a)| (i, a.venue.clone(), a.score, a.since_ns));
        let Some((ai, inc_venue, inc_score, inc_since)) = incumbent else {
            let mut best: Option<(usize, f64)> = None;
            for (i, o) in sess.iter().enumerate() {
                if o.health.eligible(&self.cfg) && o.score >= self.cfg.score_floor {
                    if best.map(|(_, s)| o.score > s).unwrap_or(true) {
                        best = Some((i, o.score));
                    }
                }
            }
            if let Some((bi, sc)) = best {
                sess[bi].role = Role::Active;
                sess[bi].since_ns = now_ns;
                emitted.push(SessionEvent::Activated {
                    pair: pair.to_string(),
                    venue: sess[bi].venue.clone(),
                    score: sc,
                });
                self.events.extend(emitted.clone());
            }
            return emitted;
        };

        // ---- 3. failback streak: a recovered (Failed) venue must
        //         lead the incumbent for N consecutive ticks ----
        if sess[vi].role == Role::Failed
            && sess[vi].health.eligible(&self.cfg)
            && sess[vi].score >= inc_score + self.cfg.switch_margin
        {
            sess[vi].failback_streak += 1;
            if sess[vi].failback_streak >= self.cfg.failback_ticks {
                sess[vi].role = Role::Active;
                sess[vi].since_ns = now_ns;
                sess[vi].failback_streak = 0;
                sess[ai].role = Role::Standby;
                sess[ai].since_ns = now_ns;
                let streak = self.cfg.failback_ticks;
                emitted.push(SessionEvent::Failback { pair: pair.to_string(), to: venue.to_string(), streak });
                self.events.extend(emitted.clone());
                return emitted;
            }
        } else if sess[vi].role == Role::Failed {
            sess[vi].failback_streak = 0;
        }

        // ---- 4. graded switch: a Standby beats the incumbent by the
        //         margin (only the reporting venue may challenge),
        //         after the incumbent's dwell elapsed ----
        if sess[vi].role == Role::Standby
            && sess[vi].health.eligible(&self.cfg)
            && sess[vi].score >= self.cfg.score_floor
            && sess[vi].score >= inc_score + self.cfg.switch_margin
            && now_ns.saturating_sub(inc_since) >= self.cfg.min_dwell_ns
        {
            let margin = sess[vi].score - inc_score;
            sess[vi].role = Role::Active;
            sess[vi].since_ns = now_ns;
            sess[ai].role = Role::Standby;
            sess[ai].since_ns = now_ns;
            emitted.push(SessionEvent::Switched {
                pair: pair.to_string(),
                from: inc_venue,
                to: venue.to_string(),
                margin,
            });
            self.events.extend(emitted.clone());
            return emitted;
        }

        // ---- 5. the Active venue degraded below the floor but is
        //         still "eligible" (fresh feed, breaker closed): its
        //         score collapsing under the floor is a forced exit
        //         too — quoting a dead-spread book is not quoting. ----
        if sess[vi].role == Role::Active && sess[vi].score < self.cfg.score_floor {
            let sc = sess[vi].score;
            sess[vi].role = Role::Failed;
            match promote_best_standby(sess, now_ns) {
                Some(to) => emitted.push(SessionEvent::FailedOver {
                    pair: pair.to_string(),
                    from: venue.to_string(),
                    to,
                    reason: format!("score_{sc:.3}_below_floor_{:.3}", self.cfg.score_floor),
                }),
                None => emitted.push(SessionEvent::QuotesPulled {
                    pair: pair.to_string(),
                    reason: format!("active_score_{sc:.3}_below_floor"),
                }),
            }
            self.events.extend(emitted.clone());
        }
        emitted
    }

    /// Record a position change at a venue (fills / transfers).
    pub fn on_position(&mut self, pair: &str, venue: &str, position: f64) {
        if let Some(sess) = self.sessions.get_mut(pair) {
            if let Some(v) = sess.iter_mut().find(|x| x.venue == venue) {
                v.position = position;
            }
        }
    }

    /// The venue to quote the pair on right now (None = pulled).
    pub fn active(&self, pair: &str) -> Option<&str> {
        self.sessions.get(pair).and_then(|sess| {
            sess.iter().find(|v| v.role == Role::Active && v.health.eligible(&self.cfg)).map(|v| v.venue.as_str())
        })
    }

    /// Desk-level net position across all venues listing the pair —
    /// the number the risk layer gates on (a failover does not change
    /// it; the position stays where it is until traded/transferred).
    pub fn desk_position(&self, pair: &str) -> f64 {
        self.sessions.get(pair).map(|sess| sess.iter().map(|v| v.position).sum()).unwrap_or(0.0)
    }

    /// Session snapshot rows for the UI (venue, role, score, spread,
    /// latency, position).
    pub fn snapshot(&self, pair: &str) -> Vec<(&str, &'static str, f64, f64, f64, f64)> {
        self.sessions
            .get(pair)
            .map(|sess| {
                sess.iter()
                    .map(|v| {
                        (
                            v.venue.as_str(),
                            v.role.as_str(),
                            v.score,
                            v.health.spread_bps,
                            v.health.latency_ms,
                            v.position,
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const S: u64 = 1_000_000_000;
    const MIN: u64 = 60 * S;

    fn health(spread_bps: f64, latency_ms: f64) -> VenueHealth {
        VenueHealth {
            spread_bps,
            depth_base: 40.0,
            latency_ms,
            fee_bps: 2.0,
            feed_age_ms: 100,
            breaker_open: false,
            kill_latched: false,
        }
    }

    fn mgr() -> SessionManager {
        SessionManager::new(SessionConfig::default())
    }

    #[test]
    fn better_book_is_active() {
        let mut m = mgr();
        m.register("BTC", "gate", health(3.0, 80.0), 0);
        m.register("BTC", "kraken", health(8.0, 200.0), 0);
        assert_eq!(m.active("BTC"), Some("gate"));
        // score of the active must reflect the better book
        let rows = m.snapshot("BTC");
        let gate = rows.iter().find(|r| r.0 == "gate").unwrap();
        let kraken = rows.iter().find(|r| r.0 == "kraken").unwrap();
        assert!(gate.2 > kraken.2);
        assert_eq!(gate.1, "active");
        assert_eq!(kraken.1, "standby");
    }

    #[test]
    fn breaker_open_forces_immediate_failover() {
        let mut m = mgr();
        m.register("BTC", "gate", health(3.0, 80.0), 0);
        m.register("BTC", "kraken", health(8.0, 200.0), MIN);
        // positions live at their venues
        m.on_position("BTC", "gate", 2.5);
        let mut h = health(3.0, 80.0);
        h.breaker_open = true;
        let ev = m.on_health("BTC", "gate", h, 2 * MIN);
        assert_eq!(m.active("BTC"), Some("kraken"));
        assert!(matches!(ev.last(), Some(SessionEvent::FailedOver { from, to, .. }) if from == "gate" && to == "kraken"));
        // desk position is unchanged by the failover
        assert!((m.desk_position("BTC") - 2.5).abs() < 1e-12);
    }

    #[test]
    fn stale_feed_forces_failover_and_quotes_pulled_when_all_down() {
        let mut m = mgr();
        m.register("BTC", "gate", health(3.0, 80.0), 0);
        m.register("BTC", "kraken", health(8.0, 200.0), 0);
        let mut stale = health(3.0, 80.0);
        stale.feed_age_ms = 30_000; // beyond max_feed_age
        m.on_health("BTC", "gate", stale, MIN);
        assert_eq!(m.active("BTC"), Some("kraken"));
        // now kraken dies too
        let mut h = health(8.0, 200.0);
        h.breaker_open = true;
        let ev = m.on_health("BTC", "kraken", h, 2 * MIN);
        assert_eq!(m.active("BTC"), None);
        assert!(matches!(ev.last(), Some(SessionEvent::QuotesPulled { .. })));
        // ...and recovery: gate comes back eligible → promoted
        let ev = m.on_health("BTC", "gate", health(3.0, 80.0), 3 * MIN);
        assert_eq!(m.active("BTC"), Some("gate"));
        assert!(matches!(ev.last(), Some(SessionEvent::Activated { .. })));
    }

    #[test]
    fn graded_switch_requires_margin_and_dwell() {
        let mut m = mgr();
        m.register("BTC", "gate", health(3.0, 80.0), 0);
        m.register("BTC", "kraken", health(7.0, 200.0), 0);
        // kraken improves but within the margin (score gap < 0.10) → no switch
        m.on_health("BTC", "kraken", health(3.6, 150.0), 10 * MIN);
        assert_eq!(m.active("BTC"), Some("gate"));
        // kraken decisively better (tight spread, deep book, rebate
        // fees) but dwell not elapsed → no switch
        let great = VenueHealth {
            spread_bps: 1.0,
            depth_base: 50.0,
            latency_ms: 50.0,
            fee_bps: -2.0,
            feed_age_ms: 100,
            breaker_open: false,
            kill_latched: false,
        };
        m.on_health("BTC", "kraken", great.clone(), 30 * S);
        assert_eq!(m.active("BTC"), Some("gate"), "dwell must hold");
        // after dwell: the same challenge switches
        m.on_health("BTC", "kraken", great, 10 * MIN);
        assert_eq!(m.active("BTC"), Some("kraken"));
        assert!(m.events.iter().any(|e| matches!(e, SessionEvent::Switched { .. })));
    }

    #[test]
    fn failback_is_earned_over_consecutive_ticks() {
        let mut m = mgr();
        m.register("BTC", "gate", health(3.0, 80.0), 0);
        m.register("BTC", "kraken", health(8.0, 200.0), MIN);
        // gate breaks → forced failover to kraken
        let mut dead = health(3.0, 80.0);
        dead.breaker_open = true;
        m.on_health("BTC", "gate", dead, 2 * MIN);
        assert_eq!(m.active("BTC"), Some("kraken"));
        // gate recovers, clearly better — but only for 1 tick
        let ev = m.on_health("BTC", "gate", health(2.0, 60.0), 3 * MIN);
        assert_eq!(m.active("BTC"), Some("kraken"), "one tick is not enough");
        assert!(ev.is_empty());
        // flicker: gate degrades again → streak resets
        m.on_health("BTC", "gate", health(6.0, 300.0), 4 * MIN);
        // decisive recovery for failback_ticks consecutive updates
        for i in 0..5u32 {
            m.on_health("BTC", "gate", health(2.0, 60.0), (5 + i as u64) * MIN);
            assert_eq!(m.active("BTC"), Some("kraken"), "streak {} must not promote yet", i + 1);
        }
        let ev = m.on_health("BTC", "gate", health(2.0, 60.0), 11 * MIN);
        assert_eq!(m.active("BTC"), Some("gate"));
        assert!(matches!(ev.last(), Some(SessionEvent::Failback { to, streak, .. }) if to == "gate" && *streak == 6));
    }

    #[test]
    fn active_below_score_floor_is_a_forced_exit() {
        let mut m = mgr();
        m.register("BTC", "gate", health(3.0, 80.0), 0);
        m.register("BTC", "kraken", health(8.0, 200.0), 0);
        // gate's book craters: spread 40bps (0), latency 500ms (0),
        // fee 10bps (0) — only the depth term survives → score 0.16,
        // well under the 0.35 floor, while the feed stays fresh
        let cratered = VenueHealth {
            spread_bps: 40.0,
            depth_base: 40.0,
            latency_ms: 500.0,
            fee_bps: 10.0,
            feed_age_ms: 100,
            breaker_open: false,
            kill_latched: false,
        };
        let ev = m.on_health("BTC", "gate", cratered, MIN);
        assert_eq!(m.active("BTC"), Some("kraken"));
        assert!(matches!(ev.last(), Some(SessionEvent::FailedOver { reason, .. }) if reason.contains("floor")));
    }

    #[test]
    fn ineligible_venue_never_activates() {
        let mut m = mgr();
        let mut dead = health(1.0, 50.0); // great book...
        dead.breaker_open = true; // ...but open breaker
        m.register("BTC", "gate", dead, 0);
        m.register("BTC", "kraken", health(8.0, 200.0), 0);
        assert_eq!(m.active("BTC"), Some("kraken"), "the broken venue must not hold the role");
        assert_eq!(m.snapshot("BTC").iter().find(|r| r.0 == "gate").unwrap().1, "standby");
    }

    #[test]
    fn desk_position_nets_across_venues() {
        let mut m = mgr();
        m.register("BTC", "gate", health(3.0, 80.0), 0);
        m.register("BTC", "kraken", health(8.0, 200.0), 0);
        m.on_position("BTC", "gate", 3.0);
        m.on_position("BTC", "kraken", -1.25);
        assert!((m.desk_position("BTC") - 1.75).abs() < 1e-12);
    }

    #[test]
    fn unknown_pair_is_pull_by_default() {
        let m = mgr();
        assert_eq!(m.active("NOPE"), None);
        assert_eq!(m.desk_position("NOPE"), 0.0);
    }
}
