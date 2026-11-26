#![forbid(unsafe_code)]
//! # prod — the production-readiness layer for perp-mm
//!
//! Everything between "research system" and "desk that can hold live
//! capital", implemented as composable, individually-tested components.
//! This crate is the code answer to the v0.7 production-readiness
//! report: every P0 gap has a module here, and every module is driven
//! by the same event/journal discipline.
//!
//! ```text
//!                       ┌────────────────────────────────────────┐
//!   operator ────────▶  │ kill.rs        global kill switch      │
//!                       │                (manual + auto, drill)  │
//!                       └───────┬────────────────────────────────┘
//!                               │ blocks everything below
//!   desired quote ─────▶ pretrade.rs ── fail-closed checks (size,
//!                       │               collar, position, notional,
//!                       │               loss caps) — reject = journaled
//!                       ▼
//!   orders.rs ── order state machine + event-sourced WAL journal;
//!   │            idempotent submit/cancel/amend, exactly-once fills,
//!   │            crash recovery via replay
//!   ▼
//!   ratelimit.rs ── token-bucket governor per venue/endpoint class;
//!   │               cancels outrank new orders when budget is low
//!   ▼
//!   xconn (Gate / OKX signed private paths — place / cancel /
//!   cancel-all / amend / account)
//!
//!   watchdog.rs ── feed staleness + sequence-gap fail-safe: a stale
//!   │              book PULLS QUOTES, never quotes blind; latency
//!   │              histograms (tick→quote, quote→ack, fill lag)
//!   recon.rs ──── continuous reconciliation: local journal vs
//!   │              exchange truth (orders, positions, balances);
//!   │              phantom / orphan / drift classification
//!   circuit.rs ── per-venue circuit breakers (open / half-open /
//!   │              closed) for exchange incidents
//!   alerts.rs ── rule-based alerting with dedupe + escalation +
//!   │             JSONL audit trail (order lifecycle + ops actions)
//!   secrets.rs ── credential vault: trade-only scope enforcement
//!   │             (withdrawal scope = refuse to boot), rotation age,
//!   │             IP allowlists, log redaction
//!   policy.rs ── RL policy registry (versions, per-pair pinning,
//!   │             rollback) + walk-forward gate (N consecutive
//!   │             windows) + canary harness + regime fallback
//!   shadow.rs ── shadow mode: policy quotes against the live book
//!   │             with zero risk; predicted vs realized fills
//!   drift.rs ─── realized-vs-replayed markout / fill-ratio drift
//!   │             alarms (kills the policy on divergence)
//!   fees.rs ──── per-venue fee schedules: VIP tiers, MM-program
//!   │             rebate tiers, funding — the fee-tier study formalized
//!   attribution.rs ── daily PnL attribution: spread capture,
//!                    inventory, fees, rebates, funding
//!   compliance.rs ── market-conduct monitoring: quote-to-trade
//!                   ratio, order lifetimes, self-trade prevention
//!   fillcal.rs ─── fill-probability calibration: the shadow gap
//!                  turned into a logistic P(fill | touch) model
//!   session.rs ─── multi-venue session manager: quote the better
//!                  book, forced failover, graded switch, earned
//!                  failback, desk-level position
//!   capital.rs ─── capital sweep + venue credit limits: working
//!                  floors, reserve discipline, margin ceilings
//!   recovery.rs ── recovery drills (WAL replay, RTO, exactly-once)
//!                  + cold-standby promotion checklist
//!   paper.rs ───── phase-1 paper gateway: the whole stack over a
//!                  simulated or OKX-demo executor
//! ```
//!
//! ## Fail-closed philosophy
//!
//! Every gate in this crate defaults to **rejecting**: an order with a
//! missing mid (collar cannot be validated) is rejected, a credential
//! with withdrawal scope refuses to load, a stale feed pulls quotes, a
//! rate-limit denial sheds new orders before cancels. The system never
//! "tries its best" on the live path — it either has everything it
//! needs or it stands down.
//!
//! ## Journal-everything discipline
//!
//! The research ledger already records every fill; this crate extends
//! the same idea to the control plane: every order transition, risk
//! rejection, reconciliation finding, kill-switch event and operator
//! action lands in an append-only JSONL journal that can be replayed
//! to reconstruct state — the audit trail and the crash-recovery
//! mechanism are the same artifact.

pub mod alerts;
pub mod attribution;
pub mod capital;
pub mod circuit;
pub mod compliance;
pub mod drift;
pub mod fees;
pub mod fillcal;
pub mod kill;
pub mod orders;
pub mod paper;
pub mod policy;
pub mod pretrade;
pub mod ratelimit;
pub mod recon;
pub mod recovery;
pub mod secrets;
pub mod session;
pub mod shadow;
pub mod watchdog;
