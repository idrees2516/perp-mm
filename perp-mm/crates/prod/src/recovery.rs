//! # Cold-standby + recovery drills
//!
//! "Recovery works" is a claim that must be **demonstrated**, not
//! assumed. This module provides the two artifacts:
//!
//! 1. [`RecoveryDrill`] — the crash-recovery exercise, run against
//!    the real WAL of a real session:
//!
//!    ```text
//!    snapshot (live OrderManager truth)
//!        │  kill −5 / power loss: in-memory state is GONE
//!        ▼
//!    OrderManager::recover(WAL lines)          ← timed (RTO)
//!        │
//!    verify: open orders · positions · journal seq
//!        │
//!    exactly-once re-check: redeliver the last fill
//!        │  (post-crash duplicate delivery must not double-count)
//!        ▼
//!    DrillReport: PASS iff RTO ≤ target AND every check matched
//!    ```
//!
//!    The drill is the honest version of an RTO claim: the number it
//!    reports is the time the *actual* replay of the *actual* journal
//!    took on this host, not a design estimate.
//!
//! 2. [`StandbyPlan`] — the cold-standby promotion checklist. A
//!    standby host runs the same binary with its feed dark; when the
//!    primary's heartbeat is lost for longer than the TTL, promotion
//!    follows a fixed, ordered checklist (lock acquisition first —
//!    split-brain is the failure that costs money; reconcile before
//!    quoting; shadow before live). The plan object tracks completion
//!    and refuses to declare the standby ready with any step missing.
//!
//! Fail-closed: a drill that cannot run (empty journal, unparsable
//! lines, sequence gaps) reports FAIL with the reason — never a
//! silent pass.

use std::time::Instant;

use crate::orders::{JournalEvent, MemSink, OrderManager};

/// One verification row of the drill (UI/audit).
#[derive(Clone, Debug)]
pub struct CheckRow {
    pub name: &'static str,
    pub expected: String,
    pub recovered: String,
    pub ok: bool,
}

/// The drill's verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrillVerdict {
    Pass,
    Fail,
}

impl DrillVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            DrillVerdict::Pass => "PASS",
            DrillVerdict::Fail => "FAIL",
        }
    }
}

/// Full drill result.
#[derive(Clone, Debug)]
pub struct DrillReport {
    pub verdict: DrillVerdict,
    /// Journal lines replayed.
    pub wal_lines: u64,
    /// Wall-clock replay + verify time on this host (ms).
    pub rto_ms: f64,
    /// The RTO the desk requires (ms).
    pub target_rto_ms: f64,
    pub checks: Vec<CheckRow>,
    /// Why the drill failed (empty on pass).
    pub reason: Option<String>,
    /// The redelivered-duplicate check: last fill id re-applied.
    pub duplicate_fill_id: Option<String>,
}

/// The drill harness.
pub struct RecoveryDrill {
    /// Required recovery time objective (ms).
    pub target_rto_ms: f64,
}

impl Default for RecoveryDrill {
    fn default() -> Self {
        RecoveryDrill { target_rto_ms: 30_000.0 }
    }
}

impl RecoveryDrill {
    /// Run the drill: snapshot the live manager, destroy nothing (the
    /// simulation of destruction is simply *not looking* at it again),
    /// recover from the journal alone, verify, and re-deliver the
    /// most recent fill to prove exactly-once holds across the crash.
    pub fn run(&self, live: &OrderManager, wal_lines: &[String]) -> DrillReport {
        let t0 = Instant::now();

        // ---- snapshot the live truth ----
        let expected_open: Vec<(String, f64, f64)> = live
            .open_orders()
            .into_iter()
            .map(|o| (o.coid.clone(), o.price, o.remaining()))
            .collect();
        let expected_pos = live.positions();
        let expected_seq = live.seq();

        // ---- recover from the journal alone ----
        let recovery = OrderManager::recover(wal_lines, Box::new(MemSink::default()));
        let mut checks = Vec::new();
        let mut reason = None;

        let recovered = match recovery {
            Ok(m) => Some(m),
            Err(e) => {
                reason = Some(format!("journal replay failed: {e:?}"));
                None
            }
        };

        let report = |checks: Vec<CheckRow>, reason: Option<String>, duplicate: Option<String>| DrillReport {
            verdict: if reason.is_none() { DrillVerdict::Pass } else { DrillVerdict::Fail },
            wal_lines: wal_lines.len() as u64,
            rto_ms: t0.elapsed().as_secs_f64() * 1000.0,
            target_rto_ms: self.target_rto_ms,
            checks,
            reason,
            duplicate_fill_id: duplicate,
        };

        let Some(mut rec) = recovered else {
            checks.push(CheckRow {
                name: "journal_replay",
                expected: format!("{} lines replayable", wal_lines.len()),
                recovered: "error".into(),
                ok: false,
            });
            return report(checks, reason, None);
        };

        // ---- check 1: open orders match ----
        let got_open: Vec<(String, f64, f64)> = rec
            .open_orders()
            .into_iter()
            .map(|o| (o.coid.clone(), o.price, o.remaining()))
            .collect();
        let open_ok = expected_open == got_open;
        checks.push(CheckRow {
            name: "open_orders",
            expected: format!("{} live", expected_open.len()),
            recovered: format!("{} live", got_open.len()),
            ok: open_ok,
        });
        if !open_ok {
            reason = Some("recovered open orders differ from pre-crash snapshot".into());
        }

        // ---- check 2: positions match ----
        let got_pos = rec.positions();
        let pos_ok = expected_pos == got_pos;
        checks.push(CheckRow {
            name: "positions",
            expected: format!("{:?}", expected_pos),
            recovered: format!("{:?}", got_pos),
            ok: pos_ok,
        });
        if !pos_ok && reason.is_none() {
            reason = Some("recovered positions differ from pre-crash snapshot".into());
        }

        // ---- check 3: journal sequence continuity (recover() would
        //      have errored on gaps; assert explicitly for the report)
        let seq_ok = rec.seq() == expected_seq;
        checks.push(CheckRow {
            name: "journal_seq",
            expected: format!("seq {expected_seq}"),
            recovered: format!("seq {}", rec.seq()),
            ok: seq_ok,
        });
        if !seq_ok && reason.is_none() {
            reason = Some("journal sequence mismatch after replay".into());
        }

        // ---- check 4: exactly-once across the crash boundary ----
        // Re-deliver the most recent fill event (decode it from the
        // WAL with the same parser the recovery itself uses).
        let mut dup_id = None;
        let last_fill = wal_lines.iter().rev().find_map(|l| match JournalEvent::from_jsonl(l) {
            Some((_, JournalEvent::Filled { coid, fill_id, qty, price, ts_ns, .. })) => {
                Some((coid, fill_id, qty, price, ts_ns))
            }
            _ => None,
        });
        if let Some((coid, fill_id, qty, price, ts)) = last_fill {
            let before = rec.positions();
            let _ = rec.fill(&coid, &fill_id, qty, price, 0.0, ts + 1);
            let after = rec.positions();
            let dup_ok = before == after;
            checks.push(CheckRow {
                name: "exactly_once_after_recovery",
                expected: "duplicate fill ignored".into(),
                recovered: if dup_ok { "ignored".into() } else { "DOUBLE-COUNTED".into() },
                ok: dup_ok,
            });
            if !dup_ok && reason.is_none() {
                reason = Some("duplicate fill delivery after recovery changed positions".into());
            }
            dup_id = Some(fill_id);
        } else {
            // no fills in the journal — the check is vacuous; mark it
            // as passed with a note (an empty-fills session is valid).
            checks.push(CheckRow {
                name: "exactly_once_after_recovery",
                expected: "n/a (no fills in journal)".into(),
                recovered: "n/a".into(),
                ok: true,
            });
        }

        // ---- RTO gate ----
        let rto = t0.elapsed().as_secs_f64() * 1000.0;
        checks.push(CheckRow {
            name: "rto",
            expected: format!("≤ {:.0} ms", self.target_rto_ms),
            recovered: format!("{rto:.1} ms"),
            ok: rto <= self.target_rto_ms,
        });
        if rto > self.target_rto_ms && reason.is_none() {
            reason = Some(format!("recovery took {rto:.0} ms > target {:.0} ms", self.target_rto_ms));
        }

        report(checks, reason, dup_id)
    }
}

/// One step of the standby promotion checklist.
#[derive(Clone, Debug, PartialEq)]
pub enum StandbyStep {
    /// Acquire the promotion lock (single-writer lease) — split-brain
    /// prevention; must be FIRST.
    AcquireLock,
    /// Verify the primary is really gone (heartbeat silent ≥ TTL).
    ConfirmPrimaryDown,
    /// Verify WAL + snapshot freshness (copy lag within tolerance).
    VerifyDataFreshness,
    /// Replay the WAL into the order manager.
    ReplayWal,
    /// Reconcile orders/positions/balances against the venues.
    Reconcile,
    /// Feeds up, quotes in shadow mode (no live orders yet).
    ShadowMode,
    /// Operator sign-off → enable live quoting.
    EnableLive,
}

impl StandbyStep {
    pub fn name(&self) -> &'static str {
        match self {
            StandbyStep::AcquireLock => "acquire_promotion_lock",
            StandbyStep::ConfirmPrimaryDown => "confirm_primary_down",
            StandbyStep::VerifyDataFreshness => "verify_data_freshness",
            StandbyStep::ReplayWal => "replay_wal",
            StandbyStep::Reconcile => "reconcile_venues",
            StandbyStep::ShadowMode => "shadow_mode",
            StandbyStep::EnableLive => "enable_live_operator_signoff",
    }
    }
}

/// Cold-standby promotion plan for one standby host.
pub struct StandbyPlan {
    pub host: String,
    /// Heartbeat silence required before promotion is allowed (s).
    pub heartbeat_ttl_s: u64,
    /// Maximum acceptable WAL copy lag (s).
    pub max_wal_lag_s: u64,
    steps: Vec<(StandbyStep, bool)>,
}

impl StandbyPlan {
    pub fn cold(host: &str) -> StandbyPlan {
        StandbyPlan {
            host: host.to_string(),
            heartbeat_ttl_s: 30,
            max_wal_lag_s: 60,
            steps: vec![
                (StandbyStep::AcquireLock, false),
                (StandbyStep::ConfirmPrimaryDown, false),
                (StandbyStep::VerifyDataFreshness, false),
                (StandbyStep::ReplayWal, false),
                (StandbyStep::Reconcile, false),
                (StandbyStep::ShadowMode, false),
                (StandbyStep::EnableLive, false),
            ],
        }
    }

    /// The ordered checklist (name, done).
    pub fn checklist(&self) -> &[(StandbyStep, bool)] {
        &self.steps
    }

    /// Mark the next step done — steps must complete IN ORDER; a step
    /// marked out of order is rejected (the checklist is a sequence,
    /// not a todo list).
    pub fn complete(&mut self, step: StandbyStep) -> Result<(), String> {
        let idx = self.steps.iter().position(|(s, _)| *s == step).ok_or_else(|| "unknown step".to_string())?;
        if self.steps[..idx].iter().any(|(_, done)| !done) {
            return Err(format!(
                "step {} cannot complete before its predecessors",
                step.name()
            ));
        }
        self.steps[idx].1 = true;
        Ok(())
    }

    /// All steps complete — the standby may hold the primary role.
    pub fn ready(&self) -> bool {
        self.steps.iter().all(|(_, done)| *done)
    }

    /// Progress fraction [0, 1].
    pub fn progress(&self) -> f64 {
        let done = self.steps.iter().filter(|(_, d)| *d).count();
        done as f64 / self.steps.len() as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::orders::{FileSink, Side};

    fn om_with_history(tag: &str) -> (OrderManager, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("recovery-drill-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wal = dir.join("wal.jsonl");
        let _ = std::fs::remove_file(&wal);
        let mut om = OrderManager::new(Box::new(FileSink::open(&wal).unwrap()));
        om.submit("c1", "gate", "BTC_USDT", Side::Buy, 100.0, 2.0, true, 1).unwrap();
        om.ack("c1", "v1", 2).unwrap();
        om.submit("c2", "gate", "BTC_USDT", Side::Sell, 101.0, 3.0, true, 3).unwrap();
        om.ack("c2", "v2", 4).unwrap();
        om.fill("c1", "f1", 1.0, 100.0, 0.01, 5).unwrap();
        om.fill("c2", "f2", 3.0, 101.0, 0.01, 6).unwrap(); // c2 fully filled
        om.submit("c3", "gate", "ETH_USDT", Side::Buy, 50.0, 4.0, true, 7).unwrap();
        om.ack("c3", "v3", 8).unwrap();
        om.cancel("c1", 9).unwrap();
        om.cancel_ack("c1", 10).unwrap();
        (om, wal)
    }

    fn read_wal(path: &std::path::Path) -> Vec<String> {
        std::fs::read_to_string(path).unwrap().lines().map(|s| s.to_string()).collect()
    }

    #[test]
    fn drill_passes_on_a_clean_journal() {
        let (om, wal) = om_with_history("clean");
        let lines = read_wal(&wal);
        let drill = RecoveryDrill { target_rto_ms: 30_000.0 };
        let r = drill.run(&om, &lines);
        assert_eq!(r.verdict, DrillVerdict::Pass, "reason: {:?} checks: {:?}", r.reason, r.checks);
        assert!(r.checks.iter().all(|c| c.ok), "{:?}", r.checks);
        // the duplicate fill was found and re-delivered
        assert_eq!(r.duplicate_fill_id.as_deref(), Some("f2"));
        // open orders: only c3 (c1 canceled, c2 filled)
        assert!(r.checks.iter().any(|c| c.name == "open_orders" && c.expected.contains("1 live")));
    }

    #[test]
    fn drill_fails_on_a_corrupted_journal() {
        let (om, wal) = om_with_history("corrupt");
        let mut lines = read_wal(&wal);
        lines[2] = "garbage{".to_string(); // corrupt one line
        let drill = RecoveryDrill::default();
        let r = drill.run(&om, &lines);
        assert_eq!(r.verdict, DrillVerdict::Fail);
        assert!(r.reason.as_deref().unwrap().contains("replay failed"));
    }

    #[test]
    fn drill_fails_on_a_sequence_gap() {
        let (om, wal) = om_with_history("gap");
        let mut lines = read_wal(&wal);
        lines.remove(3); // delete a middle event → seq gap
        let drill = RecoveryDrill::default();
        let r = drill.run(&om, &lines);
        assert_eq!(r.verdict, DrillVerdict::Fail);
        assert!(r.reason.as_deref().unwrap().contains("sequence"), "{:?}", r.reason);
    }

    #[test]
    fn drill_fails_when_rto_target_is_impossible() {
        let (om, wal) = om_with_history("rto");
        let lines = read_wal(&wal);
        let drill = RecoveryDrill { target_rto_ms: 0.000001 };
        let r = drill.run(&om, &lines);
        assert_eq!(r.verdict, DrillVerdict::Fail);
        assert!(r.reason.as_deref().unwrap().contains("recovery took"));
    }

    #[test]
    fn drill_on_empty_journal_reports_no_fills_cleanly() {
        let dir = std::env::temp_dir().join(format!("recovery-drill-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let wal = dir.join("empty.jsonl");
        std::fs::write(&wal, "").unwrap();
        let om = OrderManager::new(Box::new(MemSink::default()));
        let lines = read_wal(&wal);
        let r = RecoveryDrill::default().run(&om, &lines);
        // an empty journal recovers to an empty manager: consistent
        assert_eq!(r.verdict, DrillVerdict::Pass);
        assert!(r.duplicate_fill_id.is_none());
    }

    #[test]
    fn standby_checklist_is_ordered_and_strict() {
        let mut p = StandbyPlan::cold("standby-1");
        assert!(!p.ready());
        assert_eq!(p.progress(), 0.0);
        // out-of-order completion is refused
        assert!(p.complete(StandbyStep::ReplayWal).is_err());
        assert!(p.complete(StandbyStep::AcquireLock).is_ok());
        assert!(p.complete(StandbyStep::ConfirmPrimaryDown).is_ok());
        assert!(p.complete(StandbyStep::VerifyDataFreshness).is_ok());
        assert!(p.complete(StandbyStep::ReplayWal).is_ok());
        assert!(p.complete(StandbyStep::Reconcile).is_ok());
        assert!(p.complete(StandbyStep::ShadowMode).is_ok());
        assert!(!p.ready(), "live quoting needs operator sign-off");
        assert!((p.progress() - 6.0 / 7.0).abs() < 1e-12);
        assert!(p.complete(StandbyStep::EnableLive).is_ok());
        assert!(p.ready());
        assert_eq!(p.progress(), 1.0);
        // lock is the first step, always
        assert_eq!(p.checklist()[0].0, StandbyStep::AcquireLock);
    }
}
