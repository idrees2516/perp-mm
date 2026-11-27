//! # Alerting + the audit trail
//!
//! Two jobs in one module because they share one artifact: the
//! append-only audit log. Every alert raised is an audit line, and
//! every order-lifecycle / operator / risk event can be audited too —
//! the report's P0: "structured logging with a full order-lifecycle
//! audit trail".
//!
//! ## Alert rules (P0 list from the report)
//!
//! * PnL drawdown beyond threshold
//! * Feed staleness (from the watchdog)
//! * Order reject spike (from the pre-trade gate + venue rejects)
//! * API error rate beyond ratio
//! * Reconciliation drift (from recon.rs)
//! * Kill-switch state changes (from kill.rs)
//! * Rate-limit saturation (from ratelimit.rs)
//! * Credential rotation overdue (from secrets.rs)
//! * Drift alarms (from drift.rs)
//!
//! ## Anti-storm
//!
//! Same alert key within `dedupe_window_s` is suppressed and counted
//! (`suppressed`), not re-delivered. Severity escalates when the same
//! key keeps firing across windows: Info → Warn → Critical after 3
//! consecutive windows. Delivery channels are pluggable
//! ([`AlertSink`]): the log sink ships here; a webhook/pager sink
//! plugs in behind the same trait in production.

use std::collections::HashMap;

/// Alert severity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Info,
    Warn,
    Critical,
}

impl Severity {
    pub fn as_str(&self) -> &'static str {
        match self {
            Severity::Info => "info",
            Severity::Warn => "warn",
            Severity::Critical => "critical",
        }
    }
}

/// One raised alert.
#[derive(Clone, Debug)]
pub struct Alert {
    pub ts_ns: u64,
    pub key: String,
    pub severity: Severity,
    pub message: String,
    /// How many identical-key alerts were suppressed before this one
    /// was delivered (0 = first).
    pub suppressed_before: u32,
}

/// Alert delivery channel.
pub trait AlertSink {
    fn deliver(&mut self, alert: &Alert);
}

/// Stdout sink (the built-in channel).
pub struct LogSink;
impl AlertSink for LogSink {
    fn deliver(&mut self, a: &Alert) {
        println!("[ALERT {}] {}: {}", a.severity.as_str(), a.key, a.message);
    }
}

/// Collect-only sink (tests / the UI history feed).
#[derive(Default)]
pub struct MemSink2 {
    pub delivered: Vec<Alert>,
}
impl AlertSink for MemSink2 {
    fn deliver(&mut self, a: &Alert) {
        self.delivered.push(a.clone());
    }
}

/// What kind of event lands in the audit trail.
#[derive(Clone, Debug)]
pub enum AuditKind {
    OrderLifecycle { coid: String, event: String },
    RiskReject { code: String, detail: String },
    KillSwitch { event: String },
    Reconciliation { summary: String },
    Operator { action: String },
    Alert { key: String },
    Policy { event: String },
    Credential { event: String }, // NOTE: never contains secret material (redacted upstream)
    Drill { result: String },
}

impl AuditKind {
    pub fn kind_str(&self) -> &'static str {
        match self {
            AuditKind::OrderLifecycle { .. } => "order",
            AuditKind::RiskReject { .. } => "risk_reject",
            AuditKind::KillSwitch { .. } => "kill",
            AuditKind::Reconciliation { .. } => "recon",
            AuditKind::Operator { .. } => "operator",
            AuditKind::Alert { .. } => "alert",
            AuditKind::Policy { .. } => "policy",
            AuditKind::Credential { .. } => "credential",
            AuditKind::Drill { .. } => "drill",
        }
    }
}

/// The audit trail: append-only JSONL lines, same shape as the order
/// journal (sequence numbers, replayable).
pub struct AuditLog {
    seq: u64,
    lines: Vec<String>,
    /// Retention cap for the in-memory copy (the file copy is the
    /// durable one; this ring powers the UI feed).
    capacity: usize,
}

impl AuditLog {
    pub fn new(capacity: usize) -> AuditLog {
        AuditLog { seq: 0, lines: Vec::new(), capacity }
    }

    /// Record one audit event.
    pub fn record(&mut self, ts_ns: u64, kind: AuditKind) {
        use xconn::json::Value as V;
        self.seq += 1;
        let (extra_k, extra_v) = match &kind {
            AuditKind::OrderLifecycle { coid, event } => ("detail", format!("{coid}: {event}")),
            AuditKind::RiskReject { code, detail } => ("detail", format!("{code}: {detail}")),
            AuditKind::KillSwitch { event } => ("detail", event.clone()),
            AuditKind::Reconciliation { summary } => ("detail", summary.clone()),
            AuditKind::Operator { action } => ("detail", action.clone()),
            AuditKind::Alert { key } => ("detail", key.clone()),
            AuditKind::Policy { event } => ("detail", event.clone()),
            AuditKind::Credential { event } => ("detail", event.clone()),
            AuditKind::Drill { result } => ("detail", result.clone()),
        };
        let line = V::obj(vec![
            ("seq", V::uint(self.seq)),
            ("ts_ns", V::uint(ts_ns)),
            ("kind", V::str(kind.kind_str())),
            (extra_k, V::str(extra_v)),
        ])
        .to_json();
        self.lines.push(line);
        if self.lines.len() > self.capacity {
            self.lines.remove(0);
        }
    }

    /// Recent lines (newest last) for the UI feed.
    pub fn tail(&self, n: usize) -> Vec<String> {
        let start = self.lines.len().saturating_sub(n);
        self.lines[start..].to_vec()
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }
    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }
}

/// Dedupe/escalation state per alert key.
#[derive(Clone, Debug, Default)]
struct KeyState {
    /// None = never delivered (fixes the t=0 sentinel problem).
    last_delivered_ns: Option<u64>,
    suppressed: u32,
    consecutive_windows: u32,
}

/// The alert manager.
pub struct AlertManager {
    /// Dedupe window (ns).
    pub dedupe_window_ns: u64,
    /// Escalate severity after this many consecutive windows.
    pub escalate_after: u32,
    keys: HashMap<String, KeyState>,
    history: Vec<Alert>,
    sinks: Vec<Box<dyn AlertSink>>,
    audit: std::rc::Rc<std::cell::RefCell<AuditLog>>,
}

impl AlertManager {
    pub fn new(dedupe_window_ns: u64, audit: std::rc::Rc<std::cell::RefCell<AuditLog>>) -> AlertManager {
        AlertManager {
            dedupe_window_ns,
            escalate_after: 3,
            keys: HashMap::new(),
            history: Vec::new(),
            sinks: vec![Box::new(LogSink)],
            audit,
        }
    }

    /// Attach a delivery channel (webhook/pager in production).
    pub fn add_sink(&mut self, sink: Box<dyn AlertSink>) {
        self.sinks.push(sink);
    }

    /// Raise an alert. Deduped by key within the window; severity
    /// escalates with consecutive windows.
    pub fn raise(&mut self, ts_ns: u64, key: &str, base_severity: Severity, message: &str) {
        let st = self.keys.entry(key.to_string()).or_default();
        let suppressed_now = match st.last_delivered_ns {
            Some(last) if ts_ns.saturating_sub(last) < self.dedupe_window_ns => {
                st.suppressed += 1;
                return; // suppressed — not delivered, not audited (storm guard)
            }
            _ => {
                let s = st.suppressed;
                st.suppressed = 0;
                st.last_delivered_ns = Some(ts_ns);
                s
            }
        };
        st.consecutive_windows += 1;
        let severity = if st.consecutive_windows >= self.escalate_after {
            Severity::Critical
        } else {
            base_severity
        };
        let alert = Alert {
            ts_ns,
            key: key.to_string(),
            severity,
            message: message.to_string(),
            suppressed_before: suppressed_now,
        };
        for sink in &mut self.sinks {
            sink.deliver(&alert);
        }
        self.history.push(alert);
        if self.history.len() > 500 {
            self.history.remove(0);
        }
        self.audit.borrow_mut().record(
            ts_ns,
            AuditKind::Alert { key: format!("{key} [{}] {message}", severity.as_str()) },
        );
    }

    /// Mark a key healthy (resets escalation).
    pub fn resolve(&mut self, key: &str) {
        if let Some(st) = self.keys.get_mut(key) {
            st.consecutive_windows = 0;
        }
    }

    /// The alert history feed for the UI (newest last).
    pub fn history(&self) -> &[Alert] {
        &self.history
    }

    /// JSON snapshot for the UI.
    pub fn snapshot_json(&self) -> String {
        use xconn::json::Value as V;
        let arr: Vec<V> = self
            .history
            .iter()
            .rev()
            .take(50)
            .map(|a| {
                V::obj(vec![
                    ("ts_ns", V::uint(a.ts_ns)),
                    ("key", V::str(a.key.clone())),
                    ("severity", V::str(a.severity.as_str())),
                    ("message", V::str(a.message.clone())),
                    ("suppressed", V::uint(a.suppressed_before as u64)),
                ])
            })
            .collect();
        V::arr(arr).to_json()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audit() -> std::rc::Rc<std::cell::RefCell<AuditLog>> {
        std::rc::Rc::new(std::cell::RefCell::new(AuditLog::new(100)))
    }

    const S: u64 = 1_000_000_000;

    #[test]
    fn dedupe_suppresses_storms() {
        let a = audit();
        let mut m = AlertManager::new(60 * S, a.clone());
        m.raise(0, "feed_stale:gate", Severity::Warn, "gate book stale");
        m.raise(S, "feed_stale:gate", Severity::Warn, "gate book stale");
        m.raise(2 * S, "feed_stale:gate", Severity::Warn, "gate book stale");
        assert_eq!(m.history().len(), 1); // suppressed twice
        // after the window passes, delivery resumes
        m.raise(120 * S, "feed_stale:gate", Severity::Warn, "gate book stale");
        assert_eq!(m.history().len(), 2);
        assert_eq!(m.history()[1].suppressed_before, 2);
        // the audit log has exactly the two deliveries
        assert_eq!(a.borrow().len(), 2);
    }

    #[test]
    fn severity_escalates_across_consecutive_windows() {
        let a = audit();
        let mut m = AlertManager::new(10 * S, a);
        for w in 0..4 {
            m.raise(w * 20 * S, "drawdown", Severity::Warn, "pnl below threshold");
        }
        let hist = m.history();
        assert_eq!(hist[0].severity, Severity::Warn);
        assert_eq!(hist[3].severity, Severity::Critical); // 4th consecutive window
    }

    #[test]
    fn resolve_resets_escalation() {
        let a = audit();
        let mut m = AlertManager::new(10 * S, a);
        m.raise(0, "recon_drift", Severity::Warn, "phantom order");
        m.resolve("recon_drift");
        m.raise(20 * S, "recon_drift", Severity::Warn, "phantom order");
        assert_eq!(m.history()[1].severity, Severity::Warn);
    }

    #[test]
    fn audit_log_kinds_and_tail() {
        let mut log = AuditLog::new(3);
        for i in 0..5 {
            log.record(i * S, AuditKind::Operator { action: format!("action-{i}") });
        }
        assert_eq!(log.len(), 3); // ring capped
        let tail = log.tail(2);
        assert!(tail[1].contains("action-4"));
        assert!(tail[0].contains("action-3"));
    }

    #[test]
    fn snapshot_json_lists_alerts() {
        let a = audit();
        let mut m = AlertManager::new(60 * S, a);
        m.raise(5, "kill", Severity::Critical, "manual trip");
        let s = m.snapshot_json();
        assert!(s.contains("kill"));
        assert!(s.contains("critical"));
    }
}
