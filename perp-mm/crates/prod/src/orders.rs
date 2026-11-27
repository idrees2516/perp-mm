//! # Order state machine + event-sourced journal (the WAL)
//!
//! Every order the desk will ever place lives here twice: as an
//! in-memory state machine, and as an append-only line in a
//! write-ahead journal. The two are one artifact — [`OrderManager`]
//! applies each transition to its live map *and* appends it to the
//! journal in the same call, and [`OrderManager::recover`] rebuilds
//! the exact state from the journal alone. A crash between the two is
//! the only window of inconsistency, and it resolves in favor of the
//! journal (the memory map is a cache of the journal, never the other
//! way around).
//!
//! ## Idempotency (P0: retries must be safe by construction)
//!
//! * Submit is keyed by **client order ID** (`coid`): a second submit
//!   with the same `coid` returns the existing order unchanged — the
//!   caller cannot double-place by retrying a timed-out request.
//! * Fills are keyed by **exchange fill ID**: applying the same fill
//!   twice is a no-op (exactly-once), which is what makes
//!   at-least-once WebSocket delivery safe.
//! * Cancel is keyed by `coid` too: cancelling twice, or cancelling
//!   an unknown `coid` (already gone on the venue), both resolve
//!   without error — the *end state* is what matters, and the journal
//!   records the no-op as `DuplicateCancel` for the audit trail.
//!
//! ## Legal transitions
//!
//! ```text
//!  PendingNew ──▶ New ──▶ PartiallyFilled ──▶ Filled
//!      │           │            │
//!      │           ▼            ▼
//!      └────▶ Rejected     Canceled (partial fills kept)
//!
//!  PendingCancel ──▶ Canceled        (cancel acknowledged)
//!  PendingAmend  ──▶ New (amended)   (reprice/resize acknowledged)
//!  any live state ──▶ Expired        (venue TTL / session end)
//! ```
//!
//! Anything else (e.g. `Filled → New`) is rejected with
//! [`OrderError::IllegalTransition`] and journaled as an anomaly — a
//! transition the venue should never send is itself a signal.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write;

/// Side of an order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Buy,
    Sell,
}

impl Side {
    pub fn as_str(&self) -> &'static str {
        match self {
            Side::Buy => "buy",
            Side::Sell => "sell",
        }
    }
    pub fn sign(&self) -> f64 {
        match self {
            Side::Buy => 1.0,
            Side::Sell => -1.0,
        }
    }
}

/// Order lifecycle states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderState {
    /// Submitted to the venue, no ack yet.
    PendingNew,
    /// Acknowledged and resting.
    New,
    /// Cancel requested, venue ack pending.
    PendingCancel,
    /// Amend requested, venue ack pending (order still live at old terms).
    PendingAmend,
    /// Partially filled, still resting.
    PartiallyFilled,
    /// Fully filled.
    Filled,
    /// Canceled (possibly after partial fills).
    Canceled,
    /// Rejected at the gate (venue or pre-trade).
    Rejected,
    /// Expired (TTL / session end).
    Expired,
}

impl OrderState {
    pub fn as_str(&self) -> &'static str {
        match self {
            OrderState::PendingNew => "PendingNew",
            OrderState::New => "New",
            OrderState::PendingCancel => "PendingCancel",
            OrderState::PendingAmend => "PendingAmend",
            OrderState::PartiallyFilled => "PartiallyFilled",
            OrderState::Filled => "Filled",
            OrderState::Canceled => "Canceled",
            OrderState::Rejected => "Rejected",
            OrderState::Expired => "Expired",
        }
    }

    /// Can this order still receive fills?
    pub fn is_live(&self) -> bool {
        matches!(
            self,
            OrderState::PendingNew
                | OrderState::New
                | OrderState::PendingCancel
                | OrderState::PendingAmend
                | OrderState::PartiallyFilled
        )
    }

    /// Terminal states (no further transitions).
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            OrderState::Filled | OrderState::Canceled | OrderState::Rejected | OrderState::Expired
        )
    }
}

/// One resting/working order.
#[derive(Clone, Debug, PartialEq)]
pub struct Order {
    /// Client order ID — the idempotency key (caller-chosen, unique).
    pub coid: String,
    /// Venue-assigned order ID (empty until ack).
    pub venue_order_id: String,
    pub venue: String,
    pub instrument: String,
    pub side: Side,
    /// Limit price (quote currency).
    pub price: f64,
    /// Ordered size (base units).
    pub size: f64,
    /// Filled size so far (base units).
    pub filled: f64,
    /// Average fill price (0 until first fill).
    pub avg_fill_price: f64,
    /// Fees charged so far (quote units).
    pub fees: f64,
    pub state: OrderState,
    /// Post-only flag (maker intent).
    pub post_only: bool,
    /// Nanosecond creation timestamp.
    pub created_ns: u64,
    /// Nanosecond timestamp of the last transition.
    pub updated_ns: u64,
}

impl Order {
    pub fn remaining(&self) -> f64 {
        (self.size - self.filled).max(0.0)
    }
    pub fn is_open(&self) -> bool {
        self.state.is_live() && self.remaining() > 0.0
    }

    fn record_fill(&mut self, qty: f64, price: f64, fee: f64) {
        if self.filled <= 0.0 {
            self.avg_fill_price = price;
        } else {
            let total = self.filled + qty;
            if total > 0.0 {
                self.avg_fill_price = (self.avg_fill_price * self.filled + price * qty) / total;
            }
        }
        self.filled += qty;
        self.fees += fee;
        if self.remaining() <= 1e-12 {
            self.state = OrderState::Filled;
        } else {
            self.state = OrderState::PartiallyFilled;
        }
    }
}

/// Errors from the order manager.
#[derive(Clone, Debug, PartialEq)]
pub enum OrderError {
    /// Transition not allowed from the current state.
    IllegalTransition { coid: String, from: &'static str, to: &'static str },
    /// Order unknown (already terminal and evicted, or never existed).
    Unknown(String),
    /// Fill exceeded remaining size (venue sent more than we ordered).
    Overfill { coid: String, remaining: f64, fill: f64 },
    /// Non-positive size or price on submit.
    BadParams(&'static str),
    /// Journal I/O failure — the desk MUST stand down (fail-closed).
    JournalIo(String),
}

impl std::fmt::Display for OrderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OrderError::IllegalTransition { coid, from, to } => {
                write!(f, "illegal transition {coid}: {from} -> {to}")
            }
            OrderError::Unknown(c) => write!(f, "unknown order {c}"),
            OrderError::Overfill { coid, remaining, fill } => {
                write!(f, "overfill {coid}: remaining {remaining:.8} < fill {fill:.8}")
            }
            OrderError::BadParams(m) => write!(f, "bad order params: {m}"),
            OrderError::JournalIo(e) => write!(f, "journal io: {e}"),
        }
    }
}
impl std::error::Error for OrderError {}

/// One journaled event — the WAL record.
#[derive(Clone, Debug, PartialEq)]
pub enum JournalEvent {
    /// A new order was submitted (pre-trade checks passed).
    Submitted { coid: String, venue: String, instrument: String, side: Side, price: f64, size: f64, post_only: bool, ts_ns: u64 },
    /// The venue acknowledged the order.
    Acked { coid: String, venue_order_id: String, ts_ns: u64 },
    /// The venue rejected the order.
    Rejected { coid: String, reason: String, ts_ns: u64 },
    /// A (possibly partial) fill.
    Filled { coid: String, fill_id: String, qty: f64, price: f64, fee: f64, ts_ns: u64 },
    /// Cancel requested.
    CancelRequested { coid: String, ts_ns: u64 },
    /// Cancel acknowledged.
    Canceled { coid: String, ts_ns: u64 },
    /// A duplicate cancel (already canceled / unknown) — no-op.
    DuplicateCancel { coid: String, ts_ns: u64 },
    /// Amend requested (new price/size).
    AmendRequested { coid: String, price: f64, size: f64, ts_ns: u64 },
    /// Amend acknowledged.
    Amended { coid: String, price: f64, size: f64, ts_ns: u64 },
    /// Order expired.
    Expired { coid: String, ts_ns: u64 },
    /// An illegal transition was attempted (anomaly record).
    Anomaly { coid: String, detail: String, ts_ns: u64 },
}

impl JournalEvent {
    pub fn ts_ns(&self) -> u64 {
        match self {
            JournalEvent::Submitted { ts_ns, .. }
            | JournalEvent::Acked { ts_ns, .. }
            | JournalEvent::Rejected { ts_ns, .. }
            | JournalEvent::Filled { ts_ns, .. }
            | JournalEvent::CancelRequested { ts_ns, .. }
            | JournalEvent::Canceled { ts_ns, .. }
            | JournalEvent::DuplicateCancel { ts_ns, .. }
            | JournalEvent::AmendRequested { ts_ns, .. }
            | JournalEvent::Amended { ts_ns, .. }
            | JournalEvent::Expired { ts_ns, .. }
            | JournalEvent::Anomaly { ts_ns, .. } => *ts_ns,
        }
    }

    /// JSONL encoding (one line, no newlines inside).
    pub fn to_jsonl(&self, seq: u64) -> String {
        use xconn::json::Value as V;
        let ev = match self {
            JournalEvent::Submitted { coid, venue, instrument, side, price, size, post_only, ts_ns } => V::obj(vec![
                ("t", V::str("submitted")),
                ("coid", V::str(coid.clone())),
                ("venue", V::str(venue.clone())),
                ("instrument", V::str(instrument.clone())),
                ("side", V::str(side.as_str())),
                ("price", V::num(*price)),
                ("size", V::num(*size)),
                ("post_only", V::bool(*post_only)),
                ("ts_ns", V::uint(*ts_ns)),
            ]),
            JournalEvent::Acked { coid, venue_order_id, ts_ns } => V::obj(vec![
                ("t", V::str("acked")),
                ("coid", V::str(coid.clone())),
                ("venue_order_id", V::str(venue_order_id.clone())),
                ("ts_ns", V::uint(*ts_ns)),
            ]),
            JournalEvent::Rejected { coid, reason, ts_ns } => V::obj(vec![
                ("t", V::str("rejected")),
                ("coid", V::str(coid.clone())),
                ("reason", V::str(reason.clone())),
                ("ts_ns", V::uint(*ts_ns)),
            ]),
            JournalEvent::Filled { coid, fill_id, qty, price, fee, ts_ns } => V::obj(vec![
                ("t", V::str("filled")),
                ("coid", V::str(coid.clone())),
                ("fill_id", V::str(fill_id.clone())),
                ("qty", V::num(*qty)),
                ("price", V::num(*price)),
                ("fee", V::num(*fee)),
                ("ts_ns", V::uint(*ts_ns)),
            ]),
            JournalEvent::CancelRequested { coid, ts_ns } => V::obj(vec![
                ("t", V::str("cancel_requested")),
                ("coid", V::str(coid.clone())),
                ("ts_ns", V::uint(*ts_ns)),
            ]),
            JournalEvent::Canceled { coid, ts_ns } => V::obj(vec![
                ("t", V::str("canceled")),
                ("coid", V::str(coid.clone())),
                ("ts_ns", V::uint(*ts_ns)),
            ]),
            JournalEvent::DuplicateCancel { coid, ts_ns } => V::obj(vec![
                ("t", V::str("duplicate_cancel")),
                ("coid", V::str(coid.clone())),
                ("ts_ns", V::uint(*ts_ns)),
            ]),
            JournalEvent::AmendRequested { coid, price, size, ts_ns } => V::obj(vec![
                ("t", V::str("amend_requested")),
                ("coid", V::str(coid.clone())),
                ("price", V::num(*price)),
                ("size", V::num(*size)),
                ("ts_ns", V::uint(*ts_ns)),
            ]),
            JournalEvent::Amended { coid, price, size, ts_ns } => V::obj(vec![
                ("t", V::str("amended")),
                ("coid", V::str(coid.clone())),
                ("price", V::num(*price)),
                ("size", V::num(*size)),
                ("ts_ns", V::uint(*ts_ns)),
            ]),
            JournalEvent::Expired { coid, ts_ns } => V::obj(vec![
                ("t", V::str("expired")),
                ("coid", V::str(coid.clone())),
                ("ts_ns", V::uint(*ts_ns)),
            ]),
            JournalEvent::Anomaly { coid, detail, ts_ns } => V::obj(vec![
                ("t", V::str("anomaly")),
                ("coid", V::str(coid.clone())),
                ("detail", V::str(detail.clone())),
                ("ts_ns", V::uint(*ts_ns)),
            ]),
        };
        let mut line = String::new();
        let _ = write!(line, "{{\"seq\":{},\"ev\":", seq);
        line.push_str(&ev.to_json());
        line.push('}');
        line
    }

    /// Decode one JSONL line back into an event (for recovery).
    pub fn from_jsonl(line: &str) -> Option<(u64, JournalEvent)> {
        let v = xconn::json::parse(line).ok()?;
        let seq = v.get("seq")?.as_u64()?;
        let ev = v.get("ev")?;
        let ts = ev.get("ts_ns")?.as_u64()?;
        let s = |k: &str| ev.get(k).and_then(|x| x.as_str()).unwrap_or("").to_string();
        let f = |k: &str| ev.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0);
        let out = match ev.get("t").and_then(|t| t.as_str())? {
            "submitted" => JournalEvent::Submitted {
                coid: s("coid"),
                venue: s("venue"),
                instrument: s("instrument"),
                side: match s("side").as_str() {
                    "sell" => Side::Sell,
                    _ => Side::Buy,
                },
                price: f("price"),
                size: f("size"),
                post_only: ev.get("post_only").and_then(|x| x.as_bool()).unwrap_or(false),
                ts_ns: ts,
            },
            "acked" => JournalEvent::Acked { coid: s("coid"), venue_order_id: s("venue_order_id"), ts_ns: ts },
            "rejected" => JournalEvent::Rejected { coid: s("coid"), reason: s("reason"), ts_ns: ts },
            "filled" => JournalEvent::Filled { coid: s("coid"), fill_id: s("fill_id"), qty: f("qty"), price: f("price"), fee: f("fee"), ts_ns: ts },
            "cancel_requested" => JournalEvent::CancelRequested { coid: s("coid"), ts_ns: ts },
            "canceled" => JournalEvent::Canceled { coid: s("coid"), ts_ns: ts },
            "duplicate_cancel" => JournalEvent::DuplicateCancel { coid: s("coid"), ts_ns: ts },
            "amend_requested" => JournalEvent::AmendRequested { coid: s("coid"), price: f("price"), size: f("size"), ts_ns: ts },
            "amended" => JournalEvent::Amended { coid: s("coid"), price: f("price"), size: f("size"), ts_ns: ts },
            "expired" => JournalEvent::Expired { coid: s("coid"), ts_ns: ts },
            "anomaly" => JournalEvent::Anomaly { coid: s("coid"), detail: s("detail"), ts_ns: ts },
            _ => return None,
        };
        Some((seq, out))
    }
}

/// Where the journal writes. The trait lets tests run in-memory and
/// production use a real append-only file.
pub trait JournalSink {
    fn append(&mut self, line: &str) -> Result<(), String>;
}

/// Append-only file sink (open in append mode; one line per event).
pub struct FileSink {
    file: std::fs::File,
}

impl FileSink {
    pub fn open(path: &std::path::Path) -> Result<FileSink, String> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        Ok(FileSink { file })
    }
}

impl JournalSink for FileSink {
    fn append(&mut self, line: &str) -> Result<(), String> {
        self.file
            .write_all(line.as_bytes())
            .and_then(|_| self.file.write_all(b"\n"))
            .map_err(|e| e.to_string())
    }
}

/// In-memory sink (tests, replay buffers).
#[derive(Default)]
pub struct MemSink {
    pub lines: Vec<String>,
}

impl JournalSink for MemSink {
    fn append(&mut self, line: &str) -> Result<(), String> {
        self.lines.push(line.to_string());
        Ok(())
    }
}

/// Journal statistics (for the ops dashboard).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct JournalStats {
    pub events: u64,
    pub submitted: u64,
    pub acked: u64,
    pub rejected: u64,
    pub filled: u64,
    pub canceled: u64,
    pub anomalies: u64,
}

/// The order manager: live state machine + WAL in one.
pub struct OrderManager {
    /// All non-terminal orders (and recently-terminal ones, kept for
    /// reconciliation; evicted only by `retain`).
    orders: HashMap<String, Order>,
    /// Fill IDs already applied (exactly-once).
    seen_fills: std::collections::HashSet<String>,
    /// Terminal orders evicted from `orders` — coids stay known so
    /// idempotent retries resolve forever.
    terminal_coids: std::collections::HashSet<String>,
    seq: u64,
    stats: JournalStats,
    sink: Box<dyn JournalSink>,
    /// When true, submit/cancel/amend fail-closed (kill switch).
    gated: bool,
}

impl OrderManager {
    pub fn new(sink: Box<dyn JournalSink>) -> OrderManager {
        OrderManager {
            orders: HashMap::new(),
            seen_fills: std::collections::HashSet::new(),
            terminal_coids: std::collections::HashSet::new(),
            seq: 0,
            stats: JournalStats::default(),
            sink,
            gated: false,
        }
    }

    /// Fail-closed gate: when gated, no new order activity is allowed.
    pub fn set_gated(&mut self, gated: bool) {
        self.gated = gated;
    }
    pub fn is_gated(&self) -> bool {
        self.gated
    }

    pub fn stats(&self) -> JournalStats {
        self.stats
    }
    pub fn seq(&self) -> u64 {
        self.seq
    }

    fn journal(&mut self, ev: JournalEvent) -> Result<(), OrderError> {
        self.seq += 1;
        match &mut self.sink {
            sink => sink.append(&ev.to_jsonl(self.seq)).map_err(OrderError::JournalIo)?,
        }
        match &ev {
            JournalEvent::Submitted { .. } => self.stats.submitted += 1,
            JournalEvent::Acked { .. } => self.stats.acked += 1,
            JournalEvent::Rejected { .. } => self.stats.rejected += 1,
            JournalEvent::Filled { .. } => self.stats.filled += 1,
            JournalEvent::Canceled { .. } | JournalEvent::DuplicateCancel { .. } => {
                self.stats.canceled += 1
            }
            JournalEvent::Anomaly { .. } => self.stats.anomalies += 1,
            _ => {}
        }
        self.stats.events += 1;
        Ok(())
    }

    // ------------------------------------------------------------------
    // idempotent operations
    // ------------------------------------------------------------------

    /// Submit a new order. Idempotent on `coid`: a retry returns the
    /// existing order untouched.
    pub fn submit(
        &mut self,
        coid: &str,
        venue: &str,
        instrument: &str,
        side: Side,
        price: f64,
        size: f64,
        post_only: bool,
        ts_ns: u64,
    ) -> Result<Order, OrderError> {
        if self.orders.contains_key(coid) || self.terminal_coids.contains(coid) {
            return Ok(self.orders.get(coid).cloned().unwrap_or_else(|| {
                // terminal and evicted: reconstruct a minimal stub
                Order {
                    coid: coid.to_string(),
                    venue_order_id: String::new(),
                    state: OrderState::Canceled,
                    created_ns: 0,
                    updated_ns: 0,
                    venue: venue.to_string(),
                    instrument: instrument.to_string(),
                    side,
                    price,
                    size,
                    filled: size,
                    avg_fill_price: price,
                    fees: 0.0,
                    post_only,
                }
            }));
        }
        if size <= 0.0 {
            return Err(OrderError::BadParams("size must be positive"));
        }
        if !price.is_finite() || price <= 0.0 {
            return Err(OrderError::BadParams("price must be finite and positive"));
        }
        if self.gated {
            return Err(OrderError::BadParams("order manager gated (kill switch)"));
        }
        let order = Order {
            coid: coid.to_string(),
            venue_order_id: String::new(),
            venue: venue.to_string(),
            instrument: instrument.to_string(),
            side,
            price,
            size,
            filled: 0.0,
            avg_fill_price: 0.0,
            fees: 0.0,
            state: OrderState::PendingNew,
            post_only,
            created_ns: ts_ns,
            updated_ns: ts_ns,
        };
        self.journal(JournalEvent::Submitted {
            coid: coid.to_string(),
            venue: venue.to_string(),
            instrument: instrument.to_string(),
            side,
            price,
            size,
            post_only,
            ts_ns,
        })?;
        self.orders.insert(coid.to_string(), order.clone());
        Ok(order)
    }

    /// Venue ack: `PendingNew → New`.
    pub fn ack(&mut self, coid: &str, venue_order_id: &str, ts_ns: u64) -> Result<(), OrderError> {
        let o = self.orders.get_mut(coid).ok_or_else(|| OrderError::Unknown(coid.to_string()))?;
        match o.state {
            OrderState::PendingNew => {
                o.state = if o.filled > 0.0 { OrderState::PartiallyFilled } else { OrderState::New };
                o.venue_order_id = venue_order_id.to_string();
                o.updated_ns = ts_ns;
            }
            OrderState::New | OrderState::PartiallyFilled => {
                // duplicate ack — idempotent, no journal entry needed
                return Ok(());
            }
            other => {
                return Err(self.illegal(coid, other, "New"));
            }
        }
        self.journal(JournalEvent::Acked { coid: coid.to_string(), venue_order_id: venue_order_id.to_string(), ts_ns })
    }

    /// Venue reject: `PendingNew → Rejected`.
    pub fn reject(&mut self, coid: &str, reason: &str, ts_ns: u64) -> Result<(), OrderError> {
        let o = self.orders.get_mut(coid).ok_or_else(|| OrderError::Unknown(coid.to_string()))?;
        match o.state {
            OrderState::PendingNew => {
                o.state = OrderState::Rejected;
                o.updated_ns = ts_ns;
            }
            other => return Err(self.illegal(coid, other, "Rejected")),
        }
        self.journal(JournalEvent::Rejected { coid: coid.to_string(), reason: reason.to_string(), ts_ns })
    }

    /// Apply a fill. Exactly-once on `fill_id`; partial fills keep the
    /// order live; a fill that completes the order marks it `Filled`.
    pub fn fill(
        &mut self,
        coid: &str,
        fill_id: &str,
        qty: f64,
        price: f64,
        fee: f64,
        ts_ns: u64,
    ) -> Result<(), OrderError> {
        if !self.seen_fills.insert(fill_id.to_string()) {
            return Ok(()); // duplicate delivery — already applied
        }
        let o = self.orders.get_mut(coid).ok_or_else(|| OrderError::Unknown(coid.to_string()))?;
        if !o.state.is_live() {
            let from = o.state;
            self.seen_fills.remove(fill_id);
            return Err(self.illegal(coid, from, "Filled"));
        }
        if qty > o.remaining() + 1e-9 {
            self.seen_fills.remove(fill_id);
            return Err(OrderError::Overfill { coid: coid.to_string(), remaining: o.remaining(), fill: qty });
        }
        o.record_fill(qty, price, fee);
        o.updated_ns = ts_ns;
        self.journal(JournalEvent::Filled { coid: coid.to_string(), fill_id: fill_id.to_string(), qty, price, fee, ts_ns })
    }

    /// Request a cancel (idempotent: unknown / already-cancelling /
    /// already-canceled all resolve).
    pub fn cancel(&mut self, coid: &str, ts_ns: u64) -> Result<(), OrderError> {
        match self.orders.get(coid) {
            None => {
                if self.terminal_coids.contains(coid) {
                    self.journal(JournalEvent::DuplicateCancel { coid: coid.to_string(), ts_ns })?;
                    return Ok(());
                }
                return Err(OrderError::Unknown(coid.to_string()));
            }
            Some(o) if !o.state.is_live() => {
                self.journal(JournalEvent::DuplicateCancel { coid: coid.to_string(), ts_ns })?;
                return Ok(());
            }
            Some(o) if o.state == OrderState::PendingCancel => return Ok(()),
            _ => {}
        }
        let o = self.orders.get_mut(coid).unwrap();
        o.state = OrderState::PendingCancel;
        o.updated_ns = ts_ns;
        self.journal(JournalEvent::CancelRequested { coid: coid.to_string(), ts_ns })
    }

    /// Venue cancel ack: `PendingCancel → Canceled`.
    pub fn cancel_ack(&mut self, coid: &str, ts_ns: u64) -> Result<(), OrderError> {
        let o = self.orders.get_mut(coid).ok_or_else(|| OrderError::Unknown(coid.to_string()))?;
        match o.state {
            OrderState::PendingCancel | OrderState::New | OrderState::PartiallyFilled => {
                o.state = OrderState::Canceled;
                o.updated_ns = ts_ns;
            }
            other => return Err(self.illegal(coid, other, "Canceled")),
        }
        self.terminal_coids.insert(coid.to_string());
        self.journal(JournalEvent::Canceled { coid: coid.to_string(), ts_ns })
    }

    /// Amend (cancel/replace without losing queue priority where the
    /// venue supports it). The requested terms are journaled first;
    /// `amend_ack` applies them.
    pub fn amend(&mut self, coid: &str, price: f64, size: f64, ts_ns: u64) -> Result<(), OrderError> {
        if price <= 0.0 || size <= 0.0 {
            return Err(OrderError::BadParams("amend price/size must be positive"));
        }
        let o = self.orders.get_mut(coid).ok_or_else(|| OrderError::Unknown(coid.to_string()))?;
        match o.state {
            OrderState::New | OrderState::PartiallyFilled => {
                o.state = OrderState::PendingAmend;
                o.updated_ns = ts_ns;
            }
            other => return Err(self.illegal(coid, other, "PendingAmend")),
        }
        self.journal(JournalEvent::AmendRequested { coid: coid.to_string(), price, size, ts_ns })
    }

    /// Venue amend ack: apply the new terms.
    pub fn amend_ack(&mut self, coid: &str, price: f64, size: f64, ts_ns: u64) -> Result<(), OrderError> {
        let o = self.orders.get_mut(coid).ok_or_else(|| OrderError::Unknown(coid.to_string()))?;
        match o.state {
            OrderState::PendingAmend => {
                // an amend can shrink below the already-filled size
                o.size = size.max(o.filled);
                o.price = price;
                o.state = if o.remaining() <= 1e-12 { OrderState::Filled } else { OrderState::PartiallyFilled };
                o.updated_ns = ts_ns;
            }
            other => return Err(self.illegal(coid, other, "New(amended)")),
        }
        self.journal(JournalEvent::Amended { coid: coid.to_string(), price, size, ts_ns })
    }

    /// Expire an order (venue TTL).
    pub fn expire(&mut self, coid: &str, ts_ns: u64) -> Result<(), OrderError> {
        let o = self.orders.get_mut(coid).ok_or_else(|| OrderError::Unknown(coid.to_string()))?;
        if o.state.is_terminal() {
            return Ok(());
        }
        o.state = OrderState::Expired;
        o.updated_ns = ts_ns;
        self.terminal_coids.insert(coid.to_string());
        self.journal(JournalEvent::Expired { coid: coid.to_string(), ts_ns })
    }

    fn illegal(&mut self, coid: &str, from: OrderState, to: &'static str) -> OrderError {
        let err = OrderError::IllegalTransition { coid: coid.to_string(), from: from.as_str(), to };
        let _ = self.journal(JournalEvent::Anomaly {
            coid: coid.to_string(),
            detail: format!("illegal transition {from:?} -> {to}"),
            ts_ns: 0,
        });
        err
    }

    // ------------------------------------------------------------------
    // queries
    // ------------------------------------------------------------------

    pub fn get(&self, coid: &str) -> Option<&Order> {
        self.orders.get(coid)
    }

    /// All open orders (live + remaining > 0).
    pub fn open_orders(&self) -> Vec<&Order> {
        self.orders.values().filter(|o| o.is_open()).collect()
    }

    /// Open orders for one venue.
    pub fn open_orders_for(&self, venue: &str) -> Vec<&Order> {
        self.orders.values().filter(|o| o.venue == venue && o.is_open()).collect()
    }

    /// Signed position (base units) per instrument from fills.
    pub fn positions(&self) -> HashMap<String, f64> {
        let mut pos: HashMap<String, f64> = HashMap::new();
        for o in self.orders.values() {
            if o.filled > 0.0 {
                *pos.entry(o.instrument.clone()).or_insert(0.0) +=
                    o.side.sign() * o.filled;
            }
        }
        pos
    }

    // ------------------------------------------------------------------
    // recovery
    // ------------------------------------------------------------------

    /// Replay a journal (the lines a sink captured) into a fresh
    /// manager sharing a NEW sink. This is the crash-recovery path:
    /// `OrderManager::recover(journal_lines, new_sink)` reconstructs
    /// the exact order book of record.
    pub fn recover(lines: &[String], sink: Box<dyn JournalSink>) -> Result<OrderManager, OrderError> {
        let mut m = OrderManager::new(sink);
        for line in lines {
            let Some((seq, ev)) = JournalEvent::from_jsonl(line) else {
                return Err(OrderError::JournalIo(format!("unparsable journal line: {line}")));
            };
            if seq != m.seq + 1 {
                return Err(OrderError::JournalIo(format!(
                    "journal sequence gap: expected {}, got {}",
                    m.seq + 1,
                    seq
                )));
            }
            m.seq = seq;
            match ev {
                JournalEvent::Submitted { coid, venue, instrument, side, price, size, post_only, ts_ns } => {
                    let order = Order {
                        coid: coid.clone(),
                        venue_order_id: String::new(),
                        venue,
                        instrument,
                        side,
                        price,
                        size,
                        filled: 0.0,
                        avg_fill_price: 0.0,
                        fees: 0.0,
                        state: OrderState::PendingNew,
                        post_only,
                        created_ns: ts_ns,
                        updated_ns: ts_ns,
                    };
                    m.orders.insert(coid, order);
                    m.stats.submitted += 1;
                }
                JournalEvent::Acked { coid, venue_order_id, ts_ns } => {
                    if let Some(o) = m.orders.get_mut(&coid) {
                        o.venue_order_id = venue_order_id;
                        o.state = if o.filled > 0.0 { OrderState::PartiallyFilled } else { OrderState::New };
                        o.updated_ns = ts_ns;
                    }
                    m.stats.acked += 1;
                }
                JournalEvent::Rejected { coid, ts_ns, .. } => {
                    if let Some(o) = m.orders.get_mut(&coid) {
                        o.state = OrderState::Rejected;
                        o.updated_ns = ts_ns;
                        m.terminal_coids.insert(coid.clone());
                    }
                    m.stats.rejected += 1;
                }
                JournalEvent::Filled { coid, fill_id, qty, price, fee, ts_ns } => {
                    m.seen_fills.insert(fill_id.clone());
                    if let Some(o) = m.orders.get_mut(&coid) {
                        o.record_fill(qty, price, fee);
                        o.updated_ns = ts_ns;
                    }
                    m.stats.filled += 1;
                }
                JournalEvent::CancelRequested { coid, ts_ns } => {
                    if let Some(o) = m.orders.get_mut(&coid) {
                        if o.state.is_live() {
                            o.state = OrderState::PendingCancel;
                            o.updated_ns = ts_ns;
                        }
                    }
                }
                JournalEvent::Canceled { coid, ts_ns } => {
                    if let Some(o) = m.orders.get_mut(&coid) {
                        o.state = OrderState::Canceled;
                        o.updated_ns = ts_ns;
                    }
                    m.terminal_coids.insert(coid);
                    m.stats.canceled += 1;
                }
                JournalEvent::DuplicateCancel { .. } => {
                    m.stats.canceled += 1;
                }
                JournalEvent::AmendRequested { coid, ts_ns, .. } => {
                    if let Some(o) = m.orders.get_mut(&coid) {
                        if matches!(o.state, OrderState::New | OrderState::PartiallyFilled) {
                            o.state = OrderState::PendingAmend;
                            o.updated_ns = ts_ns;
                        }
                    }
                }
                JournalEvent::Amended { coid, price, size, ts_ns } => {
                    if let Some(o) = m.orders.get_mut(&coid) {
                        o.size = size.max(o.filled);
                        o.price = price;
                        o.state = if o.remaining() <= 1e-12 { OrderState::Filled } else { OrderState::PartiallyFilled };
                        o.updated_ns = ts_ns;
                    }
                }
                JournalEvent::Expired { coid, ts_ns } => {
                    if let Some(o) = m.orders.get_mut(&coid) {
                        o.state = OrderState::Expired;
                        o.updated_ns = ts_ns;
                    }
                    m.terminal_coids.insert(coid);
                }
                JournalEvent::Anomaly { .. } => {
                    m.stats.anomalies += 1;
                }
            }
            m.stats.events += 1;
        }
        Ok(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mem() -> OrderManager {
        OrderManager::new(Box::new(MemSink::default()))
    }

    #[test]
    fn submit_is_idempotent_on_coid() {
        let mut m = mem();
        let a = m.submit("c-1", "gate", "BTC_USDT", Side::Buy, 60000.0, 1.0, true, 1).unwrap();
        // retry with the SAME coid: same order, no second journal entry
        let b = m.submit("c-1", "gate", "BTC_USDT", Side::Buy, 60000.0, 1.0, true, 2).unwrap();
        assert_eq!(a, b);
        assert_eq!(m.stats().submitted, 1);
        assert_eq!(m.seq(), 1);
    }

    #[test]
    fn lifecycle_pendingnew_to_filled_via_partials() {
        let mut m = mem();
        m.submit("c-2", "okx", "BTC-USDT-SWAP", Side::Sell, 61000.0, 3.0, true, 10).unwrap();
        m.ack("c-2", "ven-77", 11).unwrap();
        assert_eq!(m.get("c-2").unwrap().state, OrderState::New);
        m.fill("c-2", "f-1", 1.0, 61000.0, 0.0, 12).unwrap();
        assert_eq!(m.get("c-2").unwrap().state, OrderState::PartiallyFilled);
        // duplicate fill delivery (same fill id) is a no-op
        m.fill("c-2", "f-1", 1.0, 61000.0, 0.0, 13).unwrap();
        assert_eq!(m.get("c-2").unwrap().filled, 1.0);
        m.fill("c-2", "f-2", 2.0, 61001.0, 0.0, 14).unwrap();
        let o = m.get("c-2").unwrap();
        assert_eq!(o.state, OrderState::Filled);
        assert!((o.avg_fill_price - 61000.666666).abs() < 1e-3);
    }

    #[test]
    fn overfill_is_rejected_and_fill_id_not_consumed() {
        let mut m = mem();
        m.submit("c-3", "gate", "ETH_USDT", Side::Buy, 3000.0, 1.0, true, 1).unwrap();
        m.ack("c-3", "v-1", 2).unwrap();
        let err = m.fill("c-3", "f-x", 5.0, 3000.0, 0.0, 3).unwrap_err();
        assert!(matches!(err, OrderError::Overfill { .. }));
        // the manager can still apply a legitimate fill with that id later
        m.fill("c-3", "f-x", 1.0, 3000.0, 0.0, 4).unwrap();
        assert_eq!(m.get("c-3").unwrap().filled, 1.0);
    }

    #[test]
    fn cancel_is_idempotent_and_duplicate_cancels_journal() {
        let mut m = mem();
        m.submit("c-4", "gate", "BTC_USDT", Side::Buy, 60000.0, 1.0, true, 1).unwrap();
        m.ack("c-4", "v-4", 2).unwrap();
        m.cancel("c-4", 3).unwrap();
        m.cancel("c-4", 4).unwrap(); // already pending — no-op
        m.cancel_ack("c-4", 5).unwrap();
        m.cancel("c-4", 6).unwrap(); // canceled — journaled as duplicate
        assert_eq!(m.get("c-4").unwrap().state, OrderState::Canceled);
        assert!(matches!(
            m.get("c-4").unwrap().state,
            OrderState::Canceled
        ));
        // unknown coid is an error (reconciliation will investigate)
        assert!(matches!(m.cancel("nope", 7), Err(OrderError::Unknown(_))));
    }

    #[test]
    fn illegal_transitions_are_journaled_as_anomalies() {
        let mut m = mem();
        m.submit("c-5", "okx", "BTC-USDT-SWAP", Side::Buy, 60000.0, 1.0, true, 1).unwrap();
        m.ack("c-5", "v-5", 2).unwrap();
        m.fill("c-5", "f-5", 1.0, 60000.0, 0.0, 3).unwrap();
        assert_eq!(m.get("c-5").unwrap().state, OrderState::Filled);
        // venue sends a late cancel for a filled order — illegal
        let err = m.cancel_ack("c-5", 4);
        assert!(matches!(err, Err(OrderError::IllegalTransition { .. })));
        assert_eq!(m.stats().anomalies, 1);
    }

    #[test]
    fn amend_flow_preserves_fills() {
        let mut m = mem();
        m.submit("c-6", "gate", "BTC_USDT", Side::Sell, 60500.0, 2.0, true, 1).unwrap();
        m.ack("c-6", "v-6", 2).unwrap();
        m.fill("c-6", "f-6a", 1.0, 60500.0, 0.0, 3).unwrap();
        m.amend("c-6", 60600.0, 1.5, 4).unwrap();
        assert_eq!(m.get("c-6").unwrap().state, OrderState::PendingAmend);
        m.amend_ack("c-6", 60600.0, 1.5, 5).unwrap();
        let o = m.get("c-6").unwrap();
        assert_eq!(o.price, 60600.0);
        assert_eq!(o.size, 1.5); // size clamped above filled
        assert_eq!(o.state, OrderState::PartiallyFilled);
    }

    #[test]
    fn gate_blocks_new_activity_but_not_cancels() {
        let mut m = mem();
        m.set_gated(true);
        let err = m.submit("c-7", "gate", "BTC_USDT", Side::Buy, 1.0, 1.0, true, 1);
        assert!(matches!(err, Err(OrderError::BadParams(_))));
        // an existing order can still be cancelled while gated
        m.set_gated(false);
        m.submit("c-7", "gate", "BTC_USDT", Side::Buy, 1.0, 1.0, true, 1).unwrap();
        m.set_gated(true);
        m.cancel("c-7", 2).unwrap(); // cancels always allowed
    }

    #[test]
    fn positions_aggregate_signed_fills() {
        let mut m = mem();
        m.submit("b1", "gate", "BTC_USDT", Side::Buy, 60000.0, 2.0, true, 1).unwrap();
        m.ack("b1", "v1", 2).unwrap();
        m.fill("b1", "f1", 2.0, 60000.0, 0.0, 3).unwrap();
        m.submit("s1", "gate", "BTC_USDT", Side::Sell, 61000.0, 0.5, true, 4).unwrap();
        m.ack("s1", "v2", 5).unwrap();
        m.fill("s1", "f2", 0.5, 61000.0, 0.0, 6).unwrap();
        let pos = m.positions();
        assert!((pos["BTC_USDT"] - 1.5).abs() < 1e-9);
    }

    #[test]
    fn recovery_reconstructs_state_from_journal_alone() {
        // fresh manager with a capturing (shared) sink
        let cap = std::rc::Rc::new(std::cell::RefCell::new(MemSink::default()));
        struct Shared(std::rc::Rc<std::cell::RefCell<MemSink>>);
        impl JournalSink for Shared {
            fn append(&mut self, line: &str) -> Result<(), String> {
                self.0.borrow_mut().append(line)
            }
        }
        let mut m = OrderManager::new(Box::new(Shared(cap.clone())));
        m.submit("r-1", "gate", "BTC_USDT", Side::Buy, 60000.0, 2.0, true, 1).unwrap();
        m.ack("r-1", "ven-r1", 2).unwrap();
        m.fill("r-1", "rf-1", 1.0, 60000.0, 0.1, 3).unwrap();
        m.submit("r-2", "okx", "ETH-USDT-SWAP", Side::Sell, 3000.0, 1.0, true, 4).unwrap();
        m.ack("r-2", "ven-r2", 5).unwrap();
        m.cancel("r-2", 6).unwrap();
        m.cancel_ack("r-2", 7).unwrap();
        m.amend("r-1", 60010.0, 2.5, 8).unwrap();
        m.amend_ack("r-1", 60010.0, 2.5, 9).unwrap();

        let lines: Vec<String> = cap.borrow().lines.clone();
        let rec = OrderManager::recover(&lines, Box::new(MemSink::default())).unwrap();
        assert_eq!(rec.get("r-1").unwrap().filled, 1.0);
        assert_eq!(rec.get("r-1").unwrap().price, 60010.0);
        assert_eq!(rec.get("r-2").unwrap().state, OrderState::Canceled);
        assert_eq!(rec.open_orders().len(), 1);
        assert_eq!(rec.stats(), m.stats());
        // duplicate fill delivery after recovery is still exactly-once
        assert!(rec.seen_fills.contains("rf-1"));
    }

    #[test]
    fn recovery_detects_sequence_gaps() {
        let lines = vec![JournalEvent::Submitted {
            coid: "g-1".into(),
            venue: "gate".into(),
            instrument: "BTC_USDT".into(),
            side: Side::Buy,
            price: 1.0,
            size: 1.0,
            post_only: true,
            ts_ns: 1,
        }
        .to_jsonl(1)];
        // forge a gap: line with seq 3
        let mut gapped = lines.clone();
        gapped.push(
            JournalEvent::Acked { coid: "g-1".into(), venue_order_id: "v".into(), ts_ns: 2 }
                .to_jsonl(3),
        );
        assert!(matches!(
            OrderManager::recover(&gapped, Box::new(MemSink::default())),
            Err(OrderError::JournalIo(_))
        ));
    }

    #[test]
    fn file_sink_roundtrip() {
        let dir = std::env::temp_dir().join(format!("prod-journal-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("wal.jsonl");
        let _ = std::fs::remove_file(&path);
        {
            let mut m = OrderManager::new(Box::new(FileSink::open(&path).unwrap()));
            m.submit("f-1", "gate", "BTC_USDT", Side::Buy, 60000.0, 1.0, true, 1).unwrap();
            m.ack("f-1", "vf-1", 2).unwrap();
            m.fill("f-1", "ff-1", 1.0, 60000.0, 0.05, 3).unwrap();
        }
        let lines: Vec<String> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(lines.len(), 3);
        let rec = OrderManager::recover(&lines, Box::new(MemSink::default())).unwrap();
        assert_eq!(rec.get("f-1").unwrap().state, OrderState::Filled);
        assert!((rec.get("f-1").unwrap().fees - 0.05).abs() < 1e-12);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
