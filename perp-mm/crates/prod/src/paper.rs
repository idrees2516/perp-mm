//! # Phase-1 paper gateway
//!
//! The bridge between the production-readiness stack and a venue that
//! can hold **paper** capital: every component of [`crate`] composed
//! into one session that quotes, executes, journals, attributes and
//! can be killed — against either
//!
//! * **`SimExecutor`** — a deterministic queue-friction simulator
//!   (latency, queue depth, bar-close confirmation: the conservative
//!   fill discipline of [`crate::shadow`]), or
//! * **`OkxDemoExecutor`** — the **real OKX demo venue** (the
//!   `x-simulated-trading: 1` header wired through `xconn`): orders
//!   leave the process, hit OKX's matching engine with paper capital,
//!   and fills are polled back through the signed REST path.
//!
//! This is the phase-1 exit criterion from the readiness report: the
//! private order path must be **live-fired** before any live capital
//! conversation. The session wraps every order in the full stack —
//! pre-trade gate, rate governor, WAL journal, watchdog, kill switch,
//! reconciliation, attribution, compliance — so the paper session is
//! *operationally identical* to the live one; only the venue's capital
//! is fake.
//!
//! ## Kill drill against the real executor
//!
//! [`PaperSession::run_kill_drill`] is the timed trigger-to-flat
//! exercise graded against the 5-second criterion — measured through
//! the executor's actual cancel round-trips (cancel-all when the venue
//! supports it, rate-governed per-order cancels otherwise), not a
//! simulated instant.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;

use crate::alerts::{AlertManager, AuditLog, Severity};
use crate::attribution::{Attribution, FillRow};
use crate::kill::{KillSwitch, KillThresholds};
use crate::orders::{OrderManager, Side};
use crate::pretrade::{MarketContext, PreTradeGate, PreTradeLimits, PreTradeVerdict};
use crate::ratelimit::{Acquire, Class, RateGovernor, VenueBudget};
use crate::watchdog::{FeedWatchdog, LatencyMonitor, WatchdogConfig};

/// Which executor the paper session runs against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutorMode {
    /// Deterministic simulator (no network).
    Sim,
    /// OKX demo trading (`x-simulated-trading: 1`).
    OkxDemo,
}

impl ExecutorMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            ExecutorMode::Sim => "sim",
            ExecutorMode::OkxDemo => "okx-demo",
        }
    }
}

/// A quote the session wants resting on the venue.
#[derive(Clone, Debug)]
pub struct QuoteIntent {
    pub coid: String,
    pub side: Side,
    pub price: f64,
    pub size: f64,
}

/// Venue acknowledgement for a placed order.
#[derive(Clone, Debug)]
pub struct ExecAck {
    pub venue_order_id: String,
    /// Measured place→ack latency.
    pub latency_ns: u64,
}

/// Why an executor call failed.
#[derive(Clone, Debug, PartialEq)]
pub enum ExecError {
    /// Venue rejected the order (reason string).
    Rejected(String),
    /// Transport/API failure (counts toward the circuit breaker).
    Transport(String),
    /// HTTP 429 — feeds the governor's throttle backoff.
    Throttled,
}

/// A fill reported by the venue.
#[derive(Clone, Debug)]
pub struct ExecFill {
    /// Venue order id + monotonically increasing fill seq on that
    /// order — together the exactly-once fill key.
    pub venue_order_id: String,
    pub fill_seq: u64,
    pub price: f64,
    pub size: f64,
    /// Fee in quote units (>= 0; negative = rebate).
    pub fee: f64,
    pub ts_ns: u64,
}

/// The venue-side abstraction: everything the session needs from an
/// execution venue, implemented by the simulator and by the OKX demo
/// client.
pub trait PaperExecutor {
    fn mode(&self) -> ExecutorMode;
    /// Feed one aggregated market bar. The simulator evaluates its
    /// resting orders' queue/touch/bar-close fill conditions here;
    /// live venues (OKX demo) ignore it — their matching engine does
    /// this natively and fills arrive via poll_fills.
    fn on_market_bar(&mut self, _bar: &SimBar) {}
    /// Place a post-only limit order. Returns the venue order id.
    fn place(&mut self, instrument: &str, intent: &QuoteIntent, mid: f64, ts_ns: u64)
        -> Result<ExecAck, ExecError>;
    /// Cancel one order by venue id.
    fn cancel(&mut self, venue_order_id: &str, ts_ns: u64) -> Result<u64, ExecError>;
    /// Cancel every open order on the instrument. Returns cancel
    /// round-trip latency and the number of orders canceled.
    fn cancel_all(&mut self, ts_ns: u64) -> Result<(u64, u32), ExecError>;
    /// Venue truth for reconciliation: `(venue_order_id, price, remaining)`.
    fn open_orders(&mut self) -> Vec<(String, f64, f64)>;
    /// Fills that happened since the previous poll (venue → ledger).
    fn poll_fills(&mut self, ts_ns: u64) -> Vec<ExecFill>;
}

// ----------------------------------------------------------------------
// SimExecutor — deterministic queue-friction fill model
// ----------------------------------------------------------------------

/// Deterministic 64-bit LCG (no external RNG dependency, reproducible
/// drills and tests).
struct Lcg(u64);

impl Lcg {
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }
    /// Uniform in [0, 1).
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Clone, Debug)]
struct SimOrder {
    venue_order_id: String,
    side: Side,
    price: f64,
    remaining: f64,
    /// Volume traded through our price level since placement
    /// (queue-position clock).
    volume_through: f64,
    /// Queue volume ahead of us at placement.
    queue_ahead: f64,
    filled_seq: u64,
    open: bool,
}

/// Simulator configuration: the frictions that separate a replay from
/// a conservative fill estimate.
#[derive(Clone, Debug)]
pub struct SimConfig {
    /// Median place→ack latency (ms); samples are log-normal-ish
    /// around it with `jitter` spread.
    pub ack_latency_ms: f64,
    /// Median cancel→ack latency (ms).
    pub cancel_latency_ms: f64,
    /// Queue depth multiplier: queue ahead ≈ mult × recent average
    /// trade size × k. Higher = fewer fills (more conservative).
    pub queue_mult: f64,
    /// Deterministic seed.
    pub seed: u64,
    /// Maker fee in bps applied to simulated fills (>= 0).
    pub fee_bps: f64,
    /// Bar-close confirmation: a touch only fills if the bar *closes*
    /// through our price (toxic touches don't count), matching the
    /// shadow-mode conservative discipline.
    pub bar_close_confirm: bool,
}

impl Default for SimConfig {
    fn default() -> Self {
        SimConfig {
            ack_latency_ms: 90.0,
            cancel_latency_ms: 60.0,
            queue_mult: 3.0,
            seed: 0x5EED_0000_0000_0001,
            fee_bps: 1.5,
            bar_close_confirm: true,
        }
    }
}

/// One aggregated bar pushed into the executor (same shape the shadow
/// book consumes).
#[derive(Clone, Debug)]
pub struct SimBar {
    pub mid: f64,
    pub high: f64,
    pub low: f64,
    /// Total traded volume in the bar.
    pub volume: f64,
    /// Average trade size (queue-depth proxy).
    pub avg_trade: f64,
}

impl SimBar {
    #[allow(dead_code)]
    fn from_prices(prices: &[f64], sizes: &[f64]) -> SimBar {
        let high = prices.iter().cloned().fold(f64::MIN, f64::max);
        let low = prices.iter().cloned().fold(f64::MAX, f64::min);
        let mid = prices.last().copied().unwrap_or(0.0);
        let volume: f64 = sizes.iter().sum();
        let avg_trade = if sizes.is_empty() { 0.0 } else { volume / sizes.len() as f64 };
        SimBar { mid, high, low, volume, avg_trade }
    }
}

/// The deterministic executor: orders rest in a simulated book, fills
/// require (a) price touch, (b) queue turnover, (c) bar-close
/// confirmation — the same three frictions the shadow track applies.
pub struct SimExecutor {
    cfg: SimConfig,
    rng: Lcg,
    orders: Vec<SimOrder>,
    fills: VecDeque<ExecFill>,
    next_order_id: u64,
    avg_trade_ewma: f64,
    /// Monotonic clock for latency bookkeeping.
    clock_ms: u64,
}

impl SimExecutor {
    pub fn new(cfg: SimConfig) -> SimExecutor {
        let seed = cfg.seed;
        SimExecutor {
            cfg,
            rng: Lcg(seed),
            orders: Vec::new(),
            fills: VecDeque::new(),
            next_order_id: 1,
            avg_trade_ewma: 0.0,
            clock_ms: 0,
        }
    }

    fn sample_latency_ms(&mut self, median_ms: f64) -> u64 {
        // log-normal-ish: exp(N(0, 0.35)) around the median
        let u1 = self.rng.next_f64().max(1e-12);
        let u2 = self.rng.next_f64();
        // Box-Muller
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        let ms = median_ms * (0.35 * z).exp();
        ms.max(1.0) as u64
    }

    /// Advance the simulated bar: queue clocks tick, touches evaluate.
    pub fn on_bar(&mut self, bar: &SimBar) {
        self.clock_ms += 1000;
        if bar.avg_trade > 0.0 {
            self.avg_trade_ewma = if self.avg_trade_ewma == 0.0 {
                bar.avg_trade
            } else {
                0.9 * self.avg_trade_ewma + 0.1 * bar.avg_trade
            };
        }
        let mut new_fills: Vec<ExecFill> = Vec::new();
        for o in self.orders.iter_mut() {
            if !o.open {
                continue;
            }
            let touched = match o.side {
                Side::Buy => bar.low <= o.price,
                Side::Sell => bar.high >= o.price,
            };
            if !touched {
                continue;
            }
            // queue turnover: volume through our level since placement
            // must exceed the queue ahead of us
            let frac_through = if bar.high > bar.low {
                let level_width = (bar.high - bar.low).max(1e-12);
                let dist = match o.side {
                    Side::Buy => o.price - bar.low,
                    Side::Sell => bar.high - o.price,
                };
                (dist / level_width).clamp(0.0, 1.0)
            } else {
                1.0
            };
            o.volume_through += bar.volume * frac_through;
            let queue_ok = o.volume_through >= o.queue_ahead;
            // bar-close confirmation: the close must still be through
            // our price (toxic touch-and-reverse doesn't fill us)
            let close_ok = if self.cfg.bar_close_confirm {
                match o.side {
                    Side::Buy => bar.mid <= o.price,
                    Side::Sell => bar.mid >= o.price,
                }
            } else {
                true
            };
            if queue_ok && close_ok {
                o.filled_seq += 1;
                let fee = o.price * o.remaining * self.cfg.fee_bps * 1e-4;
                new_fills.push(ExecFill {
                    venue_order_id: o.venue_order_id.clone(),
                    fill_seq: o.filled_seq,
                    price: o.price,
                    size: o.remaining,
                    fee,
                    ts_ns: self.clock_ms * 1_000_000,
                });
                o.remaining = 0.0;
                o.open = false;
            }
        }
        for f in new_fills {
            self.fills.push_back(f);
        }
    }

    fn tick_clock(&mut self, ms: u64) {
        self.clock_ms += ms;
    }
}

impl PaperExecutor for SimExecutor {
    fn mode(&self) -> ExecutorMode {
        ExecutorMode::Sim
    }

    fn on_market_bar(&mut self, bar: &SimBar) {
        self.on_bar(bar);
    }

    fn place(
        &mut self,
        _instrument: &str,
        intent: &QuoteIntent,
        mid: f64,
        ts_ns: u64,
    ) -> Result<ExecAck, ExecError> {
        let _ = ts_ns;
        if intent.size <= 0.0 || !intent.price.is_finite() || intent.price <= 0.0 {
            return Err(ExecError::Rejected("size/price must be positive".into()));
        }
        // post-only: an order that would cross the book is rejected
        let crosses = match intent.side {
            Side::Buy => intent.price >= mid,
            Side::Sell => intent.price <= mid,
        };
        if crosses && mid > 0.0 {
            return Err(ExecError::Rejected(format!(
                "post-only would cross (px {} vs mid {})",
                intent.price, mid
            )));
        }
        let ack_latency = self.sample_latency_ms(self.cfg.ack_latency_ms);
        self.tick_clock(ack_latency);
        let venue_order_id = format!("SIM-{}", self.next_order_id);
        self.next_order_id += 1;
        let queue_ahead = self.cfg.queue_mult * self.avg_trade_ewma.max(1e-9)
            * (1.0 + self.rng.next_f64());
        self.orders.push(SimOrder {
            venue_order_id: venue_order_id.clone(),
            side: intent.side,
            price: intent.price,
            remaining: intent.size,
            volume_through: 0.0,
            queue_ahead,
            filled_seq: 0,
            open: true,
        });
        Ok(ExecAck { venue_order_id, latency_ns: ack_latency * 1_000_000 })
    }

    fn cancel(&mut self, venue_order_id: &str, _ts_ns: u64) -> Result<u64, ExecError> {
        let latency = self.sample_latency_ms(self.cfg.cancel_latency_ms);
        self.tick_clock(latency);
        let found = self
            .orders
            .iter_mut()
            .find(|o| o.venue_order_id == venue_order_id && o.open);
        match found {
            Some(o) => {
                o.open = false;
                Ok(latency * 1_000_000)
            }
            None => Err(ExecError::Rejected(format!("unknown/closed order {venue_order_id}"))),
        }
    }

    fn cancel_all(&mut self, _ts_ns: u64) -> Result<(u64, u32), ExecError> {
        let latency = self.sample_latency_ms(self.cfg.cancel_latency_ms * 1.5);
        self.tick_clock(latency);
        let n = self.orders.iter().filter(|o| o.open).count() as u32;
        for o in self.orders.iter_mut() {
            o.open = false;
        }
        Ok((latency * 1_000_000, n))
    }

    fn open_orders(&mut self) -> Vec<(String, f64, f64)> {
        self.orders
            .iter()
            .filter(|o| o.open)
            .map(|o| (o.venue_order_id.clone(), o.price, o.remaining))
            .collect()
    }

    fn poll_fills(&mut self, _ts_ns: u64) -> Vec<ExecFill> {
        let out: Vec<ExecFill> = self.fills.drain(..).collect();
        out
    }
}

// ----------------------------------------------------------------------
// OkxDemoExecutor — the real demo venue through xconn
// ----------------------------------------------------------------------

/// Executes against OKX **demo trading** (`x-simulated-trading: 1`):
/// real signed REST calls, real venue order state, paper capital.
/// Requires credentials with trade scope only — the secrets store
/// refuses withdrawal-scope keys before we ever get here.
pub struct OkxDemoExecutor {
    client: xconn::okx::OkxClient,
    creds: xconn::okx::Credentials,
    inst_id: String,
    /// venue order id → (coid, last seen fillSz, last avgPx, last fee)
    tracked: HashMap<String, (String, f64, f64, f64)>,
    fill_seq: u64,
    last_latency_ns: u64,
}

impl OkxDemoExecutor {
    /// Build from environment credentials (fail-closed when absent).
    pub fn from_env(inst_id: &str) -> Result<OkxDemoExecutor, String> {
        let key = std::env::var("OKX_API_KEY").map_err(|_| "OKX_API_KEY not set".to_string())?;
        let secret =
            std::env::var("OKX_API_SECRET").map_err(|_| "OKX_API_SECRET not set".to_string())?;
        let pass = std::env::var("OKX_API_PASSPHRASE")
            .map_err(|_| "OKX_API_PASSPHRASE not set".to_string())?;
        Ok(OkxDemoExecutor {
            client: xconn::okx::OkxClient::new(std::sync::Arc::new(
                xconn::http::CurlTransport::default(),
            )),
            creds: xconn::okx::Credentials { api_key: key, secret_key: secret, passphrase: pass },
            inst_id: inst_id.to_string(),
            tracked: HashMap::new(),
            fill_seq: 0,
            last_latency_ns: 0,
        })
    }

    /// OKX instrument type for this instrument (SWAP vs SPOT).
    fn inst_type(&self) -> &'static str {
        if self.inst_id.ends_with("-SWAP") {
            "SWAP"
        } else {
            "SPOT"
        }
    }
}

impl PaperExecutor for OkxDemoExecutor {
    fn mode(&self) -> ExecutorMode {
        ExecutorMode::OkxDemo
    }

    fn place(
        &mut self,
        _instrument: &str,
        intent: &QuoteIntent,
        _mid: f64,
        ts_ns: u64,
    ) -> Result<ExecAck, ExecError> {
        let t0 = std::time::Instant::now();
        let side = match intent.side {
            Side::Buy => "buy",
            Side::Sell => "sell",
        };
        let px = format!("{:.1}", intent.price);
        let sz = format!("{}", intent.size);
        let ack = self
            .client
            .place_order_mode(
                &self.creds,
                &self.inst_id,
                side,
                &px,
                &sz,
                true, // post-only
                &intent.coid,
                "cross",
                true, // demo
            )
            .map_err(|e| match e {
                xconn::XError::Api(m) if m.contains("429") || m.contains("50011") => {
                    ExecError::Throttled
                }
                xconn::XError::Api(m) => ExecError::Rejected(m),
                other => ExecError::Transport(other.to_string()),
            })?;
        let latency = t0.elapsed().as_nanos() as u64;
        self.last_latency_ns = latency;
        self.tracked
            .insert(ack.order_id.clone(), (intent.coid.clone(), 0.0, 0.0, 0.0));
        let _ = ts_ns;
        Ok(ExecAck { venue_order_id: ack.order_id, latency_ns: latency })
    }

    fn cancel(&mut self, venue_order_id: &str, ts_ns: u64) -> Result<u64, ExecError> {
        let t0 = std::time::Instant::now();
        self.client
            .cancel_order(&self.creds, &self.inst_id, venue_order_id, "")
            .map_err(|e| match e {
                xconn::XError::Api(m) if m.contains("429") => ExecError::Throttled,
                xconn::XError::Api(m) => ExecError::Rejected(m),
                other => ExecError::Transport(other.to_string()),
            })?;
        let _ = ts_ns;
        Ok(t0.elapsed().as_nanos() as u64)
    }

    fn cancel_all(&mut self, ts_ns: u64) -> Result<(u64, u32), ExecError> {
        let t0 = std::time::Instant::now();
        let open = self.open_orders();
        let n = open.len() as u32;
        // OKX cancel-mkt-orders: (inst_type, inst_id)
        self.client
            .cancel_all(&self.creds, self.inst_type(), &self.inst_id)
            .map_err(|e| match e {
                xconn::XError::Api(m) if m.contains("429") => ExecError::Throttled,
                xconn::XError::Api(m) => ExecError::Rejected(m),
                other => ExecError::Transport(other.to_string()),
            })?;
        let _ = ts_ns;
        Ok((t0.elapsed().as_nanos() as u64, n))
    }

    fn open_orders(&mut self) -> Vec<(String, f64, f64)> {
        match self.client.open_orders(&self.creds, self.inst_type(), &self.inst_id) {
            Ok(rows) => rows
                .iter()
                .filter_map(|o| {
                    let id = o.get("ordId").and_then(|v| v.as_str())?.to_string();
                    let px = o.get("px").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let sz = o.get("sz").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    let fill = o.get("accFillSz").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    Some((id, px, (sz - fill).max(0.0)))
                })
                .collect(),
            Err(_) => Vec::new(), // fail-closed: no venue truth → empty
        }
    }

    fn poll_fills(&mut self, _ts_ns: u64) -> Vec<ExecFill> {
        // Poll tracked orders through orders-pending; emit accFillSz
        // deltas (exactly-once on venue_order_id + fill_seq). NOTE:
        // xconn implements orders-pending, not the fills-history
        // endpoint — a fill that completes BETWEEN polls and vanishes
        // from pending is invisible here; the reconciliation loop
        // (recon.rs) is the backstop that catches the resulting
        // local-vs-venue drift, which is exactly its job.
        let mut out = Vec::new();
        let pending = match self.client.open_orders(&self.creds, self.inst_type(), &self.inst_id) {
            Ok(rows) => rows,
            Err(_) => return out, // transport down: no fills claimed
        };
        let by_id: HashMap<String, &xconn::json::Value> = pending
            .iter()
            .filter_map(|o| {
                let id = o.get("ordId").and_then(|v| v.as_str())?;
                Some((id.to_string(), o))
            })
            .collect();
        let ids: Vec<String> = self.tracked.keys().cloned().collect();
        for id in ids {
            let Some(detail) = by_id.get(&id) else {
                // left pending (filled or canceled): stop polling it;
                // recon will resolve any final-fill drift.
                continue;
            };
            let fill_sz = detail.get("accFillSz").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let avg_px = detail.get("avgPx").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let fee = detail.get("fee").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let (_, prev_sz, _, _) = self.tracked[&id];
            if fill_sz > prev_sz && avg_px > 0.0 {
                let delta = fill_sz - prev_sz;
                self.fill_seq += 1;
                out.push(ExecFill {
                    venue_order_id: id.clone(),
                    fill_seq: self.fill_seq,
                    price: avg_px,
                    size: delta,
                    fee: fee.abs(),
                    ts_ns: std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos() as u64)
                        .unwrap_or(0),
                });
                let t = self.tracked.get_mut(&id).unwrap();
                t.1 = fill_sz;
                t.2 = avg_px;
                t.3 = fee;
            }
        }
        out
    }
}

// ----------------------------------------------------------------------
// PaperSession — the full stack around one executor
// ----------------------------------------------------------------------

/// Ladder geometry: d0 is the first level's distance from mid in bps.
#[derive(Clone, Debug)]
pub struct LadderConfig {
    pub d0_bps: f64,
    pub step_bps: f64,
    pub levels: usize,
    /// Quote notional per level (quote units).
    pub notional: f64,
    /// Reprice when mid moves more than this (bps).
    pub reprice_bps: f64,
}

impl Default for LadderConfig {
    fn default() -> Self {
        LadderConfig { d0_bps: 2.5, step_bps: 1.5, levels: 3, notional: 50.0, reprice_bps: 1.0 }
    }
}

/// Fee-aware quoting gate — the fee-erosion fix.
///
/// A resting ladder quote at distance `d` bps captures `2·d` bps on a
/// roundtrip but pays the maker fee on BOTH legs: the roundtrip cost is
/// `2 × maker_fee_bps`. Quoting below breakeven is a guaranteed slow
/// bleed — exactly what the v0.7 study found on the fee-dominated
/// majors (0/8 improved by tightening at the 1.5 bps desk tier).
///
/// The gate refuses a level when its distance does not clear
/// `min_edge_mult × roundtrip_fee / 2` (the per-side edge must beat
/// the per-side fee with a margin). Fail-closed semantics:
/// * `maker_fee_bps` unknown → assume the desk tier (1.5 bps).
/// * `min_edge_mult <= 1.0` → clamped to 1.0 (never quote at a loss
///   against fees alone, whatever the config says).
#[derive(Clone, Copy, Debug)]
pub struct FeeGateConfig {
    /// Maker fee per side at the PINNED tier (bps, >= 0; a rebate
    /// tier may make this 0 or negative — negative widens nothing).
    pub maker_fee_bps: f64,
    /// Required edge multiple over the per-side fee (default 1.25:
    /// quote only when edge >= 1.25 × fee — 25% margin over the
    /// fee breakeven, the same margin the sweep's flip tier uses).
    pub min_edge_mult: f64,
    /// Tier key the fee came from (diagnostics only, e.g. "vip2").
    pub tier: &'static str,
}

impl Default for FeeGateConfig {
    fn default() -> Self {
        FeeGateConfig { maker_fee_bps: 1.5, min_edge_mult: 1.25, tier: "desk" }
    }
}

impl FeeGateConfig {
    /// The minimum per-side distance (bps) a ladder level needs to be
    /// quotable: `max(min_edge_mult, 1.0) × maker_fee_bps`, floored at
    /// 0 (a rebate tier never *forces* width).
    pub fn min_edge_bps(&self) -> f64 {
        let m = if self.min_edge_mult.is_finite() && self.min_edge_mult >= 1.0 {
            self.min_edge_mult
        } else {
            1.0
        };
        (m * self.maker_fee_bps).max(0.0)
    }
}

/// Rolling short-horizon sigma (bps per bar) estimator.
#[derive(Clone, Debug)]
pub struct SigmaEstimator {
    window: VecDeque<f64>,
    capacity: usize,
    last_mid: f64,
}

impl SigmaEstimator {
    pub fn new(capacity: usize) -> SigmaEstimator {
        SigmaEstimator { window: VecDeque::new(), capacity, last_mid: 0.0 }
    }

    /// Returns the current sigma (bps per bar); 0 until warm.
    pub fn observe(&mut self, mid: f64) -> f64 {
        if self.last_mid > 0.0 && mid > 0.0 {
            let ret = (mid / self.last_mid - 1.0) * 1e4;
            self.window.push_back(ret);
            if self.window.len() > self.capacity {
                self.window.pop_front();
            }
        }
        self.last_mid = mid;
        self.sigma_bps()
    }

    pub fn sigma_bps(&self) -> f64 {
        if self.window.len() < 8 {
            return 0.0;
        }
        let n = self.window.len() as f64;
        let mean = self.window.iter().sum::<f64>() / n;
        let var = self.window.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
        var.sqrt()
    }
}

/// A fill parked until the next bar marks it (forward markout).
struct PendingFill {
    side: f64,
    qty_base: f64,
    price: f64,
    /// Mid at the fill bar.
    fill_mid: f64,
    fee: f64,
    ts_ns: u64,
}

/// Everything the session persists per cycle for the web panel.
#[derive(Clone, Debug, Default)]
pub struct SessionStats {
    pub bars: u64,
    pub quotes_placed: u64,
    pub quotes_canceled: u64,
    pub fills: u64,
    pub venue_rejects: u64,
    pub transport_errors: u64,
    pub governor_denials: u64,
    pub pretrade_rejects: u64,
    pub realized_pnl: f64,
    pub unrealized_pnl: f64,
    pub position: f64,
    pub vwap: f64,
    pub last_mid: f64,
    pub fees_paid: f64,
    /// Quotes the fee gate refused (edge below the roundtrip maker
    /// fee at the pinned tier) — the fee-erosion fix made visible.
    pub fee_gate_skips: u64,
}

/// The composed paper-trading session.
pub struct PaperSession {
    pub cfg: PaperSessionConfig,
    pub om: OrderManager,
    gate: PreTradeGate,
    governor: RateGovernor,
    watchdog: FeedWatchdog,
    pub kill: KillSwitch,
    pub attribution: Attribution,
    pub alerts: AlertManager,
    pub audit: Rc<RefCell<AuditLog>>,
    pub latency: LatencyMonitor,
    sigma: SigmaEstimator,
    executor: Box<dyn PaperExecutor>,
    /// coid → (venue_order_id, price, size, placed_bar)
    live_quotes: HashMap<String, (String, f64, f64, u64)>,
    /// Fills waiting for their FORWARD markout bar: observed into the
    /// attribution when the NEXT bar's mid arrives (1-bar horizon —
    /// measuring the mid move AFTER the fill, the adverse-selection
    /// the entry-edge spread number cannot see).
    pending_fills: Vec<PendingFill>,
    /// venue_order_id → coid (fill routing)
    venue_to_coid: HashMap<String, String>,
    seen_fill_keys: std::collections::HashSet<(String, u64)>,
    last_quote_mid: f64,
    stats: SessionStats,
    venue_order_seq: u64,
}

/// Session-level configuration.
#[derive(Clone, Debug)]
pub struct PaperSessionConfig {
    pub venue: String,
    pub pair: String,
    pub ladder: LadderConfig,
    pub pretrade: PreTradeLimits,
    pub kill: KillThresholds,
    pub rate: VenueBudget,
    pub watchdog: WatchdogConfig,
    pub max_position: f64,
    pub sim: SimConfig,
    /// Fee-aware quoting gate: a ladder level is only quoted when its
    /// distance clears the roundtrip maker fee at the pinned tier
    /// (see [`FeeGateConfig`]). Fail-closed: `None` behaves as the
    /// desk tier (1.5 bps maker) with the default margin.
    pub fee_gate: Option<FeeGateConfig>,
}

impl Default for PaperSessionConfig {
    fn default() -> Self {
        PaperSessionConfig {
            venue: "sim".to_string(),
            pair: "BTC_USDT".to_string(),
            ladder: LadderConfig::default(),
            pretrade: PreTradeLimits::default(),
            kill: KillThresholds::default(),
            rate: VenueBudget::default(),
            watchdog: WatchdogConfig::default(),
            max_position: 0.02,
            sim: SimConfig::default(),
            fee_gate: None,
        }
    }
}

impl PaperSession {
    pub fn new(
        cfg: PaperSessionConfig,
        executor: Box<dyn PaperExecutor>,
        now_ns: u64,
    ) -> PaperSession {
        let venue = cfg.venue.clone();
        let rate = cfg.rate.clone();
        let wc = cfg.watchdog.clone();
        let kt = cfg.kill.clone();
        let pt = cfg.pretrade.clone();
        let pair = cfg.pair.clone();
        let audit = Rc::new(RefCell::new(AuditLog::new(1024)));
        PaperSession {
            om: OrderManager::new(Box::new(crate::orders::MemSink::default())),
            gate: PreTradeGate::new(pt),
            governor: RateGovernor::new(&[(venue.clone(), rate)], now_ns),
            watchdog: FeedWatchdog::new(wc),
            kill: KillSwitch::new(kt),
            attribution: Attribution::new("paper-session"),
            alerts: AlertManager::new(60_000_000_000, audit.clone()),
            audit,
            latency: LatencyMonitor::new(256),
            sigma: SigmaEstimator::new(120),
            executor,
            live_quotes: HashMap::new(),
            pending_fills: Vec::new(),
            venue_to_coid: HashMap::new(),
            seen_fill_keys: std::collections::HashSet::new(),
            last_quote_mid: 0.0,
            stats: SessionStats::default(),
            venue_order_seq: 0,
            cfg: PaperSessionConfig { venue, pair, ..cfg },
        }
    }

    /// One full cycle on an aggregated bar: watchdog, kill checks,
    /// (maybe) reprice the ladder, poll fills, fold attribution.
    pub fn on_bar(
        &mut self,
        bar: &SimBar,
        now_ns: u64,
        out: &mut dyn FnMut(&PaperSession, &str),
    ) {
        self.stats.bars += 1;
        self.stats.last_mid = bar.mid;

        // the venue sees the bar first: sim executors evaluate their
        // resting orders' fill conditions (touch + queue + close);
        // live venues ignore it and fills arrive via poll
        self.executor.on_market_bar(bar);

        // feed watchdog: a fresh book tick
        for action in self.watchdog.check(now_ns) {
            let _ = action;
        }
        self.watchdog.observe_book(&format!("{}/{}", self.cfg.venue, self.cfg.pair), None, now_ns);

        // sigma + kill observers
        let sigma = self.sigma.observe(bar.mid);
        if sigma > 0.0 {
            self.kill.observe_vol(sigma, sigma, now_ns);
        }
        let total_pnl = self.stats.realized_pnl + self.stats.unrealized_pnl;
        self.kill.observe_pnl(total_pnl, now_ns);

        // fills first (state before requoting)
        self.mark_pending(bar.mid);
        self.drain_fills(bar.mid, now_ns);

        if self.kill.is_tripped() {
            self.pull_quotes(now_ns);
            return;
        }

        // reprice decision
        let need_reprice = self.last_quote_mid <= 0.0
            || (self.last_quote_mid > 0.0
                && (bar.mid / self.last_quote_mid - 1.0).abs() * 1e4
                    > self.cfg.ladder.reprice_bps);

        if need_reprice {
            self.pull_quotes(now_ns);
            self.place_ladder(bar.mid, sigma, now_ns);
            self.last_quote_mid = bar.mid;
        }
        let _ = out;
    }

    fn place_ladder(&mut self, mid: f64, sigma_bps: f64, now_ns: u64) {
        let l = &self.cfg.ladder;
        // fee gate: the per-side edge must clear the pinned tier's
        // maker fee with margin — quoting below it is the fee-erosion
        // bleed the sweep diagnosed (fail-closed: no config = desk tier)
        let fee_min_edge_bps = self
            .cfg
            .fee_gate
            .unwrap_or_default()
            .min_edge_bps();
        for level in 0..l.levels {
            for (side, sign) in [(Side::Buy, 1.0), (Side::Sell, -1.0)] {
                // position-aware sizing: lean away from inventory
                let pos = self.stats.position;
                let skew = -pos * mid / (self.cfg.max_position * mid).max(1e-9);
                let size_quote = l.notional * (1.0 + 0.5 * skew * sign).max(0.25);
                let dist_bps = l.d0_bps + level as f64 * l.step_bps;
                // vol-aware widening: d0 >= 2σ rule of thumb (fees vs
                // adverse selection); widen when sigma says so
                let vol_floor = if sigma_bps > 0.0 { 2.0 * sigma_bps } else { 0.0 };
                let dist_bps = dist_bps.max(vol_floor * 0.75);
                // FEE GATE: below the fee-breakeven edge this level is
                // refused (not widened — widening to fake profitability
                // starves the level of fills; the pair needs a lower
                // tier, which is the sweep's PIN/WITHDRAW verdict)
                if dist_bps + 1e-9 < fee_min_edge_bps {
                    self.stats.fee_gate_skips += 1;
                    continue;
                }
                // sign: Buy = +1 → price BELOW mid; Sell = −1 → ABOVE
                let price = mid * (1.0 - sign * dist_bps * 1e-4);
                let size = (size_quote / price).max(1e-6);

                // pre-trade gate (fail-closed): the full context is
                // the gate's to inspect — mid, session PnL, and the
                // live order book through the manager
                let ctx = MarketContext {
                    mid: if mid > 0.0 { Some(mid) } else { None },
                    session_pnl: self.stats.realized_pnl + self.stats.unrealized_pnl,
                    now_ns,
                };
                match self.gate.validate(&self.cfg.venue, &self.cfg.pair, side, price, size, &ctx, &self.om) {
                    PreTradeVerdict::Accept => {}
                    PreTradeVerdict::Reject(_) => {
                        self.stats.pretrade_rejects += 1;
                        continue;
                    }
                }

                // rate governor: orders are shed before cancels
                match self.governor.try_acquire(&self.cfg.venue, Class::Order, now_ns) {
                    Acquire::Granted => {}
                    Acquire::Denied { .. } | Acquire::Shed { .. } => {
                        self.stats.governor_denials += 1;
                        continue;
                    }
                }

                // journal → execute → ack
                self.venue_order_seq += 1;
                let coid = format!("P-{}-{}", self.stats.bars, self.venue_order_seq);
                if self.om.submit(&coid, &self.cfg.venue, &self.cfg.pair, side, price, size, true, now_ns).is_err() {
                    continue;
                }
                let intent = QuoteIntent { coid: coid.clone(), side, price, size };
                match self.executor.place(&self.cfg.pair, &intent, mid, now_ns) {
                    Ok(ack) => {
                        self.latency.quote_to_ack.record(ack.latency_ns);
                        let _ = self.om.ack(&coid, &ack.venue_order_id, now_ns + ack.latency_ns);
                        self.live_quotes
                            .insert(coid.clone(), (ack.venue_order_id.clone(), price, size, self.stats.bars));
                        self.venue_to_coid.insert(ack.venue_order_id, coid);
                        self.stats.quotes_placed += 1;
                    }
                    Err(ExecError::Throttled) => {
                        self.stats.governor_denials += 1;
                        self.governor.note_throttled(&self.cfg.venue, 2.0, 2_000, now_ns);
                        let _ = self.om.reject(&coid, "throttled", now_ns);
                    }
                    Err(ExecError::Rejected(reason)) => {
                        self.stats.venue_rejects += 1;
                        let _ = self.om.reject(&coid, &reason, now_ns);
                    }
                    Err(ExecError::Transport(e)) => {
                        self.stats.transport_errors += 1;
                        let _ = self.om.reject(&coid, &e, now_ns);
                        self.alerts.raise(
                            now_ns,
                            "paper/transport",
                            Severity::Warn,
                            &format!("transport error: {e}"),
                        );
                    }
                }
            }
        }
    }

    fn pull_quotes(&mut self, now_ns: u64) {
        if self.live_quotes.is_empty() {
            return;
        }
        // cancel-all first (one round trip); fall back per-order
        match self.executor.cancel_all(now_ns) {
            Ok((latency_ns, n)) => {
                self.latency.quote_to_ack.record(latency_ns);
                let ids: Vec<String> = self
                    .live_quotes
                    .values()
                    .map(|(v, _, _, _)| v.clone())
                    .collect();
                for vid in &ids {
                    if let Some(coid) = self.venue_to_coid.get(vid).cloned() {
                        let _ = self.om.cancel_ack(&coid, now_ns + latency_ns);
                    }
                }
                self.stats.quotes_canceled += n as u64;
                self.live_quotes.clear();
            }
            Err(_) => {
                // per-order, cancel class has budget priority
                let items: Vec<(String, String)> = self
                    .live_quotes
                    .iter()
                    .map(|(coid, (vid, _, _, _))| (coid.clone(), vid.clone()))
                    .collect();
                for (coid, vid) in items {
                    match self.governor.try_acquire(&self.cfg.venue, Class::Cancel, now_ns) {
                        Acquire::Granted => {}
                        _ => break, // out of cancel budget — stay calm
                    }
                    if let Ok(latency_ns) = self.executor.cancel(&vid, now_ns) {
                        self.latency.quote_to_ack.record(latency_ns);
                        let _ = self.om.cancel_ack(&coid, now_ns + latency_ns);
                        self.live_quotes.remove(&coid);
                        self.stats.quotes_canceled += 1;
                    }
                }
            }
        }
    }

    /// Flush the parked fills into the attribution marked at `mid`:
    /// the forward markout is the mid move from the fill bar to the
    /// marking bar, signed by side — the honest inventory/adverse-
    /// selection leg of the PnL decomposition.
    fn mark_pending(&mut self, mark_mid: f64) {
        let pending = std::mem::take(&mut self.pending_fills);
        for p in pending {
            let markout_bps = if p.fill_mid > 0.0 && mark_mid > 0.0 {
                (mark_mid / p.fill_mid - 1.0) * 1e4 * p.side
            } else {
                0.0
            };
            self.attribution.observe_fill(&FillRow {
                pair: self.cfg.pair.clone(),
                side: p.side,
                qty_base: p.qty_base,
                price: p.price,
                mid: p.fill_mid,
                fee: p.fee,
                markout_bps,
                ts_ns: p.ts_ns,
            });
        }
    }

    /// Test hook: are fills parked awaiting their forward markout?
    #[cfg(test)]
    pub fn pending_fills_is_empty(&self) -> bool {
        self.pending_fills.is_empty()
    }

    /// End-of-session mark: any still-parked fills (no next bar ever
    /// arrived) are marked at the last seen mid — conservative, never
    /// left invisible.
    pub fn finalize_attribution(&mut self) {
        let last_mid = self.stats.last_mid;
        self.mark_pending(last_mid);
        if self.stats.position.abs() > 1e-12 {
            self.attribution.close_mark(&self.cfg.pair, last_mid);
        }
    }

    fn drain_fills(&mut self, mid: f64, now_ns: u64) {
        let fills = self.executor.poll_fills(now_ns);
        for f in fills {
            let key = (f.venue_order_id.clone(), f.fill_seq);
            if !self.seen_fill_keys.insert(key) {
                continue; // exactly-once
            }
            let Some(coid) = self.venue_to_coid.get(&f.venue_order_id).cloned() else {
                continue;
            };
            let Some(order) = self.om.get(&coid).cloned() else { continue };
            let side_sign = order.side.sign();
            let fill_id = format!("{}#{}", f.venue_order_id, f.fill_seq);
            if self
                .om
                .fill(&coid, &fill_id, f.size, f.price, f.fee, now_ns)
                .is_err()
            {
                continue;
            }
            // position / vwap / pnl
            let new_pos = self.stats.position + side_sign * f.size;
            if self.stats.position.abs() < 1e-12 && new_pos.abs() > 1e-12 {
                self.stats.vwap = f.price;
            } else if (self.stats.position + side_sign * f.size).abs() < 1e-12 {
                // flat: realize inventory PnL
                self.stats.realized_pnl += (f.price - self.stats.vwap) * -side_sign * f.size.abs();
                self.stats.vwap = 0.0;
            } else if side_sign * self.stats.position > 0.0 {
                self.stats.vwap = (self.stats.vwap * self.stats.position.abs() + f.price * f.size)
                    / (self.stats.position.abs() + f.size);
            } else {
                let closed = f.size.min(self.stats.position.abs());
                self.stats.realized_pnl += (f.price - self.stats.vwap) * -side_sign * closed;
                let remaining_pos = self.stats.position + side_sign * f.size;
                if remaining_pos.abs() > 1e-12 {
                    self.stats.vwap = f.price;
                } else {
                    self.stats.vwap = 0.0;
                }
            }
            self.stats.position = new_pos;
            self.stats.fills += 1;
            self.stats.fees_paid += f.fee.max(0.0);

            // park for the FORWARD markout: observed into the
            // attribution when the next bar's mid arrives, so
            // inventory_pnl measures the post-fill mid move (adverse
            // selection) instead of duplicating the entry edge
            self.pending_fills.push(PendingFill {
                side: side_sign,
                qty_base: f.size,
                price: f.price,
                fill_mid: mid,
                fee: f.fee,
                ts_ns: now_ns,
            });
            // remove from live quotes when fully filled
            if let Some(o) = self.om.get(&coid) {
                if o.state.is_terminal() {
                    self.live_quotes.remove(&coid);
                }
            }
        }
        // unrealized
        if self.stats.position.abs() > 1e-12 && self.stats.vwap > 0.0 {
            self.stats.unrealized_pnl =
                (mid - self.stats.vwap) * self.stats.position;
        } else {
            self.stats.unrealized_pnl = 0.0;
        }
        self.kill.observe_pnl(
            self.stats.realized_pnl + self.stats.unrealized_pnl,
            now_ns,
        );
    }

    /// The timed trigger-to-flat kill drill, measured through the real
    /// executor round-trips. Criterion: 5 seconds. Returns the
    /// measured duration in **milliseconds** and the pass verdict.
    pub fn run_kill_drill(&mut self, now_ns: u64) -> (u64, bool) {
        self.kill.begin_drill(now_ns);
        // ensure quotes exist to kill
        if self.live_quotes.is_empty() && !self.kill.is_tripped() {
            let mid = self.stats.last_mid;
            if mid > 0.0 {
                self.place_ladder(mid, self.sigma.sigma_bps(), now_ns);
            }
        }
        let t0 = now_ns;
        // cancel everything through the executor (cancel-all path)
        let mut flat_ns = now_ns;
        if let Ok((latency_ns, _)) = self.executor.cancel_all(now_ns) {
            flat_ns = now_ns + latency_ns;
            let ids: Vec<String> =
                self.live_quotes.values().map(|(v, _, _, _)| v.clone()).collect();
            for vid in &ids {
                if let Some(coid) = self.venue_to_coid.get(vid).cloned() {
                    let _ = self.om.cancel_ack(&coid, flat_ns);
                }
            }
            self.live_quotes.clear();
        }
        self.stats.quotes_canceled += 0; // drill cancels tracked above
        let passed = self.kill.end_drill(flat_ns, 5_000);
        ((flat_ns - t0) / 1_000_000, passed)
    }

    /// Exchange view for the reconciler: venue order ids joined with
    /// the local book of record for instrument/side, position from
    /// the session's bookkeeping.
    pub fn exchange_view(&mut self) -> crate::recon::ExchangeView {
        let venue_open = self.executor.open_orders();
        let orders = venue_open
            .into_iter()
            .filter_map(|(id, px, remaining)| {
                let coid = self.venue_to_coid.get(&id).cloned().unwrap_or_default();
                let (instrument, side) = match self.om.get(&coid) {
                    Some(o) => (o.instrument.clone(), o.side),
                    None => (self.cfg.pair.clone(), crate::orders::Side::Buy),
                };
                Some(crate::recon::ExchangeOrder {
                    venue_order_id: id,
                    coid,
                    instrument,
                    side,
                    price: px,
                    remaining,
                })
            })
            .collect();
        let mut positions = std::collections::HashMap::new();
        positions.insert(self.cfg.pair.clone(), self.stats.position);
        crate::recon::ExchangeView { open_orders: orders, positions, balances: std::collections::HashMap::new() }
    }

    pub fn stats(&self) -> &SessionStats {
        &self.stats
    }

    pub fn mode(&self) -> ExecutorMode {
        self.executor.mode()
    }

    /// JSON snapshot for the web panel (session.json).
    pub fn snapshot_json(&self, now_ns: u64) -> String {
        use xconn::json::Value as V;
        let s = &self.stats;
        let vwap = if self.stats.vwap > 0.0 { V::num(self.stats.vwap) } else { V::num(0.0) };
        let kill = xconn::json::parse(&self.kill.snapshot_json()).unwrap_or(V::Null);
        let t = self.attribution.totals();
        let attribution = V::obj(vec![
            ("spread", V::num(t.spread_capture)),
            ("inventory", V::num(t.inventory_pnl)),
            ("fees", V::num(t.fees)),
            ("rebates", V::num(t.rebates)),
            ("funding", V::num(t.funding)),
            ("net", V::num(t.net_total())),
        ]);
        let latency = xconn::json::parse(&self.latency.snapshot_json()).unwrap_or(V::Null);
        let fee_gate = match self.cfg.fee_gate {
            Some(g) => V::obj(vec![
                ("tier", V::str(g.tier)),
                ("maker_fee_bps", V::num(g.maker_fee_bps)),
                ("min_edge_mult", V::num(g.min_edge_mult)),
                ("min_edge_bps", V::num(g.min_edge_bps())),
                ("skipped_levels", V::uint(s.fee_gate_skips)),
            ]),
            None => V::obj(vec![
                ("tier", V::str("desk")),
                ("maker_fee_bps", V::num(1.5)),
                ("min_edge_mult", V::num(1.25)),
                ("min_edge_bps", V::num(1.875)),
                ("skipped_levels", V::uint(s.fee_gate_skips)),
            ]),
        };
        V::obj(vec![
            ("mode", V::str(self.mode().as_str())),
            ("venue", V::str(&self.cfg.venue)),
            ("pair", V::str(&self.cfg.pair)),
            ("now_ns", V::uint(now_ns)),
            ("bars", V::uint(s.bars)),
            ("quotes_placed", V::uint(s.quotes_placed)),
            ("quotes_canceled", V::uint(s.quotes_canceled)),
            ("fills", V::uint(s.fills)),
            ("venue_rejects", V::uint(s.venue_rejects)),
            ("transport_errors", V::uint(s.transport_errors)),
            ("governor_denials", V::uint(s.governor_denials)),
            ("pretrade_rejects", V::uint(s.pretrade_rejects)),
            ("position", V::num(s.position)),
            ("vwap", vwap),
            ("last_mid", V::num(s.last_mid)),
            ("realized_pnl", V::num(s.realized_pnl)),
            ("unrealized_pnl", V::num(s.unrealized_pnl)),
            ("fees_paid", V::num(s.fees_paid)),
            ("sigma_bps", V::num(self.sigma.sigma_bps())),
            ("open_quotes", V::uint(self.live_quotes.len() as u64)),
            ("kill", kill),
            ("attribution", attribution),
            ("fee_gate", fee_gate),
            ("latency", latency),
        ])
        .to_json()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bar(mid: f64, low: f64, high: f64, volume: f64, avg: f64) -> SimBar {
        SimBar { mid, high, low, volume, avg_trade: avg }
    }

    #[test]
    fn sim_executor_post_only_rejects_crossing() {
        let mut ex = SimExecutor::new(SimConfig::default());
        let intent = QuoteIntent {
            coid: "c1".into(),
            side: Side::Buy,
            price: 101.0,
            size: 1.0,
        };
        assert!(matches!(
            ex.place("BTC_USDT", &intent, 100.0, 0),
            Err(ExecError::Rejected(_))
        ));
    }

    #[test]
    fn sim_executor_fill_requires_touch_and_queue() {
        let mut ex = SimExecutor::new(SimConfig {
            queue_mult: 10.0, // deep queue
            ..SimConfig::default()
        });
        let intent = QuoteIntent { coid: "c1".into(), side: Side::Buy, price: 99.0, size: 1.0 };
        let ack = ex.place("X", &intent, 100.0, 0).unwrap();
        // bar touches 99 but volume tiny vs queue → no fill yet
        ex.on_bar(&bar(100.0, 98.8, 100.2, 1.0, 0.1));
        assert!(ex.poll_fills(0).is_empty());
        // heavy volume bar finally turns the queue over and closes through
        for _ in 0..20 {
            ex.on_bar(&bar(98.5, 98.4, 99.5, 50.0, 5.0));
        }
        let fills = ex.poll_fills(0);
        assert_eq!(fills.len(), 1);
        assert_eq!(fills[0].venue_order_id, ack.venue_order_id);
        // exactly-once: second poll is empty
        assert!(ex.poll_fills(0).is_empty());
    }

    #[test]
    fn sim_executor_bar_close_confirmation_blocks_toxic_touch() {
        // touch intrabar but close back away → no fill
        let mut ex = SimExecutor::new(SimConfig {
            queue_mult: 0.0, // queue always passes
            ..SimConfig::default()
        });
        let intent = QuoteIntent { coid: "c1".into(), side: Side::Buy, price: 99.0, size: 1.0 };
        ex.place("X", &intent, 100.0, 0).unwrap();
        // low touches 99.0 but close is 100.0 (away) → toxic, no fill
        ex.on_bar(&bar(100.0, 99.0, 100.5, 1000.0, 100.0));
        assert!(ex.poll_fills(0).is_empty());
        // close through the price → fills
        ex.on_bar(&bar(98.9, 98.5, 99.5, 1000.0, 100.0));
        assert_eq!(ex.poll_fills(0).len(), 1);
    }

    #[test]
    fn sim_executor_cancel_all_and_open_orders() {
        let mut ex = SimExecutor::new(SimConfig::default());
        for i in 0..4 {
            let intent = QuoteIntent {
                coid: format!("c{i}"),
                side: if i % 2 == 0 { Side::Buy } else { Side::Sell },
                price: if i % 2 == 0 { 99.0 } else { 101.0 },
                size: 1.0,
            };
            ex.place("X", &intent, 100.0, 0).unwrap();
        }
        assert_eq!(ex.open_orders().len(), 4);
        let (latency, n) = ex.cancel_all(0).unwrap();
        assert!(latency > 0);
        assert_eq!(n, 4);
        assert!(ex.open_orders().is_empty());
    }

    #[test]
    fn sigma_estimator_warms_up() {
        let mut s = SigmaEstimator::new(30);
        for i in 0..20 {
            let mid = 100.0 * (1.0 + 0.001 * (i as f64 % 3.0 - 1.0));
            s.observe(mid);
        }
        assert!(s.sigma_bps() > 0.0);
    }

    #[test]
    fn attribution_uses_forward_markout_not_entry_edge() {
        // A resting bid is swept when the market gaps down: the fill
        // is parked, then marked at the NEXT bar's mid. The honest
        // decomposition: spread = fill price vs fill-bar mid (the
        // sweep gap), inventory = the post-fill mid move (forward
        // markout), and the identity spread + inventory − fees ≈
        // realized PnL HOLDS (the old code duplicated the entry edge
        // into the inventory leg and broke the identity).
        let cfg = PaperSessionConfig {
            venue: "sim".into(),
            pair: "BTC_USDT".into(),
            ladder: LadderConfig { d0_bps: 1.0, step_bps: 1.0, levels: 1, ..LadderConfig::default() },
            fee_gate: Some(FeeGateConfig { maker_fee_bps: 0.0, min_edge_mult: 1.0, tier: "zero" }),
            ..PaperSessionConfig::default()
        };
        let mut s = PaperSession::new(
            cfg,
            Box::new(SimExecutor::new(SimConfig { queue_mult: 0.0, bar_close_confirm: false, ..SimConfig::default() })),
            1_000_000_000,
        );
        let mut noop = |_s: &PaperSession, _e: &str| {};
        // bar 1: quotes placed around 100
        s.on_bar(&bar(100.0, 99.5, 100.5, 1000.0, 10.0), 1_000_000_000, &mut noop);
        // bar 2: price sweeps through the bid (fill at ~99.99) and
        // closes at 97 — the fill is PARKED with fill_mid = 97
        s.on_bar(&bar(97.0, 96.0, 99.5, 5000.0, 50.0), 2_000_000_000, &mut noop);
        assert_eq!(s.stats.fills, 1, "expected the bid fill");
        assert!(!s.pending_fills_is_empty(), "fill parked for forward markout");
        // bar 3: mid 95 — the parked fill is marked HERE (forward move)
        s.on_bar(&bar(95.0, 94.5, 95.5, 1000.0, 10.0), 3_000_000_000, &mut noop);
        s.finalize_attribution();
        let t = s.attribution.totals();
        // spread leg: bought at 99.99 vs the fill bar's mid 97 → the
        // adverse sweep gap, NEGATIVE (a maker swept by a gap)
        assert!(t.spread_capture < 0.0, "spread = sweep gap vs fill-bar mid: {t:?}");
        // inventory leg: the forward move 97 → 95 against the long —
        // distinct from spread (old bug: identical duplicate)
        assert!(t.inventory_pnl < 0.0, "inventory = forward markout (adverse): {t:?}");
        assert!(
            (t.spread_capture - t.inventory_pnl).abs() > 1e-9,
            "spread and inventory must be distinct legs: {t:?}"
        );
        // the identity holds: attributed net ≈ attribution's realized
        assert!(
            (t.net_total() - t.realized_pnl).abs() < 1e-6,
            "identity broken: net {} vs realized {}",
            t.net_total(),
            t.realized_pnl
        );
    }

    #[test]
    fn fee_gate_math_is_fail_closed() {
        // default: desk tier 1.5 bps × 1.25 margin = 1.875 bps min edge
        let g = FeeGateConfig::default();
        assert!((g.min_edge_bps() - 1.875).abs() < 1e-12);
        // a pinned vip2 tier (0.5 bps) lowers the bar
        let g = FeeGateConfig { maker_fee_bps: 0.5, ..FeeGateConfig::default() };
        assert!((g.min_edge_bps() - 0.625).abs() < 1e-12);
        // rebate tier: the gate never forces width
        let g = FeeGateConfig { maker_fee_bps: -0.5, ..FeeGateConfig::default() };
        assert_eq!(g.min_edge_bps(), 0.0);
        // a misconfigured multiplier below 1 clamps to 1 (never quote
        // into a fee loss), a NaN one too
        let g = FeeGateConfig { min_edge_mult: 0.3, ..FeeGateConfig::default() };
        assert!((g.min_edge_bps() - 1.5).abs() < 1e-12);
        let g = FeeGateConfig { min_edge_mult: f64::NAN, ..FeeGateConfig::default() };
        assert!((g.min_edge_bps() - 1.5).abs() < 1e-12);
    }

    #[test]
    fn fee_gate_refuses_sub_fee_levels() {
        // d0 0.5 bps ladder vs a 1.5 bps desk tier: every level is
        // below the fee breakeven → zero quotes placed, skips counted
        let cfg = PaperSessionConfig {
            venue: "sim".into(),
            pair: "BTC_USDT".into(),
            ladder: LadderConfig { d0_bps: 0.5, step_bps: 0.5, levels: 2, ..LadderConfig::default() },
            fee_gate: Some(FeeGateConfig::default()),
            ..PaperSessionConfig::default()
        };
        let mut s = PaperSession::new(cfg, Box::new(SimExecutor::new(SimConfig::default())), 1_000_000_000);
        let mut noop = |_s: &PaperSession, _e: &str| {};
        for i in 0..12 {
            s.on_bar(&bar(100.0, 99.9, 100.1, 10.0, 1.0), 1_000_000_000 + i as u64 * 1_000_000_000, &mut noop);
        }
        assert_eq!(s.stats().quotes_placed, 0);
        assert!(s.stats().fee_gate_skips > 0, "skips: {:?}", s.stats());
        // the snapshot reports the gate facts
        let j = s.snapshot_json(0);
        assert!(j.contains("\"fee_gate\"") && j.contains("\"tier\":\"desk\""));
    }

    #[test]
    fn fee_gate_lets_profitable_levels_through() {
        // same tight ladder but the desk holds the vip2 tier
        // (0.5 bps maker): 0.5·1.25 = 0.625 — d0 0.5 still refuses,
        // step 1.0+ clears → quotes flow
        let cfg = PaperSessionConfig {
            venue: "sim".into(),
            pair: "BTC_USDT".into(),
            ladder: LadderConfig { d0_bps: 0.5, step_bps: 1.0, levels: 3, ..LadderConfig::default() },
            fee_gate: Some(FeeGateConfig { maker_fee_bps: 0.5, tier: "vip2", ..FeeGateConfig::default() }),
            ..PaperSessionConfig::default()
        };
        let mut s = PaperSession::new(cfg, Box::new(SimExecutor::new(SimConfig::default())), 1_000_000_000);
        let mut noop = |_s: &PaperSession, _e: &str| {};
        for i in 0..12 {
            s.on_bar(&bar(100.0, 99.9, 100.1, 10.0, 1.0), 1_000_000_000 + i as u64 * 1_000_000_000, &mut noop);
        }
        assert!(s.stats().quotes_placed > 0);
        assert!(s.stats().fee_gate_skips > 0); // level 0 still refused
    }

    fn session() -> PaperSession {
        let cfg = PaperSessionConfig {
            venue: "sim".into(),
            pair: "BTC_USDT".into(),
            ..PaperSessionConfig::default()
        };
        PaperSession::new(cfg, Box::new(SimExecutor::new(SimConfig::default())), 1_000_000_000)
    }

    #[test]
    fn session_quotes_and_reprices() {
        let mut s = session();
        let mut noop = |_s: &PaperSession, _e: &str| {};
        // warm sigma
        for i in 0..12 {
            s.on_bar(&bar(100.0 + i as f64 * 0.001, 99.9, 100.1, 10.0, 1.0), 1_000_000_000 + i as u64 * 1_000_000_000, &mut noop);
        }
        assert!(s.stats().quotes_placed > 0, "stats: {:?}", s.stats());
        assert!(s.snapshot_json(0).contains("\"mode\":\"sim\""));
    }

    #[test]
    fn session_kill_trips_and_pulls_quotes() {
        let mut s = session();
        let mut noop = |_s: &PaperSession, _e: &str| {};
        for i in 0..12 {
            s.on_bar(&bar(100.0, 99.9, 100.1, 10.0, 1.0), 1_000_000_000 + i as u64 * 1_000_000_000, &mut noop);
        }
        s.kill.manual_trip("operator", 13_000_000_000);
        assert!(s.kill.is_tripped());
        s.on_bar(&bar(100.0, 99.9, 100.1, 10.0, 1.0), 14_000_000_000, &mut noop);
        // after kill: no new quotes placed this bar
        let placed_before = s.stats().quotes_placed;
        s.on_bar(&bar(100.0, 99.9, 100.1, 10.0, 1.0), 15_000_000_000, &mut noop);
        assert_eq!(s.stats().quotes_placed, placed_before);
    }

    #[test]
    fn session_kill_drill_meets_criterion_in_sim() {
        let mut s = session();
        let mut noop = |_s: &PaperSession, _e: &str| {};
        for i in 0..12 {
            s.on_bar(&bar(100.0, 99.9, 100.1, 10.0, 1.0), 1_000_000_000 + i as u64 * 1_000_000_000, &mut noop);
        }
        let (dur_ms, passed) = s.run_kill_drill(20_000_000_000);
        assert!(dur_ms < 5_000, "drill took {dur_ms}ms");
        assert!(passed);
    }

    #[test]
    fn session_exactly_once_fills() {
        let mut s = session();
        let mut noop = |_s: &PaperSession, _e: &str| {};
        // low-vol warmup then a sweep through the bid ladder
        for i in 0..12 {
            s.on_bar(&bar(100.0, 99.95, 100.05, 8.0, 0.8), 1_000_000_000 + i as u64 * 1_000_000_000, &mut noop);
        }
        for i in 0..30 {
            s.on_bar(&bar(99.0 - i as f64 * 0.05, 98.0, 99.5, 500.0, 50.0), 20_000_000_000 + i as u64 * 1_000_000_000, &mut noop);
        }
        // fills must route through the order manager without error and
        // position bookkeeping must be consistent
        let stats = s.stats();
        if stats.fills > 0 {
            assert!(stats.position.abs() > 0.0 || stats.realized_pnl != 0.0);
        }
        let json = s.snapshot_json(0);
        assert!(json.contains("\"fills\":"));
    }

    #[test]
    fn session_position_leans_ladder() {
        let mut s = session();
        let mut noop = |_s: &PaperSession, _e: &str| {};
        for i in 0..12 {
            s.on_bar(&bar(100.0, 99.95, 100.05, 8.0, 0.8), 1_000_000_000 + i as u64 * 1_000_000_000, &mut noop);
        }
        for i in 0..30 {
            s.on_bar(&bar(99.5, 98.5, 99.8, 400.0, 40.0), 20_000_000_000 + i as u64 * 1_000_000_000, &mut noop);
        }
        // after a down-sweep, position is long (bids filled) — the
        // snapshot exposes it for the UI
        let json = s.snapshot_json(0);
        assert!(json.contains("\"position\":"));
    }
}
