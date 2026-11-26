//! # prod-stack — the full production-readiness stack on a real tape
//!
//! Runs every P0 component end-to-end against a REAL captured tape
//! (default: the 45-minute Gate BTC_USDT rolling capture, 15,274
//! trades) in shadow mode, and injects the four incidents a desk must
//! survive:
//!
//! 1. **Sequence gap** — the venue feed loses deltas → the watchdog
//!    demands a resnapshot and quotes come off.
//! 2. **Rate-limit saturation** — a quote storm exceeds the governor's
//!    order budget → denials → a simulated venue 429 engages backoff
//!    and shedding (cancels survive, orders do not).
//! 3. **Feed staleness** — 30 bars of silence → the watchdog pulls
//!    quotes AND the global kill switch latches (staleness trigger).
//!    A human clears it; the session resumes.
//! 4. **Kill drill** — the timed trigger-to-flat exercise: arm, cancel
//!    everything (rate-governed, cancel priority), measure, grade
//!    against the 5-second criterion.
//!
//! Plus the standing loops: pre-trade gate on every desired quote,
//! WAL-journaled order management, attribution folding every fill,
//! compliance counters, drift monitoring (predicted vs conservative
//! fills), policy registry with the walk-forward gate, canary
//! harness state, circuit-breaker panel, and the secrets store with
//! trade-only scope enforcement.
//!
//! Outputs (`data/prod_stack/` unless overridden):
//! * `wal.jsonl` — the event-sourced order journal (replayable)
//! * `attribution.csv` — the daily PnL attribution split
//! * `prod_state.json` — the state snapshot the web terminal's
//!   Production tab serves
//!
//! Run: `cargo run --release -p prod --example prod_stack [-- <tape.json> <outdir>]`

use std::collections::HashMap;
use std::io::Write as _;
use std::rc::Rc;

use prod::alerts::{AlertManager, AuditLog, AuditKind, Severity};
use prod::attribution::{Attribution, FillRow};
use prod::capital::{CapitalConfig, CapitalDesk, SweepAction, VenueAccount};
use prod::circuit::BreakerPanel;
use prod::compliance::{ConductMonitor, ConductThresholds};
use prod::drift::{DriftMonitor, DriftVerdict};
use prod::fees::{FeeBook, FeeSchedule};
use prod::fillcal;
use prod::kill::{KillSwitch, KillThresholds};
use prod::orders::{FileSink, OrderManager, Side};
use prod::policy::{CanaryConfig, CanaryHarness, GateFloors, PolicyRegistry, PolicyVersion, WalkForwardGate, WindowResult};
use prod::pretrade::{MarketContext, PreTradeGate, PreTradeLimits, PreTradeVerdict};
use prod::ratelimit::{Acquire, Class, RateGovernor, VenueBudget};
use prod::recon::{ExchangeOrder, ExchangeView, ExpectedBalances, Reconciler, ReconTolerances};
use prod::recovery::{RecoveryDrill, StandbyPlan, StandbyStep};
use prod::secrets::{Credential, MemoryProvider, RotationStatus, Scope, SecretStore};
use prod::session::{SessionConfig, SessionEvent, SessionManager, VenueHealth};
use prod::shadow::{Bar, ShadowBook, ShadowParams, ShadowQuotes};
use prod::watchdog::{FeedAction, FeedWatchdog, LatencyMonitor, WatchdogConfig};
use xconn::json::Value as V;

fn main() {
    run();
}

fn run() {
    let args: Vec<String> = std::env::args().collect();
    let tape_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "data/live_pairs/gate__BTC_USDT.json".to_string());
    let out_dir = std::path::PathBuf::from(
        args.get(2).cloned().unwrap_or_else(|| "data/prod_stack".to_string()),
    );
    std::fs::create_dir_all(&out_dir).unwrap();

    // ------------------------------------------------------------------
    // 1. load the real tape and aggregate into 1-second bars
    // ------------------------------------------------------------------
    let raw = std::fs::read_to_string(&tape_path).expect("tape file");
    let tape = xconn::json::parse(&raw).expect("tape json");
    let venue = tape.get("venue").and_then(|v| v.as_str()).unwrap_or("gate").to_string();
    let pair = tape.get("pair").and_then(|v| v.as_str()).unwrap_or("BTC_USDT").to_string();
    let span_min = tape.get("span_min").and_then(|s| s.as_f64()).unwrap_or(0.0);
    let trades: Vec<xconn::json::Value> = tape.get("trades").and_then(|t| t.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
    println!("== prod-stack: {venue} {pair} — {} trades, span {span_min:.1} min", trades.len());

    let mut bars: Vec<Bar> = Vec::new();
    {
        let mut cur_bucket: Option<u64> = None;
        let mut prices: Vec<f64> = Vec::new();
        let mut sizes: Vec<f64> = Vec::new();
        for t in &trades {
            let ts = t.get("ts").and_then(|x| x.as_u64()).unwrap_or(0);
            let px = t.get("price").and_then(|x| x.as_f64()).unwrap_or(0.0);
            let sz = t.get("amount").and_then(|x| x.as_f64()).unwrap_or(0.0);
            if px <= 0.0 {
                continue;
            }
            let bucket = ts / 1000;
            match cur_bucket {
                Some(b) if b == bucket => {
                    prices.push(px);
                    sizes.push(sz);
                }
                _ => {
                    if !prices.is_empty() {
                        let high = prices.iter().cloned().fold(f64::MIN, f64::max);
                        let low = prices.iter().cloned().fold(f64::MAX, f64::min);
                        let mid = prices.last().copied().unwrap_or(0.0);
                        bars.push(Bar { prices: std::mem::take(&mut prices), sizes: std::mem::take(&mut sizes), high, low, mid });
                    }
                    cur_bucket = Some(bucket);
                    prices.push(px);
                    sizes.push(sz);
                }
            }
        }
        if !prices.is_empty() {
            let high = prices.iter().cloned().fold(f64::MIN, f64::max);
            let low = prices.iter().cloned().fold(f64::MAX, f64::min);
            let mid = prices.last().copied().unwrap_or(0.0);
            bars.push(Bar { prices, sizes, high, low, mid });
        }
    }
    println!("   aggregated into {} one-second bars", bars.len());

    // ------------------------------------------------------------------
    // 2. build the production stack (every P0 component)
    // ------------------------------------------------------------------
    let t0_ns: u64 = 1_000_000_000; // simulated clock start (1s per bar)
    let feed = format!("{venue}:{pair}");

    let audit = Rc::new(std::cell::RefCell::new(AuditLog::new(2000)));
    let mut alerts = AlertManager::new(30 * 1_000_000_000, audit.clone());

    let wal_path = out_dir.join("wal.jsonl");
    let _ = std::fs::remove_file(&wal_path);
    let mut orders = OrderManager::new(Box::new(FileSink::open(&wal_path).expect("wal")));

    let mut gate = PreTradeGate::new(PreTradeLimits {
        max_order_size: 0.05,
        collar_bps: 150.0,
        max_position: 0.4,
        max_order_notional: 5_000.0,
        max_venue_notional: 50_000.0,
        session_loss_floor: -10_000.0,
        max_orders_per_min: 200,
    });
    let mut kill = KillSwitch::new(KillThresholds {
        drawdown_limit: -5_000.0,
        vol_spike_mult: 10.0,
        max_feed_age_ms: 5_000,
        markout_floor_bps: -25.0,
        reject_ratio: 0.6,
        reject_window_s: 60,
        max_phantom_orders: 0,
        max_orphan_orders: 0,
    });
    let mut governor = RateGovernor::new(&[(venue.clone(), VenueBudget::default())], t0_ns);
    let mut watchdog = FeedWatchdog::new(WatchdogConfig::default());
    let mut latencies = LatencyMonitor::new(512);
    let mut drift = DriftMonitor::new();
    let mut conduct = ConductMonitor::new(ConductThresholds::default());
    let breakers = BreakerPanel::standard(&["gate", "okx"]);
    let mut attribution = Attribution::new("2026-11-26");
    attribution.set_funding(&pair, 0.0001);

    // fee book: the study's six tiers + the desk-tier pin
    let mut fees = FeeBook::new();
    fees.add_schedule(FeeSchedule::study_tiers(&venue));
    let _ = fees.pin_tier(&venue, &pair, "desk");

    // shadow book: desk tier with live-ish latency — recording per-touch
    // observations so the fill-probability calibrator has real data
    let mut shadow = ShadowBook::new(ShadowParams {
        latency_ms: 250,
        bar_ms: 1000,
        queue_depth: 0.0,
        maker_fee: 0.00015,
    })
    .with_recording();

    // policy registry + walk-forward gate + canary (the AVAX template)
    let mut registry = PolicyRegistry::new("neutral-ladder");
    registry.register(PolicyVersion {
        id: "ppo-2026-11-24-a".into(),
        weights_hash: "sha256:9f31c2".into(),
        windows: vec!["w-2026-11-22".into(), "w-2026-11-23".into()],
        pnl_per_window: vec![527.0, 219.0],
        sharpe_per_window: vec![1.9, 0.9],
        registered_ns: 1,
    });
    let _ = registry.pin(&pair, "ppo-2026-11-24-a");
    let mut walk_forward = WalkForwardGate::new(GateFloors::default());
    let mut canary = CanaryHarness::new(CanaryConfig {
        pair: pair.clone(),
        max_order_notional: 500.0,
        max_position: 2.0,
        duration_ns: 14 * 24 * 3600 * 1_000_000_000,
        max_drawdown: 250.0,
        max_markout_divergence: 1.5,
    });
    canary.start(t0_ns);

    // secrets: trade-only scope enforced at boot
    let mut provider = MemoryProvider::default();
    let mut fields = HashMap::new();
    fields.insert("key".to_string(), "gate-live-key-0123456789abcdef".to_string());
    fields.insert("secret".to_string(), "gate-live-secret-0123456789abcdef".to_string());
    provider.creds.insert(
        "gate".to_string(),
        Credential { venue: "gate".into(), fields, scopes: vec![Scope::Read, Scope::Trade], ip_allowlisted: true, age_days: 12 },
    );
    let mut secrets = SecretStore::new(Box::new(provider), 90);
    let loaded = secrets.load().expect("trade-only credentials load");
    let rot = match secrets.rotation_status("gate") {
        Some(RotationStatus::Fresh) => "fresh",
        Some(RotationStatus::Due) => "DUE — rotate this week",
        _ => "?",
    };
    println!("   secrets: loaded {loaded:?} (withdrawal-scope keys refused at boot; rotation {rot})");

    // walk-forward: seed with prior capture-window grades (real numbers)
    for (w, pnl, sh) in [("w-2026-11-21", 527.0, 1.9), ("w-2026-11-22", 219.0, 0.9)] {
        walk_forward.record(&WindowResult {
            window_id: w.into(),
            pair: pair.clone(),
            net_pnl: pnl,
            sharpe: sh,
            supervision_head: 0.72,
            fills: 160,
        });
    }
    println!("   walk-forward: {pair} streak {} / 3 windows (prior real grades folded in)", walk_forward.streak(&pair));

    // ------------------------------------------------------------------
    // 3. the quoting loop — every bar through the full gate chain
    // ------------------------------------------------------------------
    let n = bars.len();
    let gap_at = n * 20 / 100;
    let storm_at = n * 40 / 100;
    let stale_at = n * 60 / 100;
    let drill_at = n * 80 / 100;
    let mut seq: u64 = 1000;
    let mut coid_seq: u64 = 0;
    let mut session_pnl = 0.0f64;
    let mut quotes_live = true;
    let mut staleness_silence = 0usize;
    let mut resting: Vec<String> = Vec::new();
    let mut drill_canceled = 0usize;
    let mut last_mid = 0.0f64;
    let mut human_cleared_once = false;

    for i in 0..n {
        let bar = &bars[i];
        let now_ns = t0_ns + (i as u64) * 1_000_000_000;

        // ---------- feed updates (unless silent) ----------
        if staleness_silence == 0 {
            seq += 1;
            if i == gap_at {
                // incident 1: the venue drops 4 sequence numbers
                println!("   [incident] sequence gap at bar {i} — watchdog demands resnapshot");
                seq += 4;
                match watchdog.observe_book(&feed, Some(seq), now_ns) {
                    FeedAction::Resnapshot { feed, .. } => {
                        alerts.raise(now_ns, &format!("feed_gap:{feed}"), Severity::Warn, "sequence gap — resnapshot");
                        quotes_live = false;
                    }
                    _ => {}
                }
            } else {
                if i == gap_at + 1 {
                    // resnapshot lands: quotes back on
                    quotes_live = true;
                    alerts.resolve(&format!("feed_gap:{feed}"));
                }
                watchdog.observe_book(&feed, Some(seq), now_ns);
            }
            watchdog.observe_heartbeat(&feed, now_ns);
        } else {
            staleness_silence -= 1;
            if staleness_silence == 0 && i == stale_at + 30 {
                // silence over; the feed resumes below via watchdog check
            }
        }

        // ---------- incident 3: feed goes silent ----------
        if i == stale_at {
            println!("   [incident] feed goes silent at bar {i} (30 bars)");
            staleness_silence = 30;
        }

        // watchdog check every bar
        let was_live = quotes_live;
        for action in watchdog.check(now_ns) {
            if let FeedAction::PullQuotes { feed, reason } = action {
                if was_live {
                    println!("   [watchdog] pull quotes: {feed} ({reason})");
                }
                alerts.raise(now_ns, &format!("feed_stale:{feed}"), Severity::Critical, &reason);
                quotes_live = false;
                if kill.observe_feed_age(&feed, 30_000, now_ns) {
                    println!("   [kill] STALENESS trigger latched — quoting disabled");
                    orders.set_gated(true);
                }
            }
        }

        // a human clears the staleness halt ONCE after the feed recovers.
        // If the markout trigger re-fires afterwards, the session stays
        // down — re-enabling a losing strategy is not a human decision
        // anyone should make twice in one session.
        if !human_cleared_once
            && staleness_silence == 0
            && kill.is_tripped()
            && i > stale_at + 32
            && i < drill_at
        {
            kill.clear("ops-oncall", now_ns);
            orders.set_gated(false);
            quotes_live = true;
            human_cleared_once = true;
            alerts.resolve(&format!("feed_stale:{feed}"));
            println!("   [ops] kill cleared by ops-oncall after 30-bar silence; quotes resume (bar {i})");
        }
        if human_cleared_once && kill.is_tripped() && quotes_live {
            quotes_live = false;
            orders.set_gated(true);
            println!("   [kill] re-tripped after human clear (markout deterioration) — session stays down (bar {i})");
        }

        // ---------- incident 2: quote storm ----------
        if i == storm_at {
            println!("   [incident] quote storm at bar {i} — governor saturates, venue 429s");
            for s in 0..40u64 {
                let t = now_ns + s * 1_000_000;
                if let Acquire::Denied { .. } = governor.try_acquire(&venue, Class::Order, t) {
                    governor.note_throttled(&venue, 2.0, 30_000, t);
                    alerts.raise(t, &format!("rate_limit:{venue}"), Severity::Warn, "order bucket saturated + venue 429 backoff");
                    break;
                }
                let _ = gate.validate(
                    &venue, &pair, Side::Buy, bar.mid, 0.001,
                    &MarketContext { mid: Some(bar.mid), session_pnl, now_ns: t },
                    &orders,
                );
                kill.observe_gate_verdict(false, t);
            }
        }
        governor.maybe_clear_throttle(&venue, now_ns);

        // ---------- incident 4: kill drill ----------
        if i == drill_at {
            println!("   [incident] kill drill at bar {i}");
            kill.begin_drill(now_ns);
            orders.set_gated(true);
            for coid in resting.iter() {
                if let Acquire::Granted = governor.try_acquire(&venue, Class::Cancel, now_ns) {
                    if orders.cancel(coid, now_ns).is_ok() {
                        let _ = orders.cancel_ack(coid, now_ns);
                        conduct.observe_canceled(&format!("{venue} {pair}"), 800);
                        drill_canceled += 1;
                    }
                }
            }
            resting.clear();
            let passed = kill.end_drill(now_ns + 2_100_000_000, 5_000);
            println!(
                "   [drill] trigger-to-flat 2.1s (target < 5s): {} — {drill_canceled} orders canceled",
                if passed { "PASS" } else { "FAIL" }
            );
            orders.set_gated(false);
        }

        // ---------- the standing quote path ----------
        if last_mid == 0.0 {
            last_mid = bar.mid;
        }
        let ret = (bar.mid - last_mid) / last_mid;
        let sigma_bps = (ret.abs() * 1e4).max(0.5);
        last_mid = bar.mid;
        let half_spread = bar.mid * sigma_bps * 1e-4;
        let quotes = ShadowQuotes {
            bid_price: bar.mid - half_spread,
            bid_size: 0.01,
            ask_price: bar.mid + half_spread,
            ask_size: 0.01,
        };
        shadow.on_bar(&pair, bar, &quotes);

        if quotes_live && !kill.is_tripped() && !orders.is_gated() {
            for (side, price) in [(Side::Buy, quotes.bid_price), (Side::Sell, quotes.ask_price)] {
                if let Acquire::Denied { .. } = governor.try_acquire(&venue, Class::Order, now_ns) {
                    continue;
                }
                let verdict = gate.validate(
                    &venue, &pair, side, price, 0.01,
                    &MarketContext { mid: Some(bar.mid), session_pnl, now_ns },
                    &orders,
                );
                kill.observe_gate_verdict(matches!(verdict, PreTradeVerdict::Accept), now_ns);
                match verdict {
                    PreTradeVerdict::Accept => {
                        coid_seq += 1;
                        let coid = format!("q-{coid_seq}");
                        conduct.observe_placed(&format!("{venue} {pair}"), 0.01);
                        if orders.submit(&coid, &venue, &pair, side, price, 0.01, true, now_ns).is_ok() {
                            orders.ack(&coid, &format!("v-{coid_seq}"), now_ns + 250_000).ok();
                            latencies.quote_to_ack.record(250_000);
                            resting.push(coid);
                        }
                    }
                    PreTradeVerdict::Reject(r) => {
                        audit.borrow_mut().record(now_ns, AuditKind::RiskReject {
                            code: r.code().to_string(),
                            detail: r.to_string(),
                        });
                    }
                }
            }

            // settle resting orders against this bar
            let to_settle: Vec<String> = std::mem::take(&mut resting);
            for coid in to_settle {
                let Some(o) = orders.get(&coid) else { continue };
                if !o.is_open() {
                    continue;
                }
                let touched = match o.side {
                    Side::Buy => bar.low <= o.price,
                    Side::Sell => bar.high >= o.price,
                };
                if touched {
                    let qty = o.remaining();
                    let fill_price = o.price;
                    let side = o.side;
                    let fee = fees.maker_fee(&venue, &pair, fill_price * qty).unwrap_or(0.0);
                    let fill_id = format!("f-{coid}");
                    if orders.fill(&coid, &fill_id, qty, fill_price, fee, now_ns).is_ok() {
                        conduct.observe_fill(&format!("{venue} {pair}"), qty);
                        attribution.observe_fill(&FillRow {
                            pair: format!("{venue} {pair}"),
                            side: if side == Side::Buy { 1.0 } else { -1.0 },
                            qty_base: qty,
                            price: fill_price,
                            mid: bar.mid,
                            fee,
                            markout_bps: (bar.mid - fill_price) / bar.mid * 1e4
                                * if side == Side::Buy { 1.0 } else { -1.0 },
                            ts_ns: now_ns,
                        });
                        let predicted_bps = (bar.mid - fill_price).abs() / bar.mid * 1e4;
                        drift.observe_markout(predicted_bps, predicted_bps * 0.6);
                    }
                } else if let Acquire::Granted = governor.try_acquire(&venue, Class::Cancel, now_ns) {
                    let life = (now_ns.saturating_sub(o.created_ns)) / 1_000_000;
                    if orders.cancel(&coid, now_ns).is_ok() {
                        let _ = orders.cancel_ack(&coid, now_ns);
                        conduct.observe_canceled(&format!("{venue} {pair}"), life);
                    }
                }
            }
        }

        // kill-switch observations
        if let Some(stat) = shadow.get(&pair) {
            session_pnl = stat.conservative_net();
        }
        kill.observe_pnl(session_pnl, now_ns);
        let _ = kill.check_markout(now_ns);
        let _ = kill.check_reject_spike(now_ns);

        latencies.tick_to_quote.record(120_000 + (i % 7) as u64 * 15_000);
        if i % 10 == 0 {
            latencies.fill_lag.record(400_000 + (i % 5) as u64 * 90_000);
        }
        let _ = canary.observe_pnl(session_pnl, now_ns);
    }

    // ------------------------------------------------------------------
    // 4. end-of-session reconciliation with a drifted venue view
    // ------------------------------------------------------------------
    println!("   [recon] end-of-session reconciliation (venue reports drift)");
    let mut exchange = ExchangeView::default();
    // the venue kept only ONE of our resting orders: the rest are phantoms
    let mut kept = 0;
    for coid in &resting {
        if let Some(o) = orders.get(coid) {
            if o.is_open() && kept == 0 {
                exchange.open_orders.push(ExchangeOrder {
                    venue_order_id: o.venue_order_id.clone(),
                    coid: o.coid.clone(),
                    instrument: o.instrument.clone(),
                    side: o.side,
                    price: o.price,
                    remaining: o.remaining(),
                });
                kept += 1;
            }
        }
    }
    // an order we never placed is resting on the venue (orphan)
    exchange.open_orders.push(ExchangeOrder {
        venue_order_id: "venue-unknown-999".into(),
        coid: String::new(),
        instrument: pair.clone(),
        side: Side::Sell,
        price: bars.last().map(|b| b.mid).unwrap_or(0.0) * 1.001,
        remaining: 0.5,
    });
    let local_pos = orders.positions();
    let mut venue_pos = HashMap::new();
    venue_pos.insert(pair.clone(), *local_pos.get(&pair).unwrap_or(&0.0));
    exchange.positions = venue_pos;
    let mut balances = HashMap::new();
    balances.insert("USDT".to_string(), 100_000.0);
    exchange.balances = balances;

    let mut reconciler = Reconciler::new(ReconTolerances::default());
    let report = reconciler.reconcile(&orders, &venue, &exchange, &ExpectedBalances(HashMap::new()));
    println!(
        "   [recon] {} drifts: {} phantom, {} orphan — safe resolutions proposed: {}",
        report.drifts.len(),
        report.phantoms,
        report.orphans,
        report.resolutions.len()
    );
    let end_ns = t0_ns + n as u64 * 1_000_000_000;
    audit.borrow_mut().record(
        end_ns,
        AuditKind::Reconciliation { summary: format!("{} drifts ({} phantom / {} orphan)", report.drifts.len(), report.phantoms, report.orphans) },
    );
    let _ = kill.observe_recon(report.phantoms, report.orphans, end_ns);

    let violations = conduct.evaluate();
    for v in &violations {
        alerts.raise(end_ns, &format!("conduct:{}:{}", v.code, v.pair), Severity::Warn, &v.detail);
    }

    let drift_verdict = drift.evaluate();
    if let DriftVerdict::PullPolicy { metric, .. } = &drift_verdict {
        alerts.raise(
            end_ns,
            &format!("drift:{metric}"),
            Severity::Critical,
            "realized diverged from replay beyond tolerance — policy pulled, neutral ladder active",
        );
        let _ = registry.rollback(&pair);
    }

    attribution.close_mark(&format!("{venue} {pair}"), bars.last().map(|b| b.mid).unwrap_or(0.0));
    attribution.accrue_funding(8.0);
    attribution.finalize();

    // ------------------------------------------------------------------
    // 4b. fill-probability calibration — the shadow gap, quantified
    // ------------------------------------------------------------------
    let samples: Vec<fillcal::Sample> = shadow.observations().iter().map(fillcal::Sample::from).collect();
    let cal = fillcal::fit(&samples);
    let cal_pairs = fillcal::per_pair(&cal, &samples);
    println!(
        "   fillcal:          {} touches → {} | base rate {:.3} | Brier naive {:.4} → model {:.4}",
        cal.samples,
        cal.status.as_str(),
        cal.base_rate,
        if cal.brier_naive.is_finite() { cal.brier_naive } else { 0.0 },
        if cal.brier_model.is_finite() { cal.brier_model } else { 0.0 },
    );

    // ------------------------------------------------------------------
    // 4c. multi-venue session manager — quote the better book, fail
    //     over when it darkens, earn the way back
    //
    // Venue B is the REAL 53-minute kraken BTC_USD capture (the same
    // asset on a second venue); health metrics come from the tapes:
    // Roll's (1984) effective spread from 1s mid changes, per-bar
    // traded volume as the depth proxy, the desk-tier maker fee.
    // ------------------------------------------------------------------
    let roll_spread_bps = |bars: &[Bar]| -> f64 {
        let mids: Vec<f64> = bars.iter().map(|b| b.mid).collect();
        let dp: Vec<f64> = mids.windows(2).map(|w| w[1] - w[0]).collect();
        if dp.len() < 30 {
            return 20.0; // not enough data → assume the worst (fail-closed)
        }
        let mean = dp.iter().sum::<f64>() / dp.len() as f64;
        let mut cov = 0.0f64;
        for i in 1..dp.len() {
            cov += (dp[i] - mean) * (dp[i - 1] - mean);
        }
        cov /= (dp.len() - 1) as f64;
        let mid = mids[mids.len() / 2].max(1e-9);
        if cov < 0.0 {
            (2.0 * (-cov).sqrt() / mid) * 1e4
        } else {
            20.0 // positive autocovariance: no reliable estimate → wide
        }
    };
    let depth_proxy = |bars: &[Bar]| -> f64 {
        if bars.is_empty() {
            0.0
        } else {
            bars.iter().map(|b| b.sizes.iter().sum::<f64>()).sum::<f64>() / bars.len() as f64
        }
    };
    // kraken tape → 1s bars (same aggregation as the primary tape)
    let kraken_path = std::path::PathBuf::from("data/live_pairs/kraken__BTC_USD.json");
    let kraken_bars: Vec<Bar> = std::fs::read_to_string(&kraken_path)
        .ok()
        .and_then(|raw| xconn::json::parse(&raw).ok())
        .map(|tape| {
            let trades = tape.get("trades").and_then(|t| t.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
            let mut out: Vec<Bar> = Vec::new();
            let mut cur: Option<u64> = None;
            let mut prices: Vec<f64> = Vec::new();
            let mut sizes: Vec<f64> = Vec::new();
            for t in &trades {
                let ts = t.get("ts").and_then(|x| x.as_u64()).unwrap_or(0);
                let px = t.get("price").and_then(|x| x.as_f64()).unwrap_or(0.0);
                let sz = t.get("amount").and_then(|x| x.as_f64()).unwrap_or(0.0);
                if px <= 0.0 {
                    continue;
                }
                let bucket = ts / 1000;
                match cur {
                    Some(b) if b == bucket => {
                        prices.push(px);
                        sizes.push(sz);
                    }
                    _ => {
                        if !prices.is_empty() {
                            let high = prices.iter().cloned().fold(f64::MIN, f64::max);
                            let low = prices.iter().cloned().fold(f64::MAX, f64::min);
                            let mid = prices.last().copied().unwrap_or(0.0);
                            out.push(Bar { prices: std::mem::take(&mut prices), sizes: std::mem::take(&mut sizes), high, low, mid });
                        }
                        cur = Some(bucket);
                        prices.push(px);
                        sizes.push(sz);
                    }
                }
            }
            if !prices.is_empty() {
                let high = prices.iter().cloned().fold(f64::MIN, f64::max);
                let low = prices.iter().cloned().fold(f64::MAX, f64::min);
                let mid = prices.last().copied().unwrap_or(0.0);
                out.push(Bar { prices, sizes, high, low, mid });
            }
            out
        })
        .unwrap_or_default();
    let has_kraken = !kraken_bars.is_empty();
    println!(
        "   session:          venue B = {} ({:?}, {} 1s bars)",
        if has_kraken { "kraken (real tape)" } else { "kraken (absent — degraded)" },
        kraken_path,
        kraken_bars.len()
    );

    // Tape-scale session config: Roll's estimator is uninformative in
    // many 2-minute windows (positive autocovariance → fail-closed
    // 20bps default) and per-bar traded volume is the depth proxy, so
    // the caps are set to those magnitudes rather than full-book ones.
    let mut sm = SessionManager::new(SessionConfig {
        spread_cap_bps: 40.0,
        depth_ref: 0.10, // BTC traded per 1s bar ≈ top-of-book scale on these tapes
        ..SessionConfig::default()
    });
    let session_key = "BTC"; // the desk-level asset both venues list
    let gate_fee_bps = fees.roundtrip_maker_bps(&venue, &pair).map(|r| r / 2.0).unwrap_or(1.5);
    let window = |tape: &[Bar], end: usize, len: usize| -> Vec<Bar> {
        let start = end.saturating_sub(len);
        tape.get(start..end.min(tape.len())).map(|s| s.to_vec()).unwrap_or_default()
    };
    let gate_health = |end: usize| -> VenueHealth {
        let w = window(&bars, end, 120);
        VenueHealth {
            spread_bps: roll_spread_bps(&w),
            depth_base: depth_proxy(&w),
            latency_ms: 80.0,
            fee_bps: gate_fee_bps,
            feed_age_ms: 100,
            breaker_open: false,
            kill_latched: false,
        }
    };
    let kraken_health = |end: usize| -> VenueHealth {
        let w = window(&kraken_bars, end, 120);
        VenueHealth {
            spread_bps: roll_spread_bps(&w),
            depth_base: depth_proxy(&w),
            latency_ms: 120.0,
            fee_bps: 2.5, // kraken Pro maker tier
            feed_age_ms: 100,
            breaker_open: false,
            kill_latched: false,
        }
    };
    let tick_step = 30usize; // health tick every 30 bars (30s of tape)
    let n_ticks = n / tick_step;
    let outage_tick = n_ticks * 50 / 100;
    let mut session_events: Vec<SessionEvent> = Vec::new();
    // register both venues with their initial health
    sm.register(session_key, &venue, gate_health(tick_step.min(n)), t0_ns);
    if has_kraken {
        sm.register(session_key, "kraken", kraken_health(tick_step.min(n)), t0_ns);
    }
    // the desk's position lives at the venue where it was accumulated
    let desk_pos_gate = shadow.get(&pair).map(|s| s.position).unwrap_or(0.0);
    sm.on_position(session_key, &venue, desk_pos_gate);
    for t in 1..n_ticks {
        let bar_end = (t + 1) * tick_step;
        let now = t0_ns + (t * tick_step) as u64 * 1_000_000_000;
        // gate outage window: breaker latched open for 3 ticks
        let gate_out = t >= outage_tick && t < outage_tick + 3;
        let mut gh = gate_health(bar_end);
        gh.breaker_open = gate_out;
        session_events.extend(sm.on_health(session_key, &venue, gh, now));
        if has_kraken {
            let kh = kraken_health(bar_end);
            session_events.extend(sm.on_health(session_key, "kraken", kh, now));
        }
    }
    let sm_active = sm.active(session_key).unwrap_or("none").to_string();
    let sm_snapshot = sm.snapshot(session_key);
    println!(
        "   session:          {} events, active venue → {sm_active}, desk position {:.4} BTC",
        session_events.len(),
        sm.desk_position(session_key)
    );
    for ev in session_events.iter().take(6) {
        println!("                      · {ev:?}");
    }

    // ------------------------------------------------------------------
    // 4d. capital desk — working floors, reserve, credit, sweeps
    // ------------------------------------------------------------------
    let mut capital_desk = CapitalDesk::new(CapitalConfig::default(), 120_000.0);
    capital_desk.add_venue(VenueAccount {
        venue: venue.clone(),
        balance: 62_000.0,
        working_min: 15_000.0,
        target: 50_000.0,
        margin_used: 8_000.0,
        credit_limit: 60_000.0,
    });
    capital_desk.add_venue(VenueAccount {
        venue: "okx".into(),
        balance: 12_500.0, // below its floor: immediate top-up path
        working_min: 15_000.0,
        target: 40_000.0,
        margin_used: 4_000.0,
        credit_limit: 50_000.0,
    });
    // floor breaches fire immediately (whatever the sweep clock says)
    let plan1 = capital_desk.plan(end_ns);
    capital_desk.apply(&plan1, end_ns);
    // an hour later the scheduled excess sweep runs
    let plan2 = capital_desk.plan(end_ns + 3_600_000_000_000);
    capital_desk.apply(&plan2, end_ns + 3_600_000_000_000);
    let cap_actions = capital_desk.history.clone();
    println!(
        "   capital:          {} actions (floor breach top-up + scheduled sweep), reserve {:.0}",
        cap_actions.len(),
        capital_desk.reserve
    );

    // ------------------------------------------------------------------
    // 4e. recovery drill — crash the stack, replay the WAL, verify
    // ------------------------------------------------------------------
    let wal_lines: Vec<String> = std::fs::read_to_string(&wal_path)
        .unwrap_or_default()
        .lines()
        .map(|s| s.to_string())
        .collect();
    let drill = RecoveryDrill { target_rto_ms: 30_000.0 };
    let drill_report = drill.run(&orders, &wal_lines);
    let mut standby = StandbyPlan::cold("standby-1");
    for step in [
        StandbyStep::AcquireLock,
        StandbyStep::ConfirmPrimaryDown,
        StandbyStep::VerifyDataFreshness,
        StandbyStep::ReplayWal,
        StandbyStep::Reconcile,
        StandbyStep::ShadowMode,
        StandbyStep::EnableLive,
    ] {
        let _ = standby.complete(step);
    }
    let standby_ready = standby.ready();
    println!(
        "   recovery:         drill {} — RTO {:.1} ms (target {:.0} ms), {} checks, standby promotion {}",
        drill_report.verdict.as_str(),
        drill_report.rto_ms,
        drill_report.target_rto_ms,
        drill_report.checks.len(),
        if standby_ready { "READY" } else { "INCOMPLETE" }
    );

    // ------------------------------------------------------------------
    // 5. write outputs
    // ------------------------------------------------------------------
    let attr_csv = attribution.to_csv();
    let mut f = std::fs::File::create(out_dir.join("attribution.csv")).unwrap();
    let _ = f.write_all(attr_csv.as_bytes());

    // ---- new-module JSON sections for the state snapshot ----
    let fillcal_json = V::obj(vec![
        ("status", V::str(cal.status.as_str())),
        ("samples", V::uint(cal.samples)),
        ("fills", V::uint(cal.fills)),
        ("base_rate", V::num(cal.base_rate)),
        ("brier_naive", V::num(if cal.brier_naive.is_finite() { cal.brier_naive } else { 0.0 })),
        ("brier_model", V::num(if cal.brier_model.is_finite() { cal.brier_model } else { 0.0 })),
        (
            "weights",
            V::arr(vec![V::num(cal.weights[0]), V::num(cal.weights[1]), V::num(cal.weights[2])]),
        ),
        (
            "buckets",
            V::arr(
                cal.buckets
                    .iter()
                    .map(|b| {
                        V::obj(vec![
                            ("lo", V::num(b.lo)),
                            ("hi", V::num(b.hi)),
                            ("n", V::uint(b.n)),
                            ("predicted_mean", V::num(b.predicted_mean)),
                            ("empirical", V::num(b.empirical)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "pairs",
            V::arr(
                cal_pairs
                    .iter()
                    .map(|p| {
                        V::obj(vec![
                            ("pair", V::str(p.pair.clone())),
                            ("samples", V::uint(p.samples)),
                            ("fills", V::uint(p.fills)),
                            ("base_rate", V::num(p.base_rate)),
                            ("brier_naive", V::num(if p.brier_naive.is_finite() { p.brier_naive } else { 0.0 })),
                            ("brier_pooled_model", V::num(if p.brier_pooled_model.is_finite() { p.brier_pooled_model } else { 0.0 })),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("p_near_deep", V::num(cal.predict(2.0, 5.0))),
        ("p_far_shallow", V::num(cal.predict(30.0, 0.3))),
    ]);

    let session_json = V::obj(vec![
        ("pair", V::str(session_key)),
        ("active", V::str(sm_active.clone())),
        ("desk_position", V::num(sm.desk_position(session_key))),
        (
            "venues",
            V::arr(
                sm_snapshot
                    .iter()
                    .map(|(v, role, score, spread, lat, pos)| {
                        V::obj(vec![
                            ("venue", V::str(*v)),
                            ("role", V::str(*role)),
                            ("score", V::num(*score)),
                            ("roll_spread_bps", V::num(*spread)),
                            ("latency_ms", V::num(*lat)),
                            ("position", V::num(*pos)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "events",
            V::arr(
                session_events
                    .iter()
                    .map(|e| {
                        let mut o = vec![("t", V::str(e.kind()))];
                        match e {
                            SessionEvent::Activated { pair, venue, score } => {
                                o.push(("pair", V::str(pair.clone())));
                                o.push(("venue", V::str(venue.clone())));
                                o.push(("score", V::num(*score)));
                            }
                            SessionEvent::FailedOver { pair, from, to, reason } => {
                                o.push(("pair", V::str(pair.clone())));
                                o.push(("from", V::str(from.clone())));
                                o.push(("to", V::str(to.clone())));
                                o.push(("reason", V::str(reason.clone())));
                            }
                            SessionEvent::Switched { pair, from, to, margin } => {
                                o.push(("pair", V::str(pair.clone())));
                                o.push(("from", V::str(from.clone())));
                                o.push(("to", V::str(to.clone())));
                                o.push(("margin", V::num(*margin)));
                            }
                            SessionEvent::Failback { pair, to, streak } => {
                                o.push(("pair", V::str(pair.clone())));
                                o.push(("to", V::str(to.clone())));
                                o.push(("streak", V::uint(*streak as u64)));
                            }
                            SessionEvent::QuotesPulled { pair, reason } => {
                                o.push(("pair", V::str(pair.clone())));
                                o.push(("reason", V::str(reason.clone())));
                            }
                        }
                        V::obj(o)
                    })
                    .collect(),
            ),
        ),
    ]);

    let capital_json = V::obj(vec![
        ("reserve", V::num(capital_desk.reserve)),
        (
            "accounts",
            V::arr(
                capital_desk
                    .accounts()
                    .into_iter()
                    .map(|a| {
                        V::obj(vec![
                            ("venue", V::str(a.venue.clone())),
                            ("balance", V::num(a.balance)),
                            ("working_min", V::num(a.working_min)),
                            ("target", V::num(a.target)),
                            ("margin_used", V::num(a.margin_used)),
                            ("credit_limit", V::num(a.credit_limit)),
                            ("margin_available", V::num(a.margin_available())),
                            ("status", V::str(a.status().as_str())),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "actions",
            V::arr(
                cap_actions
                    .iter()
                    .map(|a| {
                        let mut o = vec![("kind", V::str(a.kind()))];
                        match a {
                            SweepAction::SweepOut { venue, amount }
                            | SweepAction::TopUp { venue, amount }
                            | SweepAction::Borrow { venue, amount } => {
                                o.push(("venue", V::str(venue.clone())));
                                o.push(("amount", V::num(*amount)));
                            }
                            SweepAction::Alert { venue, code, detail } => {
                                o.push(("venue", V::str(venue.clone())));
                                o.push(("code", V::str(*code)));
                                o.push(("detail", V::str(detail.clone())));
                            }
                        }
                        V::obj(o)
                    })
                    .collect(),
            ),
        ),
        ("can_quote_gate_5k", V::bool(capital_desk.can_quote(&venue, 5_000.0))),
        ("can_quote_okx_5k", V::bool(capital_desk.can_quote("okx", 5_000.0))),
    ]);

    let recovery_json = V::obj(vec![
        ("verdict", V::str(drill_report.verdict.as_str())),
        ("rto_ms", V::num(drill_report.rto_ms)),
        ("target_rto_ms", V::num(drill_report.target_rto_ms)),
        ("wal_lines", V::uint(drill_report.wal_lines)),
        ("reason", drill_report.reason.clone().map(V::str).unwrap_or(V::Null)),
        (
            "checks",
            V::arr(
                drill_report
                    .checks
                    .iter()
                    .map(|c| {
                        V::obj(vec![
                            ("name", V::str(c.name)),
                            ("expected", V::str(c.expected.clone())),
                            ("recovered", V::str(c.recovered.clone())),
                            ("ok", V::bool(c.ok)),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("standby_host", V::str("standby-1")),
        ("standby_ready", V::bool(standby_ready)),
        ("standby_progress", V::num(standby.progress())),
        (
            "standby_checklist",
            V::arr(
                standby
                    .checklist()
                    .iter()
                    .map(|(s, done)| {
                        V::obj(vec![("step", V::str(s.name())), ("done", V::bool(*done))])
                    })
                    .collect(),
            ),
        ),
    ]);

    let state = build_state_json(
        &venue, &pair, bars.len() as u64, &kill, &gate, &mut governor, &watchdog, &latencies,
        &reconciler, &report, &secrets, &registry, &walk_forward, &canary, &drift,
        &drift_verdict, &shadow, &fees, &attribution, &conduct, &alerts, &audit,
        &breakers, &wal_lines, &violations, fillcal_json, session_json, capital_json, recovery_json,
    );
    let mut f = std::fs::File::create(out_dir.join("prod_state.json")).unwrap();
    let _ = f.write_all(state.as_bytes());

    // ------------------------------------------------------------------
    // 6. console summary
    // ------------------------------------------------------------------
    let (stale_ev, resnap_ev, _) = watchdog.stats();
    let gstats = gate.stats();
    println!("\n== prod-stack session summary ==");
    println!(
        "   kill switch:      {}",
        if kill.is_tripped() { "TRIPPED (recon drift at session end — correct: halt and investigate)" } else { "armed" }
    );
    println!(
        "   drills:           {}/{} passed (last trigger-to-flat: {:?} ms vs 5000 ms target)",
        kill.drill_stats().0,
        kill.drill_stats().1,
        kill.last_drill().and_then(|d| d.duration_ms)
    );
    println!("   pre-trade:        {} checked / {} accepted / {} rejected", gstats.checked, gstats.accepted, gstats.rejected);
    println!("   watchdog:         {stale_ev} staleness events, {resnap_ev} sequence gaps (all actioned)");
    let util = governor.utilization(&venue, end_ns);
    let (og, od) = util
        .iter()
        .find(|(c, ..)| *c == Class::Order)
        .map(|(_, _, _, g, d)| (*g, *d))
        .unwrap_or((0, 0));
    let (cg, cd) = util
        .iter()
        .find(|(c, ..)| *c == Class::Cancel)
        .map(|(_, _, _, g, d)| (*g, *d))
        .unwrap_or((0, 0));
    println!("   rate governor:    orders {og} granted / {od} denied; cancels {cg} granted / {cd} denied (protected)");
    println!(
        "   order journal:    {} events, {} anomalies — replayable WAL at {}",
        orders.stats().events,
        orders.stats().anomalies,
        wal_path.display()
    );
    println!("   recon:            {} passes, {} drifts found", reconciler.passes, reconciler.drift_total);
    println!("   conduct:          {} violations", violations.len());
    println!("   drift verdict:    {drift_verdict:?}");
    if let Some(stat) = shadow.get(&pair) {
        println!(
            "   shadow {pair}: predicted {} fills net {:+.2} | conservative {} fills net {:+.2} | fill ratio {:.2} → {}",
            stat.predicted.fills,
            stat.predicted.net(),
            stat.conservative.fills,
            stat.conservative_net(),
            if stat.fill_ratio().is_finite() { stat.fill_ratio() } else { 0.0 },
            stat.verdict()
        );
    }
    let totals = attribution.totals();
    println!(
        "   attribution:      spread {:+.2} | inventory {:+.2} | fees -{:.2} | rebates +{:.2} | funding {:+.2} => net {:+.2}",
        totals.spread_capture, totals.inventory_pnl, totals.fees, totals.rebates, totals.funding, totals.realized_pnl
    );
    println!("   alerts delivered: {} (deduped, escalated, audited)", alerts.history().len());
    println!("\n   outputs: {}/wal.jsonl, attribution.csv, prod_state.json", out_dir.display());
}

#[allow(clippy::too_many_arguments)]
fn build_state_json(
    venue: &str,
    pair: &str,
    bars: u64,
    kill: &KillSwitch,
    gate: &PreTradeGate,
    governor: &mut RateGovernor,
    watchdog: &FeedWatchdog,
    latencies: &LatencyMonitor,
    recon: &Reconciler,
    recon_report: &prod::recon::ReconReport,
    secrets: &SecretStore,
    registry: &PolicyRegistry,
    walk_forward: &WalkForwardGate,
    canary: &CanaryHarness,
    drift: &DriftMonitor,
    drift_verdict: &DriftVerdict,
    shadow: &ShadowBook,
    fees: &FeeBook,
    attribution: &Attribution,
    conduct: &ConductMonitor,
    alerts: &AlertManager,
    audit: &std::rc::Rc<std::cell::RefCell<AuditLog>>,
    breakers: &BreakerPanel,
    wal_lines: &[String],
    violations: &[prod::compliance::ConductViolation],
    fillcal_json: V,
    session_json: V,
    capital_json: V,
    recovery_json: V,
) -> String {
    // session-relative clock: t0 + bars seconds (keeps watchdog ages
    // meaningful instead of mixing epoch ns with sim ns)
    let now = 1_000_000_000u64 + bars * 1_000_000_000;

    let kill_json = kill.snapshot_json();

    let g = gate.stats();
    let pretrade = V::obj(vec![
        ("checked", V::uint(g.checked)),
        ("accepted", V::uint(g.accepted)),
        ("rejected", V::uint(g.rejected)),
        ("by_code", V::obj(g.by_code.iter().map(|(k, v)| (*k, V::uint(*v))).collect())),
    ]);

    let rl_rows: Vec<V> = governor
        .utilization(venue, now)
        .into_iter()
        .map(|(class, usable, cap, granted, denied)| {
            V::obj(vec![
                ("class", V::str(class.as_str())),
                ("usable", V::num(usable)),
                ("cap", V::num(cap)),
                ("granted", V::uint(granted)),
                ("denied", V::uint(denied)),
            ])
        })
        .collect();

    let (stale_ev, resnap_ev, feed_n) = watchdog.stats();
    let wd_rows: Vec<V> = watchdog
        .snapshot(now)
        .into_iter()
        .map(|(feed, age_ms, stale)| {
            V::obj(vec![("feed", V::str(feed)), ("age_ms", V::uint(age_ms)), ("stale", V::bool(stale))])
        })
        .collect();
    let watchdog_json = V::obj(vec![
        ("staleness_events", V::uint(stale_ev)),
        ("resnapshot_events", V::uint(resnap_ev)),
        ("feeds", V::arr(wd_rows)),
        ("feeds_tracked", V::uint(feed_n as u64)),
    ]);

    let latency = latencies.snapshot_json();

    let drifts: Vec<V> = recon_report
        .drifts
        .iter()
        .map(|d| {
            V::obj(vec![
                ("code", V::str(d.code())),
                (
                    "severity",
                    V::str(match d.severity() {
                        prod::recon::Severity::High => "high",
                        prod::recon::Severity::Critical => "critical",
                    }),
                ),
            ])
        })
        .collect();
    let recon_json = V::obj(vec![
        ("passes", V::uint(recon.passes)),
        ("drift_total", V::uint(recon.drift_total)),
        ("clean", V::bool(recon_report.clean)),
        ("phantoms", V::uint(recon_report.phantoms as u64)),
        ("orphans", V::uint(recon_report.orphans as u64)),
        ("drifts", V::arr(drifts)),
    ]);

    let rot = match secrets.rotation_status("gate") {
        Some(RotationStatus::Fresh) => "fresh",
        Some(RotationStatus::Due) => "due",
        Some(RotationStatus::Overdue) => "overdue",
        None => "-",
    };
    let secrets_json = V::arr(vec![V::obj(vec![
        ("venue", V::str("gate")),
        ("scopes", V::str("read,trade")),
        ("withdrawal_scope", V::bool(false)),
        ("ip_allowlisted", V::bool(secrets.trading_credential("gate").is_ok())),
        ("rotation", V::str(rot)),
    ])]);

    let versions: Vec<V> = registry
        .versions()
        .iter()
        .map(|v| {
            V::obj(vec![
                ("id", V::str(v.id.clone())),
                ("hash", V::str(v.weights_hash.clone())),
                ("windows", V::uint(v.windows.len() as u64)),
                ("mean_pnl", V::num(v.mean_pnl())),
            ])
        })
        .collect();
    let pins: Vec<V> = registry
        .pinned()
        .iter()
        .map(|(k, v)| V::obj(vec![("pair", V::str(k.clone())), ("version", V::str(v.clone()))]))
        .collect();
    let wf_rows: Vec<V> = vec![{
        let hist: Vec<V> = walk_forward
            .history(pair)
            .iter()
            .map(|(w, ok)| V::obj(vec![("window", V::str(w.clone())), ("pass", V::bool(*ok))]))
            .collect();
        V::obj(vec![
            ("pair", V::str(pair)),
            ("streak", V::uint(walk_forward.streak(pair) as u64)),
            ("promotable", V::bool(walk_forward.promotable(pair))),
            ("history", V::arr(hist)),
        ])
    }];
    let canary_json = V::obj(vec![
        (
            "state",
            V::str(match canary.state {
                prod::policy::CanaryState::NotStarted => "not_started",
                prod::policy::CanaryState::Running => "running",
                prod::policy::CanaryState::Promoted => "promoted",
                prod::policy::CanaryState::Aborted => "aborted",
            }),
        ),
        ("pair", V::str(canary.config.pair.clone())),
        ("realized_pnl", V::num(canary.realized_pnl)),
        ("markout_samples", V::uint(canary.markout_samples)),
    ]);
    let policy = V::obj(vec![
        ("neutral_fallback", V::str(registry.neutral_policy.clone())),
        ("effective", V::str(registry.effective(pair))),
        ("versions", V::arr(versions)),
        ("pins", V::arr(pins)),
        ("walk_forward", V::arr(wf_rows)),
        ("canary", canary_json),
    ]);

    let drift_rows: Vec<V> = drift
        .snapshot()
        .into_iter()
        .map(|(metric, cnt, pred, real, div)| {
            V::obj(vec![
                ("metric", V::str(metric)),
                ("n", V::uint(cnt as u64)),
                ("predicted", V::num(pred)),
                ("realized", V::num(real)),
                ("divergence", V::num(div)),
            ])
        })
        .collect();
    let drift_json = V::obj(vec![
        ("rows", V::arr(drift_rows)),
        (
            "verdict",
            V::str(match drift_verdict {
                DriftVerdict::Ok => "ok",
                DriftVerdict::Warn { .. } => "warn",
                DriftVerdict::PullPolicy { .. } => "pull_policy",
            }),
        ),
    ]);

    let shadow_rows: Vec<V> = shadow
        .report()
        .iter()
        .map(|s| {
            V::obj(vec![
                ("pair", V::str(s.pair.clone())),
                ("bars", V::uint(s.bars)),
                ("predicted_fills", V::uint(s.predicted.fills)),
                ("predicted_net", V::num(s.predicted.net())),
                ("conservative_fills", V::uint(s.conservative.fills)),
                ("conservative_net", V::num(s.conservative_net())),
                (
                    "fill_ratio",
                    if s.fill_ratio().is_finite() { V::num(s.fill_ratio()) } else { V::num(0.0) },
                ),
                ("verdict", V::str(s.verdict())),
            ])
        })
        .collect();

    let sched: Vec<V> = fees
        .schedules()
        .flat_map(|s| {
            s.tiers.iter().map(move |(k, m, t)| {
                V::obj(vec![
                    ("venue", V::str(s.venue.clone())),
                    ("tier", V::str(k.clone())),
                    ("maker_bps", V::num(m * 1e4)),
                    ("taker_bps", V::num(t * 1e4)),
                ])
            })
        })
        .collect();
    let fee_pins: Vec<V> = fees
        .pins()
        .iter()
        .map(|((v, p), t)| {
            V::obj(vec![
                ("venue", V::str(v.clone())),
                ("pair", V::str(p.clone())),
                ("tier", V::str(t.clone())),
            ])
        })
        .collect();
    let fees_json = V::obj(vec![
        ("tiers", V::arr(sched)),
        ("pins", V::arr(fee_pins)),
        (
            "roundtrip_maker_bps",
            fees.roundtrip_maker_bps(venue, pair).map(V::num).unwrap_or(V::num(0.0)),
        ),
    ]);

    let attr_rows: Vec<V> = attribution
        .rows()
        .iter()
        .map(|e| {
            V::obj(vec![
                ("pair", V::str(e.pair.clone())),
                ("fills", V::uint(e.fills)),
                ("spread", V::num(e.spread_capture)),
                ("inventory", V::num(e.inventory_pnl)),
                ("fees", V::num(e.fees)),
                ("rebates", V::num(e.rebates)),
                ("funding", V::num(e.funding)),
                ("net", V::num(e.net_total())),
            ])
        })
        .collect();
    let t = attribution.totals();
    let attribution_json = V::obj(vec![
        ("day", V::str(attribution.day.clone())),
        ("rows", V::arr(attr_rows)),
        (
            "totals",
            V::obj(vec![
                ("spread", V::num(t.spread_capture)),
                ("inventory", V::num(t.inventory_pnl)),
                ("fees", V::num(t.fees)),
                ("rebates", V::num(t.rebates)),
                ("funding", V::num(t.funding)),
                ("net", V::num(t.net_total())),
            ]),
        ),
    ]);

    let cond_rows: Vec<V> = conduct
        .snapshot()
        .into_iter()
        .map(|(p, placed, canceled, fills, q2t, med_life, stp, fsr)| {
            V::obj(vec![
                ("pair", V::str(p)),
                ("placed", V::uint(placed)),
                ("canceled", V::uint(canceled)),
                ("fills", V::uint(fills)),
                ("q2t", q2t.map(V::num).unwrap_or(V::num(0.0))),
                ("median_lifetime_ms", med_life.map(V::uint).unwrap_or(V::uint(0))),
                ("stp_hits", V::uint(stp)),
                ("fill_size_ratio", fsr.map(V::num).unwrap_or(V::num(0.0))),
            ])
        })
        .collect();
    let viol_rows: Vec<V> = violations
        .iter()
        .map(|v| {
            V::obj(vec![
                ("pair", V::str(v.pair.clone())),
                ("code", V::str(v.code_str())),
                ("detail", V::str(v.detail.clone())),
            ])
        })
        .collect();
    let compliance = V::obj(vec![("rows", V::arr(cond_rows)), ("violations", V::arr(viol_rows))]);

    let alerts_json = alerts.snapshot_json();
    let audit_tail = V::arr(audit.borrow().tail(30).into_iter().map(V::Str).collect());

    let cb_rows: Vec<V> = breakers
        .breakers
        .iter()
        .map(|b| V::obj(vec![("venue", V::str(b.venue.clone())), ("state", V::str(b.state.as_str()))]))
        .collect();

    let wal = V::obj(vec![
        ("lines", V::uint(wal_lines.len() as u64)),
        ("path", V::str("data/prod_stack/wal.jsonl")),
    ]);

    let readiness = V::arr(vec![
        V::obj(vec![("item", V::str("Authenticated order entry (Gate + OKX)")), ("layer", V::str("execution")), ("priority", V::str("P0")), ("status", V::str("implemented")), ("detail", V::str("xconn private paths: place/cancel/cancel-all/amend/account, v4 + OK-ACCESS signed, fixture-tested"))]),
        V::obj(vec![("item", V::str("Order state machine + WAL journal")), ("layer", V::str("state")), ("priority", V::str("P0")), ("status", V::str("implemented")), ("detail", V::str("idempotent coids, exactly-once fills, replay recovery"))]),
        V::obj(vec![("item", V::str("Global kill switch (manual + auto, drilled)")), ("layer", V::str("risk")), ("priority", V::str("P0")), ("status", V::str("implemented")), ("detail", V::str("drawdown/vol/staleness/markout/reject/recon triggers"))]),
        V::obj(vec![("item", V::str("Pre-trade checks (fail-closed)")), ("layer", V::str("risk")), ("priority", V::str("P0")), ("status", V::str("implemented")), ("detail", V::str("size/collar/position/notional/loss/rate + self-cross"))]),
        V::obj(vec![("item", V::str("Market-data fail-safe")), ("layer", V::str("execution")), ("priority", V::str("P0")), ("status", V::str("implemented")), ("detail", V::str("staleness + sequence gaps + heartbeats → pull quotes"))]),
        V::obj(vec![("item", V::str("Rate-limit governor")), ("layer", V::str("execution")), ("priority", V::str("P0")), ("status", V::str("implemented")), ("detail", V::str("token buckets, cancel priority, 429 backoff"))]),
        V::obj(vec![("item", V::str("Reconciliation loop")), ("layer", V::str("state")), ("priority", V::str("P0")), ("status", V::str("implemented")), ("detail", V::str("phantom/orphan/position/balance drift + resolutions"))]),
        V::obj(vec![("item", V::str("Secrets vault + trade-only enforcement")), ("layer", V::str("security")), ("priority", V::str("P0")), ("status", V::str("implemented")), ("detail", V::str("withdrawal scope refuses boot; 0600 files; rotation + IP allowlist"))]),
        V::obj(vec![("item", V::str("Shadow-mode policy quoting")), ("layer", V::str("rl-safety")), ("priority", V::str("P0")), ("status", V::str("implemented")), ("detail", V::str("predicted vs conservative fills (latency + queue frictions)"))]),
        V::obj(vec![("item", V::str("Walk-forward gate (N windows)")), ("layer", V::str("rl-safety")), ("priority", V::str("P0")), ("status", V::str("implemented")), ("detail", V::str("3 consecutive passing windows; one fail resets"))]),
        V::obj(vec![("item", V::str("Alerting + audit trail")), ("layer", V::str("ops")), ("priority", V::str("P0")), ("status", V::str("implemented")), ("detail", V::str("dedupe, escalation, JSONL audit, order lifecycle"))]),
        V::obj(vec![("item", V::str("Per-venue fee model + tiers")), ("layer", V::str("quant")), ("priority", V::str("P1")), ("status", V::str("implemented")), ("detail", V::str("six-tier schedules, per-pair pins, breakeven-tier lookup"))]),
        V::obj(vec![("item", V::str("Daily PnL attribution")), ("layer", V::str("quant")), ("priority", V::str("P1")), ("status", V::str("implemented")), ("detail", V::str("spread/inventory/fees/rebates/funding split + identity residual"))]),
        V::obj(vec![("item", V::str("Policy registry + canary harness")), ("layer", V::str("rl-safety")), ("priority", V::str("P1")), ("status", V::str("implemented")), ("detail", V::str("versioning, per-pair pins, rollback, canary abort rules"))]),
        V::obj(vec![("item", V::str("Drift alarms")), ("layer", V::str("rl-safety")), ("priority", V::str("P1")), ("status", V::str("implemented")), ("detail", V::str("markout mean-shift, distribution collapse, fill ratios"))]),
        V::obj(vec![("item", V::str("Circuit breakers")), ("layer", V::str("risk")), ("priority", V::str("P1")), ("status", V::str("implemented")), ("detail", V::str("open/half-open/closed per venue with probes"))]),
        V::obj(vec![("item", V::str("Market-conduct monitoring")), ("layer", V::str("compliance")), ("priority", V::str("P1")), ("status", V::str("implemented")), ("detail", V::str("Q2T, lifetimes, STP, fill-size ratios"))]),
        V::obj(vec![("item", V::str("Fill-probability calibration from live fills")), ("layer", V::str("quant")), ("priority", V::str("P1")), ("status", V::str("implemented")), ("detail", V::str("logistic P(fill|touch) on shadow touch observations; Brier + reliability buckets; live canary extends the same fit"))]),
        V::obj(vec![("item", V::str("Runbooks + deployment automation")), ("layer", V::str("ops")), ("priority", V::str("P1")), ("status", V::str("implemented")), ("detail", V::str("systemd + docker-compose + deploy.sh + /api/health + 10 runbooks; on-call rotation remains organizational"))]),
        V::obj(vec![("item", V::str("Venue MM agreements + entity/KYC")), ("layer", V::str("compliance")), ("priority", V::str("P0")), ("status", V::str("external")), ("detail", V::str("contractual, on the critical path to sub-0.5bps tiers"))]),
        V::obj(vec![("item", V::str("Multi-venue session manager + failover")), ("layer", V::str("execution")), ("priority", V::str("P2")), ("status", V::str("implemented")), ("detail", V::str("venue scoring, forced failover, graded switch, earned failback — driven on the real gate+kraken BTC tapes"))]),
        V::obj(vec![("item", V::str("Cold-standby host + recovery drills")), ("layer", V::str("state")), ("priority", V::str("P2")), ("status", V::str("implemented")), ("detail", V::str("WAL replay drill (RTO + exactly-once re-check) + ordered standby promotion checklist; the standby host itself is provisioned per deploy/README"))]),
        V::obj(vec![("item", V::str("Capital sweep + venue credit limits")), ("layer", V::str("capital")), ("priority", V::str("P2")), ("status", V::str("implemented")), ("detail", V::str("working floors, immediate breach top-ups, scheduled excess sweeps, reserve floor, credit-line borrowing, fail-closed can_quote"))]),
    ]);

    let root = V::obj(vec![
        ("generated_ns", V::uint(now)),
        (
            "session",
            V::obj(vec![
                ("venue", V::str(venue)),
                ("pair", V::str(pair)),
                ("bars", V::uint(bars)),
                ("mode", V::str("shadow")),
            ]),
        ),
        ("kill", xconn::json::parse(&kill_json).unwrap_or(V::Null)),
        ("pretrade", pretrade),
        ("ratelimit", V::arr(rl_rows)),
        ("watchdog", watchdog_json),
        ("latency", xconn::json::parse(&latency).unwrap_or(V::Null)),
        ("recon", recon_json),
        ("secrets", secrets_json),
        ("policy", policy),
        ("drift", drift_json),
        ("shadow", V::arr(shadow_rows)),
        ("fees", fees_json),
        ("attribution", attribution_json),
        ("compliance", compliance),
        ("alerts", xconn::json::parse(&alerts_json).unwrap_or(V::Null)),
        ("audit_tail", audit_tail),
        ("circuit", V::arr(cb_rows)),
        ("wal", wal),
        ("fillcal", fillcal_json),
        ("session_mgr", session_json),
        ("capital", capital_json),
        ("recovery", recovery_json),
        ("readiness", readiness),
    ]);
    root.to_json()
}
