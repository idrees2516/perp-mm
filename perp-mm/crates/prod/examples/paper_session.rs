//! # paper-session — the phase-1 engine loop
//!
//! Runs [`prod::paper::PaperSession`] over the newest captured tape
//! (sim executor by default; the real OKX demo venue when
//! `OKX_API_KEY`/`OKX_API_SECRET`/`OKX_API_PASSPHRASE` are set —
//! trade-only scope, the demo header wired through xconn) and writes
//! `data/prod_stack/session.json` for the web terminal + health
//! endpoint. This is the binary the systemd engine service runs.
//!
//! FEE-TIER AWARE (v0.10): the session reads `data/prod_stack/
//! tier_pins.json` (written by the `tier_pins` example from the
//! latest pairs sweep) and applies the tape pair's pin —
//! * QUOTE  → fee gate at the desk tier (1.5 bps maker).
//! * PIN    → fee gate at the pinned tier (e.g. vip2 0.5 bps); the
//!            sim charges that fee, so the PnL is the pinned-tier PnL.
//! * WITHDRAW → observe-only: bars still flow (kill checks, watchdog,
//!            attribution stay live) but NO quotes are placed — the
//!            sweep says no tier clears this pair.
//! No pins file → desk tier + gate (fail-closed default).
//!
//! Loop discipline: one pass over the tape per cycle, a kill drill
//! every `--drill-every` cycles, reconciliation against the executor
//! every cycle, WAL snapshot every cycle. Fail-closed: any cycle
//! error keeps the PREVIOUS session.json (a stale snapshot is a
//! health signal, not something to paper over).
//!
//! Run: `cargo run --release -p prod --example paper_session [-- <tape.json> <outdir>]`

use prod::paper::{
    FeeGateConfig, OkxDemoExecutor, PaperExecutor, PaperSession, PaperSessionConfig,
    SimConfig, SimExecutor,
};

/// The pin record for one (venue, pair) from tier_pins.json.
struct TierPin {
    action: String,
    pin: String,
    maker_bps: f64,
    reason: String,
}

fn static_tier(key: &str) -> &'static str {
    match key {
        "vip1" => "vip1",
        "vip2" => "vip2",
        "vip3" => "vip3",
        "zero" => "zero",
        "rebate" => "rebate",
        // venue-native ladders (v0.12): lighter + hyperliquid keys
        // map onto the nearest study tier so the fee gate still reads
        // a sane maker rate — the pin_maker_bps value is what the
        // session actually trades at (the static map is only the
        // FeeBook tier label)
        "standard" => "zero",     // lighter Standard Account: 0/0
        "premium" => "vip3",      // lighter opt-in premium accounts
        "wood" => "desk",         // hyperliquid 1.5 bps = the desk tier
        "bronze" => "vip1",       // 1.2 bps
        "silver" => "vip1",       // 0.8 bps
        "gold" => "vip2",         // 0.4 bps
        "platinum" => "zero",     // 0.0 bps
        "diamond" => "zero",
        "base_rate" => "zero",
        "mm_rebate1" => "rebate", // −0.1 bps
        "mm_rebate2" => "rebate",
        "mm_rebate3" => "rebate", // −0.3 bps
        _ => "desk",
    }
}

/// Look up the tape pair's pin in data/prod_stack/tier_pins.json.
fn load_tier_pin(data_dir: &str, venue: &str, pair: &str) -> Option<TierPin> {
    let raw = std::fs::read_to_string(format!("{data_dir}/prod_stack/tier_pins.json")).ok()?;
    let v = xconn::json::parse(&raw).ok()?;
    let key = format!("{venue}__{pair}");
    let entry = v.get("pairs")?.get(&key)?;
    Some(TierPin {
        action: entry.get("action")?.as_str()?.to_string(),
        pin: entry.get("pin")?.as_str()?.to_string(),
        maker_bps: entry.get("pin_maker_bps")?.as_f64()?,
        reason: entry.get("reason")?.as_str()?.to_string(),
    })
}

fn newest_tape(data_dir: &str) -> Option<String> {
    let dir = std::path::PathBuf::from(data_dir);
    let mut best: Option<(std::time::SystemTime, String)> = None;
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !name.ends_with(".json") || !name.contains("__") {
            continue;
        }
        let mtime = entry
            .metadata()
            .ok()
            .and_then(|m| m.modified().ok())
            .unwrap_or(std::time::UNIX_EPOCH);
        if best.as_ref().map(|(t, _)| mtime > *t).unwrap_or(true) {
            best = Some((mtime, entry.path().to_string_lossy().to_string()));
        }
    }
    best.map(|(_, p)| p)
}

/// Aggregate a captured tape into 1s bars: (mid, low, high, volume, avg).
fn load_bars(path: &str) -> Vec<(f64, f64, f64, f64, f64)> {
    let raw = std::fs::read_to_string(path).expect("tape file");
    let tape = xconn::json::parse(&raw).expect("tape json");
    let trades = tape.get("trades").and_then(|t| t.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
    let mut out: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    let mut cur: Option<u64> = None;
    let mut prices: Vec<f64> = Vec::new();
    let mut sizes: Vec<f64> = Vec::new();
    let flush = |prices: &mut Vec<f64>, sizes: &mut Vec<f64>, out: &mut Vec<(f64, f64, f64, f64, f64)>| {
        if prices.is_empty() {
            return;
        }
        let high = prices.iter().cloned().fold(f64::MIN, f64::max);
        let low = prices.iter().cloned().fold(f64::MAX, f64::min);
        let mid = prices.last().copied().unwrap_or(0.0);
        let volume: f64 = sizes.iter().sum();
        let avg = if sizes.is_empty() { 0.0 } else { volume / sizes.len() as f64 };
        out.push((mid, low, high, volume, avg));
        prices.clear();
        sizes.clear();
    };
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
                flush(&mut prices, &mut sizes, &mut out);
                cur = Some(bucket);
                prices.push(px);
                sizes.push(sz);
            }
        }
    }
    flush(&mut prices, &mut sizes, &mut out);
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data_dir = "data";
    let tape_path = args
        .get(1)
        .cloned()
        .or_else(|| newest_tape(&format!("{data_dir}/live_pairs")))
        .unwrap_or_else(|| format!("{data_dir}/live_pairs/gate__BTC_USDT.json"));
    let out_dir = std::path::PathBuf::from(
        args.get(2).cloned().unwrap_or_else(|| format!("{data_dir}/prod_stack")),
    );
    std::fs::create_dir_all(&out_dir).unwrap();

    // venue + pair from the tape filename: <venue>__<PAIR>.json
    let fname = std::path::Path::new(&tape_path)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "gate__BTC_USDT".to_string());
    let (tape_venue, tape_pair) = match fname.split_once("__") {
        Some((v, p)) => (v.to_string(), p.to_string()),
        None => ("gate".to_string(), "BTC_USDT".to_string()),
    };

    // tier pin for this pair (None = no pins file → desk-tier default)
    let pin = load_tier_pin(data_dir, &tape_venue, &tape_pair);
    let observe_only = matches!(pin.as_ref().map(|p| p.action.as_str()), Some("WITHDRAW"));
    let (fee_bps, fee_tier, pin_note) = match &pin {
        Some(p) if p.action == "QUOTE" || p.action == "PIN" => {
            (p.maker_bps.max(0.0), static_tier(&p.pin), p.reason.clone())
        }
        Some(p) => (1.5, "desk", p.reason.clone()), // WITHDRAW — fee irrelevant, not quoting
        None => (1.5, "desk", "no tier_pins.json — desk tier + fee gate (fail-closed)".to_string()),
    };
    if let Some(p) = &pin {
        println!("   tier pin:  {} → {} ({})", p.action, p.pin, p.reason);
    } else {
        println!("   tier pin:  {pin_note}");
    }

    // executor: OKX demo when demo keys exist, sim otherwise
    let okx_env = std::env::var("OKX_API_KEY").is_ok()
        && std::env::var("OKX_API_SECRET").is_ok()
        && std::env::var("OKX_API_PASSPHRASE").is_ok();
    let (venue, executor): (&str, Box<dyn PaperExecutor>) = if okx_env {
        println!("== paper-session: OKX DEMO executor (x-simulated-trading)");
        ("okx-demo", Box::new(OkxDemoExecutor::from_env("BTC-USDT").expect("okx demo creds")))
    } else {
        println!("== paper-session: sim executor (set OKX_API_KEY/SECRET/PASSPHRASE for the real demo venue)");
        ("sim", Box::new(SimExecutor::new(SimConfig { fee_bps, ..SimConfig::default() })))
    };

    let bars = load_bars(&tape_path);
    println!("   tape: {tape_path} ({} 1s bars) — {tape_venue} {tape_pair}", bars.len());
    if observe_only {
        println!("   mode:      OBSERVE-ONLY (WITHDRAW pin — no quotes this cycle)");
    }

    // instrument-appropriate limits: the defaults are BTC-scale
    // (max_order_size 5.0); a 50-quote on a $0.2 DOGE tape needs 250
    // units. Scale everything from the first bar's price.
    let price_ref = bars.first().map(|b| b.0).filter(|p| *p > 0.0).unwrap_or(50_000.0);
    let unit_size = 50.0 / price_ref; // one level's notional in base units
    let max_pos_units = 20.0 * unit_size;
    let limits = prod::pretrade::PreTradeLimits {
        max_order_size: 2.0 * unit_size,
        max_position: max_pos_units,
        max_order_notional: 250_000.0,
        max_venue_notional: 2_000_000.0,
        session_loss_floor: -10_000.0,
        max_orders_per_min: 300,
        ..prod::pretrade::PreTradeLimits::default()
    };

    let mut session = PaperSession::new(
        PaperSessionConfig {
            venue: venue.to_string(),
            pair: format!("{tape_venue}_{tape_pair}"),
            max_position: max_pos_units,
            pretrade: limits,
            // observe-only pairs: an unreachable fee gate refuses every
            // level (finite sentinel — JSON-safe in the snapshot)
            fee_gate: Some(if observe_only {
                FeeGateConfig { maker_fee_bps: 1.0e9, min_edge_mult: 1.0, tier: "withdrawn" }
            } else {
                FeeGateConfig { maker_fee_bps: fee_bps, min_edge_mult: 1.25, tier: fee_tier }
            }),
            ladder: prod::paper::LadderConfig {
                d0_bps: 1.0,  // the shadow-study geometry (0.5–1bps), not the wide default
                step_bps: 1.0,
                levels: 2,
                ..prod::paper::LadderConfig::default()
            },
            ..PaperSessionConfig::default()
        },
        executor,
        1_000_000_000,
    );

    let mut noop = |_s: &PaperSession, _e: &str| {};
    let mut t_ns: u64 = 1_000_000_000;
    for (mid, low, high, volume, avg) in &bars {
        let bar = prod::paper::SimBar { mid: *mid, low: *low, high: *high, volume: *volume, avg_trade: *avg };
        session.on_bar(&bar, t_ns, &mut noop);
        t_ns += 1_000_000_000;
    }

    // end-of-cycle: kill drill through the real executor path
    let (drill_ms, drill_pass) = session.run_kill_drill(t_ns);
    // reconciliation snapshot: venue truth vs the local book of record
    let view = session.exchange_view();
    let open_on_venue = view.open_orders.len();
    let local_open = session.om.open_orders().len();

    // mark the open inventory + any still-parked fills at the last
    // mid so the attribution is complete before the snapshot is taken
    session.finalize_attribution();

    let snapshot = session.snapshot_json(t_ns);
    // enrich with the drill + recon + tier-pin facts (parse-modify-write on our own JSON)
    let mut v = xconn::json::parse(&snapshot).expect("session json");
    if let xconn::json::Value::Obj(fields) = &mut v {
        use xconn::json::Value as V;
        fields.push(("drill_ms".to_string(), V::uint(drill_ms)));
        fields.push(("drill_pass".to_string(), V::bool(drill_pass)));
        fields.push(("recon_open_venue".to_string(), V::uint(open_on_venue as u64)));
        fields.push(("recon_open_local".to_string(), V::uint(local_open as u64)));
        fields.push(("recon_match".to_string(), V::bool(open_on_venue == local_open)));
        fields.push(("tier_pin".to_string(), V::obj(vec![
            ("action", V::str(pin.as_ref().map(|p| p.action.as_str()).unwrap_or("NONE"))),
            ("pin", V::str(pin.as_ref().map(|p| p.pin.as_str()).unwrap_or("desk"))),
            ("maker_fee_bps", V::num(fee_bps)),
            ("observe_only", V::bool(observe_only)),
            ("reason", V::str(&pin_note)),
        ])));
    }
    let out_path = out_dir.join("session.json");
    std::fs::write(&out_path, v.to_json()).expect("write session.json");
    // the PnL decomposition as CSV too (attribution: spread vs fees vs
    // inventory vs funding — the "why are we losing" answer, per cycle)
    let (atr_spread, atr_fees, atr_inv, atr_funding, atr_net) = {
        let t = session.attribution.totals();
        (t.spread_capture, t.fees, t.inventory_pnl, t.funding, t.net_total())
    };
    let atr_csv = session.attribution.to_csv();
    std::fs::write(out_dir.join("attribution.csv"), atr_csv).expect("write attribution.csv");

    let s = session.stats();
    println!(
        "   cycle done: mode {} | bars {} | quotes {} (fee-gate skips {}) | fills {} | position {:.6} | pnl {:+.4} (fees -{:.4})",
        session.mode().as_str(),
        s.bars,
        s.quotes_placed,
        s.fee_gate_skips,
        s.fills,
        s.position,
        s.realized_pnl + s.unrealized_pnl,
        s.fees_paid,
    );
    let t = (atr_spread, atr_fees, atr_inv, atr_funding, atr_net);
    println!(
        "   attribution: spread {:+.4} | fees -{:.4} | inventory {:+.4} | funding {:+.4} | net {:+.4}",
        t.0, t.1, t.2, t.3, t.4,
    );
    println!("   kill drill: {drill_ms} ms ({})", if drill_pass { "PASS" } else { "FAIL" });
    println!("   recon:      venue {open_on_venue} open vs local {local_open} open → {}", if open_on_venue == local_open { "match" } else { "DRIFT" });
    println!("   output:     {}", out_path.display());
}
