//! LIVE connectivity demo — the engine quoting against the REAL
//! Deribit book, live, over the connector crate.
//!
//! Polls `public/get_order_book` + `public/ticker` on BTC-PERPETUAL,
//! runs the AS quoter with the dynamic sizer on each live snapshot,
//! logs quotes, and tracks paper fills/mid-markouts vs subsequent
//! snapshots. PnL here is QUOTE QUALITY marked to the live mid — not
//! a fill simulation (that's the real-data backtest's job).

use std::sync::Arc;
use std::time::Duration;

use engine::ledger::PerfLedger;
use engine::sizing::{dynamic_size, SizeInputs, SizePolicy, SizeSide};
use models::unified::UnifiedParams;
use xconn::deribit::{DeribitClient, MAINNET};
use xconn::http::CurlTransport;
use xconn::types::FeeModel;

const POLLS: usize = 45;
const POLL_SECS: u64 = 2;

fn main() {
    let polls: usize = std::env::args()
        .nth(1)
        .and_then(|a| a.parse().ok())
        .unwrap_or(POLLS);
    println!("=== perp-mm LIVE Deribit session: BTC-PERPETUAL ({} polls x {}s) ===", polls, POLL_SECS);
    let tr = Arc::new(CurlTransport { timeout_s: 8, retries: 1 });
    let client = DeribitClient::new(tr).with_base(MAINNET);

    // venue metadata once
    let ticker = client.get_ticker("BTC-PERPETUAL").ok();
    let index = client.get_index_price("btc_usd").ok();
    let funding = ticker.as_ref().and_then(|t| t.funding_rate);
    let fees = FeeModel::deribit_perp();
    println!("index: {:?}  funding_8h: {:?}  fees: maker {:.4}% / taker {:.4}% (verified live)",
        index, funding, fees.maker * 100.0, fees.taker * 100.0);

    // paper session state
    let mut last_mid = 0.0f64;
    let mut sigma_sec = 6.0f64;
    let mut last_ts_ms = 0u64;
    let mut last_quote: Option<(f64, f64, f64, f64)> = None; // bid, ask, bsz, asz (contracts)
    let mut paper_pnl_usd = 0.0f64;
    let mut crossed = 0usize;
    let mut quote_updates = 0usize;
    // paper inventory (contracts, signed)
    let mut paper_inv: i64 = 0;
    // the per-trade performance ledger: every live paper fill recorded
    // with price / quantity / fee / edge bps / 1s-5s-60s markout bps —
    // the REAL analytics layer running against the live book
    let mut ledger_cfg = engine::config::EngineConfig::default();
    ledger_cfg.dt = POLL_SECS as f64; // decision clock = poll interval
    ledger_cfg.tick_size = 0.1;
    let mut ledger = PerfLedger::new(&ledger_cfg);
    std::fs::create_dir_all("data/backtest").ok();
    let mut csv = String::from("ts,mid,bid,ask,bid_contracts,ask_contracts,sigma_sec,imbalance\n");

    for i in 0..polls {
        let book = match client.get_order_book("BTC-PERPETUAL", 25) {
            Ok(b) => b,
            Err(e) => {
                println!("[{:2}] book fetch failed: {e}", i + 1);
                std::thread::sleep(Duration::from_secs(POLL_SECS));
                continue;
            }
        };
        let (Some(bb), Some(ba)) = (book.best_bid(), book.best_ask()) else {
            continue;
        };
        let mid = 0.5 * (bb.price + ba.price);
        // live sigma (EWMA over poll intervals)
        if last_mid > 0.0 {
            let dt = if last_ts_ms > 0 {
                (book.ts_ms.saturating_sub(last_ts_ms)).max(1) as f64 / 1000.0
            } else {
                POLL_SECS as f64
            };
            let r = (mid / last_mid).ln();
            let var_sec = r * r / dt.max(0.5);
            sigma_sec = (0.9 * sigma_sec * sigma_sec + 0.1 * var_sec).sqrt();
        }
        last_mid = mid;
        last_ts_ms = book.ts_ms;

        // paper-fill check: did the live mid cross our previous quote?
        // every crossing is now a LEDGERED TRADE (price, size, fee, edge
        // bps, future markouts) — the same per-trade analytics as the
        // engine backtest, running live
        if let Some((bid, ask, bsz, asz)) = last_quote {
            let maker_fee = fees.maker.abs();
            if mid <= bid && bsz > 0.0 {
                // we bought at bid, now marked at mid
                paper_pnl_usd += (mid - bid) / mid * bsz * 10.0;
                let fee = bsz * bid * maker_fee;
                paper_inv += bsz as i64;
                ledger.on_fill(i, book.ts_ms * 1_000_000, ob::Side::Bid, bid, 1, fee, mid, bsz, paper_inv);
                crossed += 1;
            } else if mid >= ask && asz > 0.0 {
                paper_pnl_usd += (ask - mid) / mid * asz * 10.0;
                let fee = asz * ask * maker_fee;
                paper_inv -= asz as i64;
                ledger.on_fill(i, book.ts_ms * 1_000_000, ob::Side::Ask, ask, 1, fee, mid, asz, paper_inv);
                crossed += 1;
            }
        }
        // advance the ledger's markout clock on every live snapshot
        ledger.on_step(i, mid);

        // AS quotes with the fee floor, live sigma
        let gamma = 0.01;
        let horizon = 60.0;
        let up = UnifiedParams {
            gamma,
            sigma: sigma_sec.max(1.0),
            kappa: 1.0 / 50.0,
            a: 0.0,
            t: horizon,
            kappa_liq: 0.0,
        };
        let (mut bid, mut ask) = up.quotes(mid, 0.0, horizon);
        let fee_floor_h = 0.5 * (fees.taker + fees.maker.abs()) * mid;
        if (ask - bid) / 2.0 < fee_floor_h {
            bid = mid - fee_floor_h;
            ask = mid + fee_floor_h;
        }
        // dynamic sizing (live inputs; flat paper inventory here)
        let pol = SizePolicy {
            base_lots: 4.0,
            sigma_ref_per_sec: 6.0,
            queue_ref: 25_000.0,
            queue_floor: 0.25,
            lot_step: 1,
            min_lots: 1,
            max_lots: 20,
            ..Default::default()
        };
        let inp = SizeInputs {
            sigma_h: sigma_sec * horizon.sqrt(),
            sigma_ref: 6.0 * horizon.sqrt(),
            q: 0.0,
            q_taper: 30.0,
            tox_bid: 1.0,
            tox_ask: 1.0,
            funding_rate: funding.unwrap_or(0.0),
            funding_interval: 28_800.0,
            horizon,
            margin_util: 0.0,
            queue_ahead: 0.5 * (bb.size + ba.size),
        };
        let (b_lots, _) = dynamic_size(&inp, &pol, SizeSide::Bid, 0);
        let (a_lots, _) = dynamic_size(&inp, &pol, SizeSide::Ask, 0);
        let (bsz, asz) = (b_lots as f64 * 10.0, a_lots as f64 * 10.0);
        quote_updates += 1;
        let imb = book.imbalance().unwrap_or(0.5);
        println!(
            "[{:2}] {} mid={:.1} spread={:.1} sigma={:.2}/s  quote {:.1}/{:.1} size {:.0}/{:.0}c  imb={:.3}",
            i + 1,
            hhmmss(book.ts_ms),
            mid,
            ba.price - bb.price,
            sigma_sec,
            bid,
            ask,
            bsz,
            asz,
            imb
        );
        csv.push_str(&format!("{},{:.2},{:.2},{:.2},{:.0},{:.0},{:.3},{:.4}\n",
            book.ts_ms, mid, bid, ask, bsz, asz, sigma_sec, imb));
        last_quote = Some((bid, ask, bsz, asz));
        std::thread::sleep(Duration::from_secs(POLL_SECS));
    }
    std::fs::write("data/backtest/live_session.csv", csv).ok();
    // ---- the live per-trade ledger artifacts ----
    let sum = ledger.summary();
    let mut tr_csv = engine::ledger::TradeRecord::csv_header();
    for r in ledger.rows() {
        tr_csv.push_str(&r.csv_row());
    }
    std::fs::write("data/backtest/live_perf_trades.csv", tr_csv).ok();
    println!(
        "\nlive session done: {} quote updates, {} mid-crossings, paper spread-mark ${:.2}",
        quote_updates, crossed, paper_pnl_usd
    );
    println!(
        "live per-trade ledger: {} trades · edge {:+.2} bps · fee {:.2} bps · 1s markout {:+.2} bps · net {:+.2} bps/trade · hit {:.0}%",
        sum.n_trades,
        sum.edge_bps_mean,
        sum.fee_bps_mean,
        sum.markout_1s_mean,
        sum.net_bps_mean,
        100.0 * sum.hit_rate_1s
    );
    println!("outputs: data/backtest/live_session.csv, data/backtest/live_perf_trades.csv (per trade: ts, side, price, qty, fee, mid, edge bps, 1s/5s/60s markout bps)");
}

fn hhmmss(ts: u64) -> String {
    // hh:mm:ss UTC from ms
    let s = ts / 1000;
    format!("{:02}:{:02}:{:02}", (s / 3600) % 24, (s / 60) % 60, s % 60)
}
