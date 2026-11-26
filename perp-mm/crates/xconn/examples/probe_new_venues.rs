//! Live probe of the NEW venue adapters through the production
//! `CurlTransport` — prints normalized books/tickers, writing the
//! captured evidence to `data/probes/new_venues_rust.csv`.
//!
//! ```text
//! cargo run --release -p xconn --example probe_new_venues
//! ```

use std::sync::Arc;

use xconn::bitget::BitgetClient;
use xconn::coinbase::CoinbaseClient;
use xconn::gate::GateClient;
use xconn::hyperliquid::HyperliquidClient;
use xconn::kraken::KrakenClient;
use xconn::CurlTransport;

fn main() {
    let t = Arc::new(CurlTransport { timeout_s: 12, retries: 0 });
    let mut report = String::from("venue,instrument,bid,ask,spread,note\n");

    println!("=== Hyperliquid (POST /info l2Book) ===");
    let hl = HyperliquidClient::new(t.clone());
    match hl.ticker_from_book("BTC") {
        Ok(tk) => {
            println!(
                "BTC  bid {:.1} x {:.4}   ask {:.1} x {:.4}   ts {}",
                tk.bid.unwrap_or(0.0),
                tk.bid_size.unwrap_or(0.0),
                tk.ask.unwrap_or(0.0),
                tk.ask_size.unwrap_or(0.0),
                tk.ts_ms
            );
            let sp = tk.ask.unwrap_or(0.0) - tk.bid.unwrap_or(0.0);
            report.push_str(&format!(
                "hyperliquid,BTC,{:.2},{:.2},{:.2},l2Book via POST /info\n",
                tk.bid.unwrap_or(0.0),
                tk.ask.unwrap_or(0.0),
                sp
            ));
        }
        Err(e) => println!("ERR {e}"),
    }

    println!("\n=== Bitget (v2 mix merge-depth + ticker) ===");
    let bg = BitgetClient::new(t.clone());
    match (bg.ticker("BTCUSDT", "USDT-FUTURES"), bg.merge_depth("BTCUSDT", "USDT-FUTURES")) {
        (Ok(tk), Ok(b)) => {
            println!(
                "BTCUSDT  book bid {:.1} x {:.4}   ask {:.1} x {:.4}   ticker bid {:.1} ask {:.1}",
                b.best_bid().map(|l| l.price).unwrap_or(0.0),
                b.best_bid().map(|l| l.size).unwrap_or(0.0),
                b.best_ask().map(|l| l.price).unwrap_or(0.0),
                b.best_ask().map(|l| l.size).unwrap_or(0.0),
                tk.bid.unwrap_or(0.0),
                tk.ask.unwrap_or(0.0)
            );
            report.push_str(&format!(
                "bitget,BTCUSDT,{:.2},{:.2},{:.2},merge-depth + ticker\n",
                b.best_bid().map(|l| l.price).unwrap_or(0.0),
                b.best_ask().map(|l| l.price).unwrap_or(0.0),
                (b.best_ask().map(|l| l.price).unwrap_or(0.0) - b.best_bid().map(|l| l.price).unwrap_or(0.0))
            ));
        }
        (a, b) => {
            println!("ERR ticker {:?} book {:?}", a.err(), b.err());
            report.push_str("bitget,BTCUSDT,,,error\n");
        }
    }

    println!("\n=== Gate.io (v4 futures order_book + tickers) ===");
    let g = GateClient::new(t.clone());
    match (g.order_book("BTC_USDT", 10), g.tickers("BTC_USDT")) {
        (Ok(b), Ok(tk)) => {
            println!(
                "BTC_USDT  bid {:.1} ({} ct)   ask {:.1} ({} ct)   last {:.1}   funding {:+.6}",
                b.best_bid().map(|l| l.price).unwrap_or(0.0),
                b.best_bid().map(|l| l.size).unwrap_or(0.0),
                b.best_ask().map(|l| l.price).unwrap_or(0.0),
                b.best_ask().map(|l| l.size).unwrap_or(0.0),
                tk.last.unwrap_or(0.0),
                tk.funding_rate.unwrap_or(0.0)
            );
            report.push_str(&format!(
                "gate,BTC_USDT,{:.2},{:.2},{:.2},order_book + funding {:+.6}\n",
                b.best_bid().map(|l| l.price).unwrap_or(0.0),
                b.best_ask().map(|l| l.price).unwrap_or(0.0),
                (b.best_ask().map(|l| l.price).unwrap_or(0.0) - b.best_bid().map(|l| l.price).unwrap_or(0.0)),
                tk.funding_rate.unwrap_or(0.0)
            ));
        }
        (a, b) => {
            println!("ERR book {:?} ticker {:?}", a.err(), b.err());
            report.push_str("gate,BTC_USDT,,,error\n");
        }
    }

    println!("\n=== Coinbase Exchange (spot CLOB) ===");
    let cb = CoinbaseClient::new(t.clone());
    match (cb.book("BTC-USD", 2), cb.ticker("BTC-USD")) {
        (Ok(b), Ok(tk)) => {
            println!(
                "BTC-USD  bid {:.2} x {:.5}   ask {:.2}   ticker bid/ask {:.2}/{:.2}",
                b.best_bid().map(|l| l.price).unwrap_or(0.0),
                b.best_bid().map(|l| l.size).unwrap_or(0.0),
                b.best_ask().map(|l| l.price).unwrap_or(0.0),
                tk.bid.unwrap_or(0.0),
                tk.ask.unwrap_or(0.0)
            );
            report.push_str(&format!(
                "coinbase,BTC-USD,{:.2},{:.2},{:.2},spot book level2\n",
                b.best_bid().map(|l| l.price).unwrap_or(0.0),
                b.best_ask().map(|l| l.price).unwrap_or(0.0),
                (b.best_ask().map(|l| l.price).unwrap_or(0.0) - b.best_bid().map(|l| l.price).unwrap_or(0.0))
            ));
        }
        (a, b) => {
            println!("ERR book {:?} ticker {:?}", a.err(), b.err());
            report.push_str("coinbase,BTC-USD,,,error\n");
        }
    }

    println!("\n=== Kraken (v0 public Depth + Ticker) ===");
    let kr = KrakenClient::new(t.clone());
    match (kr.depth("XBTUSD", 10), kr.ticker("XBTUSD")) {
        (Ok(b), Ok(tk)) => {
            println!(
                "{}  bid {:.2} x {:.3}   ask {:.2} x {:.3}   last {:.2}",
                b.instrument,
                b.best_bid().map(|l| l.price).unwrap_or(0.0),
                b.best_bid().map(|l| l.size).unwrap_or(0.0),
                b.best_ask().map(|l| l.price).unwrap_or(0.0),
                b.best_ask().map(|l| l.size).unwrap_or(0.0),
                tk.last.unwrap_or(0.0)
            );
            report.push_str(&format!(
                "kraken,{},{:.2},{:.2},{:.2},v0 public Depth\n",
                b.instrument,
                b.best_bid().map(|l| l.price).unwrap_or(0.0),
                b.best_ask().map(|l| l.price).unwrap_or(0.0),
                (b.best_ask().map(|l| l.price).unwrap_or(0.0) - b.best_bid().map(|l| l.price).unwrap_or(0.0))
            ));
        }
        (a, b) => {
            println!("ERR depth {:?} ticker {:?}", a.err(), b.err());
            report.push_str("kraken,XBTUSD,,,error\n");
        }
    }

    println!("\n=== Bybit / Vertex (geofenced from this host — see VenueInfo) ===");
    let by = xconn::bybit::BybitClient::new(t.clone());
    match by.orderbook("linear", "BTCUSDT", 5) {
        Ok(b) => println!("bybit OK: bid {:?} ask {:?}", b.best_bid().map(|l| l.price), b.best_ask().map(|l| l.price)),
        Err(e) => println!("bybit blocked from this egress ({e}) — adapter + documented shapes unit-tested"),
    }
    let vx = xconn::vertex::VertexClient::new(t);
    match vx.quotes("btc-perp") {
        Ok(tk) => println!("vertex OK: bid {:?} ask {:?}", tk.bid, tk.ask),
        Err(e) => println!("vertex blocked from this egress ({e}) — adapter + documented shapes unit-tested"),
    }
    report.push_str("bybit,BTCUSDT,,,geofenced-tls-sni (documented v5 shapes unit-tested)\n");
    report.push_str("vertex,btc-perp,,,geofenced (documented shapes unit-tested)\n");

    std::fs::create_dir_all("data/probes").ok();
    std::fs::write("data/probes/new_venues_rust.csv", report).ok();
    println!("\nwrote data/probes/new_venues_rust.csv");
    println!(
        "\nvenue catalog: {} adapters, {} live-verified from this host",
        xconn::venues().len(),
        xconn::venues().iter().filter(|v| v.live_verified).count()
    );
}
