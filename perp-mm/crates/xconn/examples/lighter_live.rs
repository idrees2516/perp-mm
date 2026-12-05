//! Live probe: the Lighter mainnet API through the Rust connector.
//!
//! Prints the market catalog head, the BTC book, BTC stats and the
//! newest prints — proving the connector parses production shapes
//! end-to-end (UA-sensitive WAF included: the CurlTransport sends a
//! browser-like User-Agent). No auth, read-only public endpoints.
//!
//! Run: `cargo run --release -p xconn --example lighter_live`

use std::sync::Arc;

use xconn::http::CurlTransport;
use xconn::lighter::LighterClient;

fn main() {
    let c = LighterClient::new(Arc::new(CurlTransport::default()));

    let books = c.order_books().expect("orderBooks");
    let perps: Vec<_> = books.iter().filter(|m| m.market_type == "perp").collect();
    println!("orderBooks: {} markets ({} perps)", books.len(), perps.len());
    for m in perps.iter().take(5) {
        println!(
            "  {:8} id={:5} maker={:.4} taker={:.4} min_quote={}",
            m.symbol, m.market_id, m.maker_fee, m.taker_fee, m.min_quote_amount
        );
    }

    let btc = perps
        .iter()
        .find(|m| m.symbol == "BTC")
        .expect("BTC perp on mainnet");
    let book = c.order_book(btc.market_id, 50).expect("orderBookOrders");
    println!(
        "\nBTC book: {} bids x {} asks — best {}/{}",
        book.bids.len(),
        book.asks.len(),
        book.best_bid().map(|l| l.price).unwrap_or(0.0),
        book.best_ask().map(|l| l.price).unwrap_or(0.0),
    );

    for st in c.order_book_details(Some(btc.market_id)).expect("orderBookDetails") {
        println!(
            "{}: mark {} index {} last {} oi {} 24h trades {} 24h quote vol {:.0}",
            st.symbol, st.mark_price, st.index_price, st.last_trade_price, st.open_interest, st.daily_trades, st.daily_quote_volume
        );
    }

    let trades = c.recent_trades(btc.market_id, 10).expect("recentTrades");
    println!("\nrecentTrades ({} of them):", trades.len());
    for (ts, px, sz, side) in trades.iter().take(5) {
        println!("  ts={ts} px={px} sz={sz} side={side:+}");
    }
}
