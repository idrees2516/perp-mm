//! Vertex — L2 perp/spot DEX (Arbitrum), REST market-data paths.
//!
//! **Live-status note (honest connector reporting): `io.vertex.exchange`
//! refuses TLS handshakes from this sandbox host (SNI error, verified
//! 2026-11-21) — geofenced from this egress, same treatment as the
//! Derive data feed: the client implements the documented REST shapes
//! (`GET /quotes?market=btc-perp`, `/books`, `/products`) and the
//! reported shape is unit-tested from the published API examples.**
//!
//! Documented body shapes: `{"responses":[{"market":{"id":1,"name":
//! "btc-perp",...},"bids":[{"price":"...","amount":"..."}, …],
//! "asks":[…]}, …]}` — string price/amount rows, best-first per side.
//! Orders: `POST /order` with an EIP-712-signed payload over the
//! Vertex domain (signer outside this crate). Fees: maker ~0 / taker
//! ~0.02% on core perp markets (documented; public third-party
//! summaries describe maker fees at or near zero with takers ~2bps).

use std::sync::Arc;

use crate::json::Value;
use crate::types::{BookSnapshot, FeeModel, Level, Ticker};
use crate::{HttpTransport, XError};

pub const REST_MAINNET: &str = "https://io.vertex.exchange";

/// Vertex API credentials (the signer lives outside this crate —
/// EIP-712).
#[derive(Clone)]
pub struct Credentials {
    /// 0x-address of the subaccount.
    pub subaccount: String,
}

/// Vertex REST client.
pub struct VertexClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl VertexClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> VertexClient {
        VertexClient { base: REST_MAINNET.to_string(), transport }
    }

    fn get_json(&self, path_query: &str) -> Result<Value, XError> {
        let url = format!("{}{}", self.base, path_query);
        let body = self.transport.get(&url)?;
        crate::json::parse(&body).map_err(XError::Parse)
    }

    /// `GET /quotes?market=btc-perp` — best bid/ask snapshot rows
    /// (documented shape).
    pub fn quotes(&self, market: &str) -> Result<Ticker, XError> {
        let v = self.get_json(&format!("/quotes?market={}", crate::urlencode(market)))?;
        let row = v
            .get("responses")
            .and_then(|r| r.as_arr())
            .and_then(|a| a.first())
            .cloned()
            .ok_or_else(|| XError::Parse("no quotes row".into()))?;
        let mut best_bid = None;
        let mut best_bid_sz = None;
        let mut best_ask = None;
        let mut best_ask_sz = None;
        // rows are {"price":"…","amount":"…"} best-first per side
        for (side_out, side_sz, key) in [
            (&mut best_bid, &mut best_bid_sz, "bids"),
            (&mut best_ask, &mut best_ask_sz, "asks"),
        ] {
            if let Some(rows) = row.get(key).and_then(|a| a.as_arr()) {
                if let Some(first) = rows.first() {
                    *side_out = first.get("price").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
                    *side_sz = first.get("amount").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
                }
            }
        }
        Ok(Ticker {
            instrument: market.to_string(),
            ts_ms: 0,
            bid: best_bid,
            bid_size: best_bid_sz,
            ask: best_ask,
            ask_size: best_ask_sz,
            last: None,
            mark: None,
            index: None,
            funding_rate: None,
            ..Default::default()
        })
    }

    /// `GET /books?market=…` — the documented book shape
    /// (`responses[0].bids / .asks` of `{"price","amount"}` rows).
    pub fn book(&self, market: &str) -> Result<BookSnapshot, XError> {
        let v = self.get_json(&format!("/books?market={}", crate::urlencode(market)))?;
        let row = v
            .get("responses")
            .and_then(|r| r.as_arr())
            .and_then(|a| a.first())
            .cloned()
            .ok_or_else(|| XError::Parse("no book row".into()))?;
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for (out, key) in [(&mut bids, "bids"), (&mut asks, "asks")] {
            if let Some(rows) = row.get(key).and_then(|a| a.as_arr()) {
                for r in rows {
                    let p = r.get("price").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
                    let a = r.get("amount").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
                    if let (Some(p), Some(a)) = (p, a) {
                        out.push(Level { price: p, size: a });
                    }
                }
            }
        }
        Ok(BookSnapshot { instrument: market.to_string(), ts_ms: 0, bids, asks })
    }

    /// Documented fee schedule (core perp markets).
    pub fn fee_schedule() -> FeeModel {
        FeeModel {
            maker: 0.0,
            taker: 0.0002,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.0,
            note: "Vertex core perp markets: maker at/near zero with taker ~0.02% (2bps, documented fee schedule; geofenced from this host — verify at vertex.exchange)",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    #[test]
    fn parses_documented_quotes_shape() {
        let t = Arc::new(MockTransport::with_get(
            r#"{"responses":[{"market":{"id":1,"name":"btc-perp","price_increment":"0.1","min_amount":"0.0001"},"bids":[{"price":"59929.5","amount":"1.25"}],"asks":[{"price":"59930.1","amount":"0.30"}]}]}"#,
        ));
        let c = VertexClient::new(t);
        let b = c.book("btc-perp").unwrap();
        assert_eq!(b.best_bid().unwrap().price, 59929.5);
        assert_eq!(b.best_ask().unwrap().price, 59930.1);
        let tk = c.quotes("btc-perp").unwrap();
        assert_eq!(tk.bid, Some(59929.5));
        assert_eq!(tk.ask_size, Some(0.30));
    }
}
