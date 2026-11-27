//! Coinbase — Advanced Trade / Exchange REST (spot CLOB).
//!
//! **Verified live (2026-11-21)** against
//! `https://api.exchange.coinbase.com/products/BTC-USD/book?level=2` and
//! `/products/BTC-USD/ticker` (captured in `data/probes/coinbase_book.json`
//! / `coinbase_ticker.json`): book rows are `[price, size, num-orders]`
//! arrays, bids descending / asks ascending; the ticker carries
//! bid/ask/last/volume as strings plus an RFC3339 timestamp.
//!
//! Included as the regulated spot-CLOB leg of the connectivity matrix
//! (no perps — the derivatives legs are Deribit/Bybit/Derive/Aevo/…).
//! Auth (private): `cb-access-key`, `cb-access-passphrase`,
//! `cb-access-sign` = base64(hmac_sha256(secret,
//! timestamp + method + requestPath + body)), `cb-access-timestamp`.
//! Fees (Exchange tier $0–10K, outside the Liquidity Program): taker
//! 0.60% / maker 0.40% (documented at
//! help.coinbase.com/exchange/trading-and-funding/exchange-fees).

use std::sync::Arc;

use crate::json::Value;
use crate::sha256::{b64, hmac_sha256};
use crate::types::{BookSnapshot, FeeModel, Level, Ticker, Trade};
use crate::{HttpTransport, XError};

pub const REST_EXCHANGE: &str = "https://api.exchange.coinbase.com";
pub const WS_FEED: &str = "wss://ws-feed.exchange.coinbase.com";

/// Coinbase Exchange API credentials.
#[derive(Clone)]
pub struct Credentials {
    pub key: String,
    pub secret: String,
    pub passphrase: String,
}

/// Coinbase Exchange REST client.
pub struct CoinbaseClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl CoinbaseClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> CoinbaseClient {
        CoinbaseClient { base: REST_EXCHANGE.to_string(), transport }
    }

    fn get_json(&self, path_query: &str) -> Result<Value, XError> {
        let url = format!("{}{}", self.base, path_query);
        let body = self.transport.get(&url)?;
        crate::json::parse(&body).map_err(XError::Parse)
    }

    /// Exchange sign string: `timestamp + method + requestPath + body`
    /// (body empty for GET).
    pub fn string_to_sign(timestamp: &str, method: &str, request_path: &str, body: &str) -> String {
        format!("{timestamp}{method}{request_path}{body}")
    }

    pub fn signed_headers(
        creds: &Credentials,
        timestamp: &str,
        method: &str,
        request_path: &str,
        body: &str,
    ) -> Vec<(&'static str, String)> {
        let sts = Self::string_to_sign(timestamp, method, request_path, body);
        let sign = b64(&hmac_sha256(creds.secret.as_bytes(), sts.as_bytes()));
        vec![
            ("CB-ACCESS-KEY", creds.key.clone()),
            ("CB-ACCESS-SIGN", sign),
            ("CB-ACCESS-TIMESTAMP", timestamp.to_string()),
            ("CB-ACCESS-PASSPHRASE", creds.passphrase.clone()),
        ]
    }

    /// `GET /products/:id/book` — normalized (`[price, size, orders]`
    /// rows, bids descending / asks ascending per the live capture).
    pub fn book(&self, product: &str, level: u32) -> Result<BookSnapshot, XError> {
        let v = self.get_json(&format!("/products/{}/book?level={}", crate::urlencode(product), level))?;
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for (out, key) in [(&mut bids, "bids"), (&mut asks, "asks")] {
            if let Some(rows) = v.get(key).and_then(|a| a.as_arr()) {
                for row in rows {
                    if let Some(f) = row.as_arr() {
                        let price = f.first().and_then(|p| p.as_str()).and_then(|s| s.parse::<f64>().ok());
                        let size = f.get(1).and_then(|p| p.as_str()).and_then(|s| s.parse::<f64>().ok());
                        if let (Some(p), Some(s)) = (price, size) {
                            out.push(Level { price: p, size: s });
                        }
                    }
                }
            }
        }
        Ok(BookSnapshot { instrument: product.to_string(), ts_ms: 0, bids, asks })
    }

    /// `GET /products/:id/ticker` — best bid/ask + last + volume.
    pub fn ticker(&self, product: &str) -> Result<Ticker, XError> {
        let v = self.get_json(&format!("/products/{}/ticker", crate::urlencode(product)))?;
        let p = |k: &str| v.get(k).and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
        Ok(Ticker {
            instrument: product.to_string(),
            ts_ms: 0,
            bid: p("bid"),
            bid_size: None,
            ask: p("ask"),
            ask_size: None,
            last: p("price"),
            mark: None,
            index: None,
            funding_rate: None,
            ..Default::default()
        })
    }

    /// `GET /products/:id/trades` — the public tape.
    pub fn trades(&self, product: &str) -> Result<Vec<Trade>, XError> {
        let v = self.get_json(&format!("/products/{}/trades", crate::urlencode(product)))?;
        let rows = v.as_arr().map(|a| a.to_vec()).unwrap_or_default();
        // "time" is RFC3339 — keep ts 0 (venue-native clock handling
        // happens at the feed layer); price/size/side carry the signal.
        Ok(rows
            .iter()
            .filter_map(|t| {
                let px = t.get("price").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok())?;
                let sz = t.get("size").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok())?;
                let side = t.get("side").and_then(|x| x.as_str()).unwrap_or("");
                Some(Trade {
                    instrument: product.to_string(),
                    ts_ms: 0,
                    price: px,
                    size: sz,
                    side: if side == "buy" { 1.0 } else { -1.0 },
                })
            })
            .collect())
    }

    /// Documented fee schedule (Exchange $0–10K tier).
    pub fn fee_schedule() -> FeeModel {
        FeeModel {
            maker: 0.004,
            taker: 0.006,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.0,
            note: "Coinbase Exchange spot, $0-10K tier (outside Liquidity Program): maker 0.40% / taker 0.60% (documented at help.coinbase.com/exchange/trading-and-funding/exchange-fees; Liquidity Program tiers reach 0bps maker)",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    #[test]
    fn sign_string_is_direct_concatenation() {
        let sts = CoinbaseClient::string_to_sign("1795278000", "GET", "/products/BTC-USD/book", "");
        assert_eq!(sts, "1795278000GET/products/BTC-USD/book");
    }

    #[test]
    fn parses_real_book_shape() {
        // captured live 2026-11-21 (data/probes/coinbase_book.json)
        let t = Arc::new(MockTransport::with_get(
            r#"{"bids":[["59922.56","0.12455512",2],["59920.5","0.00016784",1]],"asks":[["59924.3","0.2",1],["59924.31","0.15",1]]}"#,
        ));
        let c = CoinbaseClient::new(t);
        let b = c.book("BTC-USD", 2).unwrap();
        assert_eq!(b.best_bid().unwrap().price, 59922.56);
        assert_eq!(b.best_bid().unwrap().size, 0.12455512);
        assert_eq!(b.best_ask().unwrap().price, 59924.3);
    }
}
