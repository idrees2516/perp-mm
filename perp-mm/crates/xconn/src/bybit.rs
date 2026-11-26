//! Bybit — REST v5 (linear/inverse perps + options).
//!
//! Public endpoints (documented, v5):
//! `GET /v5/market/orderbook?category=linear&symbol=BTCUSDT&limit=50`,
//! `/v5/market/tickers`, `/v5/market/recent-trade`, `/v5/market/instruments-info`.
//! Body shape: `{"retCode":0,"result":{...}}`, string price/size fields,
//! bids best-first descending, asks ascending.
//!
//! **Live-status note (honest connector reporting): `api.bybit.com`
//! refuses TLS handshakes from this sandbox host (SNI "unrecognized
//! name", verified 2026-11-21; `api.bytick.com` mirror returns 403) —
//! the client parses the documented v5 shapes, unit-tested against the
//! published response format, and reports Transport errors live until
//! a reachable egress exists.** Fee schedule: Regular User linear
//! perps maker 0.02% / taker 0.055% (bybit.com/en/fee/futures).
//!
//! Auth (private): headers `X-BAPI-API-KEY`, `X-BAPI-TIMESTAMP`,
//! `X-BAPI-RECV-WINDOW`, `X-BAPI-SIGN` = hex(hmac_sha256(secret,
//! timestamp + api_key + recv_window + (queryString | body))) — the
//! DIRECT concatenation, query string for GET, raw body for POST.

use std::sync::Arc;

use crate::json::Value;
use crate::sha256::{hex, hmac_sha256};
use crate::types::{BookSnapshot, FeeModel, Level, Ticker, Trade};
use crate::{HttpTransport, XError};

pub const REST_MAINNET: &str = "https://api.bybit.com";
pub const WS_PUBLIC_LINEAR: &str = "wss://stream.bybit.com/v5/public/linear";

/// Bybit API credentials.
#[derive(Clone)]
pub struct Credentials {
    pub api_key: String,
    pub secret_key: String,
}

/// Bybit v5 REST client.
pub struct BybitClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl BybitClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> BybitClient {
        BybitClient { base: REST_MAINNET.to_string(), transport }
    }

    fn get_json(&self, path_query: &str) -> Result<Value, XError> {
        let url = format!("{}{}", self.base, path_query);
        let body = self.transport.get(&url)?;
        let v = crate::json::parse(&body).map_err(XError::Parse)?;
        if v.get("retCode").and_then(|c| c.as_i64()) != Some(0) {
            return Err(XError::Api(v.get("retMsg").and_then(|m| m.as_str()).unwrap_or("bybit error").to_string()));
        }
        Ok(v)
    }

    /// v5 signature: `hmac(secret, timestamp + api_key + recv_window +
    /// payload)` where payload is the raw query string (GET) or body
    /// (POST).
    pub fn string_to_sign(timestamp: &str, api_key: &str, recv_window: &str, payload: &str) -> String {
        format!("{timestamp}{api_key}{recv_window}{payload}")
    }

    pub fn signed_headers(
        creds: &Credentials,
        timestamp: &str,
        recv_window: &str,
        payload: &str,
    ) -> Vec<(&'static str, String)> {
        let sts = Self::string_to_sign(timestamp, &creds.api_key, recv_window, payload);
        let sign = hex(&hmac_sha256(creds.secret_key.as_bytes(), sts.as_bytes()));
        vec![
            ("X-BAPI-API-KEY", creds.api_key.clone()),
            ("X-BAPI-TIMESTAMP", timestamp.to_string()),
            ("X-BAPI-RECV-WINDOW", recv_window.to_string()),
            ("X-BAPI-SIGN", sign),
        ]
    }

    /// `GET /v5/market/orderbook` — normalized (string rows, best-first
    /// both sides per v5 spec).
    pub fn orderbook(&self, category: &str, symbol: &str, limit: u32) -> Result<BookSnapshot, XError> {
        let v = self.get_json(&format!(
            "/v5/market/orderbook?category={}&symbol={}&limit={}",
            crate::urlencode(category),
            crate::urlencode(symbol),
            limit
        ))?;
        let r = v.get("result").cloned().unwrap_or(Value::Null);
        let ts = r.get("ts").and_then(|t| t.as_u64()).unwrap_or(0);
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for (out, key) in [(&mut bids, "b"), (&mut asks, "a")] {
            if let Some(rows) = r.get(key).and_then(|a| a.as_arr()) {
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
        Ok(BookSnapshot { instrument: symbol.to_string(), ts_ms: ts, bids, asks })
    }

    /// `GET /v5/market/tickers` — one row per symbol.
    pub fn tickers(&self, category: &str, symbol: &str) -> Result<Ticker, XError> {
        let v = self.get_json(&format!(
            "/v5/market/tickers?category={}&symbol={}",
            crate::urlencode(category),
            crate::urlencode(symbol)
        ))?;
        let row = v
            .get("result")
            .and_then(|r| r.get("list"))
            .and_then(|l| l.as_arr())
            .and_then(|a| a.first())
            .cloned()
            .ok_or_else(|| XError::Parse("no ticker row".into()))?;
        let p = |k: &str| row.get(k).and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
        Ok(Ticker {
            instrument: symbol.to_string(),
            ts_ms: row.get("timestamp").and_then(|t| t.as_u64()).unwrap_or(0),
            bid: p("bid1Price"),
            bid_size: p("bid1Size"),
            ask: p("ask1Price"),
            ask_size: p("ask1Size"),
            last: p("lastPrice"),
            mark: p("markPrice"),
            index: p("indexPrice"),
            funding_rate: p("fundingRate"),
            ..Default::default()
        })
    }

    /// `GET /v5/market/recent-trade`.
    pub fn recent_trades(&self, category: &str, symbol: &str, limit: u32) -> Result<Vec<Trade>, XError> {
        let v = self.get_json(&format!(
            "/v5/market/recent-trade?category={}&symbol={}&limit={}",
            crate::urlencode(category),
            crate::urlencode(symbol),
            limit
        ))?;
        let rows = v
            .get("result")
            .and_then(|r| r.get("list"))
            .and_then(|l| l.as_arr())
            .map(|a| a.to_vec())
            .unwrap_or_default();
        Ok(rows
            .iter()
            .filter_map(|t| {
                let px = t.get("price").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok())?;
                let sz = t.get("size").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok())?;
                let side = t.get("side").and_then(|x| x.as_str()).unwrap_or("");
                Some(Trade {
                    instrument: symbol.to_string(),
                    ts_ms: t.get("time").and_then(|x| x.as_u64()).unwrap_or(0),
                    price: px,
                    size: sz,
                    side: if side == "Buy" { 1.0 } else { -1.0 },
                })
            })
            .collect())
    }

    /// Documented fee schedule (Regular User, linear perps; MNT
    /// discounts exist for spot/USDT-family but not API orders).
    pub fn fee_schedule() -> FeeModel {
        FeeModel {
            maker: 0.0002,
            taker: 0.00055,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.0,
            note: "Bybit v5 linear perps, Regular User tier: maker 0.02% / taker 0.055% (documented at bybit.com/en/fee/futures)",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    #[test]
    fn sign_string_is_direct_concatenation() {
        let sts = BybitClient::string_to_sign("1795278000000", "mykey", "5000", "category=linear&symbol=BTCUSDT");
        assert_eq!(sts, "1795278000000mykey5000category=linear&symbol=BTCUSDT");
        let creds = Credentials { api_key: "mykey".into(), secret_key: "apidesecret".into() };
        let hdrs = BybitClient::signed_headers(&creds, "1795278000000", "5000", "category=linear&symbol=BTCUSDT");
        // deterministic HMAC prefix (full hex checked against the same
        // hmac helper)
        let expect = hex(&hmac_sha256(b"apidesecret", b"1795278000000mykey5000category=linear&symbol=BTCUSDT"));
        assert_eq!(hdrs[3].1, expect);
    }

    #[test]
    fn parses_v5_book_shape() {
        // documented v5 orderbook shape (string rows, best-first)
        let t = Arc::new(MockTransport::with_get(
            r#"{"retCode":0,"retMsg":"OK","result":{"s":"BTCUSDT","b":[["60001.5","0.1"],["60001.0","0.2"]],
              "a":[["60002.0","0.3"],["60002.5","0.4"]],"ts":1795278000000,"u":1}}"#,
        ));
        let c = BybitClient::new(t);
        let b = c.orderbook("linear", "BTCUSDT", 50).unwrap();
        assert_eq!(b.best_bid().unwrap().price, 60001.5);
        assert_eq!(b.best_ask().unwrap().price, 60002.0);
        assert_eq!(b.ts_ms, 1_795_278_000_000);
    }
}
