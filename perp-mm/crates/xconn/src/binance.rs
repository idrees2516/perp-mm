//! Binance options — eapi REST.
//!
//! Verified live (2026-11-20): `GET https://eapi.binance.com/eapi/v1/
//! time`, `/exchangeInfo` (1,922 option symbols), `/ticker`,
//! `/mark` (mark price + IV + greeks), `/depth`, `/trades` — string
//! fields throughout.
//!
//! Auth (private, SAPI): `signature = hex(hmac_sha256(secret,
//! request_query))` appended to the query string.

use std::sync::Arc;

use crate::json::Value;
use crate::sha256::{hex, hmac_sha256};
use crate::types::{BookSnapshot, Level};
use crate::{HttpTransport, XError};

pub const REST_MAINNET: &str = "https://eapi.binance.com";

/// Binance API credentials.
#[derive(Clone)]
pub struct Credentials {
    pub api_key: String,
    pub secret_key: String,
}

/// Binance options (eapi) client.
pub struct BinanceOptClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl BinanceOptClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> BinanceOptClient {
        BinanceOptClient { base: REST_MAINNET.to_string(), transport }
    }

    fn get_json(&self, path_query: &str) -> Result<Value, XError> {
        let url = format!("{}{}", self.base, path_query);
        let body = self.transport.get(&url)?;
        crate::json::parse(&body).map_err(|e| XError::Parse(e))
    }

    /// `GET /eapi/v1/time`.
    pub fn time(&self) -> Result<u64, XError> {
        let v = self.get_json("/eapi/v1/time")?;
        v.get("serverTime").and_then(|t| t.as_u64()).ok_or_else(|| XError::Parse("time".into()))
    }

    /// `GET /eapi/v1/exchangeInfo` — contracts + option symbols.
    pub fn exchange_info(&self) -> Result<Value, XError> {
        self.get_json("/eapi/v1/exchangeInfo")
    }

    /// `GET /eapi/v1/ticker?symbol=..` — 24h stats per option.
    pub fn ticker(&self, symbol: &str) -> Result<Value, XError> {
        self.get_json(&format!("/eapi/v1/ticker?symbol={}", crate::urlencode(symbol)))
    }

    /// `GET /eapi/v1/mark?symbol=..` — mark price, IV, greeks.
    pub fn mark(&self, symbol: &str) -> Result<Value, XError> {
        self.get_json(&format!("/eapi/v1/mark?symbol={}", crate::urlencode(symbol)))
    }

    /// `GET /eapi/v1/depth?symbol=..&limit=..` — normalized book.
    pub fn depth(&self, symbol: &str, limit: u32) -> Result<BookSnapshot, XError> {
        let v = self.get_json(&format!(
            "/eapi/v1/depth?symbol={}&limit={}",
            crate::urlencode(symbol),
            limit
        ))?;
        let ts = v.get("T").and_then(|t| t.as_u64()).unwrap_or(0);
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for (dst, key) in [(&mut bids, "bids"), (&mut asks, "asks")] {
            if let Some(arr) = v.get(key).and_then(|x| x.as_arr()) {
                for lvl in arr {
                    let px = lvl.idx(0).and_then(|p| p.as_f64());
                    let sz = lvl.idx(1).and_then(|s| s.as_f64());
                    if let (Some(px), Some(sz)) = (px, sz) {
                        dst.push(Level { price: px, size: sz });
                    }
                }
            }
        }
        bids.sort_by(|a, b| b.price.partial_cmp(&a.price).unwrap());
        asks.sort_by(|a, b| a.price.partial_cmp(&b.price).unwrap());
        Ok(BookSnapshot { instrument: symbol.to_string(), ts_ms: ts, bids, asks })
    }

    /// `GET /eapi/v1/trades?symbol=..` — recent prints.
    pub fn trades(&self, symbol: &str, limit: u32) -> Result<Vec<crate::types::Trade>, XError> {
        let v = self.get_json(&format!(
            "/eapi/v1/trades?symbol={}&limit={}",
            crate::urlencode(symbol),
            limit
        ))?;
        let arr = match &v {
            Value::Arr(a) => a.clone(),
            _ => Vec::new(),
        };
        Ok(arr
            .iter()
            .map(|t| crate::types::Trade {
                instrument: symbol.to_string(),
                ts_ms: t.get("time").and_then(|x| x.as_u64()).unwrap_or(0),
                price: t.get("price").and_then(|x| x.as_f64()).unwrap_or(0.0),
                size: t.get("quantity").and_then(|x| x.as_f64()).unwrap_or(0.0),
                side: match t.get("side") {
                    Some(Value::Num(n)) if *n > 0.0 => 1.0,
                    Some(Value::Num(_)) => -1.0,
                    Some(Value::Str(s)) if s == "buy" => 1.0,
                    Some(Value::Str(_)) => -1.0,
                    _ => 0.0,
                },
            })
            .collect())
    }

    /// Signed SAPI query: `query + "&signature=" + hex(hmac(secret, query))`.
    pub fn signed_query(creds: &Credentials, query: &str) -> String {
        let sig = hex(&hmac_sha256(creds.secret_key.as_bytes(), query.as_bytes()));
        format!("{query}&signature={sig}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    #[test]
    fn signed_query_matches_fixture() {
        // python fixture: hmac("secret",
        //   "symbol=BTC-261120-62000-C&timestamp=1710000000000")
        //   = 4640aa609a93e7f13b5679978f86b657996897ccec4e8c351cf1a379e36e6bbb
        let creds = Credentials { api_key: "k".into(), secret_key: "secret".into() };
        let q = BinanceOptClient::signed_query(
            &creds,
            "symbol=BTC-261120-62000-C&timestamp=1710000000000",
        );
        assert_eq!(
            q,
            "symbol=BTC-261120-62000-C&timestamp=1710000000000&signature=4640aa609a93e7f13b5679978f86b657996897ccec4e8c351cf1a379e36e6bbb"
        );
    }

    #[test]
    fn parses_depth_shape() {
        let t = Arc::new(MockTransport::with_get(
            r#"{"asks":[["62035.1","0.5"],["62036.0","1.0"]],
                "bids":[["62030.0","0.7"],["62029.9","1.2"]],"T":1795146300000}"#,
        ));
        let c = BinanceOptClient::new(t);
        let b = c.depth("BTC-261120-62000-C", 20).unwrap();
        assert_eq!(b.best_bid().unwrap().price, 62030.0);
        assert_eq!(b.best_ask().unwrap().price, 62035.1);
    }
}
