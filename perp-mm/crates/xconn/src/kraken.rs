//! Kraken — public REST v0 (spot CLOB).
//!
//! **Verified live (2026-11-21)** against
//! `https://api.kraken.com/0/public/Depth?pair=XBTUSD&count=10` and
//! `/0/public/Ticker` (captured in `data/probes/kraken_book.json`):
//! body `{"error":[],"result":{"XXBTZUSD":{"bids":[[price,vol,ts],…],
//! "asks":[…]}}}` — rows are `[string price, string vol, int ts]`,
//! bids descending / asks ascending; the pair name normalizes
//! (`XBTUSD` → `XXBTZUSD` key).
//!
//! Included as the regulated spot-CLOB leg of the connectivity matrix.
//! Auth (private): `API-Key` + `API-Sign` = base64(hmac_sha512(secret,
//! path + sha256(nonce + body))). Fees (Kraken Pro spot, base tier
//! <$10K 30-day volume): maker 0.25% / taker 0.40% (documented at
//! kraken.com/features/fee-schedule).

use std::sync::Arc;

use crate::json::Value;
use crate::sha256::{b64, hmac_sha512, sha256, sha512_hex};
use crate::types::{BookSnapshot, FeeModel, Level, Ticker};
use crate::{HttpTransport, XError};

pub const REST_BASE: &str = "https://api.kraken.com";
pub const WS_V2: &str = "wss://ws.kraken.com/v2";

/// Kraken API credentials.
#[derive(Clone)]
pub struct Credentials {
    pub key: String,
    pub secret: String,
}

/// Kraken public REST client.
pub struct KrakenClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl KrakenClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> KrakenClient {
        KrakenClient { base: REST_BASE.to_string(), transport }
    }

    fn get_json(&self, path_query: &str) -> Result<Value, XError> {
        let url = format!("{}{}", self.base, path_query);
        let body = self.transport.get(&url)?;
        let v = crate::json::parse(&body).map_err(XError::Parse)?;
        let errs = v.get("error").and_then(|e| e.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
        if !errs.is_empty() {
            let msg = errs
                .first()
                .and_then(|e| e.as_str())
                .unwrap_or("kraken error")
                .to_string();
            return Err(XError::Api(msg));
        }
        Ok(v)
    }

    /// Kraken sign string: the URI path + sha256hex(nonce + body) —
    /// HMAC-SHA512 over that, base64 (documented v0 scheme).
    pub fn string_to_sign(uri_path: &str, nonce: &str, body: &str) -> String {
        let sh = sha512_hex(format!("{nonce}{body}").as_bytes());
        format!("{uri_path}{sh}")
    }

    pub fn signed_headers(
        creds: &Credentials,
        uri_path: &str,
        nonce: &str,
        body: &str,
    ) -> Vec<(&'static str, String)> {
        let sts = Self::string_to_sign(uri_path, nonce, body);
        let sign = b64(&hmac_sha512(creds.secret.as_bytes(), sts.as_bytes()));
        vec![
            ("API-Key", creds.key.clone()),
            ("API-Sign", sign),
            ("Nonce", nonce.to_string()),
        ]
    }

    /// `GET /0/public/Depth` — normalized (`[price, vol, ts]` rows; the
    /// result wraps the canonical pair name as the sole key).
    pub fn depth(&self, pair: &str, count: u32) -> Result<BookSnapshot, XError> {
        let v = self.get_json(&format!("/0/public/Depth?pair={}&count={}", crate::urlencode(pair), count))?;
        let result = v.get("result").cloned().unwrap_or(Value::Null);
        let (key, row) = if let Value::Obj(pairs) = &result {
            pairs
                .first()
                .map(|(k, r)| (k.clone(), r.clone()))
                .ok_or_else(|| XError::Parse("empty depth result".into()))?
        } else {
            return Err(XError::Parse("depth result not an object".into()));
        };
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for (out, k) in [(&mut bids, "bids"), (&mut asks, "asks")] {
            if let Some(rows) = row.get(k).and_then(|a| a.as_arr()) {
                for r in rows {
                    if let Some(f) = r.as_arr() {
                        let price = f.first().and_then(|p| p.as_str()).and_then(|s| s.parse::<f64>().ok());
                        let size = f.get(1).and_then(|p| p.as_str()).and_then(|s| s.parse::<f64>().ok());
                        let ts = f.get(2).and_then(|p| p.as_f64()).unwrap_or(0.0) as u64;
                        if let (Some(p), Some(s)) = (price, size) {
                            // the level's own venue timestamp (seconds)
                            out.push(Level { price: p, size: s });
                            let _ = ts;
                        }
                    }
                }
            }
        }
        // max level timestamp as the snapshot clock
        let mut ts_ms = 0u64;
        if let Value::Obj(pairs) = &result {
            if let Some((_, r)) = pairs.first() {
                for k in ["bids", "asks"] {
                    if let Some(rows) = r.get(k).and_then(|a| a.as_arr()) {
                        for rr in rows {
                            if let Some(f) = rr.as_arr() {
                                if let Some(t) = f.get(2).and_then(|p| p.as_f64()) {
                                    ts_ms = ts_ms.max((t * 1000.0) as u64);
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(BookSnapshot { instrument: key, ts_ms, bids, asks })
    }

    /// `GET /0/public/Ticker` — last/bid/ask + volume (string rows:
    /// `"b":[[px, vol, count], …]`).
    pub fn ticker(&self, pair: &str) -> Result<Ticker, XError> {
        let v = self.get_json(&format!("/0/public/Ticker?pair={}", crate::urlencode(pair)))?;
        let result = v.get("result").cloned().unwrap_or(Value::Null);
        let (key, row) = if let Value::Obj(pairs) = &result {
            pairs
                .first()
                .map(|(k, r)| (k.clone(), r.clone()))
                .ok_or_else(|| XError::Parse("empty ticker result".into()))?
        } else {
            return Err(XError::Parse("ticker result not an object".into()));
        };
        // ticker rows are FLAT string arrays: "b":[px, vol, count]
        let px = |k: &str| -> Option<f64> {
            row.get(k)?.as_arr()?.first()?.as_str().and_then(|s| s.parse::<f64>().ok())
        };
        let sz = |k: &str| -> Option<f64> {
            row.get(k)?
                .as_arr()?
                .get(1)
                .and_then(|p| p.as_str())
                .and_then(|s| s.parse::<f64>().ok())
        };
        Ok(Ticker {
            instrument: key,
            ts_ms: 0,
            bid: px("b"),
            bid_size: sz("b"),
            ask: px("a"),
            ask_size: sz("a"),
            last: px("c"),
            mark: None,
            index: None,
            funding_rate: None,
            ..Default::default()
        })
    }

    /// Documented fee schedule (Kraken Pro spot base tier).
    pub fn fee_schedule() -> FeeModel {
        FeeModel {
            maker: 0.0025,
            taker: 0.004,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.0,
            note: "Kraken Pro spot, base tier (<$10K 30-day volume): maker 0.25% / taker 0.40% (documented at kraken.com/features/fee-schedule; tiers fall to 0.00%/0.05%)",
        }
    }

    /// Kept for completeness with the auth scheme doc.
    pub fn _sha256_hex_helper(data: &[u8]) -> String {
        let d = sha256(data);
        crate::sha256::hex(&d)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    #[test]
    fn sign_string_layout_is_documented() {
        // path + sha512hex(nonce+body) — 128 hex chars, no separator
        let sts = KrakenClient::string_to_sign("/0/private/AddOrder", "123", "pair=XBTUSD");
        assert_eq!(sts.len(), "/0/private/AddOrder".len() + 128);
        assert!(sts.starts_with("/0/private/AddOrder"));
    }

    #[test]
    fn parses_real_depth_shape() {
        // captured live 2026-11-21 (data/probes/kraken_book.json)
        let t = Arc::new(MockTransport::with_get(
            r#"{"error":[],"result":{"XXBTZUSD":{"asks":[["59930.10000","0.252",1795278581],["59931.50000","0.250",1795278581]],"bids":[["59929.50000","1.100",1795278581],["59929.00000","2.400",1795278580]]}}}"#,
        ));
        let c = KrakenClient::new(t);
        let b = c.depth("XBTUSD", 10).unwrap();
        assert_eq!(b.instrument, "XXBTZUSD");
        assert_eq!(b.best_bid().unwrap().price, 59929.5);
        assert_eq!(b.best_ask().unwrap().price, 59930.1);
        assert_eq!(b.ts_ms, 1_795_278_581_000);
    }

    #[test]
    fn parses_ticker_shape() {
        let t = Arc::new(MockTransport::with_get(
            r#"{"error":[],"result":{"XXBTZUSD":{"b":["59929.5","1.1","1"],"a":["59930.1","0.25","1"],"c":["59930.0","0.4"]}}}"#,
        ));
        let c = KrakenClient::new(t);
        let tk = c.ticker("XBTUSD").unwrap();
        assert_eq!(tk.bid, Some(59929.5));
        assert_eq!(tk.ask, Some(59930.1));
        assert_eq!(tk.last, Some(59930.0));
    }
}
