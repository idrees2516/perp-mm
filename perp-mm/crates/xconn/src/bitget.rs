//! Bitget — mix market v2 (USDT perp futures).
//!
//! **Verified live (2026-11-21)** against
//! `https://api.bitget.com/api/v2/mix/market/merge-depth?symbol=BTCUSDT&productType=USDT-FUTURES`
//! and `/api/v2/mix/market/ticker` (captured in
//! `data/probes/bitget_book.json`): bodies are
//! `{"code":"00000","msg":"success","data":{...}}`; depth rows are
//! NUMERIC `[price, size]` arrays, asks ascending / bids descending.
//!
//! Auth (private): `ACCESS-KEY` / `ACCESS-SIGN` (base64 HMAC-SHA256 of
//! timestamp + method + requestPath + queryString + body) /
//! `ACCESS-TIMESTAMP` / `ACCESS-PASSPHRASE` headers. Fees: USDT futures
//! maker 0.02% / taker 0.06% (documented base tier,
//! bitget.com/support/articles/12560603817155).

use std::sync::Arc;

use crate::json::Value;
use crate::sha256::{b64, hmac_sha256};
use crate::types::{BookSnapshot, FeeModel, Level, Ticker, Trade};
use crate::{HttpTransport, XError};

pub const REST_MAINNET: &str = "https://api.bitget.com";
pub const WS_PUBLIC: &str = "wss://ws.bitget.com/v2/ws/public";

/// Bitget API credentials.
#[derive(Clone)]
pub struct Credentials {
    pub api_key: String,
    pub secret_key: String,
    pub passphrase: String,
}

/// Bitget v2 mix-market client.
pub struct BitgetClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl BitgetClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> BitgetClient {
        BitgetClient { base: REST_MAINNET.to_string(), transport }
    }

    fn get_json(&self, path_query: &str) -> Result<Value, XError> {
        let url = format!("{}{}", self.base, path_query);
        let body = self.transport.get(&url)?;
        let v = crate::json::parse(&body).map_err(XError::Parse)?;
        if v.get("code").and_then(|c| c.as_str()) != Some("00000") {
            let msg = v
                .get("msg")
                .and_then(|m| m.as_str())
                .unwrap_or("bitget error")
                .to_string();
            return Err(XError::Api(msg));
        }
        Ok(v)
    }

    /// v2 sign string: `timestamp + method + requestPath + queryString
    /// + body` (empty parts omitted positionally — same as OKX's
    /// direct concatenation).
    pub fn string_to_sign(timestamp: &str, method: &str, request_path: &str, query_or_body: &str) -> String {
        format!("{timestamp}{method}{request_path}{query_or_body}")
    }

    pub fn signed_headers(
        creds: &Credentials,
        timestamp: &str,
        method: &str,
        request_path: &str,
        query_or_body: &str,
    ) -> Vec<(&'static str, String)> {
        let sts = Self::string_to_sign(timestamp, method, request_path, query_or_body);
        let sign = b64(&hmac_sha256(creds.secret_key.as_bytes(), sts.as_bytes()));
        vec![
            ("ACCESS-KEY", creds.api_key.clone()),
            ("ACCESS-SIGN", sign),
            ("ACCESS-TIMESTAMP", timestamp.to_string()),
            ("ACCESS-PASSPHRASE", creds.passphrase.clone()),
            ("Content-Type", "application/json".to_string()),
        ]
    }

    /// `GET /api/v2/mix/market/merge-depth` — normalized (numeric rows,
    /// asks ascending / bids descending per the live capture).
    pub fn merge_depth(&self, symbol: &str, product_type: &str) -> Result<BookSnapshot, XError> {
        let v = self.get_json(&format!(
            "/api/v2/mix/market/merge-depth?symbol={}&productType={}",
            crate::urlencode(symbol),
            crate::urlencode(product_type)
        ))?;
        let d = v.get("data").cloned().unwrap_or(Value::Null);
        let ts = v.get("requestTime").and_then(|t| t.as_u64()).unwrap_or(0);
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for (out, key) in [(&mut bids, "bids"), (&mut asks, "asks")] {
            if let Some(rows) = d.get(key).and_then(|a| a.as_arr()) {
                for row in rows {
                    if let Some(f) = row.as_arr() {
                        let price = f.first().and_then(|p| p.as_f64());
                        let size = f.get(1).and_then(|p| p.as_f64());
                        if let (Some(p), Some(s)) = (price, size) {
                            out.push(Level { price: p, size: s });
                        }
                    }
                }
            }
        }
        Ok(BookSnapshot { instrument: symbol.to_string(), ts_ms: ts, bids, asks })
    }

    /// `GET /api/v2/mix/market/ticker` — one row per symbol.
    pub fn ticker(&self, symbol: &str, product_type: &str) -> Result<Ticker, XError> {
        let v = self.get_json(&format!(
            "/api/v2/mix/market/ticker?symbol={}&productType={}",
            crate::urlencode(symbol),
            crate::urlencode(product_type)
        ))?;
        let row = v
            .get("data")
            .and_then(|d| d.as_arr())
            .and_then(|a| a.first())
            .cloned()
            .ok_or_else(|| XError::Parse("no ticker row".into()))?;
        let p = |k: &str| row.get(k).and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
        Ok(Ticker {
            instrument: symbol.to_string(),
            ts_ms: row.get("ts").and_then(|t| t.as_u64()).unwrap_or(0),
            bid: p("bidPr"),
            bid_size: p("bidSz"),
            ask: p("askPr"),
            ask_size: p("askSz"),
            last: p("lastPr"),
            mark: None,
            index: None,
            funding_rate: None,
            ..Default::default()
        })
    }

    /// `GET /api/v2/mix/market/fills` — recent public trades.
    pub fn fills(&self, symbol: &str, product_type: &str, limit: u32) -> Result<Vec<Trade>, XError> {
        let v = self.get_json(&format!(
            "/api/v2/mix/market/fills?symbol={}&productType={}&limit={}",
            crate::urlencode(symbol),
            crate::urlencode(product_type),
            limit
        ))?;
        let rows = v
            .get("data")
            .and_then(|d| d.as_arr())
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
                    ts_ms: t.get("ts").and_then(|x| x.as_u64()).unwrap_or(0),
                    price: px,
                    size: sz,
                    side: if side == "buy" { 1.0 } else { -1.0 },
                })
            })
            .collect())
    }

    /// Documented fee schedule (USDT-FUTURES base tier).
    pub fn fee_schedule() -> FeeModel {
        FeeModel {
            maker: 0.0002,
            taker: 0.0006,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.0,
            note: "Bitget USDT-FUTURES base tier: maker 0.02% / taker 0.06% (documented at bitget.com/support/articles/12560603817155; BGB/VIP discounts exist)",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    #[test]
    fn sign_string_is_direct_concatenation() {
        let sts = BitgetClient::string_to_sign(
            "1795278000000",
            "GET",
            "/api/v2/mix/market/ticker",
            "?symbol=BTCUSDT&productType=USDT-FUTURES",
        );
        assert_eq!(sts, "1795278000000GET/api/v2/mix/market/ticker?symbol=BTCUSDT&productType=USDT-FUTURES");
    }

    #[test]
    fn parses_real_merge_depth_shape() {
        // captured live 2026-11-21 (data/probes/bitget_book.json):
        // NUMERIC [price, size] rows
        let t = Arc::new(MockTransport::with_get(
            r#"{"code":"00000","msg":"success","requestTime":1795278582071,"data":{"asks":[[60011.6,1.4409],[60011.9,0.0001]],"bids":[[60010.1,0.0005],[60009.8,0.044]]}}"#,
        ));
        let c = BitgetClient::new(t);
        let b = c.merge_depth("BTCUSDT", "USDT-FUTURES").unwrap();
        assert_eq!(b.best_bid().unwrap().price, 60010.1);
        assert_eq!(b.best_ask().unwrap().price, 60011.6);
        assert_eq!(b.best_ask().unwrap().size, 1.4409);
    }
}
