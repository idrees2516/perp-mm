//! Paradex (the "TradeParadigm" lineage venue) — portfolio-margined
//! perps + everlasting options DEX.
//!
//! Verified live (2026-11-20): `GET https://api.prod.paradex.trade/v1
//! markets/` returns 10,397 markets (10,330 OPTION across BTC/ETH/SOL/
//! equities/commodities + 65 PERP + 2 SPOT) with protocol metadata
//! (price/IV bands, position limits, order-size increments);
//! `GET /v1/orderbook/{symbol}` returns the live per-market book
//! (`bids`/`asks` as string `{price, size}` rows — young books, the
//! venue is RFQ-primary through Paradigm).
//!
//! Auth (private): Paradex uses a JWT minted from a Stark-signed
//! challenge (secp256k1-stark, off-chain key derived from the API
//! secret). The signer is behind a trait — see [`ParadexSigner`] —
//! the crate itself never touches keys.

use std::sync::Arc;

use crate::json::Value;
use crate::types::{BookSnapshot, Level};
use crate::{HttpTransport, XError};

pub const MAINNET: &str = "https://api.prod.paradex.trade/v1";
pub const TESTNET: &str = "https://api.testnet.paradex.trade/v1";

/// Stark-signer for Paradex JWT auth (plug in an implementation; the
/// protocol signs a challenge with a secp256k1-stark key).
pub trait ParadexSigner: Send + Sync {
    fn sign(&self, message: &str) -> String;
}

/// Paradex REST client.
pub struct ParadexClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl ParadexClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> ParadexClient {
        ParadexClient { base: MAINNET.to_string(), transport }
    }

    pub fn testnet(transport: Arc<dyn HttpTransport>) -> ParadexClient {
        ParadexClient { base: TESTNET.to_string(), transport }
    }

    fn get_json(&self, path: &str) -> Result<Value, XError> {
        let url = format!("{}{}", self.base, path);
        let body = self.transport.get(&url)?;
        crate::json::parse(&body).map_err(|e| XError::Parse(format!("{path}: {e}")))
    }

    /// `GET /markets/` — all listed markets with protocol metadata.
    pub fn markets(&self) -> Result<Vec<Value>, XError> {
        let v = self.get_json("/markets/")?;
        Ok(v.get("results").and_then(|r| r.as_arr()).map(|a| a.to_vec()).unwrap_or_default())
    }

    /// Filtered market list (e.g. `asset_kind = "OPTION"`, `base_currency
    /// = "BTC"`).
    pub fn markets_filtered(
        &self,
        asset_kind: &str,
        base_currency: Option<&str>,
    ) -> Result<Vec<Value>, XError> {
        Ok(self
            .markets()?
            .into_iter()
            .filter(|m| m.get("asset_kind").and_then(|v| v.as_str()) == Some(asset_kind))
            .filter(|m| match base_currency {
                None => true,
                Some(b) => m.get("base_currency").and_then(|v| v.as_str()) == Some(b),
            })
            .collect())
    }

    /// `GET /orderbook/{symbol}` — normalized book (string prices).
    pub fn orderbook(&self, symbol: &str) -> Result<BookSnapshot, XError> {
        let path = format!("/orderbook/{}", crate::urlencode(symbol));
        let v = self.get_json(&path)?;
        Self::parse_book(&v, symbol)
    }

    fn parse_book(v: &Value, symbol: &str) -> Result<BookSnapshot, XError> {
        let ts = v
            .get("last_updated_at")
            .and_then(|t| t.as_f64())
            .map(|t| if t > 1e12 { t as u64 } else { (t * 1000.0) as u64 })
            .unwrap_or(0);
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for (dst, key) in [(&mut bids, "bids"), (&mut asks, "asks")] {
            if let Some(arr) = v.get(key).and_then(|x| x.as_arr()) {
                for row in arr {
                    let px = row.get("price").and_then(|p| p.as_f64());
                    let sz = row.get("size").and_then(|s| s.as_f64());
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

    /// The nearest-2-expiry option chain slice around spot (the
    /// desk's RFQ quoting universe on this venue).
    pub fn option_universe(&self, base: &str, now_ms: u64) -> Result<Vec<String>, XError> {
        let opts = self.markets_filtered("OPTION", Some(base))?;
        let mut expiries: Vec<u64> = opts
            .iter()
            .filter_map(|m| m.get("expiry_at").and_then(|v| v.as_u64()))
            .filter(|e| *e > now_ms)
            .collect();
        expiries.sort();
        expiries.dedup();
        let nearest: std::collections::HashSet<u64> =
            expiries.into_iter().take(2).collect();
        Ok(opts
            .iter()
            .filter(|m| {
                m.get("expiry_at")
                    .and_then(|v| v.as_u64())
                    .map(|e| nearest.contains(&e))
                    .unwrap_or(false)
            })
            .filter_map(|m| m.get("symbol").and_then(|v| v.as_str()).map(String::from))
            .collect())
    }

    /// JWT auth scaffolding: `Authorization: Bearer <jwt>` headers.
    pub fn jwt_headers(jwt: &str) -> Vec<(String, String)> {
        vec![("Authorization".to_string(), format!("Bearer {jwt}"))]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    /// Real captured perp book (data/probes/paradex_perp_book.json,
    /// truncated): bids/asks as string rows.
    const REAL_BOOK: &str = r#"{"market":"BTC-USD-PERP","seq_no":123,"last_updated_at":1795146294,
        "asks":[{"price":"62118.1","size":"0.0006"},{"price":"62118.2","size":"0.0012"}],
        "bids":[{"price":"61812.0","size":"0.01372"},{"price":"61811.9","size":"0.004"}]}"#;

    #[test]
    fn parses_real_paradex_book() {
        let v = crate::json::parse(REAL_BOOK).unwrap();
        let b = ParadexClient::parse_book(&v, "BTC-USD-PERP").unwrap();
        assert_eq!(b.best_bid().unwrap().price, 61812.0);
        assert_eq!(b.best_ask().unwrap().price, 62118.1);
        assert_eq!(b.instrument, "BTC-USD-PERP");
        assert_eq!(b.ts_ms, 1_795_146_294_000);
    }

    #[test]
    fn markets_url_and_results() {
        let t = Arc::new(MockTransport::with_get(
            r#"{"results":[{"symbol":"BTC-USD-PERP","asset_kind":"PERP","base_currency":"BTC"}]}"#,
        ));
        let c = ParadexClient::new(t.clone());
        let ms = c.markets().unwrap();
        assert_eq!(ms.len(), 1);
        let calls = t.calls.lock().unwrap();
        assert_eq!(calls[0].0, "https://api.prod.paradex.trade/v1/markets/");
    }
}
