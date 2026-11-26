//! Hyperliquid — L1 perp DEX, the `POST /info` JSON API.
//!
//! **Verified live (2026-11-21)** against `https://api.hyperliquid.xyz/info`:
//! `{"type":"l2Book","coin":"BTC"}` (book), `{"type":"allMids"}`,
//! `{"type":"meta"}` (perp universe) — captured in
//! `data/probes/hyperliquid_book.json` / `hyperliquid_mids.json`.
//!
//! Book shape: `{"coin":"BTC","time":...,"levels":[[bidlevels...],
//! [asklevels...]]}` with `{"px":"60027.0","sz":"0.0015","n":1}`
//! entries — `levels[0]` bids best-first, `levels[1]` asks best-first.
//!
//! Orders go through `POST /exchange` with an EIP-712 signed action
//! (agent wallet signature over the Hyperliquid domain) — the private
//! path requires an EIP-712 signer, documented scaffolding only.
//! Fees: perps taker 0.045% / maker 0.015% base tier
//! (hyperliquid.gitbook.io/trading/fees).

use std::sync::Arc;

use crate::json::Value;
use crate::types::{BookSnapshot, FeeModel, Level, Ticker};
use crate::{HttpTransport, XError};

pub const REST_INFO: &str = "https://api.hyperliquid.xyz/info";
pub const REST_EXCHANGE: &str = "https://api.hyperliquid.xyz/exchange";
pub const WS_SUBSCRIBE: &str = "wss://api.hyperliquid.xyz/ws";

/// Hyperliquid API credentials (agent wallet; the exchange path is
/// EIP-712-signed — the signer lives outside this crate).
#[derive(Clone)]
pub struct Credentials {
    /// 0x-address of the agent/trading wallet.
    pub address: String,
}

/// Hyperliquid info-API client.
pub struct HyperliquidClient {
    pub info_url: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl HyperliquidClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> HyperliquidClient {
        HyperliquidClient { info_url: REST_INFO.to_string(), transport }
    }

    fn post_info(&self, body: &str) -> Result<Value, XError> {
        let out = self
            .transport
            .post(&self.info_url, body, &[("Content-Type", "application/json".to_string())])?;
        crate::json::parse(&out).map_err(XError::Parse)
    }

    /// `{"type":"l2Book","coin":...}` — normalized (best-first both
    /// sides; the venue returns them that way).
    pub fn l2_book(&self, coin: &str) -> Result<BookSnapshot, XError> {
        let body = format!("{{\"type\":\"l2Book\",\"coin\":\"{}\"}}", crate::urlencode(coin));
        let v = self.post_info(&body)?;
        let ts = v.get("time").and_then(|t| t.as_u64()).unwrap_or(0);
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        if let Some(levels) = v.get("levels").and_then(|l| l.as_arr()) {
            for (i, out) in [Some(&mut bids), Some(&mut asks)].into_iter().flatten().enumerate() {
                if let Some(rows) = levels.get(i).and_then(|l| l.as_arr()) {
                    for row in rows {
                        let px = row.get("px").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
                        let sz = row.get("sz").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
                        if let (Some(p), Some(s)) = (px, sz) {
                            out.push(Level { price: p, size: s });
                        }
                    }
                }
            }
        }
        Ok(BookSnapshot { instrument: coin.to_string(), ts_ms: ts, bids, asks })
    }

    /// `{"type":"allMids"}` — mid prices for every coin
    /// (`{"mids":{"BTC":"60025.0",...}}`), string values.
    pub fn all_mids(&self) -> Result<Vec<(String, f64)>, XError> {
        let v = self.post_info("{\"type\":\"allMids\"}")?;
        let mut out = Vec::new();
        let mids = v.get("mids").cloned().unwrap_or(Value::Null);
        if let Value::Obj(pairs) = mids {
            for (k, val) in pairs {
                if let Some(s) = val.as_str() {
                    if let Ok(p) = s.parse::<f64>() {
                        out.push((k, p));
                    }
                }
            }
        }
        Ok(out)
    }

    /// `{"type":"meta"}` — the perp universe (names, max leverage).
    pub fn perp_meta(&self) -> Result<Vec<String>, XError> {
        let v = self.post_info("{\"type\":\"meta\"}")?;
        let mut out = Vec::new();
        if let Some(universe) = v.get("universe").and_then(|u| u.as_arr()) {
            for row in universe {
                if let Some(name) = row.get("name").and_then(|n| n.as_str()) {
                    out.push(name.to_string());
                }
            }
        }
        Ok(out)
    }

    /// A best-bid/best-ask ticker synthesized from the l2 book (the
    /// info API has no ticker endpoint — this is the venue-native
    /// way to get a two-sided quote).
    pub fn ticker_from_book(&self, coin: &str) -> Result<Ticker, XError> {
        let b = self.l2_book(coin)?;
        Ok(Ticker {
            instrument: coin.to_string(),
            ts_ms: b.ts_ms,
            bid: b.best_bid().map(|l| l.price),
            bid_size: b.best_bid().map(|l| l.size),
            ask: b.best_ask().map(|l| l.price),
            ask_size: b.best_ask().map(|l| l.size),
            last: None,
            mark: None,
            index: None,
            funding_rate: None,
            ..Default::default()
        })
    }

    /// Documented fee schedule (perp base tier).
    pub fn fee_schedule() -> FeeModel {
        FeeModel {
            maker: 0.00015,
            taker: 0.00045,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.0,
            note: "Hyperliquid perps base tier: taker 0.045% / maker 0.015% (documented at hyperliquid.gitbook.io/trading/fees; HIP-2 growth mode can cut the taker leg further)",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    #[test]
    fn parses_real_l2_book_shape() {
        // captured live 2026-11-21 (data/probes/hyperliquid_book.json)
        let t = Arc::new(MockTransport::with_post(
            r#"{"coin":"BTC","time":1795278566230,"levels":[[{"px":"60027.0","sz":"0.0015","n":1},{"px":"60023.0","sz":"0.48133","n":2}],[{"px":"60027.5","sz":"0.02","n":1},{"px":"60028.0","sz":"0.10","n":2}]]}"#,
        ));
        let c = HyperliquidClient::new(t);
        let b = c.l2_book("BTC").unwrap();
        assert_eq!(b.best_bid().unwrap().price, 60027.0);
        assert_eq!(b.best_ask().unwrap().price, 60027.5);
        assert_eq!(b.best_ask().unwrap().size, 0.02);
        assert_eq!(b.ts_ms, 1_795_278_566_230);
    }

    #[test]
    fn ticker_synthesizes_from_book() {
        let t = Arc::new(MockTransport::with_post(
            r#"{"coin":"BTC","time":1795278566230,"levels":[[{"px":"100.0","sz":"1","n":1}],[{"px":"101.0","sz":"2","n":1}]]}"#,
        ));
        let c = HyperliquidClient::new(t);
        let tk = c.ticker_from_book("BTC").unwrap();
        assert_eq!(tk.bid, Some(100.0));
        assert_eq!(tk.ask, Some(101.0));
        assert_eq!(tk.ask_size, Some(2.0));
    }
}
