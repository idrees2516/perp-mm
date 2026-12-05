//! Hyperliquid — L1 perp DEX, the `POST /info` JSON API.
//!
//! **Verified live (2026-11-21, re-verified 2026-12-05)** against
//! `https://api.hyperliquid.xyz/info`:
//! `{"type":"l2Book","coin":"BTC"}` (book), `{"type":"allMids"}`,
//! `{"type":"meta"}` (perp universe), `{"type":"metaAndAssetCtxs"}`
//! (mark/funding/OI contexts), `{"type":"candleSnapshot",...}` (OHLCV)
//! — captured in `data/probes/hyperliquid_book.json` /
//! `hyperliquid_mids.json`.
//!
//! Book shape: `{"coin":"BTC","time":...,"levels":[[bidlevels...],
//! [asklevels...]]}` with `{"px":"60027.0","sz":"0.0015","n":1}`
//! entries — `levels[0]` bids best-first, `levels[1]` asks best-first.
//!
//! Orders go through `POST /exchange` with an EIP-712 signed action
//! (agent wallet signature over the Hyperliquid domain) — the private
//! path requires an EIP-712 signer, documented scaffolding only.
//! Fees: perps wood tier taker 0.045% / maker 0.015%, falling with
//! 14-day volume to maker 0.0% at platinum ($500M), plus HYPE-staking
//! discounts up to 40% and maker-program rebates −0.1..−0.3 bps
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

/// One perp's live asset context (`metaAndAssetCtxs[1][i]`).
#[derive(Clone, Copy, Debug, Default)]
pub struct HlAssetCtx {
    pub mark_px: f64,
    pub prev_day_px: f64,
    /// Funding rate per hour (fraction).
    pub funding: f64,
    /// Open interest in base units.
    pub open_interest: f64,
    /// 24h notional volume (USD).
    pub day_ntl_vlm: f64,
    /// Mark-vs-index premium (fraction).
    pub premium: f64,
}

/// One OHLCV candle from `candleSnapshot`.
#[derive(Clone, Copy, Debug, Default)]
pub struct HlCandle {
    /// Candle open (ms).
    pub ts_ms: u64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
    pub trades: u64,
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

    /// `{"type":"metaAndAssetCtxs"}` — the perp universe paired with
    /// its live asset contexts (mark, funding, OI, 24h volume).
    /// Verified live 2026-12-05: the response is a **tuple**
    /// `[universe, assetCtxs]`, index-aligned.
    pub fn meta_and_asset_ctxs(&self) -> Result<Vec<(String, HlAssetCtx)>, XError> {
        let v = self.post_info("{\"type\":\"metaAndAssetCtxs\"}")?;
        let mut out = Vec::new();
        // the response is a top-level TUPLE [meta, assetCtxs] where
        // meta = {"universe":[...],"marginTables":[...]} (NOT a bare
        // array) — verified live 2026-12-05
        let Some(top) = v.as_arr() else { return Ok(out) };
        let uni_rows: Vec<Value> = top
            .first()
            .and_then(|m| m.get("universe"))
            .and_then(|u| u.as_arr())
            .map(|s| s.to_vec())
            .unwrap_or_default();
        let ctx_rows: Vec<Value> = top
            .get(1)
            .and_then(|c| c.as_arr())
            .map(|s| s.to_vec())
            .unwrap_or_default();
        for (i, row) in uni_rows.iter().enumerate() {
            let Some(name) = row.get("name").and_then(|n| n.as_str()) else { continue };
            let ctx = ctx_rows.get(i);
            let sf = |k: &str| {
                ctx.and_then(|x| x.get(k))
                    .and_then(|x| x.as_str())
                    .and_then(|s| s.parse::<f64>().ok())
                    .unwrap_or(0.0)
            };
            out.push((
                name.to_string(),
                HlAssetCtx {
                    mark_px: sf("markPx"),
                    prev_day_px: sf("prevDayPx"),
                    funding: sf("funding"),
                    open_interest: sf("openInterest"),
                    day_ntl_vlm: sf("dayNtlVlm"),
                    premium: sf("premium"),
                },
            ));
        }
        Ok(out)
    }

    /// `{"type":"candleSnapshot","req":{coin,interval,startTime,endTime}}`
    /// — OHLCV candles (intervals "1m"…"1M", most recent 5000). Only
    /// OHLCV: no taker side per print — trade direction needs the WS
    /// `trades` subscription (see `WS_SUBSCRIBE`).
    pub fn candle_snapshot(
        &self,
        coin: &str,
        interval: &str,
        start_ms: u64,
        end_ms: u64,
    ) -> Result<Vec<HlCandle>, XError> {
        let body = format!(
            "{{\"type\":\"candleSnapshot\",\"req\":{{\"coin\":\"{}\",\"interval\":\"{}\",\"startTime\":{},\"endTime\":{}}}}}",
            crate::urlencode(coin),
            crate::urlencode(interval),
            start_ms,
            end_ms
        );
        let v = self.post_info(&body)?;
        let mut out = Vec::new();
        if let Some(rows) = v.as_arr() {
            for row in rows {
                let sf = |k: &str| {
                    row.get(k)
                        .and_then(|x| x.as_str())
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or(0.0)
                };
                let t = row.get("t").and_then(|x| x.as_u64()).unwrap_or(0);
                let n = row.get("n").and_then(|x| x.as_u64()).unwrap_or(0);
                out.push(HlCandle {
                    ts_ms: t,
                    open: sf("o"),
                    high: sf("h"),
                    low: sf("l"),
                    close: sf("c"),
                    volume: sf("v"),
                    trades: n,
                });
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

    /// Documented fee schedule (perp wood tier, zero 14d volume).
    /// The real ladder (hyperliquid.gitbook.io/trading/fees, verified
    /// 2026-12-05): maker 1.5 bps / taker 4.5 bps at wood, falling
    /// with 14-day volume — bronze 1.2/4.0 ($5M), silver 0.8/3.5
    /// ($25M), gold 0.4/3.0 ($100M), platinum 0.0/2.8 ($500M),
    /// diamond 0.0/2.6 ($2B), base 0.0/2.4 ($7B) — plus HYPE-staking
    /// discounts up to 40% and a maker program paying rebates
    /// (−0.1…−0.3 bps at 0.5–3% of 14d maker volume share).
    pub fn fee_schedule() -> FeeModel {
        FeeModel {
            maker: 0.00015,
            taker: 0.00045,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.0,
            note: "Hyperliquid perps wood tier: maker 1.5 / taker 4.5 bps; volume ladder to maker 0.0 at platinum ($500M 14d), maker program rebates −0.1..−0.3 bps; HYPE staking cuts both legs up to 40% (hyperliquid.gitbook.io/trading/fees)",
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

    #[test]
    fn parses_meta_and_asset_ctxs_tuple() {
        // verified live 2026-12-05: metaAndAssetCtxs = [meta, assetCtxs]
        // where meta = {"universe":[...]} and assetCtxs = [ctx,...]
        let t = Arc::new(MockTransport::with_post(
            r#"[{"universe":[{"name":"BTC","szDecimals":5,"maxLeverage":40},{"name":"ETH","szDecimals":4,"maxLeverage":25}]},[{"funding":"0.00001250","markPx":"113000.0","prevDayPx":"112000.0","openInterest":"82.1","dayNtlVlm":"123456789.0","premium":"0.0001"},{"funding":"-0.00000500","markPx":"4000.0","prevDayPx":"4010.0","openInterest":"500.0","dayNtlVlm":"98765432.0","premium":"-0.00005"}]]"#,
        ));
        let c = HyperliquidClient::new(t);
        let rows = c.meta_and_asset_ctxs().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].0, "BTC");
        assert_eq!(rows[0].1.mark_px, 113000.0);
        assert_eq!(rows[0].1.funding, 0.0000125);
        assert_eq!(rows[0].1.open_interest, 82.1);
        assert_eq!(rows[1].1.funding, -0.000005);
        assert_eq!(rows[1].1.day_ntl_vlm, 98765432.0);
    }

    #[test]
    fn parses_candle_snapshot() {
        // shape from the docs: {"t":open_ms,"T":close_ms,"s":coin,
        // "i":interval,"o","c","h","l","v":strings,"n":trades}
        let t = Arc::new(MockTransport::with_post(
            r#"[{"T":1681924499999,"c":"29258.0","h":"29309.0","i":"15m","l":"29250.0","n":189,"o":"29295.0","s":"BTC","t":1681923600000,"v":"0.98639"}]"#,
        ));
        let c = HyperliquidClient::new(t);
        let candles = c.candle_snapshot("BTC", "15m", 0, 0).unwrap();
        assert_eq!(candles.len(), 1);
        assert_eq!(candles[0].ts_ms, 1_681_923_600_000);
        assert_eq!(candles[0].open, 29295.0);
        assert_eq!(candles[0].close, 29258.0);
        assert_eq!(candles[0].volume, 0.98639);
        assert_eq!(candles[0].trades, 189);
    }
}
