//! Lighter — zk-rollup perp + spot DEX on Ethereum (lighter.xyz), the
//! `mainnet.zklighter.elliot.ai` REST API (v1).
//!
//! **Shapes verified live (2026-12-05)** against mainnet (235 active
//! perp markets, every one zero-fee for Standard Accounts — see
//! `data/probes/lighter_orderbooks_mainnet.json`) and the public
//! testnet `https://api.testnet.lighter.xyz`. The mainnet WAF is
//! User-Agent-sensitive: a browser-like UA passes, the default
//! curl UA is refused with 403 — the CurlTransport sends one.
//!
//! * `GET /api/v1/orderBooks` — the market catalog: per-market
//!   `taker_fee`/`maker_fee` as decimal strings, min sizes, decimals,
//!   status. Mainnet perps: **0 maker / 0 taker for Standard
//!   Accounts** (docs.lighter.xyz/trading/trading-fees — regular
//!   orders; TWAP/RFQ pay 1 bp; opt-in Premium/Advanced accounts get
//!   a maker 0.40 bps / taker 2.80 bps table with LIT-staking
//!   discounts down to 0.32/2.24 bps).
//! * `GET /api/v1/orderBookDetails?market_id=` — per-market stats:
//!   `mark_price`, `index_price`, `last_trade_price`, open interest,
//!   daily volume/high/low (numbers), margin fractions.
//! * `GET /api/v1/orderBookOrders?market_id=&limit=[&n_sig_figs=]` —
//!   the resting book: raw `asks`/`bids` order rows (ascending /
//!   descending = best-first) plus aggregated `ask_levels`/`bid_levels`
//!   `{price,size,orders}` when `n_sig_figs` is passed.
//! * `GET /api/v1/recentTrades?market_id=&limit=` — trade prints with
//!   `timestamp` (ms), `size`, `price` strings and `is_maker_ask`:
//!   maker was the ask ⇒ the taker **bought** ⇒ `side = +1`.
//!
//! Orders go through `POST /api/v1/orders` with an HMAC-SHA256
//! signature over the body under the `LIGHTER_API_KEY` /
//! `LIGHTER_API_SECRET` headers created from an in-app API key (the
//! wallet never leaves the venue) — documented scaffolding only; the
//! signer lives outside this crate.

use std::sync::Arc;

use crate::json::Value;
use crate::types::{BookSnapshot, FeeModel, Level};
use crate::{HttpTransport, XError};

pub const REST_MAINNET: &str = "https://mainnet.zklighter.elliot.ai";
pub const REST_TESTNET: &str = "https://api.testnet.lighter.xyz";
/// Lighter on Robinhood Chain (same API, different L2).
pub const REST_RH_MAINNET: &str = "https://api.rh.lighter.xyz";
pub const WS_MAINNET: &str = "wss://mainnet.zklighter.elliot.ai/ws";

/// Lighter API credentials (in-app API key; the private path is
/// HMAC-signed — the signer lives outside this crate).
#[derive(Clone)]
pub struct Credentials {
    pub api_key: String,
    pub api_secret: String,
}

/// One row of the `orderBooks` catalog.
#[derive(Clone, Debug, Default)]
pub struct LighterMarket {
    pub market_id: i64,
    pub symbol: String,
    /// "perp" | "spot".
    pub market_type: String,
    pub status: String,
    /// Maker/taker fee as a fraction ("0.0000" → 0.0).
    pub maker_fee: f64,
    pub taker_fee: f64,
    pub min_base_amount: f64,
    pub min_quote_amount: f64,
    pub size_decimals: u32,
    pub price_decimals: u32,
}

/// Per-market stats from `orderBookDetails` (numbers, not strings).
#[derive(Clone, Debug, Default)]
pub struct LighterMarketStats {
    pub market_id: i64,
    pub symbol: String,
    pub mark_price: f64,
    pub index_price: f64,
    pub last_trade_price: f64,
    pub open_interest: f64,
    pub daily_trades: f64,
    pub daily_base_volume: f64,
    pub daily_quote_volume: f64,
    pub daily_low: f64,
    pub daily_high: f64,
}

/// Lighter REST client (public market data).
pub struct LighterClient {
    pub base_url: String,
    pub transport: Arc<dyn HttpTransport>,
}

fn f_of(v: &Value, key: &str) -> f64 {
    // numbers come as JSON numbers in orderBookDetails and as decimal
    // strings in orderBooks/recentTrades — accept both
    match v.get(key) {
        Some(Value::Num(x)) => *x,
        Some(Value::Str(s)) => s.parse().unwrap_or(0.0),
        _ => 0.0,
    }
}

fn s_of(v: &Value, key: &str) -> String {
    v.get(key).and_then(|x| x.as_str()).unwrap_or("").to_string()
}

fn i_of(v: &Value, key: &str) -> i64 {
    match v.get(key) {
        Some(Value::Num(x)) => *x as i64,
        Some(Value::Str(s)) => s.parse().unwrap_or(0),
        _ => 0,
    }
}

impl LighterClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> LighterClient {
        LighterClient { base_url: REST_MAINNET.to_string(), transport }
    }

    /// Point the client at another environment (testnet / Robinhood Chain).
    pub fn with_base(mut self, base: &str) -> LighterClient {
        self.base_url = base.to_string();
        self
    }

    fn get(&self, path: &str) -> Result<Value, XError> {
        let url = format!("{}{}", self.base_url, path);
        let out = self.transport.get(&url)?;
        crate::json::parse(&out).map_err(XError::Parse)
    }

    fn check_code(&self, v: &Value) -> Result<(), XError> {
        // the venue answers {"code":200,...} on success and
        // {"code":20001,"message":"invalid param "} on a bad request
        match v.get("code").and_then(|c| c.as_i64()) {
            Some(c) if c != 200 => {
                let msg = s_of(v, "message");
                Err(XError::Api(format!("lighter code {c}: {msg}")))
            }
            _ => Ok(()),
        }
    }

    /// `GET /api/v1/orderBooks` — the full market catalog (id → symbol,
    /// type, fee schedule, min sizes, decimals).
    pub fn order_books(&self) -> Result<Vec<LighterMarket>, XError> {
        let v = self.get("/api/v1/orderBooks")?;
        self.check_code(&v)?;
        let mut out = Vec::new();
        if let Some(rows) = v.get("order_books").and_then(|o| o.as_arr()) {
            for row in rows {
                if s_of(row, "status") != "active" {
                    continue;
                }
                out.push(LighterMarket {
                    market_id: i_of(row, "market_id"),
                    symbol: s_of(row, "symbol"),
                    market_type: s_of(row, "market_type"),
                    status: s_of(row, "status"),
                    maker_fee: f_of(row, "maker_fee"),
                    taker_fee: f_of(row, "taker_fee"),
                    min_base_amount: f_of(row, "min_base_amount"),
                    min_quote_amount: f_of(row, "min_quote_amount"),
                    size_decimals: i_of(row, "supported_size_decimals") as u32,
                    price_decimals: i_of(row, "supported_price_decimals") as u32,
                });
            }
        }
        Ok(out)
    }

    /// `GET /api/v1/orderBookDetails?market_id=` — mark/index/last,
    /// open interest and daily stats for one market (or every market
    /// when `market_id` is `None` with the `filter` query).
    pub fn order_book_details(&self, market_id: Option<i64>) -> Result<Vec<LighterMarketStats>, XError> {
        let path = match market_id {
            Some(id) => format!("/api/v1/orderBookDetails?market_id={id}"),
            None => "/api/v1/orderBookDetails".to_string(),
        };
        let v = self.get(&path)?;
        self.check_code(&v)?;
        let mut out = Vec::new();
        if let Some(rows) = v.get("order_book_details").and_then(|o| o.as_arr()) {
            for row in rows {
                out.push(LighterMarketStats {
                    market_id: i_of(row, "market_id"),
                    symbol: s_of(row, "symbol"),
                    mark_price: f_of(row, "mark_price"),
                    index_price: f_of(row, "index_price"),
                    last_trade_price: f_of(row, "last_trade_price"),
                    open_interest: f_of(row, "open_interest"),
                    daily_trades: f_of(row, "daily_trades_count"),
                    daily_base_volume: f_of(row, "daily_base_token_volume"),
                    daily_quote_volume: f_of(row, "daily_quote_token_volume"),
                    daily_low: f_of(row, "daily_price_low"),
                    daily_high: f_of(row, "daily_price_high"),
                });
            }
        }
        Ok(out)
    }

    /// `GET /api/v1/orderBookOrders?market_id=&limit=&n_sig_figs=` —
    /// the normalized two-sided book. Prefers the venue-side
    /// aggregated `ask_levels`/`bid_levels` (present when
    /// `n_sig_figs` is passed); otherwise aggregates the raw order
    /// rows by price client-side. Both raw arrays are best-first
    /// (asks ascending, bids descending — verified live).
    pub fn order_book(&self, market_id: i64, limit: i64) -> Result<BookSnapshot, XError> {
        let path =
            format!("/api/v1/orderBookOrders?market_id={market_id}&limit={limit}&n_sig_figs=5");
        let v = self.get(&path)?;
        self.check_code(&v)?;

        let mut bids: Vec<Level> = Vec::new();
        let mut asks: Vec<Level> = Vec::new();
        if let Some(levels) = v.get("bid_levels").and_then(|l| l.as_arr()) {
            for row in levels {
                let p = f_of(row, "price");
                let s = f_of(row, "size");
                if p > 0.0 && s > 0.0 {
                    bids.push(Level { price: p, size: s });
                }
            }
        } else if let Some(rows) = v.get("bids").and_then(|b| b.as_arr()) {
            bids = aggregate_orders(rows);
        }
        if let Some(levels) = v.get("ask_levels").and_then(|l| l.as_arr()) {
            for row in levels {
                let p = f_of(row, "price");
                let s = f_of(row, "size");
                if p > 0.0 && s > 0.0 {
                    asks.push(Level { price: p, size: s });
                }
            }
        } else if let Some(rows) = v.get("asks").and_then(|b| b.as_arr()) {
            asks = aggregate_orders(rows);
        }
        // defensive re-sort: bids descending, asks ascending (best-first)
        bids.sort_by(|a, b| b.price.partial_cmp(&a.price).unwrap_or(std::cmp::Ordering::Equal));
        asks.sort_by(|a, b| a.price.partial_cmp(&b.price).unwrap_or(std::cmp::Ordering::Equal));

        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        Ok(BookSnapshot {
            instrument: format!("lighter:{market_id}"),
            ts_ms: now_ms,
            bids,
            asks,
        })
    }

    /// `GET /api/v1/recentTrades?market_id=&limit=` — the last
    /// `limit` (≤ 100) prints, normalized into `(ts_ms, price, size,
    /// side)` rows. `is_maker_ask` = true ⇒ the resting order was the
    /// ask ⇒ the taker crossed up and **bought** ⇒ `side = +1`;
    /// false ⇒ taker sold ⇒ `side = -1`.
    pub fn recent_trades(&self, market_id: i64, limit: i64) -> Result<Vec<(u64, f64, f64, f64)>, XError> {
        let path = format!("/api/v1/recentTrades?market_id={market_id}&limit={limit}");
        let v = self.get(&path)?;
        self.check_code(&v)?;
        let mut out = Vec::new();
        if let Some(rows) = v.get("trades").and_then(|t| t.as_arr()) {
            for row in rows {
                if s_of(row, "type") != "trade" {
                    continue; // skip liquidation / deleverage prints
                }
                let ts = i_of(row, "timestamp") as u64;
                let px = f_of(row, "price");
                let amt = f_of(row, "size");
                let side = if matches!(row.get("is_maker_ask"), Some(Value::Bool(true))) { 1.0 } else { -1.0 };
                if ts > 0 && px > 0.0 && amt > 0.0 {
                    out.push((ts, px, amt, side));
                }
            }
        }
        Ok(out)
    }

    /// Documented Standard-Account fee schedule (regular orders):
    /// zero maker / zero taker. Premium/Advanced opt-in accounts pay
    /// maker 4.0 bps / taker 28.0 bps with LIT-staking discounts —
    /// never worth it for a resting-quote maker, so the maker model
    /// here is zero and the venue's own per-market numbers (read
    /// live from `orderBooks`) always win at runtime.
    pub fn fee_schedule() -> FeeModel {
        FeeModel {
            maker: 0.0,
            taker: 0.0,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.0,
            note: "Lighter Standard Account: 0 maker / 0 taker on regular perp+spot orders (docs.lighter.xyz/trading/trading-fees); TWAP/RFQ 1 bp; opt-in Premium accounts maker 4.0 / taker 28.0 bps with LIT staking discounts",
        }
    }
}

/// Aggregate raw order rows `{price, remaining_base_amount}` by price.
fn aggregate_orders(rows: &[Value]) -> Vec<Level> {
    let mut acc: Vec<Level> = Vec::new();
    for row in rows {
        let p = f_of(row, "price");
        let s = f_of(row, "remaining_base_amount");
        if p <= 0.0 || s <= 0.0 {
            continue;
        }
        match acc.iter_mut().find(|l| l.price == p) {
            Some(l) => l.size += s,
            None => acc.push(Level { price: p, size: s }),
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    // captured live from https://api.testnet.lighter.xyz/api/v1/orderBooks
    // (2026-12-05) — the BTC perp row: zero fees, min sizes, decimals.
    const ORDER_BOOKS: &str = r#"{"code":200,"order_books":[{"symbol":"LIT/USDC","market_id":4099,"market_type":"spot","base_asset_id":2,"quote_asset_id":3,"status":"active","taker_fee":"0.0000","is_taker_fee_enabled":true,"maker_fee":"0.0000","is_maker_fee_enabled":true,"liquidation_fee":"0.0000","min_base_amount":"1.00","min_quote_amount":"0.001000","order_quote_limit":"281474976.710655","supported_size_decimals":2,"supported_price_decimals":4,"supported_quote_decimals":6,"created_at":"1795880184961","multiplier":"1.000000000000000000","start_timestamp":0,"end_timestamp":0,"open_interest":"0.000000","outcome":0,"operator_account_index":1,"fee_collector_account_index":0,"settlement_cap":0,"settlement_type":0,"settlement_price":0,"default_price":0,"is_frozen":false,"market_deployer":"lighter"},{"symbol":"BTC","market_id":4096,"market_type":"perp","base_asset_id":0,"quote_asset_id":0,"status":"active","taker_fee":"0.0000","is_taker_fee_enabled":true,"maker_fee":"0.0000","is_maker_fee_enabled":true,"liquidation_fee":"1.0000","min_base_amount":"0.00020","min_quote_amount":"10.000000","order_quote_limit":"281474976.710655","supported_size_decimals":5,"supported_price_decimals":1,"supported_quote_decimals":6,"created_at":"1795880182185","multiplier":"1.000000000000000000","start_timestamp":0,"end_timestamp":0,"open_interest":"216.030110","outcome":0,"operator_account_index":1,"fee_collector_account_index":0,"settlement_cap":0,"settlement_type":0,"settlement_price":0,"default_price":0,"is_frozen":false,"market_deployer":"lighter"}]}"#;

    // captured live from
    // https://api.testnet.lighter.xyz/api/v1/recentTrades?market_id=4096&limit=1
    // (2026-12-05) — is_maker_ask:true, so the taker BOUGHT (dir +1).
    const RECENT_TRADES: &str = r#"{"code":200,"trades":[{"trade_id":1000009115,"trade_id_str":"1000009115","tx_hash":"00000000033b7769","type":"trade","market_id":4096,"market_symbol":"BTC","market_kind":"perps","size":"0.00116","price":"43433.4","usd_amount":"50.382744","ask_id":562949965150036,"bid_id":844424918893261,"ask_account_id":246,"bid_account_id":213,"is_maker_ask":true,"block_height":130768,"timestamp":1796487314232,"taker_fee":280,"maker_fee":40,"transaction_time":1796487314381368}]}"#;

    // captured live from
    // https://api.testnet.lighter.xyz/api/v1/orderBookOrders?market_id=4096&limit=3&n_sig_figs=5
    // (2026-12-05) — aggregated levels, asks ascending / bids
    // descending (best-first), sizes as decimal strings.
    const BOOK: &str = r#"{"code":200,"total_asks":3,"asks":[{"order_id":"562949959038225","remaining_base_amount":"3.28851","price":"44061.3","order_expiry":1798910861175},{"order_id":"562949963929116","remaining_base_amount":"6.57653","price":"44064.6","order_expiry":1799056576679}],"total_bids":2,"bids":[{"order_id":"562949960992026","remaining_base_amount":"0.57715","price":"43400.1","order_expiry":1799056589291}],"group_size":100,"ask_levels":[{"price":"44061.3","size":"3.28851","orders":1},{"price":"44064.6","size":"6.57653","orders":1}],"bid_levels":[{"price":"43400.1","size":"0.57715","orders":1}]}"#;

    #[test]
    fn parses_order_books_catalog() {
        let t = Arc::new(MockTransport::with_get(ORDER_BOOKS));
        let c = LighterClient::new(t);
        let books = c.order_books().unwrap();
        assert_eq!(books.len(), 2);
        let btc = books.iter().find(|m| m.symbol == "BTC").unwrap();
        assert_eq!(btc.market_id, 4096);
        assert_eq!(btc.market_type, "perp");
        assert_eq!(btc.maker_fee, 0.0);
        assert_eq!(btc.taker_fee, 0.0);
        assert_eq!(btc.min_base_amount, 0.00020);
        assert_eq!(btc.size_decimals, 5);
        assert_eq!(btc.price_decimals, 1);
    }

    #[test]
    fn parses_recent_trades_with_taker_direction() {
        let t = Arc::new(MockTransport::with_get(RECENT_TRADES));
        let c = LighterClient::new(t);
        let trades = c.recent_trades(4096, 1).unwrap();
        assert_eq!(trades.len(), 1);
        let (ts, px, sz, side) = trades[0];
        assert_eq!(ts, 1_796_487_314_232);
        assert_eq!(px, 43433.4);
        assert_eq!(sz, 0.00116);
        assert_eq!(side, 1.0); // is_maker_ask ⇒ taker buy
    }

    #[test]
    fn parses_aggregated_book_levels() {
        let t = Arc::new(MockTransport::with_get(BOOK));
        let c = LighterClient::new(t);
        let b = c.order_book(4096, 3).unwrap();
        assert_eq!(b.best_bid().unwrap().price, 43400.1);
        assert_eq!(b.best_bid().unwrap().size, 0.57715);
        assert_eq!(b.best_ask().unwrap().price, 44061.3);
        assert_eq!(b.asks.len(), 2);
    }

    #[test]
    fn api_error_maps_to_xerror() {
        let t = Arc::new(MockTransport::with_get(
            r#"{"code":20001,"message":"invalid param "}"#,
        ));
        let c = LighterClient::new(t);
        assert!(c.order_books().is_err());
    }

    #[test]
    fn standard_account_fee_is_zero() {
        let f = LighterClient::fee_schedule();
        assert_eq!(f.maker, 0.0);
        assert_eq!(f.taker, 0.0);
    }
}
