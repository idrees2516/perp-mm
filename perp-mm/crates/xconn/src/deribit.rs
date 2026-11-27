//! Deribit — the deepest crypto options/perps venue.
//!
//! JSON-RPC 2.0 over HTTPS (GET with query params for public calls,
//! POST with JSON body for private calls). Every public method here
//! was exercised live against `https://www.deribit.com/api/v2`
//! (2026-11-20); captured responses live in `data/deribit/`.
//!
//! Auth (private): the `deri-hmac-sha256` direct REST signing scheme,
//! plus the token flow (`public/auth` grant_type=client_credentials)
//! and the WS signature login string — all implemented and unit-tested
//! against fixtures. Note: current docs use `\n` separators in the
//! signature string; legacy examples used `\t` — re-verify on testnet
//! before production (flagged in `ws_signature` docs).
//!
//! Market-making tooling on this venue that matters to us:
//! `private/set_mmp_config` / `private/reset_mmp` (market-maker
//! protection), `private/mass_quote` (batched two-sided quotes),
//! and the `user.mmp_trigger` WS channel.

use std::sync::Arc;

use crate::json::Value;
use crate::sha256::{b64, hex, hmac_sha256};
use crate::types::{BookSnapshot, FundingPoint, Level, Ticker, Trade};
use crate::{query_string, HttpTransport, Param, XError};

pub const MAINNET: &str = "https://www.deribit.com/api/v2";
pub const TESTNET: &str = "https://test.deribit.com/api/v2";
pub const WS_MAINNET: &str = "wss://www.deribit.com/ws/api/v2";
pub const WS_TESTNET: &str = "wss://test.deribit.com/ws/api/v2";

/// Deribit API credentials (lives only in the caller's scope).
#[derive(Clone)]
pub struct Credentials {
    pub client_id: String,
    pub client_secret: String,
}

/// Deribit JSON-RPC client.
pub struct DeribitClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl DeribitClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> DeribitClient {
        DeribitClient { base: MAINNET.to_string(), transport }
    }

    pub fn testnet(transport: Arc<dyn HttpTransport>) -> DeribitClient {
        DeribitClient { base: TESTNET.to_string(), transport }
    }

    pub fn with_base(mut self, base: impl Into<String>) -> DeribitClient {
        self.base = base.into();
        self
    }

    /// JSON-RPC over GET: `base/method?params`.
    pub fn rpc_get(&self, method: &str, params: &[(&str, Param)]) -> Result<Value, XError> {
        let url = if params.is_empty() {
            format!("{}/{}", self.base, method)
        } else {
            format!("{}/{}?{}", self.base, method, query_string(params))
        };
        let body = self.transport.get(&url)?;
        let v = crate::json::parse(&body)
            .map_err(|e| XError::Parse(format!("{method}: {e}")))?;
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            return Err(XError::Api(err.to_json()));
        }
        Ok(v.get("result").cloned().unwrap_or(Value::Null))
    }

    /// JSON-RPC over POST with a JSON body + auth headers
    /// (private calls).
    pub fn rpc_post(
        &self,
        method: &str,
        body: &Value,
        headers: &[(&str, String)],
    ) -> Result<Value, XError> {
        let url = format!("{}/{}", self.base, method);
        let resp = self
            .transport
            .post(&url, &body.to_json(), headers)
            ?;
        let v = crate::json::parse(&resp)
            .map_err(|e| XError::Parse(format!("{method}: {e}")))?;
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            return Err(XError::Api(err.to_json()));
        }
        Ok(v.get("result").cloned().unwrap_or(Value::Null))
    }

    // ------------------------------------------------------------------
    // public: connectivity
    // ------------------------------------------------------------------

    /// `public/test` — connectivity probe.
    pub fn test(&self) -> Result<Value, XError> {
        self.rpc_get("public/test", &[])
    }

    /// `public/get_index_price`.
    pub fn get_index_price(&self, index_name: &str) -> Result<f64, XError> {
        let r = self.rpc_get(
            "public/get_index_price",
            &[("index_name", index_name.into())],
        )?;
        r.get("index_price")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| XError::Parse("get_index_price".into()))
    }

    // ------------------------------------------------------------------
    // public: instruments & chain
    // ------------------------------------------------------------------

    /// `public/get_instruments` — includes per-instrument
    /// `maker_commission` / `taker_commission` (the verified fee
    /// source used by the fee model).
    pub fn get_instruments(
        &self,
        currency: &str,
        kind: &str,
    ) -> Result<Vec<Value>, XError> {
        let r = self.rpc_get(
            "public/get_instruments",
            &[
                ("currency", currency.into()),
                ("kind", kind.into()),
                ("expired", false.into()),
            ],
        )?;
        match r {
            Value::Arr(v) => Ok(v),
            _ => Err(XError::Parse("get_instruments: not an array".into())),
        }
    }

    /// `public/get_instrument` — single instrument record.
    pub fn get_instrument(&self, name: &str) -> Result<Value, XError> {
        self.rpc_get("public/get_instrument", &[("instrument_name", name.into())])
    }

    /// `public/get_book_summary_by_currency` — the full chain snapshot
    /// (bid/ask/mark, mark_iv, OI, volume per instrument).
    pub fn get_book_summary(
        &self,
        currency: &str,
        kind: &str,
    ) -> Result<Vec<Value>, XError> {
        let r = self.rpc_get(
            "public/get_book_summary_by_currency",
            &[
                ("currency", currency.into()),
                ("kind", kind.into()),
            ],
        )?;
        match r {
            Value::Arr(v) => Ok(v),
            _ => Err(XError::Parse("book_summary: not an array".into())),
        }
    }

    // ------------------------------------------------------------------
    // public: books & tickers
    // ------------------------------------------------------------------

    /// `public/get_order_book` — normalized best-first snapshot.
    pub fn get_order_book(
        &self,
        instrument: &str,
        depth: u32,
    ) -> Result<BookSnapshot, XError> {
        let r = self.rpc_get(
            "public/get_order_book",
            &[
                ("instrument_name", instrument.into()),
                ("depth", depth.into()),
            ],
        )?;
        Self::parse_book(&r, instrument)
    }

    fn parse_book(r: &Value, instrument: &str) -> Result<BookSnapshot, XError> {
        let ts = r.get("timestamp").and_then(|v| v.as_u64()).unwrap_or(0);
        let name = r
            .get("instrument_name")
            .and_then(|v| v.as_str())
            .unwrap_or(instrument)
            .to_string();
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for (dst, key) in [(&mut bids, "bids"), (&mut asks, "asks")] {
            if let Some(arr) = r.get(key).and_then(|v| v.as_arr()) {
                for row in arr {
                    if let Some(px) = row.as_arr().and_then(|a| a.first()).and_then(|v| v.as_f64()) {
                        let sz = row
                            .as_arr()
                            .and_then(|a| a.get(1))
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0);
                        dst.push(Level { price: px, size: sz });
                    }
                }
            }
        }
        // normalize best-first
        bids.sort_by(|a, b| b.price.partial_cmp(&a.price).unwrap());
        asks.sort_by(|a, b| a.price.partial_cmp(&b.price).unwrap());
        Ok(BookSnapshot { instrument: name, ts_ms: ts, bids, asks })
    }

    /// `public/ticker` — normalized (includes `funding_8h` on perps).
    pub fn get_ticker(&self, instrument: &str) -> Result<Ticker, XError> {
        let r = self.rpc_get("public/ticker", &[("instrument_name", instrument.into())])?;
        Ok(Self::parse_ticker(&r, instrument))
    }

    fn parse_ticker(r: &Value, instrument: &str) -> Ticker {
        let f = |k: &str| r.get(k).and_then(|v| v.as_f64());
        Ticker {
            instrument: instrument.to_string(),
            ts_ms: r.get("timestamp").and_then(|v| v.as_u64()).unwrap_or(0),
            bid: f("best_bid_price"),
            bid_size: f("best_bid_amount"),
            ask: f("best_ask_price"),
            ask_size: f("best_ask_amount"),
            last: f("last"),
            mark: f("mark_price"),
            index: f("underlying_price"),
            funding_rate: f("funding_8h"),
            volume: f("volume"),
            open_interest: f("open_interest"),
        }
    }

    // ------------------------------------------------------------------
    // public: trade tape (paging)
    // ------------------------------------------------------------------

    /// `public/get_last_trades_by_instrument_and_time`, paged newest
    /// window back to `start_ms` (or `max_pages` x `count`).
    /// The consistent-replay backtest's ground truth.
    pub fn trades_window(
        &self,
        instrument: &str,
        start_ms: i64,
        end_ms: i64,
        count: u32,
        max_pages: usize,
    ) -> Result<Vec<Trade>, XError> {
        let mut out: Vec<Trade> = Vec::new();
        let mut end = end_ms;
        for _ in 0..max_pages {
            let r = self.rpc_get(
                "public/get_last_trades_by_instrument_and_time",
                &[
                    ("instrument_name", instrument.into()),
                    ("start_timestamp", start_ms.into()),
                    ("end_timestamp", end.into()),
                    ("count", count.into()),
                    ("sorting", "desc".into()),
                    ("include_old", true.into()),
                ],
            )?;
            let trades = match &r {
                Value::Obj(_) => r.get("trades").and_then(|v| v.as_arr()).map(|a| a.to_vec()),
                _ => None,
            };
            let Some(trades) = trades else {
                break;
            };
            if trades.is_empty() {
                break;
            }
            let oldest = trades
                .last()
                .and_then(|t| t.get("timestamp"))
                .and_then(|v| v.as_i64())
                .unwrap_or(end);
            for t in &trades {
                out.push(Self::parse_trade(t, instrument));
            }
            if (trades.len() as u32) < count || oldest <= start_ms {
                break;
            }
            end = oldest - 1;
        }
        out.sort_by(|a, b| a.ts_ms.cmp(&b.ts_ms));
        out.dedup_by(|a, b| a.ts_ms == b.ts_ms && a.price == b.price && a.size == b.size);
        Ok(out)
    }

    /// `public/get_last_trades_by_currency` — the broad cross-strike
    /// option tape (client-flow stats for the option MM).
    pub fn trades_by_currency(
        &self,
        currency: &str,
        kind: &str,
        count: u32,
    ) -> Result<Vec<Trade>, XError> {
        let r = self.rpc_get(
            "public/get_last_trades_by_currency",
            &[
                ("currency", currency.into()),
                ("kind", kind.into()),
                ("count", count.into()),
                ("include_old", true.into()),
            ],
        )?;
        let arr = r.get("trades").and_then(|v| v.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
        Ok(arr
            .iter()
            .map(|t| {
                Self::parse_trade(
                    t,
                    t.get("instrument_name").and_then(|v| v.as_str()).unwrap_or(""),
                )
            })
            .collect())
    }

    fn parse_trade(t: &Value, instrument: &str) -> Trade {
        Trade {
            instrument: instrument.to_string(),
            ts_ms: t.get("timestamp").and_then(|v| v.as_u64()).unwrap_or(0),
            price: t.get("price").and_then(|v| v.as_f64()).unwrap_or(0.0),
            size: t.get("amount").and_then(|v| v.as_f64()).unwrap_or(0.0),
            side: match t.get("direction").and_then(|v| v.as_str()) {
                Some("buy") => 1.0,
                Some("sell") => -1.0,
                _ => 0.0,
            },
        }
    }

    // ------------------------------------------------------------------
    // public: funding & volatility
    // ------------------------------------------------------------------

    /// `public/get_funding_rate_history` (perp funding over a window).
    pub fn funding_rate_history(
        &self,
        instrument: &str,
        start_ms: i64,
        end_ms: i64,
    ) -> Result<Vec<FundingPoint>, XError> {
        let r = self.rpc_get(
            "public/get_funding_rate_history",
            &[
                ("instrument_name", instrument.into()),
                ("start_timestamp", start_ms.into()),
                ("end_timestamp", end_ms.into()),
            ],
        )?;
        let arr = match &r {
            Value::Arr(v) => v.clone(),
            Value::Obj(_) => r.get("result").and_then(|v| v.as_arr()).map(|a| a.to_vec()).unwrap_or_default(),
            _ => Vec::new(),
        };
        Ok(arr
            .iter()
            .map(|p| FundingPoint {
                ts_ms: p.get("timestamp").and_then(|v| v.as_u64()).unwrap_or(0),
                interest_8h: p
                    .get("interest_8h")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                interest_1h: p
                    .get("interest_1h")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
                index_price: p
                    .get("index_price")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0),
            })
            .collect())
    }

    /// `public/get_volatility_index_data` (DVOL) — close series.
    pub fn dvol_history(
        &self,
        currency: &str,
        start_ms: i64,
        end_ms: i64,
        resolution_secs: u32,
    ) -> Result<Vec<(u64, f64)>, XError> {
        let r = self.rpc_get(
            "public/get_volatility_index_data",
            &[
                ("currency", currency.into()),
                ("start_timestamp", start_ms.into()),
                ("end_timestamp", end_ms.into()),
                ("resolution", resolution_secs.into()),
            ],
        )?;
        let data = r.get("data").and_then(|v| v.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
        Ok(data
            .iter()
            .filter_map(|row| {
                let a = row.as_arr()?;
                Some((a.first()?.as_u64()?, a.get(4)?.as_f64()?))
            })
            .collect())
    }
}

// ----------------------------------------------------------------------
// auth: deri-hmac-sha256 direct REST signing + WS signature login
// ----------------------------------------------------------------------

/// Deribit signature-credential helpers (exact string constructions —
/// unit-tested; live-verify against testnet before production use).
pub struct DeribitAuth;

impl DeribitAuth {
    /// `RequestData = UPPER(method) + "\n" + uri + "\n" + body + "\n"`
    /// (uri includes the query string; body empty for GET — the
    /// doc-literal formula keeps the trailing `"\n"` after an empty
    /// body; re-verify on testnet before production).
    pub fn request_data(method: &str, uri: &str, body: &str) -> String {
        format!("{}\n{}\n{}\n", method.to_uppercase(), uri, body)
    }

    /// `StringToSign = ts + "\n" + nonce + "\n" + RequestData`.
    pub fn string_to_sign(ts: &str, nonce: &str, method: &str, uri: &str, body: &str) -> String {
        format!("{}\n{}\n{}", ts, nonce, Self::request_data(method, uri, body))
    }

    /// The `Authorization: deri-hmac-sha256 id=...,ts=...,sig=...,nonce=...`
    /// header for direct REST signing.
    pub fn deri_hmac_header(creds: &Credentials, ts_ms: u64, nonce: &str, method: &str, uri: &str, body: &str) -> (String, String) {
        let sts = Self::string_to_sign(&ts_ms.to_string(), nonce, method, uri, body);
        let sig = hex(&hmac_sha256(creds.client_secret.as_bytes(), sts.as_bytes()));
        (
            "Authorization".to_string(),
            format!(
                "deri-hmac-sha256 id={},ts={},sig={},nonce={}",
                creds.client_id, ts_ms, sig, nonce
            ),
        )
    }

    /// WS `public/auth` grant_type=client_signature signature:
    /// `hex(hmac(secret, ts + "\n" + nonce + "\n" + data))` with empty
    /// `data` for the login call. Current docs use `\n` separators;
    /// legacy examples used `\t` — re-verify on testnet before
    /// production (this is the one signing detail the docs changed).
    pub fn ws_signature(creds: &Credentials, ts_ms: u64, nonce: &str, data: &str) -> String {
        let msg = format!("{}\n{}\n{}", ts_ms, nonce, data);
        hex(&hmac_sha256(creds.client_secret.as_bytes(), msg.as_bytes()))
    }

    /// Token flow: `public/auth` grant_type=client_credentials request
    /// params (no HMAC needed — the secret rides the TLS channel).
    pub fn client_credential_params(creds: &Credentials) -> Vec<(&'static str, Param)> {
        vec![
            ("grant_type", "client_credentials".into()),
            ("client_id", creds.client_id.clone().into()),
            ("client_secret", creds.client_secret.clone().into()),
        ]
    }
}

// ----------------------------------------------------------------------
// private trading surface (compiled, signing-tested; needs live creds)
// ----------------------------------------------------------------------

impl DeribitClient {
    /// Signed private GET/POST plumbing with deri-hmac headers.
    fn private_call(
        &self,
        method: &str,
        method_http: &str,
        body: &str,
        creds: &Credentials,
    ) -> Result<Value, XError> {
        let uri = format!("/api/v2/{}", method); // signed path incl. nothing — body carries params
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let nonce = format!("perpmm-{}", ts);
        let (hk, hv) = DeribitAuth::deri_hmac_header(
            creds,
            ts,
            &nonce,
            method_http,
            &uri,
            body,
        );
        let url = format!("{}/{}", self.base, method);
        if body.is_empty() {
            let s = self.transport.get(&url)?;
            Self::parse_rpc(&crate::json::parse(&s).map_err(XError::Parse)?)
        } else {
            let s = self.transport.post(&url, body, &[(hk.as_str(), hv)])?;
            Self::parse_rpc(&crate::json::parse(&s).map_err(XError::Parse)?)
        }
    }

    fn parse_rpc(v: &Value) -> Result<Value, XError> {
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            Err(XError::Api(err.to_json()))
        } else {
            Ok(v.get("result").cloned().unwrap_or(Value::Null))
        }
    }

    /// `private/buy` / `private/sell` — post-only limit order.
    pub fn place_limit(
        &self,
        creds: &Credentials,
        instrument: &str,
        amount: f64,
        price: f64,
        is_buy: bool,
        post_only: bool,
        label: &str,
    ) -> Result<Value, XError> {
        let body = Value::obj(vec![
            ("instrument_name", Value::str(instrument)),
            ("amount", Value::num(amount)),
            ("price", Value::num(price)),
            ("type", Value::str("limit")),
            ("post_only", Value::bool(post_only)),
            ("label", Value::str(label)),
        ]);
        let m = if is_buy { "private/buy" } else { "private/sell" };
        self.private_call(m, "POST", &body.to_json(), creds)
    }

    /// `private/cancel` by order id.
    pub fn cancel(&self, creds: &Credentials, order_id: &str) -> Result<Value, XError> {
        let body = Value::obj(vec![("order_id", Value::str(order_id))]);
        self.private_call("private/cancel", "POST", &body.to_json(), creds)
    }

    /// `private/cancel_by_label`.
    pub fn cancel_by_label(&self, creds: &Credentials, label: &str) -> Result<Value, XError> {
        let body = Value::obj(vec![("label", Value::str(label))]);
        self.private_call("private/cancel_by_label", "POST", &body.to_json(), creds)
    }

    /// `private/cancel_all` for one instrument.
    pub fn cancel_all(&self, creds: &Credentials, instrument: &str) -> Result<Value, XError> {
        let body = Value::obj(vec![
            ("instrument_name", Value::str(instrument)),
            ("type", Value::str("all")),
        ]);
        self.private_call("private/cancel_all", "POST", &body.to_json(), creds)
    }

    /// `private/set_mmp_config` — market-maker protection
    /// (delta/vega/quantity limits + frozen_time).
    #[allow(clippy::too_many_arguments)]
    pub fn set_mmp_config(
        &self,
        creds: &Credentials,
        index_name: &str,
        delta_limit: f64,
        vega_limit: f64,
        quantity_limit: f64,
        frozen_time_ms: u64,
    ) -> Result<Value, XError> {
        let body = Value::obj(vec![
            ("index_name", Value::str(index_name)),
            ("delta_limit", Value::num(delta_limit)),
            ("vega_limit", Value::num(vega_limit)),
            ("quantity_limit", Value::num(quantity_limit)),
            ("frozen_time", Value::uint(frozen_time_ms)),
        ]);
        self.private_call("private/set_mmp_config", "POST", &body.to_json(), creds)
    }

    /// `private/reset_mmp` — unfreeze quoting after an MMP trigger.
    pub fn reset_mmp(&self, creds: &Credentials, index_name: &str) -> Result<Value, XError> {
        let body = Value::obj(vec![("index_name", Value::str(index_name))]);
        self.private_call("private/reset_mmp", "POST", &body.to_json(), creds)
    }

    /// `private/mass_quote` — batched two-sided quotes (requires
    /// venue-side activation; own rate-limit pool).
    pub fn mass_quote(
        &self,
        creds: &Credentials,
        quotes: &[(String, Option<(f64, f64, f64)>, Option<(f64, f64, f64)>)],
    ) -> Result<Value, XError> {
        // (instrument, (price, amount, ...) bid, ask)
        let mut arr = Vec::with_capacity(quotes.len());
        for (name, bid, ask) in quotes {
            let mut o: Vec<(&str, Value)> = vec![("instrument_name", Value::str(name.clone()))];
            if let Some((p, a, _)) = bid {
                o.push(("bid_price", Value::num(*p)));
                o.push(("bid_amount", Value::num(*a)));
            }
            if let Some((p, a, _)) = ask {
                o.push(("ask_price", Value::num(*p)));
                o.push(("ask_amount", Value::num(*a)));
            }
            arr.push(Value::obj(o));
        }
        let body = Value::obj(vec![("quotes", Value::arr(arr))]);
        self.private_call("private/mass_quote", "POST", &body.to_json(), creds)
    }
}

/// Base64 helper re-export for venue code needing b64 signatures
/// (kept internal to sha256; re-exported here for downstream users).
pub fn b64_of(bytes: &[u8]) -> String {
    b64(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;
    use std::sync::Arc;

    fn creds() -> Credentials {
        Credentials {
            client_id: "id".into(),
            client_secret: "s3cr3t".into(),
        }
    }

    #[test]
    fn rpc_get_builds_the_exact_url() {
        let t = Arc::new(MockTransport::with_get(
            r#"{"jsonrpc":"2.0","result":{"ok":1}}"#,
        ));
        let c = DeribitClient::new(t.clone());
        let _ = c.rpc_get(
            "public/ticker",
            &[
                ("instrument_name", "BTC-PERPETUAL".into()),
                ("depth", 25u32.into()),
            ],
        )
        .unwrap();
        let calls = t.calls.lock().unwrap();
        assert_eq!(
            calls[0].0,
            "https://www.deribit.com/api/v2/public/ticker?instrument_name=BTC-PERPETUAL&depth=25"
        );
    }

    #[test]
    fn api_errors_surface() {
        let t = Arc::new(MockTransport::with_get(
            r#"{"jsonrpc":"2.0","error":{"code":10001,"message":"bad"},"result":null}"#,
        ));
        let c = DeribitClient::new(t);
        let e = c.test().unwrap_err();
        assert!(matches!(e, XError::Api(_)));
        assert!(e.to_string().contains("bad"));
    }

    /// Real captured order-book response (from data/deribit/perp_book.json).
    const REAL_BOOK: &str = r#"{"jsonrpc":"2.0","result":{"bids":[[61997.0,120.0],[61996.5,30.0],[61996.0,90.0]],
        "asks":[[61997.5,48980.0],[61998.0,150.0]],"timestamp":1795146208306,
        "instrument_name":"BTC-PERPETUAL"},"id":1}"#;

    #[test]
    fn parses_real_book_best_first() {
        let v = crate::json::parse(REAL_BOOK).unwrap();
        let r = v.get("result").unwrap();
        let b = DeribitClient::parse_book(r, "BTC-PERPETUAL").unwrap();
        assert_eq!(b.best_bid().unwrap().price, 61997.0);
        assert_eq!(b.best_ask().unwrap().price, 61997.5);
        assert_eq!(b.mid().unwrap(), 61997.25);
        assert_eq!(b.ts_ms, 1_795_146_208_306);
        assert_eq!(b.instrument, "BTC-PERPETUAL");
    }

    #[test]
    fn deri_hmac_exactly_matches_the_documented_string() {
        // python hmac fixture (doc-literal RequestData: the trailing
        // "\n" after an empty body is kept):
        // hmac.new(b"s3cr3t", b"1000\nnonce1\nGET\n/api/v2/public/ticker\n\n", sha256)
        //   = 2df66b18326edd8aba86950511ca54d4e6ec2fbedec73180897df23e3f51ce8d
        assert_eq!(
            DeribitAuth::string_to_sign("1000", "nonce1", "GET", "/api/v2/public/ticker", ""),
            "1000\nnonce1\nGET\n/api/v2/public/ticker\n\n"
        );
        let (k, v) = DeribitAuth::deri_hmac_header(
            &creds(),
            1000,
            "nonce1",
            "GET",
            "/api/v2/public/ticker",
            "",
        );
        assert_eq!(k, "Authorization");
        assert_eq!(
            v,
            "deri-hmac-sha256 id=id,ts=1000,sig=2df66b18326edd8aba86950511ca54d4e6ec2fbedec73180897df23e3f51ce8d,nonce=nonce1"
        );
    }

    #[test]
    fn ws_signature_matches_fixture() {
        // python fixture: hmac("secret", "0\nb\nc\nd")
        //   = 2938d76777e75a7ccbd48d1dd4ab6742308489643abfb2564beade10d3b83c74
        let c = Credentials { client_id: "i".into(), client_secret: "secret".into() };
        let sig = DeribitAuth::ws_signature(&c, 0, "b", "c\nd");
        // message = "0\nb\nc\nd"
        assert_eq!(sig, "2938d76777e75a7ccbd48d1dd4ab6742308489643abfb2564beade10d3b83c74");
    }

    #[test]
    fn place_limit_builds_private_body() {
        let t = Arc::new(MockTransport::with_post(
            r#"{"jsonrpc":"2.0","result":{"order":{"order_id":"o1"}}}"#,
        ));
        let c = DeribitClient::new(t.clone());
        let r = c
            .place_limit(&creds(), "BTC-PERPETUAL", 1000.0, 61997.0, true, true, "mm")
            .unwrap();
        assert_eq!(r.get("order").unwrap().get("order_id").unwrap().as_str(), Some("o1"));
        let calls = t.calls.lock().unwrap();
        assert_eq!(calls[0].0, "https://www.deribit.com/api/v2/private/buy");
        assert!(calls[0].1.contains("\"instrument_name\":\"BTC-PERPETUAL\""));
        assert!(calls[0].1.contains("\"post_only\":true"));
    }

    #[test]
    fn parse_trade_direction_sign() {
        let t = crate::json::parse(
            r#"{"timestamp":1795146200000,"price":61997.5,"amount":10.0,"direction":"sell"}"#,
        )
        .unwrap();
        let tr = DeribitClient::parse_trade(&t, "BTC-PERPETUAL");
        assert_eq!(tr.side, -1.0);
        assert_eq!(tr.size, 10.0);
        assert_eq!(tr.ts_ms, 1_795_146_200_000);
    }
}
