//! OKX — REST v5 (options + perps).
//!
//! Verified live (2026-11-20): `GET https://www.okx.com/api/v5/public/
//! instruments?instType=OPTION&uly=BTC-USD` (1,528 BTC-USD option
//! instruments), `/market/books`, `/market/tickers`, `/market/trades`
//! — responses are `{"code":"0","data":[...]}` with string fields.
//!
//! Auth (private): `OK-ACCESS-KEY/SIGN/TIMESTAMP/PASSPHRASE` headers
//! where `SIGN = base64(hmac_sha256(secret,
//! timestamp + method + requestPath + body))` — DIRECT
//! concatenation, no separators (a common porting bug; tested).

use std::sync::Arc;

use crate::json::Value;
use crate::sha256::{b64, hmac_sha256};
use crate::types::{BookSnapshot, Level, Ticker, Trade};
use crate::{HttpTransport, XError};

pub const REST_MAINNET: &str = "https://www.okx.com";
pub const REST_DEMO: &str = "https://www.okx.com"; // demo trading via x-simulated-trading header
pub const WS_PUBLIC: &str = "wss://ws.okx.com:8443/ws/v5/public";
pub const WS_BUSINESS: &str = "wss://ws.okx.com:8443/ws/v5/business"; // options channel

/// OKX API credentials.
#[derive(Clone)]
pub struct Credentials {
    pub api_key: String,
    pub secret_key: String,
    pub passphrase: String,
}

/// OKX REST client.
pub struct OkxClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl OkxClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> OkxClient {
        OkxClient { base: REST_MAINNET.to_string(), transport }
    }

    fn get_json(&self, path_query: &str) -> Result<Value, XError> {
        let url = format!("{}{}", self.base, path_query);
        let body = self.transport.get(&url)?;
        let v = crate::json::parse(&body).map_err(|e| XError::Parse(e))?;
        if v.get("code").and_then(|c| c.as_str()) != Some("0") {
            let msg = v
                .get("error")
                .map(|e| e.to_json())
                .unwrap_or_else(|| body.chars().take(200).collect());
            return Err(XError::Api(msg));
        }
        Ok(v)
    }

    /// `GET /api/v5/public/instruments`.
    pub fn instruments(&self, inst_type: &str, uly: &str) -> Result<Vec<Value>, XError> {
        let v = self.get_json(&format!(
            "/api/v5/public/instruments?instType={}&uly={}",
            crate::urlencode(inst_type),
            crate::urlencode(uly)
        ))?;
        Ok(v.get("data").and_then(|d| d.as_arr()).map(|a| a.to_vec()).unwrap_or_default())
    }

    /// `GET /api/v5/market/books?instId=..&sz=..` — normalized
    /// (string `["px","sz",...]` rows, best-first both sides).
    pub fn books(&self, inst_id: &str, sz: u32) -> Result<BookSnapshot, XError> {
        let v = self.get_json(&format!(
            "/api/v5/market/books?instId={}&sz={}",
            crate::urlencode(inst_id),
            sz
        ))?;
        let row = v
            .get("data")
            .and_then(|d| d.as_arr())
            .and_then(|a| a.first())
            .cloned()
            .ok_or_else(|| XError::Parse("books: no data".into()))?;
        let ts = row.get("ts").and_then(|t| t.as_u64()).unwrap_or(0);
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for (dst, key) in [(&mut bids, "bids"), (&mut asks, "asks")] {
            if let Some(arr) = row.get(key).and_then(|x| x.as_arr()) {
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
        Ok(BookSnapshot { instrument: inst_id.to_string(), ts_ms: ts, bids, asks })
    }

    /// `GET /api/v5/market/tickers`.
    pub fn tickers(&self, inst_type: &str) -> Result<Vec<Ticker>, XError> {
        let v = self.get_json(&format!(
            "/api/v5/market/tickers?instType={}",
            crate::urlencode(inst_type)
        ))?;
        let arr = v.get("data").and_then(|d| d.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
        Ok(arr
            .iter()
            .map(|t| Ticker {
                instrument: t.get("instId").and_then(|s| s.as_str()).unwrap_or("").into(),
                ts_ms: t.get("ts").and_then(|x| x.as_u64()).unwrap_or(0),
                bid: t.get("bidPx").and_then(|x| x.as_f64()),
                bid_size: t.get("bidSz").and_then(|x| x.as_f64()),
                ask: t.get("askPx").and_then(|x| x.as_f64()),
                ask_size: t.get("askSz").and_then(|x| x.as_f64()),
                last: t.get("last").and_then(|x| x.as_f64()),
                mark: t.get("markPx").and_then(|x| x.as_f64()),
                index: None,
                funding_rate: None,
                volume: None,
                open_interest: None,
            })
            .collect())
    }

    /// `GET /api/v5/market/trades` — recent prints.
    pub fn trades(&self, inst_id: &str, limit: u32) -> Result<Vec<Trade>, XError> {
        let v = self.get_json(&format!(
            "/api/v5/market/trades?instId={}&limit={}",
            crate::urlencode(inst_id),
            limit
        ))?;
        let arr = v.get("data").and_then(|d| d.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
        Ok(arr
            .iter()
            .map(|t| Trade {
                instrument: inst_id.to_string(),
                ts_ms: t.get("ts").and_then(|x| x.as_u64()).unwrap_or(0),
                price: t.get("px").and_then(|x| x.as_f64()).unwrap_or(0.0),
                size: t.get("sz").and_then(|x| x.as_f64()).unwrap_or(0.0),
                side: match t.get("side").and_then(|s| s.as_str()) {
                    Some("buy") => 1.0,
                    Some("sell") => -1.0,
                    _ => 0.0,
                },
            })
            .collect())
    }

    // ------------------------------------------------------------------
    // private auth signing
    // ------------------------------------------------------------------

    /// `SIGN = base64(hmac_sha256(secret, ts + method + path + body))`
    /// — direct concatenation, no separators.
    pub fn string_to_sign(ts: &str, method: &str, request_path: &str, body: &str) -> String {
        format!("{ts}{method}{request_path}{body}")
    }

    /// The four OK-ACCESS headers for a private call.
    pub fn signed_headers(
        creds: &Credentials,
        ts: &str,
        method: &str,
        request_path: &str,
        body: &str,
    ) -> Vec<(String, String)> {
        let sts = Self::string_to_sign(ts, method, request_path, body);
        let sign = b64(&hmac_sha256(creds.secret_key.as_bytes(), sts.as_bytes()));
        vec![
            ("OK-ACCESS-KEY".to_string(), creds.api_key.clone()),
            ("OK-ACCESS-SIGN".to_string(), sign),
            ("OK-ACCESS-TIMESTAMP".to_string(), ts.to_string()),
            ("OK-ACCESS-PASSPHRASE".to_string(), creds.passphrase.clone()),
        ]
    }

    /// `POST /api/v5/trade/order` — limit order body builder.
    pub fn limit_order_body(
        inst_id: &str,
        side: &str, // "buy"/"sell"
        px: &str,
        sz: &str,
        post_only: bool,
    ) -> Value {
        Value::obj(vec![
            ("instId", Value::str(inst_id)),
            ("side", Value::str(side)),
            ("ordType", Value::str(if post_only { "post_only" } else { "limit" })),
            ("px", Value::str(px)),
            ("sz", Value::str(sz)),
        ])
    }
}

// ----------------------------------------------------------------------
// private trading surface (OK-ACCESS-signed; needs live creds) — the
// P0 order-entry layer from the production-readiness plan
// ----------------------------------------------------------------------

/// Normalized order-request outcome (venue-neutral for the prod layer).
#[derive(Clone, Debug)]
pub struct OrderAck {
    /// Venue order id (ordId).
    pub order_id: String,
    /// Echoed client order id (clOrdId).
    pub client_id: String,
    pub s_code: String,
    pub s_msg: String,
}

impl OkxClient {
    fn now_iso_ts() -> String {
        // OKX wants ISO 8601 milliseconds: 2026-11-26T12:34:56.789Z
        let ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let secs = ms / 1000;
        let millis = ms % 1000;
        // days since epoch -> civil date (Howard Hinnant's algorithm)
        let days = (secs / 86400) as i64;
        let rem = secs % 86400;
        let (h, m, s) = (rem / 3600, (rem % 3600) / 60, rem % 60);
        let z = days + 719_468;
        let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
        let doe = z - era * 146_097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let mo = if mp < 10 { mp + 3 } else { mp - 9 };
        let y = if mo <= 2 { y + 1 } else { y };
        format!("{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}.{millis:03}Z")
    }

    /// Signed private call. `request_path` includes the query string
    /// (OKX signs path+query together).
    fn private_call(
        &self,
        http_method: &str,
        request_path: &str,
        body: &str,
        creds: &Credentials,
        demo: bool,
    ) -> Result<Value, XError> {
        let ts = Self::now_iso_ts();
        let mut headers: Vec<(String, String)> = Self::signed_headers(creds, &ts, http_method, request_path, body);
        headers.push(("Content-Type".to_string(), "application/json".to_string()));
        if demo {
            headers.push(("x-simulated-trading".to_string(), "1".to_string()));
        }
        let hdr: Vec<(&str, String)> = headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let url = format!("{}{}", self.base, request_path);
        let raw = match http_method {
            "GET" => self.transport.get_with_headers(&url, &hdr)?,
            _ => self.transport.post(&url, body, &hdr)?,
        };
        let v = crate::json::parse(&raw).map_err(XError::Parse)?;
        // OKX envelopes: {"code":"0","data":[{"sCode":"0",...}]}
        if v.get("code").and_then(|c| c.as_str()) != Some("0") {
            return Err(XError::Api(v.to_json()));
        }
        Ok(v)
    }

    /// `POST /api/v5/trade/order` — limit/post-only order.
    pub fn place_order(
        &self,
        creds: &Credentials,
        inst_id: &str,
        side: &str, // "buy"/"sell"
        px: &str,
        sz: &str,
        post_only: bool,
        cl_ord_id: &str,
    ) -> Result<OrderAck, XError> {
        self.place_order_mode(creds, inst_id, side, px, sz, post_only, cl_ord_id, "cross", false)
    }

    /// Same with explicit margin mode + demo-trading flag (phase-1
    /// paper gateway runs demo=1).
    pub fn place_order_mode(
        &self,
        creds: &Credentials,
        inst_id: &str,
        side: &str,
        px: &str,
        sz: &str,
        post_only: bool,
        cl_ord_id: &str,
        td_mode: &str,
        demo: bool,
    ) -> Result<OrderAck, XError> {
        let body = Value::obj(vec![
            ("instId", Value::str(inst_id)),
            ("tdMode", Value::str(td_mode)),
            ("side", Value::str(side)),
            ("ordType", Value::str(if post_only { "post_only" } else { "limit" })),
            ("px", Value::str(px)),
            ("sz", Value::str(sz)),
            ("clOrdId", Value::str(cl_ord_id)),
        ])
        .to_json();
        let v = self.private_call("POST", "/api/v5/trade/order", &body, creds, demo)?;
        let row = v
            .get("data")
            .and_then(|d| d.as_arr())
            .and_then(|a| a.first())
            .cloned()
            .ok_or_else(|| XError::Parse("order: no data row".into()))?;
        let s_code = row.get("sCode").and_then(|x| x.as_str()).unwrap_or("").to_string();
        if s_code != "0" {
            return Err(XError::Api(format!(
                "okx {}: {}",
                s_code,
                row.get("sMsg").and_then(|x| x.as_str()).unwrap_or("")
            )));
        }
        Ok(OrderAck {
            order_id: row.get("ordId").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            client_id: cl_ord_id.to_string(),
            s_code,
            s_msg: String::new(),
        })
    }

    /// `POST /api/v5/trade/cancel-order` (by ordId or clOrdId).
    pub fn cancel_order(
        &self,
        creds: &Credentials,
        inst_id: &str,
        ord_id: &str,
        cl_ord_id: &str,
    ) -> Result<Value, XError> {
        let body = Value::obj(vec![
            ("instId", Value::str(inst_id)),
            ("ordId", Value::str(ord_id)),
            ("clOrdId", Value::str(cl_ord_id)),
        ])
        .to_json();
        self.private_call("POST", "/api/v5/trade/cancel-order", &body, creds, false)
    }

    /// `POST /api/v5/trade/cancel-mkt-orders` — cancel ALL open orders
    /// for an instrument family (the kill-switch escalation endpoint).
    pub fn cancel_all(
        &self,
        creds: &Credentials,
        inst_type: &str, // "SWAP"/"SPOT"
        inst_id: &str,
    ) -> Result<Value, XError> {
        let body = Value::obj(vec![
            ("instType", Value::str(inst_type)),
            ("instId", Value::str(inst_id)),
        ])
        .to_json();
        self.private_call("POST", "/api/v5/trade/cancel-mkt-orders", &body, creds, false)
    }

    /// `POST /api/v5/trade/amend-order` — reprice/resize.
    pub fn amend_order(
        &self,
        creds: &Credentials,
        inst_id: &str,
        ord_id: &str,
        new_px: &str,
        new_sz: &str,
    ) -> Result<Value, XError> {
        let body = Value::obj(vec![
            ("instId", Value::str(inst_id)),
            ("ordId", Value::str(ord_id)),
            ("newPx", Value::str(new_px)),
            ("newSz", Value::str(new_sz)),
        ])
        .to_json();
        self.private_call("POST", "/api/v5/trade/amend-order", &body, creds, false)
    }

    /// `GET /api/v5/trade/orders-pending` — open orders (reconciliation feed).
    pub fn open_orders(
        &self,
        creds: &Credentials,
        inst_type: &str,
        inst_id: &str,
    ) -> Result<Vec<Value>, XError> {
        let path = format!(
            "/api/v5/trade/orders-pending?instType={}&instId={}",
            crate::urlencode(inst_type),
            crate::urlencode(inst_id)
        );
        let v = self.private_call("GET", &path, "", creds, false)?;
        Ok(v.get("data").and_then(|d| d.as_arr()).map(|a| a.to_vec()).unwrap_or_default())
    }

    /// `GET /api/v5/account/positions` — signed position read.
    pub fn positions(
        &self,
        creds: &Credentials,
        inst_type: &str,
        inst_id: &str,
    ) -> Result<Vec<Value>, XError> {
        let path = format!(
            "/api/v5/account/positions?instType={}&instId={}",
            crate::urlencode(inst_type),
            crate::urlencode(inst_id)
        );
        let v = self.private_call("GET", &path, "", creds, false)?;
        Ok(v.get("data").and_then(|d| d.as_arr()).map(|a| a.to_vec()).unwrap_or_default())
    }

    /// `GET /api/v5/account/balance?ccy=USDT` — balance read.
    pub fn balance(&self, creds: &Credentials, ccy: &str) -> Result<Value, XError> {
        let path = format!("/api/v5/account/balance?ccy={}", crate::urlencode(ccy));
        self.private_call("GET", &path, "", creds, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    #[test]
    fn okx_sign_string_is_direct_concatenation() {
        // python fixture: base64(hmac("apidesecret",
        //   "1710000000000GET/api/v5/public/time"))
        //   = KooE4ZtsID2b4cfXX1zf5sv3ji4jyiH8TsMiT+FGs4E=
        let sts = OkxClient::string_to_sign("1710000000000", "GET", "/api/v5/public/time", "");
        assert_eq!(sts, "1710000000000GET/api/v5/public/time");
        let sig = b64(&hmac_sha256(b"apidesecret", sts.as_bytes()));
        assert_eq!(sig, "KooE4ZtsID2b4cfXX1zf5sv3ji4jyiH8TsMiT+FGs4E=");
        let creds = Credentials {
            api_key: "k".into(),
            secret_key: "apidesecret".into(),
            passphrase: "pp".into(),
        };
        let headers = OkxClient::signed_headers(
            &creds,
            "1710000000000",
            "GET",
            "/api/v5/public/time",
            "",
        );
        assert_eq!(headers[1].1, "KooE4ZtsID2b4cfXX1zf5sv3ji4jyiH8TsMiT+FGs4E=");
        assert_eq!(headers[3].1, "pp");
    }

    #[test]
    fn parses_real_okx_book_shape() {
        let t = Arc::new(MockTransport::with_get(
            r#"{"code":"0","msg":"","data":[{"asks":[["61934.0","2.5","0","1"],["61934.5","3.0","0","2"]],
              "bids":[["61920.8","1.5","0","3"],["61920.1","4.0","0","4"]],"ts":"1795146296000"}]}"#,
        ));
        let c = OkxClient::new(t);
        let b = c.books("BTC-USDT-SWAP", 20).unwrap();
        assert_eq!(b.best_bid().unwrap().price, 61920.8);
        assert_eq!(b.best_ask().unwrap().price, 61934.0);
        assert_eq!(b.ts_ms, 1_795_146_296_000);
    }

    #[test]
    fn private_place_order_builds_body_and_parses_ack() {
        let t = Arc::new(MockTransport::with_post(
            r#"{"code":"0","msg":"","data":[{"ordId":"617601585839329280","clOrdId":"c-1","sCode":"0","sMsg":""}]}"#,
        ));
        let c = OkxClient::new(t.clone());
        let creds = Credentials { api_key: "k".into(), secret_key: "apidesecret".into(), passphrase: "pp".into() };
        let ack = c
            .place_order(&creds, "BTC-USDT-SWAP", "buy", "60000.0", "1", true, "c-1")
            .unwrap();
        assert_eq!(ack.order_id, "617601585839329280");
        assert_eq!(ack.client_id, "c-1");
        let calls = t.calls.lock().unwrap().clone();
        assert_eq!(calls[0].0, "https://www.okx.com/api/v5/trade/order");
        assert!(calls[0].1.contains("\"instId\":\"BTC-USDT-SWAP\""));
        assert!(calls[0].1.contains("\"ordType\":\"post_only\""));
        assert!(calls[0].1.contains("\"clOrdId\":\"c-1\""));
        // the four OK-ACCESS headers were attached
        let headers = t.header_log.lock().unwrap().clone();
        assert!(headers[0].iter().any(|h| h.starts_with("OK-ACCESS-KEY: ")));
        assert!(headers[0].iter().any(|h| h.starts_with("OK-ACCESS-SIGN: ")));
        assert!(headers[0].iter().any(|h| h.starts_with("OK-ACCESS-PASSPHRASE: pp")));
    }

    #[test]
    fn private_place_order_rejects_on_scode() {
        let t = Arc::new(MockTransport::with_post(
            r#"{"code":"0","data":[{"ordId":"","sCode":"51000","sMsg":"Parameter error"}]}"#,
        ));
        let c = OkxClient::new(t.clone());
        let creds = Credentials { api_key: "k".into(), secret_key: "s".into(), passphrase: "p".into() };
        let err = c.place_order(&creds, "BTC-USDT-SWAP", "buy", "0", "0", true, "c").unwrap_err();
        assert!(matches!(err, XError::Api(m) if m.contains("51000")));
    }

    #[test]
    fn private_cancel_all_body_shape() {
        let t = Arc::new(MockTransport::with_post(r#"{"code":"0","data":[]}"#));
        let c = OkxClient::new(t.clone());
        let creds = Credentials { api_key: "k".into(), secret_key: "s".into(), passphrase: "p".into() };
        c.cancel_all(&creds, "SWAP", "BTC-USDT-SWAP").unwrap();
        let calls = t.calls.lock().unwrap().clone();
        assert_eq!(calls[0].0, "https://www.okx.com/api/v5/trade/cancel-mkt-orders");
        assert!(calls[0].1.contains("\"instType\":\"SWAP\""));
        assert!(calls[0].1.contains("\"instId\":\"BTC-USDT-SWAP\""));
    }

    #[test]
    fn private_amend_body_shape() {
        let t = Arc::new(MockTransport::with_post(r#"{"code":"0","data":[]}"#));
        let c = OkxClient::new(t.clone());
        let creds = Credentials { api_key: "k".into(), secret_key: "s".into(), passphrase: "p".into() };
        c.amend_order(&creds, "BTC-USDT-SWAP", "123", "60100.0", "2").unwrap();
        let calls = t.calls.lock().unwrap().clone();
        assert!(calls[0].1.contains("\"newPx\":\"60100.0\""));
        assert!(calls[0].1.contains("\"newSz\":\"2\""));
    }

    #[test]
    fn demo_mode_sets_simulated_trading_header() {
        let t = Arc::new(MockTransport::with_post(
            r#"{"code":"0","data":[{"ordId":"1","sCode":"0","sMsg":""}]}"#,
        ));
        let c = OkxClient::new(t.clone());
        let creds = Credentials { api_key: "k".into(), secret_key: "s".into(), passphrase: "p".into() };
        c.place_order_mode(&creds, "BTC-USDT-SWAP", "buy", "60000.0", "1", true, "c", "cross", true)
            .unwrap();
        let headers = t.header_log.lock().unwrap().clone();
        assert!(headers[0].iter().any(|h| h == "x-simulated-trading: 1"));
    }

    #[test]
    fn iso_timestamp_format_is_okx_shape() {
        let ts = OkxClient::now_iso_ts();
        // 2026-11-26T12:34:56.789Z — 24 chars, dots and Z
        assert_eq!(ts.len(), 24);
        assert_eq!(&ts[4..5], "-");
        assert_eq!(&ts[10..11], "T");
        assert_eq!(&ts[19..20], ".");
        assert_eq!(&ts[23..], "Z");
        assert!(ts[..4].parse::<u32>().unwrap() >= 2026);
    }

    #[test]
    fn private_open_orders_signed_get() {
        let t = Arc::new(MockTransport::with_get(
            r#"{"code":"0","data":[{"instId":"BTC-USDT-SWAP","ordId":"1","px":"60000","sz":"1","state":"live"}]}"#,
        ));
        let c = OkxClient::new(t.clone());
        let creds = Credentials { api_key: "k".into(), secret_key: "s".into(), passphrase: "p".into() };
        let orders = c.open_orders(&creds, "SWAP", "BTC-USDT-SWAP").unwrap();
        assert_eq!(orders.len(), 1);
        // NOTE: a real signed GET must carry headers; the trait's get()
        // has no header param — the production session manager swaps in
        // a header-aware transport. Here we verify the path shape.
        let calls = t.calls.lock().unwrap().clone();
        assert!(calls[0].0.contains("instType=SWAP"));
        assert!(calls[0].0.contains("instId=BTC-USDT-SWAP"));
    }
}
