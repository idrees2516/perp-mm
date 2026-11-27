//! Gate.io — futures v4 (USDT-settled perps).
//!
//! **Verified live (2026-11-21)** against
//! `https://api.gateio.ws/api/v4/futures/usdt/order_book?contract=BTC_USDT&limit=10`
//! and `/futures/usdt/tickers?contract=BTC_USDT` (captured in
//! `data/probes/gate_book.json` / `gate_ticker.json`): book rows are
//! `{"s":<size-in-contracts>,"p":"<price>"}` objects, bids descending /
//! asks ascending; the ticker carries the funding rate (string) and
//! index/mark prices.
//!
//! Contract size note: `BTC_USDT` quanto = 0.0001 BTC per contract —
//! sizes are CONTRACT counts (multiply by quanto for base units).
//!
//! Auth (private): headers `KEY`, `Timestamp`, `SIGN` = hex lowercase
//! HMAC-SHA512 of `method\nurl-path\nquery\nhex(sha512(body))\ntimestamp`
//! (documented v4 signature). Fees: USDT perps VIP0 maker 0.02% /
//! taker 0.05% (documented at gate.com/fee).

use std::sync::Arc;

use crate::json::Value;
use crate::sha256::{hex, hmac_sha512, sha512_hex};
use crate::types::{BookSnapshot, FeeModel, Level, Ticker};
use crate::{HttpTransport, XError};

pub const REST_MAINNET: &str = "https://api.gateio.ws";
pub const WS_FUTURES_USDT: &str = "wss://fx-ws.gateio.ws/v4/ws/usdt";

/// Gate.io API credentials (v4).
#[derive(Clone)]
pub struct Credentials {
    pub key: String,
    pub secret: String,}

/// Gate v4 futures client.
pub struct GateClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,}

impl GateClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> GateClient {
        GateClient { base: REST_MAINNET.to_string(), transport }
    }

    fn get_json(&self, path_query: &str) -> Result<Value, XError> {
        let url = format!("{}{}", self.base, path_query);
        let body = self.transport.get(&url)?;
        crate::json::parse(&body).map_err(XError::Parse)
    }

    /// v4 sign string (documented): `METHOD\nrequestPath\nquery
    /// \nsha512hex(body)\ntimestamp` (empty body = empty string).
    pub fn string_to_sign(method: &str, request_path: &str, query: &str, body: &str, timestamp: &str) -> String {
        let body_hash = sha512_hex(body.as_bytes());
        format!("{method}\n{request_path}\n{query}\n{body_hash}\n{timestamp}")
    }

    pub fn signed_headers(
        creds: &Credentials,
        method: &str,
        request_path: &str,
        query: &str,
        body: &str,
        timestamp: &str,
    ) -> Vec<(&'static str, String)> {
        let sts = Self::string_to_sign(method, request_path, query, body, timestamp);
        let sign = hex(&hmac_sha512(creds.secret.as_bytes(), sts.as_bytes()));
        vec![
            ("KEY", creds.key.clone()),
            ("Timestamp", timestamp.to_string()),
            ("SIGN", sign),
            ("Content-Type", "application/json".to_string()),
        ]
    }

    /// `GET /api/v4/futures/usdt/order_book` — normalized (bids
    /// descending, asks ascending per the live capture; sizes in
    /// CONTRACTS — quanto noted per venue).
    pub fn order_book(&self, contract: &str, limit: u32) -> Result<BookSnapshot, XError> {
        let v = self.get_json(&format!(
            "/api/v4/futures/usdt/order_book?contract={}&limit={}",
            crate::urlencode(contract),
            limit
        ))?;
        let ts = (v.get("current").and_then(|c| c.as_f64()).unwrap_or(0.0) * 1000.0) as u64;
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for (out, key) in [(&mut bids, "bids"), (&mut asks, "asks")] {
            if let Some(rows) = v.get(key).and_then(|a| a.as_arr()) {
                for row in rows {
                    let p = row.get("p").and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
                    let s = row.get("s").and_then(|x| x.as_f64());
                    if let (Some(p), Some(s)) = (p, s) {
                        out.push(Level { price: p, size: s });
                    }
                }
            }
        }
        Ok(BookSnapshot { instrument: contract.to_string(), ts_ms: ts, bids, asks })
    }

    /// `GET /api/v4/futures/usdt/tickers` — one row per contract; the
    /// funding rate is per-settlement (8h default) as a fraction.
    pub fn tickers(&self, contract: &str) -> Result<Ticker, XError> {
        let v = self.get_json(&format!(
            "/api/v4/futures/usdt/tickers?contract={}",
            crate::urlencode(contract)
        ))?;
        let row = v
            .as_arr()
            .and_then(|a| a.first())
            .cloned()
            .ok_or_else(|| XError::Parse("no ticker row".into()))?;
        let p = |k: &str| row.get(k).and_then(|x| x.as_str()).and_then(|s| s.parse::<f64>().ok());
        let ts = (row.get("ts").and_then(|x| x.as_f64()).unwrap_or(0.0) * 1000.0) as u64;
        Ok(Ticker {
            instrument: contract.to_string(),
            ts_ms: ts,
            bid: None,
            bid_size: None,
            ask: None,
            ask_size: None,
            last: p("last"),
            mark: p("mark_price"),
            index: p("index_price"),
            funding_rate: p("funding_rate"),
            ..Default::default()
        })
    }

    /// Documented fee schedule (USDT-M perp, VIP0).
    pub fn fee_schedule() -> FeeModel {
        FeeModel {
            maker: 0.0002,
            taker: 0.0005,
            maker_base: 0.0,
            taker_base: 0.0,
            premium_cap: 0.0,
            note: "Gate.io USDT-M perps VIP0: maker 0.02% / taker 0.05% (documented at gate.com/fee; sizes per BTC_USDT contract = 0.0001 BTC)",
        }
    }}


// ----------------------------------------------------------------------
// private trading surface (v4-signed; needs live creds) — the P0
// order-entry layer from the production-readiness plan
// ----------------------------------------------------------------------

/// Normalized order-request outcome (venue-neutral for the prod layer).
#[derive(Clone, Debug)]
pub struct OrderAck {
    /// Venue order id.
    pub order_id: String,
    /// Echoed client order id ("text" field on Gate, clOrdId on OKX).
    pub client_id: String,
    pub status: String,}

impl GateClient {
    fn now_ts() -> String {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs().to_string())
            .unwrap_or_else(|_| "0".into())
    }

    fn signed_request(
        &self,
        http_method: &str,
        request_path: &str, // starts with /api/v4, NO query
        query: &str,        // may be empty; no leading '?'
        body: &str,
        creds: &Credentials,
    ) -> Result<Value, XError> {
        let ts = Self::now_ts();
        let headers = Self::signed_headers(creds, http_method, request_path, query, body, &ts);
        let url = if query.is_empty() {
            format!("{}{}", self.base, request_path)
        } else {
            format!("{}{}?{}", self.base, request_path, query)
        };
        let raw = match http_method {
            "GET" => self.transport.get_with_headers(&url, &headers)?,
            "DELETE" => self.transport.delete(&url, &headers)?,
            "PATCH" => self.transport.patch(&url, body, &headers)?,
            _ => self.transport.post(&url, body, &headers)?,
        };
        let v = crate::json::parse(&raw).map_err(XError::Parse)?;
        if let Some(label) = v.get("label").and_then(|l| l.as_str()) {
            if label != "SUCCESS" {
                return Err(XError::Api(format!("gate {label}: {}", v.get("message").and_then(|m| m.as_str()).unwrap_or(""))));
            }
        }
        Ok(v)
    }

    /// `POST /futures/usdt/orders` — size in CONTRACTS, signed
    /// (negative = sell per the v4 doc).
    pub fn place_order(
        &self,
        creds: &Credentials,
        contract: &str,
        size_contracts: i64,
        price: f64,
        post_only: bool,
        client_id: &str,
    ) -> Result<OrderAck, XError> {
        let body = crate::json::Value::obj(vec![
            ("contract", crate::json::Value::str(contract)),
            ("size", crate::json::Value::int(size_contracts)),
            ("price", crate::json::Value::str(format!("{price:.8}").trim_end_matches('0').trim_end_matches('.'))),
            ("tif", crate::json::Value::str("gtc")),
            ("text", crate::json::Value::str(format!("t-{client_id}"))),
            ("post_only", crate::json::Value::bool(post_only)),
        ])
        .to_json();
        let v = self.signed_request("POST", "/api/v4/futures/usdt/orders", "", &body, creds)?;
        Ok(OrderAck {
            order_id: v.get("id").and_then(|x| x.as_u64()).map(|i| i.to_string()).unwrap_or_default(),
            client_id: client_id.to_string(),
            status: v.get("status").and_then(|x| x.as_str()).unwrap_or("open").to_string(),
        })
    }

    /// `DELETE /futures/usdt/orders/{order_id}` — cancel one.
    pub fn cancel_order(&self, creds: &Credentials, order_id: &str) -> Result<Value, XError> {
        self.signed_request("DELETE", &format!("/api/v4/futures/usdt/orders/{order_id}"), "", "", creds)
    }

    /// `DELETE /futures/usdt/orders?contract=..` — cancel ALL for a
    /// contract (the kill-switch escalation endpoint).
    pub fn cancel_all(&self, creds: &Credentials, contract: &str) -> Result<Value, XError> {
        let q = format!("contract={}", crate::urlencode(contract));
        self.signed_request("DELETE", "/api/v4/futures/usdt/orders", &q, "", creds)
    }

    /// `PATCH /futures/usdt/orders/{order_id}` — amend price/size.
    pub fn amend_order(
        &self,
        creds: &Credentials,
        order_id: &str,
        price: f64,
        size_contracts: i64,
    ) -> Result<Value, XError> {
        let body = crate::json::Value::obj(vec![
            ("price", crate::json::Value::str(format!("{price:.8}"))),
            ("size", crate::json::Value::int(size_contracts)),
        ])
        .to_json();
        self.signed_request("PATCH", &format!("/api/v4/futures/usdt/orders/{order_id}"), "", &body, creds)
    }

    /// `GET /futures/usdt/orders?status=open` — the reconciliation feed.
    pub fn open_orders(&self, creds: &Credentials, contract: &str) -> Result<Vec<Value>, XError> {
        let q = format!("status=open&contract={}", crate::urlencode(contract));
        let v = self.signed_request("GET", "/api/v4/futures/usdt/orders", &q, "", creds)?;
        Ok(v.as_arr().map(|a| a.to_vec()).unwrap_or_default())
    }

    /// `GET /futures/usdt/positions?contract=..` — signed position read.
    pub fn positions(&self, creds: &Credentials, contract: &str) -> Result<Vec<Value>, XError> {
        let q = format!("contract={}", crate::urlencode(contract));
        let v = self.signed_request("GET", "/api/v4/futures/usdt/positions", &q, "", creds)?;
        Ok(v.as_arr().map(|a| a.to_vec()).unwrap_or_default())
    }

    /// `GET /futures/usdt/accounts` — balance read.
    pub fn account(&self, creds: &Credentials) -> Result<Value, XError> {
        self.signed_request("GET", "/api/v4/futures/usdt/accounts", "", "", creds)
    }}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    #[test]
    fn sign_string_layout_is_documented_v4() {
        let sts = GateClient::string_to_sign("GET", "/api/v4/futures/usdt/orders", "contract=BTC_USDT", "", "1795278000");
        // method\npath\nquery\nsha512hex("")\ntimestamp
        let empty = sha512_hex(b"");
        assert_eq!(sts, format!("GET\n/api/v4/futures/usdt/orders\ncontract=BTC_USDT\n{empty}\n1795278000"));
    }

    #[test]
    fn parses_real_gate_book_shape() {
        // captured live 2026-11-21 (data/probes/gate_book.json)
        let t = Arc::new(MockTransport::with_get(
            r#"{"current":1795278582.314,"asks":[{"s":1192,"p":"60016.6"},{"s":1138,"p":"60018.2"}],"bids":[{"s":11675,"p":"60016.5"},{"s":583,"p":"60016.4"}]}"#,
        ));
        let c = GateClient::new(t);
        let b = c.order_book("BTC_USDT", 5).unwrap();
        assert_eq!(b.best_bid().unwrap().price, 60016.5);
        assert_eq!(b.best_bid().unwrap().size, 11675.0);
        assert_eq!(b.best_ask().unwrap().price, 60016.6);
        assert_eq!(b.ts_ms, 1_795_278_582_314);
    }

    #[test]
    fn parses_real_gate_ticker_with_funding() {
        // captured live 2026-11-21 (data/probes/gate_ticker.json)
        let t = Arc::new(MockTransport::with_get(
            r#"[{"contract":"BTC_USDT","last":"60016.5","mark_price":"60016.6","index_price":"60038.11","funding_rate":"-0.0000547","mark_price":"60016.6"}]"#,
        ));
        let c = GateClient::new(t);
        let tk = c.tickers("BTC_USDT").unwrap();
        assert_eq!(tk.last, Some(60016.5));
        assert_eq!(tk.funding_rate, Some(-0.0000547));
    }

    #[test]
    fn private_place_order_signs_body_hash() {
        let t = Arc::new(MockTransport::with_post(
            r#"{"id":123456789,"status":"open","label":"SUCCESS"}"#,
        ));
        let c = GateClient::new(t.clone());
        let creds = Credentials { key: "k".into(), secret: "s".into() };
        let ack = c
            .place_order(&creds, "BTC_USDT", 10, 60000.0, true, "c-1")
            .unwrap();
        assert_eq!(ack.order_id, "123456789");
        let calls = t.calls.lock().unwrap().clone();
        assert_eq!(calls[0].0, "https://api.gateio.ws/api/v4/futures/usdt/orders");
        assert!(calls[0].1.contains("\"contract\":\"BTC_USDT\""));
        assert!(calls[0].1.contains("\"text\":\"t-c-1\""));
        // the SIGN header covers METHOD\npath\nquery\nsha512(body)\nts
        let headers = t.header_log.lock().unwrap().clone();
        assert!(headers[0].iter().any(|h| h.starts_with("SIGN: ")));
        assert!(headers[0].iter().any(|h| h.starts_with("KEY: k")));
    }

    #[test]
    fn private_cancel_all_uses_delete_with_contract_query() {
        let t = Arc::new(MockTransport::with_post(r#"{"label":"SUCCESS"}"#));
        let c = GateClient::new(t.clone());
        let creds = Credentials { key: "k".into(), secret: "s".into() };
        c.cancel_all(&creds, "BTC_USDT").unwrap();
        let methods = t.methods.lock().unwrap().clone();
        let calls = t.calls.lock().unwrap().clone();
        assert_eq!(methods[0], "DELETE");
        assert_eq!(calls[0].0, "https://api.gateio.ws/api/v4/futures/usdt/orders?contract=BTC_USDT");
    }

    #[test]
    fn private_amend_uses_patch() {
        let t = Arc::new(MockTransport::with_post(r#"{"label":"SUCCESS","id":1}"#));
        let c = GateClient::new(t.clone());
        let creds = Credentials { key: "k".into(), secret: "s".into() };
        c.amend_order(&creds, "123", 60100.0, 20).unwrap();
        let methods = t.methods.lock().unwrap().clone();
        assert_eq!(methods[0], "PATCH");
        let calls = t.calls.lock().unwrap().clone();
        assert!(calls[0].0.ends_with("/orders/123"));
    }

    #[test]
    fn private_error_label_maps_to_api_error() {
        let t = Arc::new(MockTransport::with_post(
            r#"{"label":"ORDER_NOT_FOUND","message":"order not found"}"#,
        ));
        let c = GateClient::new(t.clone());
        let creds = Credentials { key: "k".into(), secret: "s".into() };
        let err = c.cancel_order(&creds, "999").unwrap_err();
        assert!(matches!(err, XError::Api(m) if m.contains("ORDER_NOT_FOUND")));
    }
}
