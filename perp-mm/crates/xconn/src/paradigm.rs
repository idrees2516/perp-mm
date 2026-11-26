//! Paradigm (@tradeparadigm) — the institutional RFQ liquidity network.
//!
//! REST `https://api.prod.paradigm.trade`, HMAC-signed per request:
//! `base64(hmac_sha256(b64decode(secret),
//! timestamp + "\n" + METHOD + "\n" + path_including_query + "\n" + body))`
//! (body empty for GET; signature valid 30 s). The maker panel listens
//! on the WS DRFQ v2 channel and responds with `POST /v2/drfq/orders/`.
//!
//! All endpoints are auth-gated (live probe returns 403 without
//! credentials) — the methods here are implemented and
//! signing-verified offline; executing them requires a Paradigm
//! desk account.

use std::sync::Arc;

use crate::json::Value;
use crate::sha256::{b64, hmac_sha256};
use crate::{HttpTransport, XError};

pub const REST_MAINNET: &str = "https://api.prod.paradigm.trade";
pub const REST_TESTNET: &str = "https://api.testnet.paradigm.trade";
pub const WS_DRFQ_MAINNET: &str = "wss://ws.api.prod.paradigm.trade/v2/drfq/";
pub const WS_DRFQ_TESTNET: &str = "wss://ws.api.testnet.paradigm.trade/v2/drfq/";

/// Paradigm desk credentials (access key + base64 secret).
#[derive(Clone)]
pub struct Credentials {
    pub access_key: String,
    /// base64-encoded secret key.
    pub secret_key_b64: String,
}

impl Credentials {
    /// Decode the base64 secret to raw bytes for the HMAC key.
    pub fn secret_bytes(&self) -> Result<Vec<u8>, XError> {
        b64_decode(&self.secret_key_b64)
            .ok_or_else(|| XError::Parse("bad secret key base64".into()))
    }
}

/// Minimal base64 decode (standard alphabet + padding).
fn b64_decode(s: &str) -> Option<Vec<u8>> {
    let tbl = |c: u8| -> Option<u8> {
        match c {
            b'A'..=b'Z' => Some(c - b'A'),
            b'a'..=b'z' => Some(c - b'a' + 26),
            b'0'..=b'9' => Some(c - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    let bytes: Vec<u8> = s.bytes().filter(|b| *b != b'=').collect();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        let mut n: u32 = 0;
        for (i, c) in chunk.iter().enumerate() {
            let v = tbl(*c)? as u32;
            n |= v << (18 - 6 * i);
        }
        let produced = chunk.len() - 1;
        for i in 0..produced {
            out.push(((n >> (16 - 8 * i)) & 0xFF) as u8);
        }
    }
    Some(out)
}

/// Paradigm API client (HMAC-signed).
pub struct ParadigmClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl ParadigmClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> ParadigmClient {
        ParadigmClient { base: REST_MAINNET.to_string(), transport }
    }

    /// The signed-request string:
    /// `timestamp + "\n" + METHOD + "\n" + path_incl_query + "\n" + body`.
    pub fn string_to_sign(
        ts_ms: u64,
        method: &str,
        path_with_query: &str,
        body: &str,
    ) -> String {
        format!("{}\n{}\n{}\n{}", ts_ms, method.to_uppercase(), path_with_query, body)
    }

    /// Signed headers for one request.
    pub fn signed_headers(
        creds: &Credentials,
        ts_ms: u64,
        method: &str,
        path_with_query: &str,
        body: &str,
    ) -> Result<Vec<(String, String)>, XError> {
        let secret = creds.secret_bytes()?;
        let sts = Self::string_to_sign(ts_ms, method, path_with_query, body);
        let sig = b64(&hmac_sha256(&secret, sts.as_bytes()));
        Ok(vec![
            ("Paradigm-API-Key".to_string(), creds.access_key.clone()),
            ("Paradigm-API-Signature".to_string(), sig),
            ("Paradigm-API-Timestamp".to_string(), ts_ms.to_string()),
        ])
    }

    fn signed_call(
        &self,
        method_http: &str,
        path_with_query: &str,
        body: Option<&Value>,
        creds: &Credentials,
    ) -> Result<Value, XError> {
        let body_str = body.map(|b| b.to_json()).unwrap_or_default();
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let headers = Self::signed_headers(creds, ts, method_http, path_with_query, &body_str)?;
        let url = format!("{}{}", self.base, path_with_query);
        let hrefs: Vec<(&str, String)> = headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let resp = if method_http.eq_ignore_ascii_case("get") {
            self.transport.get(&url)?
        } else {
            self.transport.post(&url, &body_str, &hrefs)?
        };
        crate::json::parse(&resp).map_err(XError::Parse)
    }

    /// `GET /v2/drfq/instruments/?venue=DBT&asset=BTC` — the
    /// RFQ-quotable instrument universe on a routed venue.
    pub fn drfq_instruments(
        &self,
        creds: &Credentials,
        venue_code: &str,
        asset: &str,
    ) -> Result<Value, XError> {
        self.signed_call(
            "GET",
            &format!("/v2/drfq/instruments/?venue={}&asset={}", venue_code, asset),
            None,
            creds,
        )
    }

    /// `GET /v2/drfq/counterparties/` — the maker panel.
    pub fn counterparties(&self, creds: &Credentials) -> Result<Value, XError> {
        self.signed_call("GET", "/v2/drfq/counterparties/", None, creds)
    }

    /// `POST /v2/drfq/rfqs/` — taker publishes an RFQ (legs with
    /// venue code, asset, kind, quantity).
    pub fn create_rfq(&self, creds: &Credentials, legs: &Value) -> Result<Value, XError> {
        self.signed_call("POST", "/v2/drfq/rfqs/", Some(legs), creds)
    }

    /// `POST /v2/drfq/orders/` — maker's firm two-sided quote
    /// response to an RFQ (price/size per side, one OPEN order per
    /// side per RFQ, `side_layering_limit` = 1).
    pub fn respond_rfq(
        &self,
        creds: &Credentials,
        rfq_id: &str,
        side: &str,
        price: f64,
        quantity: f64,
    ) -> Result<Value, XError> {
        let body = Value::obj(vec![
            ("rfq_id", Value::str(rfq_id)),
            ("side", Value::str(side)),
            ("price", Value::num(price)),
            ("quantity", Value::num(quantity)),
        ]);
        self.signed_call("POST", "/v2/drfq/orders/", Some(&body), creds)
    }

    /// `DELETE /v2/drfq/orders/{order_id}` — pull one quote.
    pub fn delete_order(&self, creds: &Credentials, order_id: &str) -> Result<Value, XError> {
        self.signed_call(
            "DELETE",
            &format!("/v2/drfq/orders/{order_id}"),
            None,
            creds,
        )
    }

    /// WS URL with the access key attached.
    pub fn ws_url(creds: &Credentials) -> String {
        format!("{}?api-key={}", WS_DRFQ_MAINNET, creds.access_key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    fn creds() -> Credentials {
        Credentials {
            access_key: "desk-key".into(),
            // base64 of "secret"
            secret_key_b64: "c2VjcmV0".into(),
        }
    }

    #[test]
    fn signing_string_and_signature_match_fixture() {
        // python fixture: base64(hmac("secret",
        //   "1000\nGET\n/v2/drfq/instruments/?venue=DBT\n"))
        //   = nhdTZoE2cpRiCRJBx00Z38dVfr1/9QuZp30zLKTWA98=
        let sts =
            ParadigmClient::string_to_sign(1000, "GET", "/v2/drfq/instruments/?venue=DBT", "");
        assert_eq!(sts, "1000\nGET\n/v2/drfq/instruments/?venue=DBT\n");
        let c = creds();
        assert_eq!(c.secret_bytes().unwrap(), b"secret".to_vec());
        let sig = b64(&hmac_sha256(b"secret", sts.as_bytes()));
        assert_eq!(sig, "nhdTZoE2cpRiCRJBx00Z38dVfr1/9QuZp30zLKTWA98=");
        let headers =
            ParadigmClient::signed_headers(&c, 1000, "GET", "/v2/drfq/instruments/?venue=DBT", "")
                .unwrap();
        assert_eq!(headers[0].1, "desk-key");
        assert_eq!(headers[1].1, "nhdTZoE2cpRiCRJBx00Z38dVfr1/9QuZp30zLKTWA98=");
        assert_eq!(headers[2].1, "1000");
    }

    #[test]
    fn base64_decode_roundtrips() {
        assert_eq!(b64_decode("c2VjcmV0").unwrap(), b"secret".to_vec());
        assert_eq!(b64_decode("Zm9vYmFy").unwrap(), b"foobar".to_vec());
        assert_eq!(b64_decode("Zg==").unwrap(), b"f".to_vec());
        assert_eq!(b64_decode("Zm8=").unwrap(), b"fo".to_vec());
    }

    #[test]
    fn rfq_response_body_shape() {
        let t = Arc::new(MockTransport::with_post(r#"{"id":"q1"}"#));
        let c = ParadigmClient::new(t.clone());
        let _ = c
            .respond_rfq(&creds(), "rfq-9", "BUY", 62031.5, 5.0)
            .unwrap();
        let calls = t.calls.lock().unwrap();
        assert_eq!(calls[0].0, "https://api.prod.paradigm.trade/v2/drfq/orders/");
        assert!(calls[0].1.contains("\"rfq_id\":\"rfq-9\""));
        assert!(calls[0].1.contains("\"price\":62031.5"));
    }

    #[test]
    fn ws_url_carries_key() {
        assert_eq!(
            ParadigmClient::ws_url(&creds()),
            "wss://ws.api.prod.paradigm.trade/v2/drfq/?api-key=desk-key"
        );
    }
}
