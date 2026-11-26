//! Derive (formerly Lyra Finance) — v3 path-based JSON-RPC.
//!
//! Verified live (2026-11-20): `POST https://api.derive.xyz/v3/{method}`
//! with params FLAT in the JSON body; responses are
//! `{"id": <uuid>, "result": ... | "error": {...}}`. The perp
//! `BTC-PERP` (USDC-quoted, tick 0.1) and 100 live BTC option series
//! were enumerated through these exact calls; captured fixtures in
//! `data/probes/`.
//!
//! Auth (private/RFQ): EVM session keys — a wallet
//! `personal_sign`s a timestamp (EIP-191) for the connection login,
//! and every state-changing action carries an EIP-712 `Action`
//! signature (domain `name="Matching", version="1.0"`,
//! `verifyingContract=0xeB8d...`, `ACTION_TYPEHASH
//! 0x4d7a9f27...`). The EVM secp256k1 signer is behind the
//! [`DeriveSigner`] trait — plug in a keystore-backed signer; this
//! crate never touches private keys.

use std::sync::Arc;

use crate::json::Value;
use crate::types::{BookSnapshot, Level, Ticker};
use crate::{HttpTransport, XError};

pub const MAINNET: &str = "https://api.derive.xyz/v3";
pub const TESTNET: &str = "https://testnet.api.derive.xyz/v3";
pub const WS_MAINNET: &str = "wss://api.derive.xyz/v3/ws";
pub const WS_TESTNET: &str = "wss://testnet.api.derive.xyz/v3/ws";

/// EIP-191 `personal_sign` signer (plug in a keystore/wallet signer).
pub trait DeriveSigner: Send + Sync {
    /// The signing address (checksummed EVM address).
    fn address(&self) -> String;
    /// `personal_sign` hex-prefixed signature of `message`.
    fn personal_sign(&self, message: &str) -> String;
    /// EIP-712 typed-data signature of the Action struct.
    fn sign_action(&self, domain_json: &str, message_json: &str) -> String;
}

/// Derive v3 client.
pub struct DeriveClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl DeriveClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> DeriveClient {
        DeriveClient { base: MAINNET.to_string(), transport }
    }

    pub fn testnet(transport: Arc<dyn HttpTransport>) -> DeriveClient {
        DeriveClient { base: TESTNET.to_string(), transport }
    }

    /// Path-based JSON-RPC: `POST base/method` with flat params.
    pub fn rpc(&self, method: &str, params: Value) -> Result<Value, XError> {
        let url = format!("{}/{}", self.base, method);
        let body = params.to_json();
        let resp = self
            .transport
            .post(&url, &body, &[])
            ?;
        let v = crate::json::parse(&resp)
            .map_err(|e| XError::Parse(format!("{method}: {e}")))?;
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            return Err(XError::Api(err.to_json()));
        }
        Ok(v.get("result").cloned().unwrap_or(Value::Null))
    }

    /// `public/get_time` — connectivity probe.
    pub fn get_time(&self) -> Result<u64, XError> {
        let r = self.rpc("public/get_time", Value::obj(vec![]))?;
        r.as_u64().ok_or_else(|| XError::Parse("get_time".into()))
    }

    /// `public/get_all_instruments` — perp/option series metadata
    /// (tick sizes, amount conventions, live fee rates).
    pub fn get_all_instruments(
        &self,
        currency: &str,
        instrument_type: &str,
    ) -> Result<Vec<Value>, XError> {
        let r = self.rpc(
            "public/get_all_instruments",
            Value::obj(vec![
                ("currency", Value::str(currency)),
                ("expired", Value::bool(false)),
                ("instrument_type", Value::str(instrument_type)),
            ]),
        )?;
        Ok(r.get("instruments").and_then(|v| v.as_arr()).map(|a| a.to_vec()).unwrap_or_default())
    }

    /// `public/get_ticker` — normalized (Derive's compact fields:
    /// `b`/`B` bid price/size, `a`/`A` ask, `M` mark, `I` index,
    /// `f` funding, `stats.v`/`stats.oi` volume/OI).
    pub fn get_ticker(&self, instrument: &str) -> Result<Ticker, XError> {
        let r = self.rpc(
            "public/get_ticker",
            Value::obj(vec![("instrument_name", Value::str(instrument))]),
        )?;
        Ok(Self::parse_ticker(&r, instrument))
    }

    fn parse_ticker(r: &Value, instrument: &str) -> Ticker {
        let f = |k: &str| r.get(k).and_then(|v| v.as_f64());
        let stats = r.get("stats").cloned().unwrap_or(Value::Null);
        Ticker {
            instrument: instrument.to_string(),
            ts_ms: r.get("t").and_then(|v| v.as_u64()).unwrap_or(0),
            bid: f("b"),
            bid_size: f("B"),
            ask: f("a"),
            ask_size: f("A"),
            last: f("c").or_else(|| stats.get("c").and_then(|v| v.as_f64())),
            mark: f("M"),
            index: f("I"),
            funding_rate: f("f"),
            volume: stats.get("v").and_then(|v| v.as_f64()),
            open_interest: stats.get("oi").and_then(|v| v.as_f64()),
        }
    }

    /// Best-effort `public/get_order_book` (WS is the primary feed on
    /// this venue; the REST snapshot shape parses levels from the same
    /// compact field convention).
    pub fn get_order_book(&self, instrument: &str) -> Result<BookSnapshot, XError> {
        let r = self.rpc(
            "public/get_order_book",
            Value::obj(vec![("instrument_name", Value::str(instrument))]),
        )?;
        let ts = r.get("t").and_then(|v| v.as_u64()).unwrap_or(0);
        let mut bids = Vec::new();
        let mut asks = Vec::new();
        for (dst, key, pk, sk) in [
            (&mut bids, "bids", "price", "amount"),
            (&mut asks, "asks", "price", "amount"),
        ] {
            if let Some(arr) = r.get(key).and_then(|v| v.as_arr()) {
                for row in arr {
                    let px = row.get(pk).and_then(|v| v.as_f64());
                    let sz = row.get(sk).and_then(|v| v.as_f64());
                    if let (Some(px), Some(sz)) = (px, sz) {
                        dst.push(Level { price: px, size: sz });
                    }
                }
            }
        }
        bids.sort_by(|a, b| b.price.partial_cmp(&a.price).unwrap());
        asks.sort_by(|a, b| a.price.partial_cmp(&b.price).unwrap());
        Ok(BookSnapshot { instrument: instrument.to_string(), ts_ms: ts, bids, asks })
    }

    /// `public/get_funding_rate_history` (raw points).
    pub fn get_funding_rate_history(&self, instrument: &str) -> Result<Value, XError> {
        self.rpc(
            "public/get_funding_rate_history",
            Value::obj(vec![("instrument_name", Value::str(instrument))]),
        )
    }

    // ------------------------------------------------------------------
    // private: session login scaffolding (EIP-191 + EIP-712)
    // ------------------------------------------------------------------

    /// Build the `public/login` request body for a wallet session:
    /// `{wallet, timestamp, signature}` where `signature` is the EIP-191
    /// `personal_sign` of the decimal timestamp string.
    pub fn login_body(signer: &dyn DeriveSigner, ts_ms: u64) -> Value {
        let sig = signer.personal_sign(&ts_ms.to_string());
        Value::obj(vec![
            ("wallet", Value::str(signer.address())),
            ("timestamp", Value::uint(ts_ms)),
            ("signature", Value::str(sig)),
        ])
    }

    /// REST headers carrying an authenticated session
    /// (`X-DeriveWallet` / `X-DeriveTimestamp` / `X-DeriveSignature`).
    pub fn auth_headers(signer: &dyn DeriveSigner, ts_ms: u64) -> Vec<(String, String)> {
        vec![
            ("X-DeriveWallet".to_string(), signer.address()),
            ("X-DeriveTimestamp".to_string(), ts_ms.to_string()),
            (
                "X-DeriveSignature".to_string(),
                signer.personal_sign(&ts_ms.to_string()),
            ),
        ]
    }

    /// `private/send_rfq` body for the taker side of the RFQ lane
    /// (open to all makers when `counterparties` is null).
    pub fn send_rfq_body(instrument: &str, amount: f64, is_buy: bool) -> Value {
        Value::obj(vec![
            ("instrument_name", Value::str(instrument)),
            ("amount", Value::num(amount)),
            ("direction", Value::str(if is_buy { "buy" } else { "sell" })),
            ("counterparties", Value::Null),
        ])
    }

    /// `private/send_quote` body for the maker side (price in quote
    /// ccy, size, optional TTL seconds).
    pub fn send_quote_body(rfq_id: u64, price: f64, amount: f64, ttl_sec: u32) -> Value {
        Value::obj(vec![
            ("rfq_id", Value::uint(rfq_id)),
            ("price", Value::num(price)),
            ("amount", Value::num(amount)),
            ("ttl_sec", Value::uint(ttl_sec as u64)),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    /// Real captured ticker response (data/probes/derive_ticker.json).
    const REAL_TICKER: &str = r#"{"id":"x","result":{"t":1795146264756,"A":"0.1909","a":"62031.5",
        "B":"1.7851","b":"62031.4","f":"0.000012500","I":"62008.4","M":"62049.1",
        "stats":{"c":"289.165","v":"18060948.449","n":3306,"oi":"460.843","h":"63990.1","l":"61241.9"},
        "minp":"60832.6","maxp":"63290.1"}}"#;

    struct StubSigner;
    impl DeriveSigner for StubSigner {
        fn address(&self) -> String {
            "0xABC0000000000000000000000000000000000123".into()
        }
        fn personal_sign(&self, m: &str) -> String {
            format!("stub({m})")
        }
        fn sign_action(&self, _d: &str, _m: &str) -> String {
            "stub-action".into()
        }
    }

    #[test]
    fn parses_real_ticker() {
        let v = crate::json::parse(REAL_TICKER).unwrap();
        let t = DeriveClient::parse_ticker(v.get("result").unwrap(), "BTC-PERP");
        assert_eq!(t.bid, Some(62031.4));
        assert_eq!(t.ask, Some(62031.5));
        assert_eq!(t.mark, Some(62049.1));
        assert_eq!(t.index, Some(62008.4));
        assert_eq!(t.funding_rate, Some(0.0000125));
        assert_eq!(t.open_interest, Some(460.843));
        assert_eq!(t.ts_ms, 1_795_146_264_756);
        assert!((t.spread_parts().0 - 0.1).abs() < 1e-9);
    }

    #[test]
    fn rpc_builds_flat_body_path_url() {
        let t = Arc::new(MockTransport::with_post(
            r#"{"id":"x","result":1795146198717}"#,
        ));
        let c = DeriveClient::new(t.clone());
        let ts = c.get_time().unwrap();
        assert_eq!(ts, 1_795_146_198_717);
        let calls = t.calls.lock().unwrap();
        assert_eq!(calls[0].0, "https://api.derive.xyz/v3/public/get_time");
        assert_eq!(calls[0].1, "{}");
    }

    #[test]
    fn error_payloads_surface() {
        let t = Arc::new(MockTransport::with_post(
            r#"{"id":"x","error":{"code":-32602,"message":"Invalid params","data":"Invalid params: missing field `instrument_name`"}}"#,
        ));
        let c = DeriveClient::new(t);
        assert!(matches!(
            c.get_ticker("BTC-PERP"),
            Err(XError::Api(_))
        ));
    }

    #[test]
    fn login_and_rfq_bodies_have_the_documented_shape() {
        let body = DeriveClient::login_body(&StubSigner, 1795146264756);
        assert_eq!(
            body.get("wallet").unwrap().as_str(),
            Some("0xABC0000000000000000000000000000000000123")
        );
        assert_eq!(body.get("timestamp").unwrap().as_u64(), Some(1_795_146_264_756));
        assert_eq!(
            body.get("signature").unwrap().as_str(),
            Some("stub(1795146264756)")
        );
        let rfq = DeriveClient::send_rfq_body("BTC-PERP", 5.0, true);
        assert_eq!(rfq.get("direction").unwrap().as_str(), Some("buy"));
        assert!(rfq.get("counterparties").unwrap().is_null());
        let q = DeriveClient::send_quote_body(7, 62031.5, 0.5, 30);
        assert_eq!(q.get("rfq_id").unwrap().as_u64(), Some(7));
        assert_eq!(q.get("ttl_sec").unwrap().as_u64(), Some(30));
    }
}

impl Ticker {
    /// (spread, mid) helper for venue-neutral consumers.
    fn spread_parts(&self) -> (f64, f64) {
        match (self.bid, self.ask) {
            (Some(b), Some(a)) => (a - b, 0.5 * (a + b)),
            _ => (f64::NAN, f64::NAN),
        }
    }
}
