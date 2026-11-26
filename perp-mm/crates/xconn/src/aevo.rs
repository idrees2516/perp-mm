//! Aevo (Ribbon spin-off) — REST + RFQ.
//!
//! Verified live (2026-11-20): `GET https://api.aevo.xyz/ping` and
//! `/markets` (2,828 markets: options + perps). Options fees per
//! docs: maker 0.03% / taker 0.05% of index notional, capped at
//! 12.5% of premium.
//!
//! Auth (private): signing keys — API key + secret derive an EIP-712
//! signing key pair; orders carry EIP-712 signatures. The signer is
//! behind the same `DeriveSigner`-style trait in `derive_x`; this
//! module exposes the public surface + the documented RFQ endpoints.

use std::sync::Arc;

use crate::json::Value;
use crate::{HttpTransport, XError};

pub const REST_MAINNET: &str = "https://api.aevo.xyz";
pub const REST_TESTNET: &str = "https://api-testnet.aevo.xyz";
pub const WS_MAINNET: &str = "wss://api.aevo.xyz/ws";

/// Aevo REST client.
pub struct AevoClient {
    pub base: String,
    pub transport: Arc<dyn HttpTransport>,
}

impl AevoClient {
    pub fn new(transport: Arc<dyn HttpTransport>) -> AevoClient {
        AevoClient { base: REST_MAINNET.to_string(), transport }
    }

    fn get_json(&self, path: &str) -> Result<Value, XError> {
        let url = format!("{}{}", self.base, path);
        let body = self.transport.get(&url)?;
        crate::json::parse(&body).map_err(|e| XError::Parse(format!("{path}: {e}")))
    }

    /// `GET /ping`.
    pub fn ping(&self) -> Result<Value, XError> {
        self.get_json("/ping")
    }

    /// `GET /markets` — all instruments (options + perps).
    pub fn markets(&self) -> Result<Vec<Value>, XError> {
        let v = self.get_json("/markets")?;
        match v {
            Value::Arr(a) => Ok(a),
            _ => Err(XError::Parse("markets: not an array".into())),
        }
    }

    /// `GET /statistics` — venue-wide stats (best effort).
    pub fn statistics(&self) -> Result<Value, XError> {
        self.get_json("/statistics")
    }

    /// `GET /funding-history?instrument_name=..` (best effort).
    pub fn funding_history(&self, instrument: &str) -> Result<Value, XError> {
        self.get_json(&format!(
            "/funding-history?instrument_name={}",
            crate::urlencode(instrument)
        ))
    }

    /// `POST /rfqs` taker body + `POST /quotes` maker body shapes
    /// (EIP-712 signed upstream by the wallet signer).
    pub fn rfq_body(instrument: &str, amount: f64, is_buy: bool) -> Value {
        Value::obj(vec![
            ("instrument", Value::str(instrument)),
            ("amount", Value::num(amount)),
            ("side", Value::str(if is_buy { "buy" } else { "sell" })),
        ])
    }

    pub fn quote_body(rfq_id: u64, price: f64, amount: f64) -> Value {
        Value::obj(vec![
            ("rfq_id", Value::uint(rfq_id)),
            ("price", Value::num(price)),
            ("amount", Value::num(amount)),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MockTransport;

    #[test]
    fn markets_url_and_parse() {
        let t = Arc::new(MockTransport::with_get(
            r#"[{"instrument_name":"BTC-PERP","active":true}]"#,
        ));
        let c = AevoClient::new(t.clone());
        let m = c.markets().unwrap();
        assert_eq!(m.len(), 1);
        let calls = t.calls.lock().unwrap();
        assert_eq!(calls[0].0, "https://api.aevo.xyz/markets");
    }
}
