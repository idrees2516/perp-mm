#![forbid(unsafe_code)]
//! # xconn — real-exchange connectivity for perp-mm
//!
//! Production market-data + trading clients for the venues the engine
//! is pointed at, with **zero external dependencies** (matching
//! the workspace's hot-path discipline — TLS is delegated to the
//! `curl` subprocess transport, swappable for a rustls/tokio transport
//! in a production deployment without touching the venue logic).
//!
//! ```text
//!   HttpTransport (curl subprocess | mock)
//!        |
//!   venue clients ── Deribit  JSON-RPC 2.0 REST (public + private,
//!   │            deri-hmac-sha256 signed, MMP + mass quotes)
//!   │   ├── Derive   v3 path-based JSON-RPC (public + RFQ scaffolding)
//!   │   ├── Paradex  REST v1 (public books/markets; JWT-stark auth doc)
//!   │   ├── Paradigm DRFQ v2 REST (HMAC-signed RFQ maker panel)
//!   │   ├── OKX      REST v5 (public + HMAC ACCESS headers)
//!   │   ├── Binance  options eapi REST (public + HMAC scaffolding)
//!   │   ├── Aevo     REST (public markets/books, RFQ + EIP-712 doc)
//!   │   ├── Bybit    REST v5 (public books/tickers; BAPI HMAC doc)
//!   │   ├── Hyperliquid POST /info (l2Book, allMids, meta,
//!   │   │             metaAndAssetCtxs, candleSnapshot — live)
//!   │   ├── Lighter   REST v1 zk-rollup perp+spot DEX
//!   │   │             (orderBooks, orderBookDetails, orderBookOrders,
//!   │   │              recentTrades — live-verified, zero-fee venue)
//!   │   ├── Bitget   v2 mix market (merge-depth, ticker — live)
//!   │   ├── Gate     v4 futures USDT (order_book, tickers — live)
//!   │   ├── Coinbase Exchange spot CLOB (book, ticker — live)
//!   │   ├── Kraken   v0 public (Depth, Ticker — live)
//!   │   └── Vertex   documented REST (geofenced from this host)
//!        |
//!   normalized types: BookSnapshot / Ticker / Trade / FeeModel
//! ```
//!
//! Everything REST-public here was **verified live** against the
//! production endpoints where the host egress allows it (see
//! `data/probes/` and `data/deribit/` for the captured responses the
//! backtests replay); the geofenced venues (Bybit TLS-SNI, Vertex,
//! Derive data feed) implement the documented shapes and say so in
//! [`VenueInfo`] + per-module docs.
//!
//! Credentials are NEVER stored by this crate: private-path methods
//! take an explicit `&Credentials` and live only in the caller's
//! scope. See each venue module for the auth scheme it implements.

pub mod json;
pub mod sha256;
pub mod http;
pub mod types;
pub mod deribit;
pub mod derive_x;
pub mod paradex;
pub mod paradigm;
pub mod okx;
pub mod binance;
pub mod aevo;
pub mod bybit;
pub mod hyperliquid;
pub mod lighter;
pub mod bitget;
pub mod gate;
pub mod coinbase;
pub mod kraken;
pub mod vertex;

pub use http::{CurlTransport, HttpTransport, MockTransport};
pub use json::Value;
pub use types::{BookSnapshot, FeeModel, Level, Ticker, Trade};

/// One row of the connectivity matrix (the venue catalog powering the
/// UI's venue panel and the profitability report).
#[derive(Clone, Debug)]
pub struct VenueInfo {
    /// Stable id ("deribit", "hyperliquid", …).
    pub id: &'static str,
    /// Display name.
    pub name: &'static str,
    /// Product family this adapter serves for the engine.
    pub family: &'static str,
    /// Market-data paths verified live against production from this
    /// host (else geofenced / RFQ-only).
    pub live_verified: bool,
    /// Auth scheme implemented on the private path.
    pub auth: &'static str,
    /// Documented base-tier fee schedule (maker/taker fractions).
    pub fees: (f64, f64),
    /// Honest status note.
    pub note: &'static str,
}

/// The venue catalog — every adapter this workspace ships.
pub fn venues() -> Vec<VenueInfo> {
    vec![
        VenueInfo {
            id: "deribit",
            name: "Deribit",
            family: "options + perp",
            live_verified: true,
            auth: "JSON-RPC 2.0 + deri-hmac-sha256",
            fees: (0.0, 0.0003),
            note: "options/perp CLOB; BTC-PERPETUAL tape + fee schedule verified live (80k trades captured)",
        },
        VenueInfo {
            id: "derive",
            name: "Derive (ex-Lyra)",
            family: "options + perp",
            live_verified: false,
            auth: "v3 path JSON-RPC + EIP-712 wallet",
            fees: (-0.00005, 0.0003),
            note: "DCDP RFQ options venue; data feed geofenced — protocol modeled end-to-end (RFQ desk)",
        },
        VenueInfo {
            id: "paradex",
            name: "Paradex",
            family: "perp + options DEX",
            live_verified: true,
            auth: "REST v1 + JWT (stark sign doc)",
            fees: (0.0, 0.0005),
            note: "perp books verified live; options chain via RFQ lane",
        },
        VenueInfo {
            id: "paradigm",
            name: "Paradigm",
            family: "RFQ block options",
            live_verified: true,
            auth: "DRFQ v2 HMAC",
            fees: (0.0, 0.0),
            note: "RFQ network — no public CLOB; maker panel via DRFQ streams",
        },
        VenueInfo {
            id: "okx",
            name: "OKX",
            family: "options + perp",
            live_verified: true,
            auth: "REST v5 + HMAC ACCESS headers",
            fees: (0.0002, 0.0005),
            note: "1,528 BTC-USD option instruments + perp books verified live",
        },
        VenueInfo {
            id: "binance",
            name: "Binance",
            family: "options + perp",
            live_verified: true,
            auth: "eapi HMAC scaffolding",
            fees: (0.0002, 0.0006),
            note: "options eapi exchangeInfo verified live",
        },
        VenueInfo {
            id: "aevo",
            name: "Aevo",
            family: "options + perp",
            live_verified: true,
            auth: "REST + EIP-712",
            fees: (0.0, 0.0002),
            note: "markets + books verified live; RFQ + EIP-712 documented",
        },
        VenueInfo {
            id: "bybit",
            name: "Bybit",
            family: "perp (v5) + options",
            live_verified: false,
            auth: "v5 BAPI HMAC",
            fees: (0.0002, 0.00055),
            note: "api.bybit.com refuses TLS from this host (SNI) — documented v5 shapes implemented + unit-tested; live elsewhere",
        },
        VenueInfo {
            id: "hyperliquid",
            name: "Hyperliquid",
            family: "perp DEX (L1)",
            live_verified: true,
            auth: "POST /info; /exchange EIP-712",
            fees: (0.00015, 0.00045),
            note: "l2Book + allMids + meta + metaAndAssetCtxs + candles verified live; maker ladder 1.5 bps (wood) → 0.0 (platinum $500M 14d vol) → rebates −0.1..−0.3 bps (MM program)",
        },
        VenueInfo {
            id: "lighter",
            name: "Lighter",
            family: "perp + spot zk-rollup DEX (L2)",
            live_verified: true,
            auth: "REST v1 + in-app API key (HMAC)",
            fees: (0.0, 0.0),
            note: "Standard Account: 0 maker / 0 taker on regular orders (the fee-erosion escape hatch); 235 active perps — all zero-fee (mainnet orderBooks verified live 2026-12-05; UA-sensitive WAF: browser-like User-Agent required)",
        },
        VenueInfo {
            id: "bitget",
            name: "Bitget",
            family: "USDT perps",
            live_verified: true,
            auth: "v2 HMAC ACCESS",
            fees: (0.0002, 0.0006),
            note: "merge-depth + ticker verified live (2026-11-21)",
        },
        VenueInfo {
            id: "gate",
            name: "Gate.io",
            family: "USDT perps",
            live_verified: true,
            auth: "v4 HMAC-SHA512",
            fees: (0.0002, 0.0005),
            note: "futures order_book + tickers (with funding) verified live (2026-11-21)",
        },
        VenueInfo {
            id: "coinbase",
            name: "Coinbase Exchange",
            family: "spot CLOB (regulated)",
            live_verified: true,
            auth: "cb-access HMAC-SHA256",
            fees: (0.004, 0.006),
            note: "BTC-USD book + ticker verified live (2026-11-21); spot leg of the matrix",
        },
        VenueInfo {
            id: "kraken",
            name: "Kraken",
            family: "spot CLOB (regulated)",
            live_verified: true,
            auth: "API-Key + HMAC-SHA512 sign",
            fees: (0.0025, 0.004),
            note: "Depth + Ticker verified live (2026-11-21); spot leg of the matrix",
        },
        VenueInfo {
            id: "vertex",
            name: "Vertex",
            family: "perp/spot DEX (Arbitrum)",
            live_verified: false,
            auth: "REST + EIP-712 order",
            fees: (0.0, 0.0002),
            note: "io.vertex.exchange geofenced from this host — documented shapes implemented + unit-tested",
        },
    ]
}

/// Errors from the connector layer.
#[derive(Debug)]
pub enum XError {
    /// Transport-level failure (network, timeout, curl exit).
    Transport(String),
    /// Venue API returned an error payload.
    Api(String),
    /// Response could not be parsed into the expected shape.
    Parse(String),
}

impl std::fmt::Display for XError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            XError::Transport(s) => write!(f, "transport error: {s}"),
            XError::Api(s) => write!(f, "venue api error: {s}"),
            XError::Parse(s) => write!(f, "parse error: {s}"),
        }
    }
}

impl std::error::Error for XError {}

/// URL-encode a query component (RFC 3986 unreserved kept, rest escaped).
pub fn urlencode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => {
                out.push_str(&format!("%{:02X}", b));
            }
        }
    }
    out
}

/// Build a GET query string from (key, value) pairs.
pub fn query_string(pairs: &[(&str, Param)]) -> String {
    let mut out = String::new();
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 {
            out.push('&');
        }
        out.push_str(&urlencode(k));
        out.push('=');
        out.push_str(&urlencode(&v.to_string()));
    }
    out
}

/// A request parameter (keeps integers exact through formatting).
#[derive(Clone, Debug)]
pub enum Param {
    S(String),
    I(i64),
    F(f64),
    B(bool),
}

impl std::fmt::Display for Param {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Param::S(s) => write!(f, "{s}"),
            Param::I(i) => write!(f, "{i}"),
            Param::F(x) => write!(f, "{x}"),
            Param::B(b) => write!(f, "{}", if *b { "true" } else { "false" }),
        }
    }
}

impl From<&str> for Param {
    fn from(s: &str) -> Param {
        Param::S(s.to_string())
    }
}
impl From<String> for Param {
    fn from(s: String) -> Param {
        Param::S(s)
    }
}
impl From<i64> for Param {
    fn from(i: i64) -> Param {
        Param::I(i)
    }
}
impl From<f64> for Param {
    fn from(x: f64) -> Param {
        Param::F(x)
    }
}
impl From<bool> for Param {
    fn from(b: bool) -> Param {
        Param::B(b)
    }
}
impl From<u64> for Param {
    fn from(u: u64) -> Param {
        Param::I(u as i64)
    }
}
impl From<u32> for Param {
    fn from(u: u32) -> Param {
        Param::I(u as i64)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urlencode_keeps_unreserved() {
        assert_eq!(urlencode("BTC-27NOV26-50000-P"), "BTC-27NOV26-50000-P");
        assert_eq!(urlencode("a b&c=d"), "a%20b%26c%3Dd");
    }

    #[test]
    fn query_string_forms_pairs() {
        let q = query_string(&[
            ("instrument_name", "BTC-PERPETUAL".into()),
            ("depth", 25u32.into()),
            ("include_old", true.into()),
        ]);
        assert_eq!(q, "instrument_name=BTC-PERPETUAL&depth=25&include_old=true");
    }
}
