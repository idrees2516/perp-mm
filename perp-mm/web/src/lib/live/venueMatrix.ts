// Venue connectivity matrix — the TS mirror of the Rust `xconn`
// venue catalog (crates/xconn/src/lib.rs::venues()): every adapter the
// workspace ships, its product family, documented fee schedule, auth
// scheme and honest live-status. The UI merges the live poll status
// (the hub's venue snapshots) into this matrix.

import type { VenueId } from "./types";

export interface VenueMatrixRow {
  id: string;
  name: string;
  family: string;
  auth: string;
  /** Documented base-tier fees (maker, taker) as fractions. */
  fees: [number, number];
  note: string;
  /** Verified live against production REST from this host (the Rust
   * adapter + captured probes in data/probes/). */
  liveVerified: boolean;
  /** Polled by the live hub (live market data in this UI). */
  polled: VenueId | null;
}

export const VENUE_MATRIX: VenueMatrixRow[] = [
  { id: "deribit", name: "Deribit", family: "options + perp", auth: "JSON-RPC 2.0 + deri-hmac-sha256", fees: [0.0, 0.0003], note: "BTC-PERPETUAL tape (80k trades) + fee schedule verified live", liveVerified: true, polled: "deribit" },
  { id: "bybit", name: "Bybit", family: "perp (v5) + options", auth: "v5 BAPI HMAC", fees: [0.0002, 0.00055], note: "documented v5 shapes unit-tested; TLS-SNI blocked from this host", liveVerified: false, polled: "bybit" },
  { id: "okx", name: "OKX", family: "options + perp", auth: "REST v5 + HMAC ACCESS", fees: [0.0002, 0.0005], note: "1,528 BTC-USD option instruments verified live", liveVerified: true, polled: "okx" },
  { id: "binance", name: "Binance", family: "options + perp", auth: "eapi HMAC scaffolding", fees: [0.0002, 0.0006], note: "options eapi exchangeInfo verified live", liveVerified: true, polled: "binance" },
  { id: "paradex", name: "Paradex", family: "perp + options DEX", auth: "REST v1 + JWT (stark)", fees: [0.0, 0.0005], note: "perp books verified live; options RFQ lane", liveVerified: true, polled: "paradex" },
  { id: "hyperliquid", name: "Hyperliquid", family: "perp DEX (L1)", auth: "POST /info; /exchange EIP-712", fees: [0.00015, 0.00045], note: "l2Book + allMids + funding verified live; maker ladder 1.5 bps (wood) → 0.0 (platinum $500M 14d vol) → rebates (MM program)", liveVerified: true, polled: "hyperliquid" },
  { id: "lighter", name: "Lighter", family: "perp + spot zk-rollup DEX (L2)", auth: "REST v1 + in-app API key (HMAC)", fees: [0.0, 0.0], note: "Standard Account 0 maker / 0 taker — 216 active perps verified live 2026-12-05 (the fee-erosion escape hatch)", liveVerified: true, polled: "lighter" },
  { id: "bitget", name: "Bitget", family: "USDT perps", auth: "v2 HMAC ACCESS", fees: [0.0002, 0.0006], note: "merge-depth + ticker + fund-rate verified live", liveVerified: true, polled: "bitget" },
  { id: "gate", name: "Gate.io", family: "USDT perps", auth: "v4 HMAC-SHA512", fees: [0.0002, 0.0005], note: "order_book + tickers (funding) verified live", liveVerified: true, polled: "gate" },
  { id: "coinbase", name: "Coinbase Exchange", family: "spot CLOB (regulated)", auth: "cb-access HMAC-SHA256", fees: [0.004, 0.006], note: "BTC-USD book + ticker verified live (Rust adapter, data/probes/)", liveVerified: true, polled: null },
  { id: "kraken", name: "Kraken", family: "spot CLOB (regulated)", auth: "API-Key + HMAC-SHA512", fees: [0.0025, 0.004], note: "Depth + Ticker verified live (Rust adapter, data/probes/)", liveVerified: true, polled: null },
  { id: "aevo", name: "Aevo", family: "options + perp", auth: "REST + EIP-712", fees: [0.0, 0.0002], note: "markets + books verified live (Rust adapter)", liveVerified: true, polled: null },
  { id: "derive", name: "Derive (ex-Lyra)", family: "options + perp", auth: "v3 path JSON-RPC + EIP-712", fees: [-0.00005, 0.0003], note: "data feed geofenced — protocol modeled end-to-end (RFQ desk)", liveVerified: false, polled: null },
  { id: "paradigm", name: "Paradigm", family: "RFQ block options", auth: "DRFQ v2 HMAC", fees: [0.0, 0.0], note: "RFQ network — no public CLOB; maker panel via DRFQ streams", liveVerified: true, polled: null },
  { id: "vertex", name: "Vertex", family: "perp/spot DEX (Arbitrum)", auth: "REST + EIP-712 order", fees: [0.0, 0.0002], note: "geofenced from this host — documented shapes unit-tested", liveVerified: false, polled: null },
];
