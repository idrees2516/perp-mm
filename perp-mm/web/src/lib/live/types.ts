// Live market-data types shared between the server-side venue hub and the
// browser engine. All prices are USD-linear unless a venue field is
// explicitly `pBtc` (inverse premium, converted at the index). IVs are
// decimals (0.35 = 35%). Sizes are in the venue's natural contract unit
// (`ctVal` documents the underlying amount per contract).

export type VenueId = "deribit" | "bybit" | "okx" | "binance" | "paradex" | "derive" | "hyperliquid" | "lighter" | "bitget" | "gate";

export interface LiveLevel {
  p: number;
  sz: number;
}

export interface LiveInstrument {
  /** Venue-native symbol. */
  sym: string;
  kind: "C" | "P";
  strike: number;
  /** Expiry timestamp (ms, UTC). */
  expMs: number;
  /** Time to expiry in years. */
  t: number;
  /** Top-of-book premium. Inverse venues also carry `pBtc`. */
  bid: number;
  ask: number;
  /** REAL displayed quantities at the touch (the staleness fix: these come
   * from per-instrument ticker/depth polls, not the chain summary). */
  bidSz: number;
  askSz: number;
  mark: number;
  pBtc?: { bid: number; ask: number; mark: number };
  ivBid: number;
  ivAsk: number;
  ivMark: number;
  /** $ per unit vol per contract (computed at the mark IV). */
  vega: number;
  delta: number;
  openInterest: number;
  vol24h: number;
  /** Exchange timestamp of the quote (ms) — null when the venue only
   * offers arrival-time freshness. */
  ts: number | null;
  /** Server arrival time of the poll that produced this quote (ms). */
  srv: number;
  /** True when a size changed since the previous poll (staleness fix UI). */
  szChanged: boolean;
  /** True when this row came from a per-instrument enrichment poll. */
  enriched: boolean;
}

export interface LiveExpiry {
  /** Display label, e.g. "27NOV26". */
  label: string;
  expMs: number;
  t: number;
  options: LiveInstrument[];
  atmIv: number;
  /** Median two-sided IV spread on this expiry (vol pts). */
  ivSpread: number;
  totalOi: number;
}

export interface LivePerp {
  bid: number;
  bidSz: number;
  ask: number;
  askSz: number;
  mark: number;
  index: number;
  /** Real funding rate per interval where public (Bybit/OKX/Binance);
   * premium-basis estimate on Deribit (`fundingEst: true`). */
  fundingRate: number;
  fundingEst: boolean;
  nextFundingMs: number | null;
  book: { bids: LiveLevel[]; asks: LiveLevel[]; ts: number | null };
  /** Trades in the last fetch window (perp tape drives the Cox MLE). */
  trades: Array<{ ts: number; price: number; lots: number; side: "buy" | "sell" }>;
  tickSize: number;
  lotSize: number;
  makerFee: number;
  takerFee: number;
  ts: number | null;
}

export interface LiveTrade {
  ts: number;
  sym: string;
  venue: VenueId;
  price: number;
  lots: number;
  iv: number | null;
  side: "buy" | "sell";
  index: number | null;
}

export interface LiveVenueSnapshot {
  id: VenueId;
  name: string;
  ok: boolean;
  err: string | null;
  /** Consecutive poll failures (drives the degraded badge). */
  fails: number;
  /** Server ms of the last successful poll. */
  lastOkMs: number;
  /** Server ms of the last poll attempt. */
  lastTryMs: number;
  /** Milliseconds the last full venue poll took. */
  pollMs: number;
  index: number;
  indexTs: number | null;
  chain: LiveExpiry[];
  perp: LivePerp | null;
  trades: LiveTrade[];
  stats: {
    instruments: number;
    twoSided: number;
    medianIvSpreadPts: number;
    medianTopDepth: number;
    totalOi: number;
    totalVol24h: number;
    tradesPerHour: number;
  };
  note: string | null;
}

export interface LiveMarketSnapshot {
  serverNow: number;
  base: string;
  venues: LiveVenueSnapshot[];
}

export interface VenueStatsRow {
  id: VenueId;
  name: string;
  status: "live" | "degraded" | "down";
  ageMs: number;
  index: number;
  twoSided: number;
  ivSpreadPts: number;
  vol24h: number;
  oi: number;
  tradesPerHour: number;
}

export interface ProfitRow {
  id: VenueId;
  name: string;
  status: "live" | "degraded" | "down";
  /** Real market IV spread, vol pts. */
  mktSpreadPts: number;
  /** Our auto-calibrated quoted IV width, vol pts. */
  ourSpreadPts: number;
  /** ATM vega per contract, $ / vol pt. */
  vegaPerCt: number;
  /** Median real trade size (contracts). */
  lotsPerFill: number;
  /** Gross edge per fill, $ (half our width × vega × lots). */
  edgePerFill: number;
  feePerFill: number;
  hedgePerFill: number;
  adversePerFill: number;
  netPerFill: number;
  /** Expected fills per day at our width. */
  fillsPerDay: number;
  netPerDay: number;
  /** Net as % of desk capital per day. */
  netBpsOfDay: number;
}

export interface CalibrationView {
  sigmaReal: number;
  sigmaImplied: number;
  aPerp: number;
  kappaPerp: number;
  gammaAuto: number;
  deskCapital: number;
  tickSize: number;
  lotSize: number;
  makerFee: number;
  takerFee: number;
  netDeltaLimit: number;
  vegaLimit: number;
  horizon: number;
  aV: number;
  vegaPerFill: number;
  fundingRate: number;
}
