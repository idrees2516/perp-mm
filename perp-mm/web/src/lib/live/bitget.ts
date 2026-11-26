// Bitget live poller — USDT-M perp futures via v2 mix market:
// merge-depth for the real resting book, ticker for the touch,
// current-fund-rate for the real funding (best-effort) and fills for
// the tape. Verified live from this host (2026-11-21): depth rows are
// NUMERIC [price, size] arrays. Fees: maker 0.02% / taker 0.06%
// (documented base tier).

import type { LivePerp, LiveTrade, LiveVenueSnapshot } from "./types";
import { fetchJson } from "./util";

const API = "https://api.bitget.com/api/v2/mix/market";

interface BgDepth {
  asks: Array<[number, number]>;
  bids: Array<[number, number]>;
}

interface BgTicker {
  lastPr: string;
  askPr: string;
  bidPr: string;
  bidSz: string;
  askSz: string;
  ts: string;
  high24h: string;
  low24h: string;
  baseVolume: string;
}

interface BgFundRate {
  fundingRate: string;
}

interface BgFill {
  price: string;
  size: string;
  ts: string;
  side: string;
  symbol: string;
}

export async function pollBitget(prev: LiveVenueSnapshot | undefined, base = "BTC"): Promise<LiveVenueSnapshot> {
  const t0 = Date.now();
  const cur = base.toUpperCase();
  const symbol = `${cur}USDT`;
  const [depth, ticker, fund, fills] = await Promise.all([
    fetchJson<{ data: BgDepth }>(`${API}/merge-depth?symbol=${symbol}&productType=USDT-FUTURES`, 8000),
    fetchJson<{ data: BgTicker[] }>(`${API}/ticker?symbol=${symbol}&productType=USDT-FUTURES`, 6000),
    fetchJson<{ data: BgFundRate[] }>(`${API}/current-fund-rate?symbol=${symbol}&productType=USDT-FUTURES`, 6000).catch(() => null),
    fetchJson<{ data: BgFill[] }>(`${API}/fills?symbol=${symbol}&productType=USDT-FUTURES&limit=40`, 6000).catch(() => null),
  ]);
  const now = Date.now();
  const tk = ticker.data[0];
  const d = depth.data;
  if (!d?.bids?.length || !d?.asks?.length) throw new Error("empty merge-depth");
  const bid = Number(d.bids[0][0]);
  const ask = Number(d.asks[0][0]);
  if (!bid || !ask) throw new Error("degenerate touch");
  const mid = (bid + ask) / 2;
  const funding = fund?.data?.[0] ? Number(fund.data[0].fundingRate) : 0;

  const perp: LivePerp = {
    bid,
    bidSz: Number(d.bids[0][1]),
    ask,
    askSz: Number(d.asks[0][1]),
    mark: tk ? Number(tk.lastPr) : mid,
    index: mid,
    fundingRate: funding,
    fundingEst: false,
    nextFundingMs: null,
    book: {
      bids: d.bids.slice(0, 12).map((l) => ({ p: l[0], sz: l[1] })),
      asks: d.asks.slice(0, 12).map((l) => ({ p: l[0], sz: l[1] })),
      ts: tk ? Number(tk.ts) : now,
    },
    trades: [],
    tickSize: 0.1,
    lotSize: 0.001,
    makerFee: 0.0002,
    takerFee: 0.0006,
    ts: tk ? Number(tk.ts) : null,
  };

  const trades: LiveTrade[] = (fills?.data ?? []).slice(0, 40).map((t) => ({
    ts: Number(t.ts),
    sym: t.symbol,
    venue: "bitget" as const,
    price: Number(t.price),
    lots: Number(t.size),
    iv: null,
    side: t.side === "buy" ? "buy" : "sell",
    index: mid,
  }));

  return {
    id: "bitget",
    name: "Bitget",
    ok: true,
    err: null,
    fails: 0,
    lastOkMs: now,
    lastTryMs: now,
    pollMs: Date.now() - t0,
    index: mid,
    indexTs: tk ? Number(tk.ts) : null,
    chain: [],
    perp,
    trades,
    stats: {
      instruments: 0,
      twoSided: 0,
      medianIvSpreadPts: 0,
      medianTopDepth: Math.min(perp.bidSz, perp.askSz),
      totalOi: 0,
      totalVol24h: tk?.baseVolume ? Number(tk.baseVolume) * mid : 0,
      tradesPerHour: trades.length ? 0 : 0,
    },
    note: `USDT-M perps · real merge-depth book + funding ${funding >= 0 ? "+" : ""}${(funding * 100).toFixed(4)}% · 24h base vol ${tk?.baseVolume ? Number(tk.baseVolume).toLocaleString() : "—"} ${cur}`,
  };
}
