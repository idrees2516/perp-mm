// Bybit live poller — USDT-linear BTC options: one tickers call carries
// everything (real bid/ask sizes, venue IVs, greeks, index, OI, volume),
// the perp ticker carries the real funding rate, and recent-trade gives
// the option tape. All quantities already in BTC.

import type { LiveExpiry, LivePerp, LiveTrade, LiveVenueSnapshot } from "./types";
import { fetchJson, parseDdmmmyy, median, buildChain, markChanged, RawRow, greeksAt, tradesPerHour } from "./util";

const API = "https://api.bybit.com/v5/market";
const YEAR_MS = 365 * 24 * 3600 * 1000;

interface BybTicker {
  symbol: string;
  bid1Price?: string;
  bid1Size?: string;
  ask1Price?: string;
  ask1Size?: string;
  bid1Iv?: string;
  ask1Iv?: string;
  markPrice?: string;
  markIv?: string;
  indexPrice?: string;
  underlyingPrice?: string;
  openInterest?: string;
  volume24h?: string;
  turnover24h?: string;
  fundingRate?: string;
  nextFundingTime?: number;
  delta?: string;
  gamma?: string;
  vega?: string;
  theta?: string;
}

export async function pollBybit(prev: LiveVenueSnapshot | undefined, base = "BTC"): Promise<LiveVenueSnapshot> {
  const t0 = Date.now();
  const cur = base.toUpperCase();
  const [tick, perpTick, perpBook, tradesJ] = await Promise.all([
    fetchJson<{ result: { list: BybTicker[] } }>(`${API}/tickers?category=option&baseCoin=${cur}`, 8000),
    fetchJson<{ result: { list: BybTicker[] } }>(`${API}/tickers?category=linear&symbol=${cur}USDT`, 6000),
    fetchJson<{ result: { b: string[][]; a: string[][]; ts: number; u: number } }>(
      `${API}/orderbook?category=linear&symbol=${cur}USDT&limit=15`,
      6000,
    ),
    fetchJson<{ result: { list: Array<{ time: number; symbol: string; price: string; size: string; side: string; iv?: string; mP?: string; iP?: string }> } }>(
      `${API}/recent-trade?category=option&baseCoin=${cur}&limit=60`,
      6000,
    ),
  ]);
  const now = Date.now();
  const pt = perpTick.result.list[0];
  const s = pt ? Number(pt.indexPrice ?? pt.markPrice) : 0;
  const idxFromChain = tick.result.list.find((t) => t.indexPrice)?.indexPrice;
  const index = s || Number(idxFromChain ?? 0);
  if (!index) throw new Error("no index price");

  const rows: RawRow[] = [];
  for (const t of tick.result.list) {
    // BTC-10OCT26-85250-C-USDT
    const m = /^([A-Z]+)-(\d{2}[A-Z]{3}\d{2})-(\d+)-([CP])-USDT$/.exec(t.symbol);
    if (!m) continue;
    const expMs = parseDdmmmyy(m[2]);
    if (!isFinite(expMs) || expMs <= now) continue;
    const k = Number(m[3]);
    const kind = m[4] as "C" | "P";
    const tY = (expMs - now) / YEAR_MS;
    const bid = Number(t.bid1Price ?? 0);
    const ask = Number(t.ask1Price ?? 0);
    const ivBid = Number(t.bid1Iv ?? 0);
    const ivAsk = Number(t.ask1Iv ?? 0);
    const ivMark = Number(t.markIv ?? 0);
    const two = bid > 0 && ask > bid;
    const g = greeksAt(kind, index, k, tY, ivMark || (ivBid + ivAsk) / 2);
    rows.push({
      sym: t.symbol,
      kind,
      strike: k,
      expMs,
      bid: two ? bid : 0,
      ask: two ? ask : 0,
      bidSz: two ? Number(t.bid1Size ?? 0) : 0,
      askSz: two ? Number(t.ask1Size ?? 0) : 0,
      mark: Number(t.markPrice ?? 0),
      ivBid,
      ivAsk,
      ivMark,
      vega: t.vega ? Math.abs(Number(t.vega)) : g.vega,
      delta: t.delta ? Number(t.delta) : g.delta,
      openInterest: Number(t.openInterest ?? 0),
      vol24h: Number(t.volume24h ?? 0),
      enriched: true,
    });
  }

  const chain: LiveExpiry[] = markChanged(prev?.chain, buildChain(rows, index, now, 4, 14));

  const perp: LivePerp = {
    bid: Number(pt?.bid1Price ?? 0),
    bidSz: Number(pt?.bid1Size ?? 0),
    ask: Number(pt?.ask1Price ?? 0),
    askSz: Number(pt?.ask1Size ?? 0),
    mark: Number(pt?.markPrice ?? 0),
    index,
    fundingRate: Number(pt?.fundingRate ?? 0),
    fundingEst: false,
    nextFundingMs: pt?.nextFundingTime ? Number(pt.nextFundingTime) : null,
    book: {
      bids: perpBook.result.b.slice(0, 12).map((l) => ({ p: Number(l[1]), sz: Number(l[2]) })),
      asks: perpBook.result.a.slice(0, 12).map((l) => ({ p: Number(l[1]), sz: Number(l[2]) })),
      ts: perpBook.result.ts,
    },
    trades: [],
    tickSize: 0.1,
    lotSize: 0.01,
    makerFee: 0.0002,
    takerFee: 0.00055,
    ts: null,
  };

  const trades: LiveTrade[] = (tradesJ.result?.list ?? []).slice(0, 50).map((t) => ({
    ts: t.time,
    sym: t.symbol,
    venue: "bybit" as const,
    price: Number(t.price),
    lots: Number(t.size),
    iv: t.iv ? Number(t.iv) : null,
    side: t.side === "Buy" ? "buy" : "sell",
    index: index,
  }));

  const twoSided = chain.flatMap((e) => e.options).filter((o) => o.ivAsk > o.ivBid && o.ivBid > 0);
  return {
    id: "bybit",
    name: "Bybit",
    ok: true,
    err: null,
    fails: 0,
    lastOkMs: now,
    lastTryMs: now,
    pollMs: Date.now() - t0,
    index,
    indexTs: now,
    chain,
    perp,
    trades,
    stats: {
      instruments: twoSided.length,
      twoSided: twoSided.length,
      medianIvSpreadPts: twoSided.length ? median(twoSided.map((o) => (o.ivAsk - o.ivBid) * 100)) : 0,
      medianTopDepth: twoSided.length ? median(twoSided.map((o) => Math.min(o.bidSz, o.askSz))) : 0,
      totalOi: chain.reduce((a, e) => a + e.totalOi, 0),
      totalVol24h: chain.flatMap((e) => e.options).reduce((a, o) => a + o.vol24h, 0),
      tradesPerHour: tradesPerHour(trades.map((t) => t.ts)),
    },
    note: "USDT-linear; venue IVs + greeks direct",
  };
}
