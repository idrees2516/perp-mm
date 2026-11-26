// Binance European-options live poller (eapi): /mark carries venue IVs +
// greeks for the whole chain, /ticker the 24h stats; REAL quantities come
// from per-instrument /depth polls (limit=10) on the nearest 2 expiries.
// The perp reference (index, funding) comes from fapi.

import type { LiveExpiry, LivePerp, LiveTrade, LiveVenueSnapshot } from "./types";
import { fetchJson, parseYymmdd, median, buildChain, markChanged, RawRow, greeksAt } from "./util";

const EAPI = "https://eapi.binance.com/eapi/v1";
const FAPI = "https://fapi.binance.com/fapi/v1";
const YEAR_MS = 365 * 24 * 3600 * 1000;

interface MarkRow {
  symbol: string;
  markPrice: string;
  bidIV: string;
  askIV: string;
  markIV: string;
  delta: string;
  theta: string;
  gamma: string;
  vega: string;
}

interface MetaRow {
  symbol: string;
  strikePrice?: string;
  strike?: string;
  expiryDate?: number | string;
  expiration?: number | string;
  side?: string; // "CALL" | "PUT"
  underlying: string;
  filters?: Array<{ filterType: string; tickSize?: string; minQty?: string; stepSize?: string }>;
}

const metaCache: { at: number; map: Map<string, { k: number; expMs: number; kind: "C" | "P"; tick: number; step: number }> } = { at: 0, map: new Map() };

async function refreshMeta(base: string): Promise<void> {
  if (Date.now() - metaCache.at < 10 * 60_000 && metaCache.map.size) return;
  const j = await fetchJson<{ optionSymbols?: MetaRow[] }>(`${EAPI}/exchangeInfo`, 12000);
  const map = new Map();
  for (const o of j.optionSymbols ?? []) {
    // BTC-261225-85000-C
    const m = /^([A-Z]+)-(\d{6})-(\d+)-([CP])$/.exec(o.symbol);
    if (!m || m[1] !== base) continue;
    const expMs = Number(o.expiryDate ?? o.expiration ?? 0);
    const k = Number(o.strikePrice ?? o.strike ?? m[3]);
    const kind = (o.side === "PUT" || o.side === "2" || m[4] === "P") ? "P" : "C";
    if (!expMs || !k) continue;
    const tick = Number(o.filters?.find((f) => f.filterType === "PRICE_FILTER")?.tickSize ?? 1);
    const step = Number(o.filters?.find((f) => f.filterType === "LOT_SIZE")?.stepSize ?? 1);
    map.set(o.symbol, { k, expMs, kind: kind as "C" | "P", tick, step });
  }
  metaCache.map = map;
  metaCache.at = Date.now();
}

export async function pollBinance(prev: LiveVenueSnapshot | undefined, base = "BTC"): Promise<LiveVenueSnapshot> {
  const t0 = Date.now();
  const cur = base.toUpperCase();
  await refreshMeta(cur).catch(() => {});
  const [marks, tickers, indexJ, fapi] = await Promise.all([
    fetchJson<MarkRow[]>(`${EAPI}/mark`, 10000),
    fetchJson<Array<{ symbol: string; lastPrice?: string; bidPrice?: string; askPrice?: string; volume?: string }>>(`${EAPI}/ticker`, 8000),
    fetchJson<{ indexPrice: string; time: number }>(`${EAPI}/index?underlying=${cur}USDT`, 6000),
    fetchJson<{ markPrice: string; indexPrice: string; lastFundingRate: string; nextFundingTime: number; time: number }>(
      `${FAPI}/premiumIndex?symbol=${cur}USDT`,
      6000,
    ),
  ]);
  const now = Date.now();
  const s = Number(indexJ.indexPrice);
  if (!s) throw new Error("no index price");
  const volMap = new Map(tickers.map((t) => [t.symbol, Number(t.volume ?? 0)]));

  const rows: RawRow[] = [];
  for (const mk of marks) {
    const meta = metaCache.map.get(mk.symbol);
    if (!meta) continue;
    const expMs = meta.expMs;
    if (expMs <= now) continue;
    const tY = (expMs - now) / YEAR_MS;
    const ivBid = Number(mk.bidIV);
    const ivAsk = Number(mk.askIV);
    const ivMark = Number(mk.markIV);
    const two = ivBid > 0 && ivAsk > ivBid;
    const g = greeksAt(meta.kind, s, meta.k, tY, ivMark);
    rows.push({
      sym: mk.symbol,
      kind: meta.kind,
      strike: meta.k,
      expMs,
      bid: two ? Number(mk.markPrice) * 0.985 : 0, // premiums refreshed by depth below
      ask: two ? Number(mk.markPrice) * 1.015 : 0,
      mark: Number(mk.markPrice),
      ivBid,
      ivAsk,
      ivMark,
      vega: Math.abs(Number(mk.vega)),
      delta: Number(mk.delta),
      openInterest: 0,
      vol24h: volMap.get(mk.symbol) ?? 0,
      ts: null,
    });
  }

  const chain0 = buildChain(rows, s, now, 4, 14);
  // --- REAL quantities: depth polls on the nearest 2 expiries, top 10
  // strikes each side of ATM (eapi depth is public, limit=10)
  const depthSyms: string[] = [];
  for (const e of chain0.slice(0, 2)) {
    const twoSided = e.options.filter((o) => o.ivAsk > o.ivBid && o.ivBid > 0);
    twoSided.sort((a, b) => Math.abs(Math.log(a.strike / s)) - Math.abs(Math.log(b.strike / s)));
    for (const o of twoSided.slice(0, 10)) depthSyms.push(o.sym);
  }
  const deadline = Date.now() + 2200;
  const depths = await Promise.all(
    depthSyms.map(async (sym) => {
      if (Date.now() > deadline) return null;
      try {
        return await fetchJson<{ bids: string[][]; asks: string[][]; T: number }>(`${EAPI}/depth?symbol=${sym}&limit=10`, 4000);
      } catch {
        return null;
      }
    }),
  );
  const depthMap = new Map<string, { bids: string[][]; asks: string[][]; T: number }>();
  depthSyms.forEach((sym, i) => {
    if (depths[i] && depths[i]!.bids.length && depths[i]!.asks.length) depthMap.set(sym, depths[i]!);
  });
  for (const r of rows) {
    const d = depthMap.get(r.sym);
    if (!d) continue;
    const bid = Number(d.bids[0][0]);
    const ask = Number(d.asks[0][0]);
    if (bid > 0 && ask > bid) {
      r.bid = bid;
      r.ask = ask;
      r.bidSz = Number(d.bids[0][1]);
      r.askSz = Number(d.asks[0][1]);
      r.ts = d.T;
      r.enriched = true;
    }
  }

  const chain: LiveExpiry[] = markChanged(prev?.chain, buildChain(rows, s, now, 4, 14));

  const perp: LivePerp = {
    bid: 0,
    bidSz: 0,
    ask: 0,
    askSz: 0,
    mark: Number(fapi.markPrice),
    index: Number(fapi.indexPrice),
    fundingRate: Number(fapi.lastFundingRate),
    fundingEst: false,
    nextFundingMs: fapi.nextFundingTime,
    book: { bids: [], asks: [], ts: fapi.time },
    trades: [],
    tickSize: 0.1,
    lotSize: 0.01,
    makerFee: 0.0002,
    takerFee: 0.0005,
    ts: fapi.time,
  };
  // perp depth for the hedge view
  try {
    const pd = await fetchJson<{ bids: string[][]; asks: string[][]; E: number }>(`${FAPI}/depth?symbol=${cur}USDT&limit=10`, 5000);
    perp.bid = Number(pd.bids[0][0]);
    perp.bidSz = Number(pd.bids[0][1]);
    perp.ask = Number(pd.asks[0][0]);
    perp.askSz = Number(pd.asks[0][1]);
    perp.book = {
      bids: pd.bids.slice(0, 12).map((l) => ({ p: Number(l[0]), sz: Number(l[1]) })),
      asks: pd.asks.slice(0, 12).map((l) => ({ p: Number(l[0]), sz: Number(l[1]) })),
      ts: pd.E,
    };
  } catch {
    // optional
  }

  const trades: LiveTrade[] = [];
  const twoSided = chain.flatMap((e) => e.options).filter((o) => o.ivAsk > o.ivBid && o.ivBid > 0);
  return {
    id: "binance",
    name: "Binance",
    ok: true,
    err: null,
    fails: 0,
    lastOkMs: now,
    lastTryMs: now,
    pollMs: Date.now() - t0,
    index: s,
    indexTs: indexJ.time,
    chain,
    perp,
    trades,
    stats: {
      instruments: twoSided.length,
      twoSided: twoSided.length,
      medianIvSpreadPts: twoSided.length ? median(twoSided.map((o) => (o.ivAsk - o.ivBid) * 100)) : 0,
      medianTopDepth: twoSided.length ? median(twoSided.filter((o) => o.enriched).map((o) => Math.min(o.bidSz, o.askSz))) : 0,
      totalOi: 0,
      totalVol24h: chain.flatMap((e) => e.options).reduce((a, o) => a + o.vol24h, 0),
      tradesPerHour: 0,
    },
    note: "USDT-linear; IVs+greeks from /mark, sizes via /depth polls",
  };
}
