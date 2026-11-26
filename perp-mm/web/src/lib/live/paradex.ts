// Paradex live poller — the Tradeparadigm/Paradex lineage venue: 8,400
// listed option markets (BTC, ETH, SOL, equities, commodities) with
// protocol-grade metadata (IV bands, price bands, position limits,
// order-size increments). Public per-market orderbooks drive REAL
// quantities where resting liquidity exists; the books are young and
// RFQ-primary, so the venue is shown honestly with its protocol state.
// The cross-venue index (median of the other venues) supplies the mark.

import type { LiveExpiry, LivePerp, LiveTrade, LiveVenueSnapshot } from "./types";
import { fetchJson, labelFor, median, markChanged, buildChain, RawRow, greeksAt, ivFromInverse } from "./util";

const API = "https://api.prod.paradex.trade/v1";
const YEAR_MS = 365 * 24 * 3600 * 1000;

interface PdxMarket {
  symbol: string;
  base_currency: string;
  expiry_at: number;
  asset_kind: string;
  price_tick_size: string;
  order_size_increment: string;
  position_limit: string;
  price_bands_width?: string;
  iv_bands_width?: string;
}

interface PdxBook {
  market: string;
  seq_no: number;
  last_updated_at: number;
  asks: Array<{ price: string; size: string }>;
  bids: Array<{ price: string; size: string }>;
}

const marketsCache: { at: number; opts: PdxMarket[] } = { at: 0, opts: [] };

async function refreshMarkets(base: string): Promise<PdxMarket[]> {
  if (Date.now() - marketsCache.at < 10 * 60_000 && marketsCache.opts.length) {
    return marketsCache.opts.filter((m) => m.base_currency === base);
  }
  const j = await fetchJson<{ results: PdxMarket[] }>(`${API}/markets/`, 25000);
  marketsCache.opts = j.results.filter((r) => r.asset_kind === "OPTION");
  marketsCache.at = Date.now();
  return marketsCache.opts.filter((m) => m.base_currency === base);
}

export async function pollParadex(
  prev: LiveVenueSnapshot | undefined,
  base = "BTC",
  crossIndex: number,
): Promise<LiveVenueSnapshot> {
  const t0 = Date.now();
  const cur = base.toUpperCase();
  const opts = await refreshMarkets(cur);
  const now = Date.now();
  const s = crossIndex;
  if (!s) throw new Error("no cross-venue index yet");

  // nearest 2 expiries with strikes around the cross index
  const byExp = new Map<number, PdxMarket[]>();
  for (const m of opts) {
    if (m.expiry_at <= now) continue;
    const arr = byExp.get(m.expiry_at) ?? [];
    arr.push(m);
    byExp.set(m.expiry_at, arr);
  }
  const exps = [...byExp.keys()].sort((a, b) => a - b).slice(0, 2);
  const rows: RawRow[] = [];
  const books: PdxBook[] = [];
  const pollMarkets: PdxMarket[] = [];
  for (const expMs of exps) {
    const ms = byExp.get(expMs)!;
    ms.sort((a, b) => {
      const ka = Number(a.symbol.split("-")[3]);
      const kb = Number(b.symbol.split("-")[3]);
      return Math.abs(Math.log(ka / s)) - Math.abs(Math.log(kb / s));
    });
    for (const m of ms.slice(0, 10)) pollMarkets.push(m);
  }
  const deadline = Date.now() + 2500;
  const fetched = await Promise.all(
    pollMarkets.map(async (m) => {
      if (Date.now() > deadline) return null;
      try {
        return await fetchJson<PdxBook>(`${API}/orderbook/${encodeURIComponent(m.symbol)}`, 5000);
      } catch {
        return null;
      }
    }),
  );
  pollMarkets.forEach((m, i) => {
    if (fetched[i]) books.push(fetched[i]!);
  });

  let resting = 0;
  for (let i = 0; i < pollMarkets.length; i++) {
    const m = pollMarkets[i];
    const parts = m.symbol.split("-"); // BTC-USD-23OCT26-84000-C
    if (parts.length !== 5) continue;
    const expMs = m.expiry_at;
    const k = Number(parts[3]);
    const kind = (parts[4] === "C" ? "C" : "P") as "C" | "P";
    const tY = Math.max((expMs - now) / YEAR_MS, 1e-4);
    const b = books.find((bb) => bb.market === m.symbol);
    let bid = 0, ask = 0, bidSz = 0, askSz = 0, ts: number | null = null;
    if (b && b.asks.length && b.bids.length) {
      const bestBid = Math.max(...b.bids.map((l) => Number(l.price)));
      const bestAsk = Math.min(...b.asks.map((l) => Number(l.price)));
      if (bestAsk > bestBid && bestBid > 0) {
        bid = bestBid;
        ask = bestAsk;
        bidSz = b.bids.filter((l) => Number(l.price) === bestBid).reduce((a, l) => a + Number(l.size), 0);
        askSz = b.asks.filter((l) => Number(l.price) === bestAsk).reduce((a, l) => a + Number(l.size), 0);
        ts = b.last_updated_at || null;
        resting++;
      }
    }
    const two = bid > 0 && ask > bid;
    const ivBid = two ? ivFromInverse(kind, s, k, tY, bid / s) : 0; // USD-linear premium → p = prem/S
    const ivAsk = two ? ivFromInverse(kind, s, k, tY, ask / s) : 0;
    const ivMark = (ivBid + ivAsk) / 2;
    const g = greeksAt(kind, s, k, tY, ivMark);
    rows.push({
      sym: m.symbol,
      kind,
      strike: k,
      expMs,
      bid,
      ask,
      bidSz,
      askSz,
      mark: two ? (bid + ask) / 2 : 0,
      ivBid,
      ivAsk,
      ivMark,
      vega: g.vega,
      delta: g.delta,
      openInterest: 0,
      vol24h: 0,
      ts,
      enriched: two,
    });
  }

  // assemble the chain with protocol metadata in the note
  const ivBand = opts[0]?.iv_bands_width ?? "?";
  const chain: LiveExpiry[] = markChanged(prev?.chain, buildChain(rows, s, now, 2, 10));

  const trades: LiveTrade[] = [];
  // public per-market trade tape for the two most active books
  try {
    const withBook = books.filter((b) => b.asks.length || b.bids.length).slice(0, 2);
    for (const b of withBook) {
      const tj = await fetchJson<{ results: Array<{ price: number; size: number; side: number; created_at: number; market: string }> }>(
        `${API}/trades?market=${encodeURIComponent(b.market)}`,
        5000,
      );
      for (const t of tj.results ?? []) {
        trades.push({
          ts: t.created_at,
          sym: t.market,
          venue: "paradex",
          price: t.price,
          lots: t.size,
          iv: null,
          side: t.side === 1 ? "buy" : "sell",
          index: s,
        });
      }
    }
  } catch {
    // tape optional
  }

  const twoSided = chain.flatMap((e) => e.options).filter((o) => o.ivAsk > o.ivBid && o.ivBid > 0);
  return {
    id: "paradex",
    name: "Paradex",
    ok: true,
    err: null,
    fails: 0,
    lastOkMs: now,
    lastTryMs: now,
    pollMs: Date.now() - t0,
    index: s,
    indexTs: null,
    chain,
    perp: null,
    trades,
    stats: {
      instruments: twoSided.length,
      twoSided: twoSided.length,
      medianIvSpreadPts: twoSided.length ? median(twoSided.map((o) => (o.ivAsk - o.ivBid) * 100)) : 0,
      medianTopDepth: twoSided.length ? median(twoSided.map((o) => Math.min(o.bidSz, o.askSz))) : 0,
      totalOi: 0,
      totalVol24h: 0,
      tradesPerHour: 0,
    },
    note: `${opts.length.toLocaleString()} listed option markets · iv-bands ${ivBand} · price-bands ${opts[0]?.price_bands_width ?? "?"} · resting books ${resting}/${pollMarkets.length} (RFQ-primary)`,
  };
}
