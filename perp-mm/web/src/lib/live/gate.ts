// Gate.io live poller — USDT-M perp futures via v4: order_book for the
// real resting book, tickers for the real funding rate + mark/index
// prices (verified live from this host 2026-11-21), trades for the
// tape. Contract BTC_USDT: sizes are CONTRACT counts (quanto 0.001
// BTC). Fees: maker 0.02% / taker 0.05% (documented VIP0 tier).

import type { LivePerp, LiveTrade, LiveVenueSnapshot } from "./types";
import { fetchJson, tradesPerHour } from "./util";

const API = "https://api.gateio.ws/api/v4/futures/usdt";

interface GateBookRow {
  p: string;
  s: number;
}

interface GateBook {
  current: number;
  asks: GateBookRow[];
  bids: GateBookRow[];
}

interface GateTicker {
  contract: string;
  last: string;
  mark_price: string;
  index_price: string;
  funding_rate: string;
  funding_next_at?: number;
  volume_24h_base: string;
  volume_24h_quote: string;
  quanto_multiplier?: string;
}

interface GateTrade {
  id: number;
  create_time: number;
  price: string;
  size: number;
  contract: string;
}

const QUANTO_BTC_DEFAULT = 0.0001; // BTC per BTC_USDT contract (venue field below overrides)

export async function pollGate(prev: LiveVenueSnapshot | undefined, base = "BTC"): Promise<LiveVenueSnapshot> {
  const t0 = Date.now();
  const cur = base.toUpperCase();
  const contract = `${cur}_USDT`;
  const [book, tickers, trades] = await Promise.all([
    fetchJson<GateBook>(`${API}/order_book?contract=${contract}&limit=20`, 8000),
    fetchJson<GateTicker[]>(`${API}/tickers?contract=${contract}`, 6000),
    fetchJson<GateTrade[]>(`${API}/trades?contract=${contract}&limit=50`, 6000).catch(() => [] as GateTrade[]),
  ]);
  const now = Date.now();
  const tk = tickers[0];
  if (!book.bids?.length || !book.asks?.length) throw new Error("empty order_book");
  const bid = Number(book.bids[0].p);
  const ask = Number(book.asks[0].p);
  if (!bid || !ask) throw new Error("degenerate touch");
  const mid = (bid + ask) / 2;
  const funding = tk?.funding_rate ? Number(tk.funding_rate) : 0;
  const quanto = tk?.quanto_multiplier ? Number(tk.quanto_multiplier) : QUANTO_BTC_DEFAULT;

  const perp: LivePerp = {
    bid,
    bidSz: book.bids[0].s * quanto,
    ask,
    askSz: book.asks[0].s * quanto,
    mark: tk?.mark_price ? Number(tk.mark_price) : mid,
    index: tk?.index_price ? Number(tk.index_price) : mid,
    fundingRate: funding,
    fundingEst: false,
    nextFundingMs: tk?.funding_next_at ? tk.funding_next_at * 1000 : null,
    book: {
      bids: book.bids.slice(0, 12).map((l) => ({ p: Number(l.p), sz: l.s * quanto })),
      asks: book.asks.slice(0, 12).map((l) => ({ p: Number(l.p), sz: l.s * quanto })),
      ts: book.current ? book.current * 1000 : null,
    },
    trades: [],
    tickSize: 0.1,
    lotSize: quanto,
    makerFee: 0.0002,
    takerFee: 0.0005,
    ts: book.current ? book.current * 1000 : null,
  };

  const liveTrades: LiveTrade[] = (trades ?? []).slice(0, 50).map((t) => ({
    ts: t.create_time * 1000,
    sym: t.contract,
    venue: "gate" as const,
    price: Number(t.price),
    lots: t.size * quanto,
    iv: null,
    side: Number(t.price) >= mid ? "buy" : "sell", // venue gives no side — infer at mid
    index: mid,
  }));

  return {
    id: "gate",
    name: "Gate.io",
    ok: true,
    err: null,
    fails: 0,
    lastOkMs: now,
    lastTryMs: now,
    pollMs: Date.now() - t0,
    index: tk?.index_price ? Number(tk.index_price) : mid,
    indexTs: tk?.mark_price ? now : null,
    chain: [],
    perp,
    trades: liveTrades,
    stats: {
      instruments: 0,
      twoSided: 0,
      medianIvSpreadPts: 0,
      medianTopDepth: Math.min(perp.bidSz, perp.askSz),
      totalOi: 0,
      totalVol24h: tk?.volume_24h_quote ? Number(tk.volume_24h_quote) : 0,
      tradesPerHour: tradesPerHour(liveTrades.map((t) => t.ts)),
    },
    note: `USDT-M perps · real book + funding ${funding >= 0 ? "+" : ""}${(funding * 100).toFixed(4)}%/interval · 24h quote vol ${tk?.volume_24h_quote ? (Number(tk.volume_24h_quote) / 1e6).toFixed(1) + "M" : "—"} · sizes ×${quanto} BTC/ct`,
  };
}
