// Lighter live poller — the zero-fee zk-rollup perp DEX via the public
// mainnet REST API: orderBooks (market_id resolution), orderBookOrders
// (aggregated levels) and orderBookDetails (mark/index/last, OI, 24h
// stats). Verified live 2026-12-05: 216 active perps, every one zero
// maker / zero taker for Standard Accounts (the fee-erosion escape
// hatch for the MM engine). The WAF is UA-sensitive — fetchJson sends
// a browser-like User-Agent, which passes.

import type { LivePerp, LiveVenueSnapshot } from "./types";
import { fetchJson } from "./util";

const HOST = "https://mainnet.zklighter.elliot.ai";

interface LtOrderBook {
  symbol: string;
  market_id: number;
  market_type: string;
  status: string;
  taker_fee: string;
  maker_fee: string;
  min_base_amount: string;
  supported_price_decimals: number;
  supported_size_decimals: number;
}

interface LtLevel {
  price: string;
  size: string;
  orders: number;
}

interface LtBookResp {
  code: number;
  bid_levels?: LtLevel[];
  ask_levels?: LtLevel[];
}

interface LtDetailsRow {
  symbol: string;
  market_id: number;
  mark_price: number;
  index_price: number;
  last_trade_price: number;
  open_interest: number;
  daily_trades_count: number;
  daily_quote_token_volume: number;
  daily_price_change: number;
}

// market_id resolution cache (symbol -> market_id; ids are stable but
// resolved live once per process — new listings appear next boot)
const MID_CACHE = new Map<string, { id: number; maker: number; taker: number }>();

async function resolveMarket(base: string): Promise<{ id: number; maker: number; taker: number }> {
  const cached = MID_CACHE.get(base);
  if (cached) return cached;
  const books = await fetchJson<{ code: number; order_books: LtOrderBook[] }>(
    `${HOST}/api/v1/orderBooks`,
    8000,
  );
  const row = (books.order_books ?? []).find(
    (o) => o.market_type === "perp" && o.symbol === base && o.status === "active",
  );
  if (!row) throw new Error(`no active ${base} perp on lighter`);
  const rec = { id: row.market_id, maker: Number(row.maker_fee), taker: Number(row.taker_fee) };
  MID_CACHE.set(base, rec);
  return rec;
}

export async function pollLighter(prev: LiveVenueSnapshot | undefined, base = "BTC"): Promise<LiveVenueSnapshot> {
  const t0 = Date.now();
  const sym = base.toUpperCase();
  const m = await resolveMarket(sym);

  const [book, details] = await Promise.all([
    fetchJson<LtBookResp>(
      `${HOST}/api/v1/orderBookOrders?market_id=${m.id}&limit=50&n_sig_figs=5`,
      8000,
    ),
    fetchJson<{ code: number; order_book_details: LtDetailsRow[] }>(
      `${HOST}/api/v1/orderBookDetails?market_id=${m.id}`,
      8000,
    ).catch(() => null),
  ]);
  if (book.code !== 200) throw new Error(`lighter code ${book.code}`);

  const bids = (book.bid_levels ?? []).map((l) => ({ p: Number(l.price), sz: Number(l.size) }));
  const asks = (book.ask_levels ?? []).map((l) => ({ p: Number(l.price), sz: Number(l.size) }));
  if (!bids.length || !asks.length) throw new Error("empty lighter book");
  const bid = bids[0].p;
  const ask = asks[0].p;
  const mid = (bid + ask) / 2;

  const d = details?.order_book_details?.find((r) => r.market_id === m.id) ?? null;
  const mark = d?.mark_price ?? mid;
  const oiBase = d?.open_interest ?? 0;
  const vol24 = d?.daily_quote_token_volume ?? 0;
  const now = Date.now();

  const perp: LivePerp = {
    bid,
    bidSz: bids[0].sz,
    ask,
    askSz: asks[0].sz,
    mark,
    index: d?.index_price ?? mid,
    fundingRate: 0, // funding not exposed on the public market-data path
    fundingEst: false,
    nextFundingMs: null,
    book: { bids: bids.slice(0, 12), asks: asks.slice(0, 12), ts: now },
    trades: [], // prints come via recentTrades in the tape capture, not this poll
    tickSize: Math.pow(10, -3), // one-tick granularity of the aggregated levels
    lotSize: 0.00001,
    makerFee: m.maker, // 0 for Standard Accounts — verified live
    takerFee: m.taker,
    ts: now,
  };

  return {
    id: "lighter",
    name: "Lighter",
    ok: true,
    err: null,
    fails: 0,
    lastOkMs: now,
    lastTryMs: now,
    pollMs: Date.now() - t0,
    index: d?.index_price ?? mid,
    indexTs: now,
    chain: [],
    perp,
    trades: [],
    stats: {
      instruments: 0,
      twoSided: 0,
      medianIvSpreadPts: 0,
      medianTopDepth: Math.min(perp.bidSz, perp.askSz),
      totalOi: oiBase * mark,
      totalVol24h: vol24,
      tradesPerHour: 0,
    },
    note: `zero-fee zk perp DEX · maker ${(m.maker * 100).toFixed(3)}% / taker ${(m.taker * 100).toFixed(3)}% (Standard Account) · OI ${(oiBase * mark / 1e6).toFixed(1)}M · 24h vol ${(vol24 / 1e6).toFixed(0)}M${d ? ` · ${d.daily_trades_count.toLocaleString()} trades/24h` : ""}`,
  };
}
