// Deribit live poller — the deepest crypto options CLOB.
// Chain base from `get_book_summary_by_currency` (prices + mark IV + OI),
// REAL top-of-book quantities from per-instrument `public/ticker` calls
// (the summary endpoint has no sizes — the stale-quantity trap), full perp
// depth for the hedge venue, and the real option + perp trade tapes that
// drive the Cox-intensity calibration. BTC options are inverse
// (premium in BTC): USD value = p × S (validated against Deribit IVs).

import type { LiveExpiry, LiveInstrument, LivePerp, LiveTrade, LiveVenueSnapshot } from "./types";
import { fetchJson, parseDdmmmyy, median, buildChain, markChanged, RawRow, ivFromInverse, greeksAt, tradesPerHour, clampNum } from "./util";

const API = "https://www.deribit.com/api/v2";
const YEAR_MS = 365 * 24 * 3600 * 1000;
/** Deribit public non-matching budget is ~20 req/s — stay well under. */
const ENRICH_BUDGET_MS = 2100;
const ENRICH_CONCURRENCY = 6;

interface SummaryRow {
  instrument_name: string;
  bid_price: number | null;
  ask_price: number | null;
  mark_price: number | null;
  mark_iv: number | null;
  underlying_price: number | null;
  open_interest: number | null;
  volume: number | null;
}

interface DeribitTicker {
  result?: {
    best_bid_price: number;
    best_bid_amount: number;
    best_ask_price: number;
    best_ask_amount: number;
    bid_iv: number | null;
    ask_iv: number | null;
    mark_iv: number | null;
    mark_price: number;
    underlying_price: number;
    greeks?: { delta: number; vega: number };
    timestamp: number;
  };
}

async function pool<T, R>(items: T[], conc: number, fn: (t: T) => Promise<R>, deadline: number): Promise<R[]> {
  const out: R[] = [];
  let i = 0;
  const workers = Array.from({ length: Math.min(conc, items.length) }, async () => {
    while (i < items.length) {
      if (Date.now() > deadline) return;
      const idx = i++;
      try {
        out[idx] = await fn(items[idx]);
      } catch {
        // keep going — partial enrichment beats no sizes
      }
    }
  });
  await Promise.all(workers);
  return out;
}

export async function pollDeribit(prev: LiveVenueSnapshot | undefined, base = "BTC"): Promise<LiveVenueSnapshot> {
  const t0 = Date.now();
  const cur = base.toUpperCase();
  const [summary, perpBook, indexJ, optTrades, perpTrades] = await Promise.all([
    fetchJson<{ result: SummaryRow[] }>(`${API}/public/get_book_summary_by_currency?currency=${cur}&kind=option`, 8000),
    fetchJson<{ result: { bids: [number, number][]; asks: [number, number][]; index_price: number; timestamp: number } }>(
      `${API}/public/get_order_book?instrument_name=${cur}-PERPETUAL`,
      6000,
    ),
    fetchJson<{ result: { index_price: number } }>(`${API}/public/get_index_price?index_name=${cur.toLowerCase()}_usd`, 5000),
    fetchJson<{ result: { trades: Array<{ timestamp: number; iv: number; price: number; amount: number; direction: string; index_price: number; instrument_name: string }> } }>(
      `${API}/public/get_last_trades_by_currency?currency=${cur}&kind=option&count=60`,
      6000,
    ),
    fetchJson<{ result: { trades: Array<{ timestamp: number; price: number; amount: number; direction: string }> } }>(
      `${API}/public/get_last_trades_by_instrument?instrument_name=${cur}-PERPETUAL&count=60`,
      6000,
    ),
  ]);
  const now = Date.now();
  const s = indexJ.result.index_price || perpBook.result.index_price;

  // --- chain rows from the summary: premiums + mark IV, IV bid/ask
  // inverted from the quoted premiums (r=q=0 forward ≈ index)
  const rows: RawRow[] = [];
  for (const r of summary.result) {
    const parts = r.instrument_name.split("-");
    if (parts.length !== 4) continue;
    const expMs = parseDdmmmyy(parts[1]);
    if (!isFinite(expMs) || expMs <= now) continue;
    const k = Number(parts[2]);
    const kind = parts[3] === "C" ? "C" : "P";
    const t = (expMs - now) / YEAR_MS;
    const markIv = (r.mark_iv ?? 0) / 100;
    const bidP = r.bid_price ?? 0;
    const askP = r.ask_price ?? 0;
    const twoSided = bidP > 0 && askP > bidP;
    const ivBid = twoSided ? ivFromInverse(kind, s, k, t, bidP) : 0;
    const ivAsk = twoSided ? ivFromInverse(kind, s, k, t, askP) : 0;
    const g = greeksAt(kind, s, k, t, markIv);
    rows.push({
      sym: r.instrument_name,
      kind,
      strike: k,
      expMs,
      bid: twoSided ? bidP * s : 0,
      ask: twoSided ? askP * s : 0,
      pBtc: twoSided ? { bid: bidP, ask: askP, mark: r.mark_price ?? 0 } : undefined,
      mark: (r.mark_price ?? 0) * s,
      ivBid: ivBid > 0.01 && ivBid < 3 ? ivBid : markIv * 0.985,
      ivAsk: ivAsk > 0.01 && ivAsk < 3 ? ivAsk : markIv * 1.015,
      ivMark: markIv,
      vega: g.vega,
      delta: g.delta,
      openInterest: r.open_interest ?? 0,
      vol24h: r.volume ?? 0,
    });
  }

  // --- enrichment: REAL quantities via per-instrument tickers on the
  // nearest 3 expiries × top 12 strikes (concurrency-limited, budgeted)
  const chain0 = buildChain(rows, s, now, 4, 14);
  const enrichSyms: string[] = [];
  for (const e of chain0.slice(0, 3)) {
    const twoSided = e.options.filter((o) => o.ask > o.bid && o.bid > 0);
    twoSided.sort((a, b) => Math.abs(Math.log(a.strike / s)) - Math.abs(Math.log(b.strike / s)));
    for (const o of twoSided.slice(0, 12)) enrichSyms.push(o.sym);
  }
  const deadline = t0 + ENRICH_BUDGET_MS;
  const tickers = await pool(
    enrichSyms,
    ENRICH_CONCURRENCY,
    (sym) => fetchJson<DeribitTicker>(`${API}/public/ticker?instrument_name=${encodeURIComponent(sym)}`, 4000),
    deadline,
  );
  const tmap = new Map<string, NonNullable<DeribitTicker["result"]>>();
  enrichSyms.forEach((sym, i) => {
    const r = tickers[i]?.result;
    if (r && r.best_bid_amount > 0 && r.best_ask_amount > 0) tmap.set(sym, r);
  });
  for (const r of rows) {
    const tk = tmap.get(r.sym);
    if (!tk) continue;
    const k = r.strike;
    const kind = r.kind;
    const t = (r.expMs - now) / YEAR_MS;
    const ivB = (tk.bid_iv ?? (r.ivMark ?? 0) * 0.985) / 100;
    const ivA = (tk.ask_iv ?? (r.ivMark ?? 0) * 1.015) / 100;
    r.bid = tk.best_bid_price * s;
    r.ask = tk.best_ask_price * s;
    r.pBtc = { bid: tk.best_bid_price, ask: tk.best_ask_price, mark: tk.mark_price };
    r.mark = tk.mark_price * s;
    r.bidSz = tk.best_bid_amount; // BTC (contract = 1 BTC)
    r.askSz = tk.best_ask_amount;
    if (ivB > 0.01 && ivB < 3) r.ivBid = ivB;
    if (ivA > 0.01 && ivA < 3) r.ivAsk = ivA;
    r.ivMark = (tk.mark_iv ?? (r.ivMark ?? 0) * 100) / 100;
    const g = greeksAt(kind, s, k, t, r.ivMark);
    r.vega = tk.greeks ? Math.abs(tk.greeks.vega) : g.vega;
    r.delta = tk.greeks ? tk.greeks.delta : g.delta;
    r.ts = tk.timestamp;
    r.enriched = true;
  }

  const chain: LiveExpiry[] = markChanged(prev?.chain, buildChain(rows, s, now, 4, 14));

  // --- perp: sizes normalized to BTC (Deribit perp amounts are USD
  // contracts of 10 USD: szBTC = sz × 10 / price)
  const perpTop = perpBook.result;
  const norm = (lv: [number, number]): [number, number] => [lv[0], (lv[1] * 10) / Math.max(lv[0], 1)];
  const mid = 0.5 * (perpTop.bids[0][0] + perpTop.asks[0][0]);
  const basis = (mid - s) / s;
  const perp: LivePerp = {
    bid: perpTop.bids[0][0],
    bidSz: (perpTop.bids[0][1] * 10) / perpTop.bids[0][0],
    ask: perpTop.asks[0][0],
    askSz: (perpTop.asks[0][1] * 10) / perpTop.asks[0][0],
    mark: mid,
    index: s,
    fundingRate: clampNum(basis / 3, -0.0075, 0.0075),
    fundingEst: true,
    nextFundingMs: null,
    book: {
      bids: perpTop.bids.map(norm).slice(0, 12).map(([p, sz]) => ({ p, sz })),
      asks: perpTop.asks.map(norm).slice(0, 12).map(([p, sz]) => ({ p, sz })),
      ts: perpTop.timestamp,
    },
    trades: perpTrades.result.trades.slice(0, 40).map((t) => ({
      ts: t.timestamp,
      price: t.price,
      lots: (t.amount * 10) / t.price,
      side: t.direction === "buy" ? "buy" : "sell",
    })),
    tickSize: 0.5,
    lotSize: 0.01,
    makerFee: 0.0000,
    takerFee: 0.0005,
    ts: perpTop.timestamp,
  };

  const trades: LiveTrade[] = optTrades.result.trades.slice(0, 50).map((t) => ({
    ts: t.timestamp,
    sym: t.instrument_name,
    venue: "deribit" as const,
    price: t.price * t.index_price,
    lots: t.amount,
    iv: t.iv > 0 ? t.iv / 100 : null,
    side: t.direction === "buy" ? "buy" : "sell",
    index: t.index_price,
  }));

  const twoSided = chain.flatMap((e) => e.options).filter((o) => o.ivAsk > o.ivBid && o.ivBid > 0 && o.enriched);
  const allTwoSided = chain.flatMap((e) => e.options).filter((o) => o.ivAsk > o.ivBid && o.ivBid > 0);
  return {
    id: "deribit",
    name: "Deribit",
    ok: true,
    err: null,
    fails: 0,
    lastOkMs: now,
    lastTryMs: now,
    pollMs: Date.now() - t0,
    index: s,
    indexTs: now,
    chain,
    perp,
    trades,
    stats: {
      instruments: allTwoSided.length,
      twoSided: allTwoSided.length,
      medianIvSpreadPts: twoSided.length ? median(twoSided.map((o) => (o.ivAsk - o.ivBid) * 100)) : 0,
      medianTopDepth: twoSided.length ? median(twoSided.map((o) => Math.min(o.bidSz, o.askSz))) : 0,
      totalOi: chain.reduce((a, e) => a + e.totalOi, 0),
      totalVol24h: chain.flatMap((e) => e.options).reduce((a, o) => a + o.vol24h, 0),
      tradesPerHour: tradesPerHour(trades.map((t) => t.ts)),
    },
    note: "inverse premiums (BTC); sizes via per-instrument ticker polls",
  };
}
