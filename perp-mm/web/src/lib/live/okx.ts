// OKX live poller — coin-margined (inverse) BTC-USD options: tickers give
// real top-of-book sizes in contracts; IVs are inverted from the BTC
// premiums via V = p × S (empirically validated against Deribit's IVs to
// within ~1 vol point). Contract values come from the instruments endpoint
// (cached 10 min). Funding is real from the USDT swap.

import type { LiveExpiry, LivePerp, LiveTrade, LiveVenueSnapshot } from "./types";
import { fetchJson, parseYymmdd, median, buildChain, markChanged, RawRow, ivFromInverse, greeksAt, tradesPerHour } from "./util";

const API = "https://www.okx.com/api/v5";
const YEAR_MS = 365 * 24 * 3600 * 1000;
const UA = { "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) perpmm-live/1.0" } as HeadersInit;

interface OkxTicker {
  instId: string;
  bidPx?: string;
  bidSz?: string;
  askPx?: string;
  askSz?: string;
  last?: string;
  vol24h?: string;
  volCcy24h?: string;
  ts: string;
}

interface OkxInst {
  instId: string;
  ctVal: string;
  uly?: string;
}

interface OkxOi {
  instId: string;
  oiCcy?: string; // already in BTC for coin-margined options
  oi?: string;
}

/** Empirically validated against volume + OI ratios (volCcy24h/vol24h =
 * 0.01 and oiCcy/oi = 0.01): 1 OKX BTC-USD option contract = 0.01 BTC. */
const CTVAL = 0.01;
/** BTC-USDT-SWAP contract size (0.01 BTC per contract). */
const SWAP_CTVAL = 0.01;

const instCache: { at: number; swapCtVal: number } = { at: 0, swapCtVal: SWAP_CTVAL };

async function refreshInstruments(base: string): Promise<void> {
  if (Date.now() - instCache.at < 10 * 60_000) return;
  const swap = await fetchJson<{ data: OkxInst[] }>(`${API}/public/instruments?instType=SWAP&instId=${base}-USDT-SWAP`, 8000, { headers: UA });
  if (swap.data[0]) instCache.swapCtVal = Number(swap.data[0].ctVal) || SWAP_CTVAL;
  instCache.at = Date.now();
}

export async function pollOkx(prev: LiveVenueSnapshot | undefined, base = "BTC"): Promise<LiveVenueSnapshot> {
  const t0 = Date.now();
  const cur = base.toUpperCase();
  await refreshInstruments(cur).catch(() => {});
  const [tick, idxJ, fundJ, swapBook] = await Promise.all([
    fetchJson<{ data: OkxTicker[] }>(`${API}/market/tickers?instType=OPTION&uly=${cur}-USD`, 8000, { headers: UA }),
    fetchJson<{ data: Array<{ idxPx: string; ts: string }> }>(`${API}/market/index-tickers?instId=${cur}-USD`, 6000, { headers: UA }),
    fetchJson<{ data: Array<{ fundingRate: string; fundingTime: string; nextFundingTime?: string }> }>(
      `${API}/public/funding-rate?instId=${cur}-USDT-SWAP`,
      6000,
      { headers: UA },
    ),
    fetchJson<{ data: Array<{ bids: string[][]; asks: string[][]; ts: string }> }>(
      `${API}/market/books?instId=${cur}-USDT-SWAP&sz=15`,
      6000,
      { headers: UA },
    ),
  ]);
  const now = Date.now();
  const s = Number(idxJ.data[0]?.idxPx ?? 0);
  if (!s) throw new Error("no index price");
  const oiJ = await fetchJson<{ data: OkxOi[] }>(`${API}/public/open-interest?instType=OPTION&uly=${cur}-USD`, 6000, { headers: UA }).catch(() => ({ data: [] as OkxOi[] }));
  const oiMap = new Map(oiJ.data.map((o) => [o.instId, Number(o.oiCcy ?? 0)]));

  const rows: RawRow[] = [];
  for (const t of tick.data) {
    // BTC-USD-261030-84000-C
    const m = /^([A-Z]+)-USD-(\d{6})-(\d+)-([CP])$/.exec(t.instId);
    if (!m) continue;
    const expMs = parseYymmdd(m[2]);
    if (!isFinite(expMs) || expMs <= now) continue;
    const k = Number(m[3]);
    const kind = m[4] as "C" | "P";
    const tY = (expMs - now) / YEAR_MS;
    const bidP = Number(t.bidPx ?? 0);
    const askP = Number(t.askPx ?? 0);
    const two = bidP > 0 && askP > bidP;
    const ivBid = two ? ivFromInverse(kind, s, k, tY, bidP) : 0;
    const ivAsk = two ? ivFromInverse(kind, s, k, tY, askP) : 0;
    const ivMark = (ivBid + ivAsk) / 2;
    const g = greeksAt(kind, s, k, tY, ivMark);
    rows.push({
      sym: t.instId,
      kind,
      strike: k,
      expMs,
      bid: two ? bidP * s * CTVAL : 0,
      ask: two ? askP * s * CTVAL : 0,
      pBtc: two ? { bid: bidP, ask: askP, mark: (bidP + askP) / 2 } : undefined,
      mark: two ? ((bidP + askP) / 2) * s * CTVAL : 0,
      bidSz: two ? Number(t.bidSz ?? 0) * CTVAL : 0,
      askSz: two ? Number(t.askSz ?? 0) * CTVAL : 0,
      ivBid,
      ivAsk,
      ivMark,
      vega: g.vega * CTVAL,
      delta: g.delta,
      openInterest: oiMap.get(t.instId) ?? 0,
      vol24h: Number(t.vol24h ?? 0) * CTVAL,
      ts: Number(t.ts),
      enriched: true,
    });
  }

  const chain: LiveExpiry[] = markChanged(prev?.chain, buildChain(rows, s, now, 4, 14));

  const sb = swapBook.data[0];
  const f = fundJ.data[0];
  const perp: LivePerp = {
    bid: Number(sb?.bids?.[0]?.[0] ?? 0),
    bidSz: Number(sb?.bids?.[0]?.[1] ?? 0) * instCache.swapCtVal,
    ask: Number(sb?.asks?.[0]?.[0] ?? 0),
    askSz: Number(sb?.asks?.[0]?.[1] ?? 0) * instCache.swapCtVal,
    mark: 0.5 * (Number(sb?.bids?.[0]?.[0] ?? 0) + Number(sb?.asks?.[0]?.[0] ?? 0)),
    index: s,
    fundingRate: Number(f?.fundingRate ?? 0),
    fundingEst: false,
    nextFundingMs: f?.nextFundingTime ? Number(f.nextFundingTime) : f ? Number(f.fundingTime) : null,
    book: {
      bids: (sb?.bids ?? []).slice(0, 12).map((l) => ({ p: Number(l[0]), sz: Number(l[1]) * instCache.swapCtVal })),
      asks: (sb?.asks ?? []).slice(0, 12).map((l) => ({ p: Number(l[0]), sz: Number(l[1]) * instCache.swapCtVal })),
      ts: Number(sb?.ts ?? 0),
    },
    trades: [],
    tickSize: 0.1,
    lotSize: 0.01,
    makerFee: 0.0002,
    takerFee: 0.0005,
    ts: Number(sb?.ts ?? 0),
  };

  const trades: LiveTrade[] = [];
  // per-instrument option tape: 3 most liquid near-ATM instruments
  try {
    const near = chain[0]?.options
      .filter((o) => o.ask > o.bid && o.bid > 0)
      .sort((a, b) => Math.abs(Math.log(a.strike / s)) - Math.abs(Math.log(b.strike / s)))
      .slice(0, 3) ?? [];
    for (const o of near) {
      const tj = await fetchJson<{ data: Array<{ ts: string; px: string; sz: string; side: string; fillPx?: string; fillSz?: string; instId: string }> }>(
        `${API}/market/trades?instId=${encodeURIComponent(o.sym)}&limit=20`,
        5000,
        { headers: UA },
      );
      for (const t of tj.data) {
        trades.push({
          ts: Number(t.ts),
          sym: o.sym,
          venue: "okx",
          price: Number(t.fillPx ?? t.px) * s * CTVAL,
          lots: Number(t.fillSz ?? t.sz) * CTVAL,
          iv: null,
          side: t.side === "buy" ? "buy" : "sell",
          index: s,
        });
      }
    }
  } catch {
    // tape optional
  }

  const twoSided = chain.flatMap((e) => e.options).filter((o) => o.ivAsk > o.ivBid && o.ivBid > 0);
  return {
    id: "okx",
    name: "OKX",
    ok: true,
    err: null,
    fails: 0,
    lastOkMs: now,
    lastTryMs: now,
    pollMs: Date.now() - t0,
    index: s,
    indexTs: Number(idxJ.data[0]?.ts ?? now),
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
    note: "inverse premiums; IVs inverted from BTC premiums (p × S)",
  };
}
