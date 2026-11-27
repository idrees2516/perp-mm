// Hyperliquid live poller — L1 perp DEX via the public `POST /info`
// API: l2Book for the real resting book, metaAndAssetCtxs for the real
// hourly funding rate. Verified live from this host (2026-11-21):
// levels are {"px","sz","n"} strings, bids best-first then asks.
// Fees: taker 0.045% / maker 0.015% (documented base tier).

import type { LivePerp, LiveVenueSnapshot } from "./types";
import { fetchJson } from "./util";

const API = "https://api.hyperliquid.xyz/info";

interface HlLevel {
  px: string;
  sz: string;
  n?: number;
}

interface HlBook {
  coin: string;
  time: number;
  levels: [HlLevel[], HlLevel[]];
}

interface HlCtx {
  funding?: string;
  markPx?: string;
  prevDayPx?: string;
  openInterest?: string;
  dayNtlVlm?: string;
}

/** `metaAndAssetCtxs` returns a TUPLE: [perpUniverse, assetCtxs]. */
interface HlMetaCtxResp {
  universe: Array<{ name: string; szDecimals?: number; maxLeverage?: number }>;
  assetCtxs: HlCtx[];
}

async function postInfo<T>(body: string, timeoutMs = 8000): Promise<T> {
  return fetchJson<T>(API, timeoutMs, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body,
  });
}

export async function pollHyperliquid(prev: LiveVenueSnapshot | undefined, base = "BTC"): Promise<LiveVenueSnapshot> {
  const t0 = Date.now();
  const coin = base.toUpperCase();
  const [book, metaResp] = await Promise.all([
    postInfo<HlBook>(JSON.stringify({ type: "l2Book", coin }), 8000),
    postInfo<[HlMetaCtxResp["universe"], HlCtx[]]>(JSON.stringify({ type: "metaAndAssetCtxs" }), 8000).catch(() => null),
  ]);
  const now = Date.now();
  const bids = book.levels[0] ?? [];
  const asks = book.levels[1] ?? [];
  const bid = bids.length ? Number(bids[0].px) : 0;
  const ask = asks.length ? Number(asks[0].px) : 0;
  if (!bid || !ask) throw new Error("empty l2 book");
  const mid = (bid + ask) / 2;

  // metaAndAssetCtxs = [universe, assetCtxs] — index-aligned
  const ctx = (() => {
    if (!metaResp || !Array.isArray(metaResp) || metaResp.length < 2) return null;
    const uni = metaResp[0];
    const ctxs = metaResp[1];
    const i = Array.isArray(uni) ? uni.findIndex((u) => u && u.name === coin) : -1;
    return i >= 0 && Array.isArray(ctxs) ? (ctxs[i] ?? null) : null;
  })();
  const funding = ctx && ctx.funding ? Number(ctx.funding) : 0; // per-hour rate
  const mark = ctx?.markPx ? Number(ctx.markPx) : mid;
  const oiBase = ctx?.openInterest ? Number(ctx.openInterest) : 0;

  const perp: LivePerp = {
    bid,
    bidSz: Number(bids[0]?.sz ?? 0),
    ask,
    askSz: Number(asks[0]?.sz ?? 0),
    mark,
    index: mid,
    fundingRate: funding,
    fundingEst: false,
    nextFundingMs: null, // hourly funding, next timestamp not public
    book: {
      bids: bids.slice(0, 12).map((l) => ({ p: Number(l.px), sz: Number(l.sz) })),
      asks: asks.slice(0, 12).map((l) => ({ p: Number(l.px), sz: Number(l.sz) })),
      ts: book.time,
    },
    trades: [],
    tickSize: 0.1,
    lotSize: 0.001,
    makerFee: 0.00015,
    takerFee: 0.00045,
    ts: book.time,
  };

  return {
    id: "hyperliquid",
    name: "Hyperliquid",
    ok: true,
    err: null,
    fails: 0,
    lastOkMs: now,
    lastTryMs: now,
    pollMs: Date.now() - t0,
    index: mid,
    indexTs: book.time,
    chain: [],
    perp,
    trades: [],
    stats: {
      instruments: 0,
      twoSided: 0,
      medianIvSpreadPts: 0,
      medianTopDepth: Math.min(perp.bidSz, perp.askSz),
      totalOi: oiBase * mid,
      totalVol24h: ctx?.dayNtlVlm ? Number(ctx.dayNtlVlm) : 0,
      tradesPerHour: 0,
    },
    note: `perp DEX (L1) · real l2 book + hourly funding ${funding >= 0 ? "+" : ""}${(funding * 100).toFixed(4)}%/h · OI ${(oiBase * mid / 1e6).toFixed(1)}M · 24h ntl vol ${((ctx?.dayNtlVlm ? Number(ctx.dayNtlVlm) : 0) / 1e6).toFixed(0)}M`,
  };
}
