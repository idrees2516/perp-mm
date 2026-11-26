// Real-tape endpoint: serves the captured Deribit BTC-PERPETUAL trade
// tape (80,000 live trades) aggregated to 1-second OHLCV bars for the
// browser-side performance replay. Server-side aggregation keeps the
// payload small and identical across clients.

import { NextResponse } from "next/server";
import { readFileSync } from "node:fs";
import { join } from "node:path";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

interface Trade {
  timestamp: number;
  price: number;
  amount: number;
  direction: string;
}

export interface TapeBar {
  t: number; // epoch ms (bucket start)
  o: number;
  h: number;
  l: number;
  c: number;
  v: number; // absolute volume (contracts)
  f: number; // signed flow (taker buys - taker sells)
}

function tapePath(): string {
  const env = process.env.PERP_MM_DATA;
  if (env) return join(env, "deribit", "perp_trades_12h.json");
  return "/home/z/my-project/perp-mm/data/deribit/perp_trades_12h.json";
}

let cache: { bars: TapeBar[]; sigmaSec: number; first: number; last: number; trades: number } | null = null;

function buildTape(): { bars: TapeBar[]; sigmaSec: number; first: number; last: number; trades: number } {
  if (cache) return cache;
  let trades: Trade[] = [];
  try {
    const raw = JSON.parse(readFileSync(tapePath(), "utf8"));
    trades = raw.trades ?? [];
  } catch {
    trades = [];
  }
  const bars: TapeBar[] = [];
  let lastTs = 0;
  let lastPx = 0;
  const rets: number[] = [];
  let cur: TapeBar | null = null;
  for (const t of trades) {
    const b = Math.floor(t.timestamp / 1000) * 1000;
    if (!cur || cur.t !== b) {
      if (cur) bars.push(cur);
      cur = { t: b, o: t.price, h: t.price, l: t.price, c: t.price, v: 0, f: 0 };
    }
    cur.c = t.price;
    cur.h = Math.max(cur.h, t.price);
    cur.l = Math.min(cur.l, t.price);
    cur.v += Math.abs(t.amount);
    cur.f += t.direction === "sell" ? -t.amount : t.amount;
    // 1s log-returns for the calibration sigma
    if (Math.floor(t.timestamp / 1000) !== Math.floor(lastTs / 1000) && lastPx > 0 && t.price > 0) {
      rets.push(Math.log(t.price / lastPx));
    }
    if (Math.floor(t.timestamp / 1000) !== Math.floor(lastTs / 1000)) {
      lastTs = t.timestamp;
      lastPx = t.price;
    }
  }
  if (cur) bars.push(cur);
  const n = Math.max(1, rets.length);
  const mean = rets.reduce((a, b) => a + b, 0) / n;
  const varr = rets.reduce((a, r) => a + (r - mean) * (r - mean), 0) / Math.max(1, n - 1);
  const meanPx = trades.length ? trades.reduce((a, t) => a + t.price, 0) / trades.length : 0;
  cache = {
    bars,
    sigmaSec: Math.sqrt(varr) * meanPx,
    first: trades.length ? trades[0].timestamp : 0,
    last: trades.length ? trades[trades.length - 1].timestamp : 0,
    trades: trades.length,
  };
  return cache;
}

export async function GET() {
  const t = buildTape();
  return NextResponse.json(
    {
      bars: t.bars,
      sigmaSec: t.sigmaSec,
      firstTs: t.first,
      lastTs: t.last,
      nTrades: t.trades,
      venue: "deribit",
      instrument: "BTC-PERPETUAL",
    },
    { headers: { "Cache-Control": "no-store, max-age=0" } },
  );
}
