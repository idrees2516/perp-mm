// Live multi-exchange market data endpoint: aggregated public options CLOB
// snapshots (Deribit, Bybit, OKX, Binance, Paradex + modeled Derive) with
// server-clock ages and per-quote exchange timestamps. no-store: quantities
// must never be served stale from any cache layer.

import { NextResponse } from "next/server";
import { getHub } from "@/lib/live/hub";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

export async function GET(req: Request) {
  const url = new URL(req.url);
  const wait = url.searchParams.get("wait") === "1";
  const hub = getHub();
  const snap = wait ? await hub.waitForFirst(6000) : hub.snapshot();
  return NextResponse.json(snap, {
    headers: { "Cache-Control": "no-store, max-age=0" },
  });
}
