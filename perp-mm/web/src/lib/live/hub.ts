// Live hub: module-level singleton that polls every venue on its own
// interval (independent async loops, in-flight guards, error back-off),
// keeps the last good snapshot per venue, and serves a merged view with
// server-clock ages. Survives across API-route invocations on the same
// Node process (guarded on globalThis against dev hot reloads).

import type { LiveMarketSnapshot, LiveVenueSnapshot } from "./types";
import { pollDeribit } from "./deribit";
import { pollBybit } from "./bybit";
import { pollOkx } from "./okx";
import { pollBinance } from "./binance";
import { pollParadex } from "./paradex";
import { pollHyperliquid } from "./hyperliquid";
import { pollLighter } from "./lighter";
import { pollBitget } from "./bitget";
import { pollGate } from "./gate";

interface VenueLoop {
  id: string;
  intervalMs: number;
  snap: LiveVenueSnapshot | null;
  running: boolean;
  fails: number;
  lastErr: string | null;
}

const INTERVALS: Record<string, number> = {
  deribit: 2500,
  bybit: 2000,
  okx: 2000,
  binance: 3000,
  paradex: 5000,
  hyperliquid: 2500,
  lighter: 4000,
  bitget: 3000,
  gate: 3000,
};

function deriveModeled(base: string): LiveVenueSnapshot {
  return {
    id: "derive",
    name: "Derive (modeled)",
    ok: false,
    err: "public data API unreachable from this host — protocol features live in the RFQ desk (V3 shape: firm TTL quotes, atomic multi-leg, combo margin)",
    fails: 0,
    lastOkMs: 0,
    lastTryMs: 0,
    pollMs: 0,
    index: 0,
    indexTs: null,
    chain: [],
    perp: null,
    trades: [],
    stats: { instruments: 0, twoSided: 0, medianIvSpreadPts: 0, medianTopDepth: 0, totalOi: 0, totalVol24h: 0, tradesPerHour: 0 },
    note: `DCDP-style RFQ options venue (${base}); data feed geofenced/retired — modeled end-to-end in the RFQ · Margin tab`,
  };
}

class LiveHub {
  loops = new Map<string, VenueLoop>();
  started = false;
  base = "BTC";

  start(base = "BTC") {
    this.base = base;
    if (this.started) return;
    this.started = true;
    for (const id of Object.keys(INTERVALS)) {
      const loop: VenueLoop = { id, intervalMs: INTERVALS[id], snap: null, running: false, fails: 0, lastErr: null };
      this.loops.set(id, loop);
      void this.runLoop(loop);
    }
  }

  private async runLoop(loop: VenueLoop) {
    // stagger venue starts so the first burst doesn't collide
    await new Promise((r) => setTimeout(r, Math.random() * 400));
    for (;;) {
      if (!loop.running) {
        loop.running = true;
        try {
          const snap = await this.pollOne(loop.id);
          loop.snap = snap;
          loop.fails = 0;
          loop.lastErr = null;
        } catch (e) {
          loop.fails++;
          loop.lastErr = e instanceof Error ? e.message : String(e);
          if (loop.snap) {
            // keep serving the last good snapshot, marked degraded
            loop.snap = { ...loop.snap, ok: false, err: loop.lastErr, fails: loop.fails };
          }
        } finally {
          loop.running = false;
        }
      }
      // back-off on failure: interval × (1 + fails/2), capped at 30 s
      const backoff = Math.min(loop.intervalMs * (1 + loop.fails / 2), 30_000);
      await new Promise((r) => setTimeout(r, backoff));
    }
  }

  private async pollOne(id: string): Promise<LiveVenueSnapshot> {
    const loop = this.loops.get(id)!;
    const prev = loop.snap ?? undefined;
    switch (id) {
      case "deribit":
        return pollDeribit(prev, this.base);
      case "bybit":
        return pollBybit(prev, this.base);
      case "okx":
        return pollOkx(prev, this.base);
      case "binance":
        return pollBinance(prev, this.base);
      case "paradex": {
        const others = ["deribit", "bybit", "okx", "binance"]
          .map((v) => this.loops.get(v)?.snap?.index ?? 0)
          .filter((x) => x > 0);
        const cross = others.length ? medianNum(others) : 0;
        return pollParadex(prev, this.base, cross);
      }
      case "hyperliquid":
        return pollHyperliquid(prev, this.base);
      case "lighter":
        return pollLighter(prev, this.base);
      case "bitget":
        return pollBitget(prev, this.base);
      case "gate":
        return pollGate(prev, this.base);
      default:
        throw new Error(`unknown venue ${id}`);
    }
  }

  snapshot(): LiveMarketSnapshot {
    this.start(this.base);
    const venues: LiveVenueSnapshot[] = [];
    for (const id of Object.keys(INTERVALS)) {
      const loop = this.loops.get(id);
      if (loop?.snap) venues.push(loop.snap);
    }
    venues.push(deriveModeled(this.base));
    return { serverNow: Date.now(), base: this.base, venues };
  }

  async waitForFirst(maxMs = 6000): Promise<LiveMarketSnapshot> {
    this.start(this.base);
    const t0 = Date.now();
    while (Date.now() - t0 < maxMs) {
      const any = [...this.loops.values()].some((l) => l.snap);
      if (any) return this.snapshot();
      await new Promise((r) => setTimeout(r, 200));
    }
    return this.snapshot();
  }
}

function medianNum(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

// hub version guard: a dev hot-reload with a CHANGED venue roster must
// rebuild the hub (a stale singleton would keep polling the old venues)
const HUB_VERSION = "v3+hyperliquid-lighter-bitget-gate";
const G = globalThis as unknown as { __perpmmLiveHub?: LiveHub; __perpmmLiveHubV?: string };
export function getHub(): LiveHub {
  if (!G.__perpmmLiveHub || G.__perpmmLiveHubV !== HUB_VERSION) {
    G.__perpmmLiveHub = new LiveHub();
    G.__perpmmLiveHubV = HUB_VERSION;
  }
  return G.__perpmmLiveHub;
}
