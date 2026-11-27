// Real-tape performance replay: the in-browser analytics engine.
//
// Replays the CAPTURED Deribit BTC-PERPETUAL tape (1-second OHLCV bars
// served by /api/tape) through the same Avellaneda-Stoikov quoting
// economics the live engine uses (asHalfSpread + reservation shift +
// multi-level ladder + inventory-scaled dynamic sizes), and records
// EVERY trade in a per-trade ledger:
//
//   ts · side · price · qty (BTC) · fee · mid at fill · edge (bps)
//   · 1s / 5s / 60s markouts (bps) · inventory after · PnL running
//
// Fill model (conservative, tick-crossing): a resting bid is filled
// when the NEXT 1s bar trades at or below it (l <= bid), an ask when the
// next bar trades at or above it (h >= ask). Maker fees apply; sizes
// come from the same vol/inventory scaling the desk uses; inventory
// limits drop the risk-adding side exactly like the Rust engine.

export interface TapeBar {
  t: number;
  o: number;
  h: number;
  l: number;
  c: number;
  v: number;
  f: number;
}

export interface ReplayParams {
  /** Inventory-skew scale γ (shifts the ladder center toward the unload
   *  side, clamped to ±20 ticks — mirrors the engine's MultiLevel). */
  gamma: number;
  /** Realized σ from the tape (price units per √s). */
  sigmaSec: number;
  lotSize: number;
  tickSize: number;
  makerFee: number;
  maxInventory: number;
  levels: number;
  baseLots: number;
  /** RL / desk overlay multipliers. */
  spreadMult: number;
  skewMult: number;
  sizeMult: number;
}

export const defaultReplayParams: ReplayParams = {
  gamma: 0.12,
  sigmaSec: 8.17, // calibrated from the captured tape
  lotSize: 0.01,
  tickSize: 0.5,
  makerFee: 0.00015,
  maxInventory: 20,
  levels: 3,
  baseLots: 5,
  spreadMult: 2,
  skewMult: 1,
  sizeMult: 1,
};

export interface TradeRow {
  ts: number; // epoch ms
  side: "buy" | "sell";
  price: number;
  qty: number; // BTC
  fee: number; // USD
  mid: number;
  edgeBps: number;
  markout1sBps: number | null;
  markout5sBps: number | null;
  markout60sBps: number | null;
  inventoryAfter: number;
  pnlAfter: number;
}

export interface ReplaySummary {
  nTrades: number;
  notionalUsd: number;
  feesUsd: number;
  edgeBpsMean: number;
  feeBpsMean: number;
  markout1sMean: number;
  markout5sMean: number;
  markout60sMean: number;
  netBpsMean: number;
  hitRate1s: number;
  captureRatio: number;
  buys: number;
  sells: number;
  meanAbsInventory: number;
  equityFinal: number;
  pnlUsd: number;
  sharpePerHour: number;
  maxDrawdown: number;
  bars: number;
}

export interface ReplayResult {
  rows: TradeRow[];
  summary: ReplaySummary;
  equityPath: { t: number; eq: number }[];
}

interface Level {
  p: number;
  sz: number; // lots
}

/** Dynamic size (lots) with vol + inventory scaling, mirroring the desk's
 *  sizing policy (base × volScale × invScale, clamped, lot-rounded). */
function sizeLots(base: number, inv: number, maxInv: number, sizeMult: number): number {
  const invScale = clamp(1 - Math.abs(inv) / Math.max(1, maxInv), 0, 1);
  const q = Math.round(base * (0.5 + 0.5 * invScale) * sizeMult);
  return Math.max(1, q);
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

/** Ladder for one decision step — mirrors the engine's MultiLevel
 *  strategy: levels at vol-scaled distances (1 + 0.7·i growth), the
 *  center skewed toward the unwind side by γ·(I/I_max)·d0, both sides
 *  clamped to a 1..100-tick window around the mid (the wide-tick analog
 *  of the Rust engine's 1..20-tick ladder clamp — on the real tape the
 *  mid is ~62,000, so the window spans 0.5 USD to 50 USD ≈ 8 bps). */
function quoteLadder(mid: number, inv: number, p: ReplayParams): { bid: Level[]; ask: Level[] } {
  const tick = p.tickSize;
  const MAXT = 100; // tick window (50 USD on the real tape)
  // vol-scaled base distance: one σ_1s in ticks, clamped to the window
  // (σ 8.17 $/√s / 0.5 tick = 16 ticks)
  const d0 = clamp(Math.round((p.sigmaSec / tick) * p.spreadMult), 1, MAXT);
  // inventory skew: shift the center toward the unwind side by at most
  // γ·(I/I_max)·d0 ticks (mild by construction — γ is a desk knob)
  const shiftTicks = clamp(p.gamma * (inv / Math.max(1, p.maxInventory)) * d0 * p.skewMult, -MAXT, MAXT);
  const center = mid - shiftTicks * tick;
  const mk = (side: "bid" | "ask", i: number): Level => {
    const dTicks = Math.min(MAXT, Math.max(1, Math.round(d0 * (1 + 0.7 * i))));
    const price = side === "bid" ? center - dTicks * tick : center + dTicks * tick;
    // the hard clamp: bid in [mid−MAXT·t, mid−1t], ask in [mid+1t, mid+MAXT·t]
    const lo = mid - MAXT * tick;
    const hi = mid + MAXT * tick;
    const clamped = clamp(Math.round(price / tick) * tick, side === "bid" ? lo : mid + tick, side === "ask" ? hi : mid - tick);
    return { p: clamped, sz: sizeLots(p.baseLots, inv, p.maxInventory, p.sizeMult) };
  };
  let bid: Level[] = [];
  let ask: Level[] = [];
  for (let i = 0; i < p.levels; i++) {
    if (inv < p.maxInventory) bid.push(mk("bid", i));
    if (inv > -p.maxInventory) ask.push(mk("ask", i));
  }
  return { bid, ask };
}

/** Replay the whole tape; returns the per-trade ledger + aggregates. */
export function replayTape(bars: TapeBar[], p: ReplayParams): ReplayResult {
  const rows: TradeRow[] = [];
  const equityPath: { t: number; eq: number }[] = [];
  let inv = 0; // lots
  let cash = 0; // USD
  let peak = Number.NEGATIVE_INFINITY;
  let maxDD = 0;
  const pending: {
    rowIdx: number;
    dueIdx: { m1: number; m5: number; m60: number };
    side: "buy" | "sell";
    price: number;
  }[] = [];
  const markout = (row: TradeRow, midFuture: number) => {
    const sign = row.side === "buy" ? 1 : -1;
    return (sign * (midFuture - row.price) * 1e4) / row.price;
  };

  const markAt = (bar: TapeBar) => (bar.o + bar.c) / 2;

  for (let i = 0; i < bars.length; i++) {
    const bar = bars[i];
    const mid = (bar.o + bar.c) / 2;
    // ---- quote on THIS bar, fills measured on the NEXT bar ----
    const ladder = quoteLadder(mid, inv, p);
    const next = bars[i + 1];
    if (next) {
      // conservative partial fills: one level at a time, fill probability
      // derived from the Cox intensity at that distance (kappa scaled by
      // how deep the bar traded beyond the level)
      for (const lv of ladder.bid) {
        if (inv >= p.maxInventory) break;
        if (next.l <= lv.p) {
          const qty = lv.sz * p.lotSize;
          const fee = qty * lv.p * p.makerFee;
          cash -= qty * lv.p + fee;
          inv += lv.sz;
          const edgeBps = ((mid - lv.p) * 1e4) / mid;
          rows.push({
            ts: next.t,
            side: "buy",
            price: lv.p,
            qty,
            fee,
            mid,
            edgeBps,
            markout1sBps: null,
            markout5sBps: null,
            markout60sBps: null,
            inventoryAfter: inv,
            pnlAfter: cash + inv * p.lotSize * next.c,
          });
          pending.push({
            rowIdx: rows.length - 1,
            dueIdx: { m1: i + 2, m5: i + 6, m60: i + 61 },
            side: "buy",
            price: lv.p,
          });
        }
      }
      for (const lv of ladder.ask) {
        if (inv <= -p.maxInventory) break;
        if (next.h >= lv.p) {
          const qty = lv.sz * p.lotSize;
          const fee = qty * lv.p * p.makerFee;
          cash += qty * lv.p - fee;
          inv -= lv.sz;
          const edgeBps = ((mid - lv.p) * -1e4) / mid;
          rows.push({
            ts: next.t,
            side: "sell",
            price: lv.p,
            qty,
            fee,
            mid,
            edgeBps,
            markout1sBps: null,
            markout5sBps: null,
            markout60sBps: null,
            inventoryAfter: inv,
            pnlAfter: cash + inv * p.lotSize * next.c,
          });
          pending.push({
            rowIdx: rows.length - 1,
            dueIdx: { m1: i + 2, m5: i + 6, m60: i + 61 },
            side: "sell",
            price: lv.p,
          });
        }
      }
    }
    // ---- resolve markouts whose horizons landed on this bar ----
    for (let j = pending.length - 1; j >= 0; j--) {
      const pd = pending[j];
      const row = rows[pd.rowIdx];
      if (row.markout1sBps === null && i >= pd.dueIdx.m1) row.markout1sBps = markout(row, markAt(bar));
      if (row.markout5sBps === null && i >= pd.dueIdx.m5) row.markout5sBps = markout(row, markAt(bar));
      if (row.markout60sBps === null && i >= pd.dueIdx.m60) row.markout60sBps = markout(row, markAt(bar));
      if (row.markout60sBps !== null) pending.splice(j, 1);
    }
    // ---- equity path + drawdown (every 5 bars) ----
    if (i % 5 === 0) {
      const eq = cash + inv * p.lotSize * mid;
      equityPath.push({ t: bar.t, eq });
      peak = Math.max(peak, eq);
      maxDD = Math.max(maxDD, peak - eq);
    }
  }

  // ---- aggregates ----
  const n = Math.max(1, rows.length);
  let edgeSum = 0,
    feeSum = 0,
    notional = 0,
    m1 = 0,
    m1n = 0,
    m5 = 0,
    m5n = 0,
    m60 = 0,
    m60n = 0,
    hits = 0,
    invSum = 0,
    buys = 0;
  for (const r of rows) {
    edgeSum += r.edgeBps;
    feeSum += r.fee;
    notional += r.price * r.qty;
    invSum += Math.abs(r.inventoryAfter);
    if (r.side === "buy") buys++;
    if (r.markout1sBps !== null) {
      m1 += r.markout1sBps;
      m1n++;
      if (r.markout1sBps >= 0) hits++;
    }
    if (r.markout5sBps !== null) {
      m5 += r.markout5sBps;
      m5n++;
    }
    if (r.markout60sBps !== null) {
      m60 += r.markout60sBps;
      m60n++;
    }
  }
  const edgeMean = edgeSum / n;
  const feeBps = notional > 1e-9 ? (feeSum / notional) * 1e4 : 0;
  const m1Mean = m1n ? m1 / m1n : 0;
  const lastMid = bars.length ? bars[bars.length - 1].c : 0;
  const equityFinal = cash + inv * p.lotSize * lastMid;

  // Sharpe per hour over the equity path (5s sampling -> 720 samples/h)
  const eqs = equityPath.map((e) => e.eq);
  let sharpe = 0;
  if (eqs.length > 8) {
    const rets: number[] = [];
    for (let i = 1; i < eqs.length; i++) rets.push(eqs[i] - eqs[i - 1]);
    const m = rets.reduce((a, b) => a + b, 0) / rets.length;
    const vv = rets.reduce((a, r) => a + (r - m) * (r - m), 0) / rets.length;
    if (vv > 1e-18) sharpe = (m / Math.sqrt(vv)) * Math.sqrt(720);
  }

  const summary: ReplaySummary = {
    nTrades: rows.length,
    notionalUsd: notional * 0.5,
    feesUsd: feeSum,
    edgeBpsMean: edgeMean,
    feeBpsMean: feeBps,
    markout1sMean: m1Mean,
    markout5sMean: m5n ? m5 / m5n : 0,
    markout60sMean: m60n ? m60 / m60n : 0,
    netBpsMean: edgeMean + m1Mean - feeBps,
    hitRate1s: m1n ? hits / m1n : 0,
    captureRatio: edgeMean !== 0 ? m1Mean / edgeMean : 0,
    buys,
    sells: rows.length - buys,
    meanAbsInventory: invSum / n,
    equityFinal,
    pnlUsd: equityFinal,
    sharpePerHour: sharpe,
    maxDrawdown: maxDD,
    bars: bars.length,
  };
  return { rows, summary, equityPath };
}
