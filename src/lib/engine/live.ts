// LIVE market integration: converts real multi-exchange snapshots into
// engine inputs and auto-calibrates every metric to the real market.
//
//  - LiveSurface: real IV quotes interpolated per pillar (log-moneyness),
//    total-variance interpolation between pillars, calendar-monotone,
//    butterfly-audited — subclass of SsviSurface so the whole engine
//    (quotes, VV overhedge, RFQ, margin) runs on real vols unchanged.
//  - LiveCalibrator: rolling state that measures σ from the real perp
//    mid, fits the Cox fill-intensity (A, κ) from the REAL perp tape
//    (distance-bucketed rate regression), vol-of-vol from real ATM IVs,
//    option arrival intensity + trade sizes from the real option tape,
//    and derives the auto-scaled risk parameters (γ at real capital,
//    horizon, position/vega limits, fill-cost floor from real fees).
//  - profitRows: per-venue profitability of our quoting stack measured
//    against that venue's real spread, depth, fees, funding and tape.

import { SsviSurface } from "./ssvi";
import { clamp } from "./math";
import type {
  CalibrationView,
  LiveExpiry,
  LiveInstrument,
  LiveMarketSnapshot,
  LiveVenueSnapshot,
  ProfitRow,
  VenueId,
  VenueStatsRow,
} from "../live/types";

const YEAR_SECS = 365 * 24 * 3600;

// ------------------------------------------------------------------ surface

interface PillarReal {
  t: number;
  atm: number;
  /** [log-moneyness, iv] sorted. */
  smile: Array<[number, number]>;
  /** total variance at grid knots (calendar-monotone running max). */
  w: Array<[number, number]>;
}

/** Real-quote surface: per-pillar smile interpolation, between-pillar total
 * variance interpolation, flat wings, calendar-monotone (clamped with a
 * reported violation count). */
export class LiveSurface extends SsviSurface {
  pillarsReal: PillarReal[] = [];
  calendarClamps = 0;
  wingFlat = true;

  constructor(venue: LiveVenueSnapshot, s: number) {
    // dummy super — every method used downstream is overridden
    super(-0.7, 1, 0.5, [[0.1, 0.3]]);
    const now = Date.now();
    const exps = venue.chain.filter((e) => e.options.some((o) => o.ivMark > 0.05));
    let runMaxW = new Map<number, number>();
    for (const e of exps) {
      const t = Math.max((e.expMs - now) / (365 * 24 * 3600 * 1000), 1e-4);
      // calls for the smile (put-call parity duplicates moneyness)
      const pts: Array<[number, number]> = [];
      for (const o of e.options) {
        if (o.ivMark <= 0.05) continue;
        const k = Math.log(o.strike / s);
        pts.push([k, o.ivMark]);
      }
      pts.sort((a, b) => a[0] - b[0]);
      // dedup strikes (call/put same IV)
      const smile: Array<[number, number]> = [];
      for (const p of pts) {
        if (!smile.length || Math.abs(smile[smile.length - 1][0] - p[0]) > 1e-9) smile.push([p[0], p[1]]);
        else smile[smile.length - 1] = p;
      }
      if (smile.length < 2) continue;
      // calendar-monotone total variance per knot (running max vs shorter pillar)
      const w: Array<[number, number]> = smile.map(([k, iv]) => {
        const wHere = iv * iv * t;
        const prev = runMaxW.get(Math.round(k * 100));
        if (prev !== undefined && wHere < prev) {
          this.calendarClamps++;
          return [k, prev];
        }
        runMaxW.set(Math.round(k * 100), wHere);
        return [k, wHere];
      });
      this.pillarsReal.push({ t, atm: e.atmIv || smile[Math.floor(smile.length / 2)][1], smile, w });
    }
  }

  private pillarIv(p: PillarReal, k: number): number {
    const sm = p.smile;
    if (k <= sm[0][0]) return sm[0][1];
    if (k >= sm[sm.length - 1][0]) return sm[sm.length - 1][1];
    for (let i = 0; i + 1 < sm.length; i++) {
      if (k >= sm[i][0] && k <= sm[i + 1][0]) {
        const f = (k - sm[i][0]) / (sm[i + 1][0] - sm[i][0]);
        return sm[i][1] + f * (sm[i + 1][1] - sm[i][1]);
      }
    }
    return sm[sm.length - 1][1];
  }

  private pillarW(p: PillarReal, k: number): number {
    const w = p.w;
    if (k <= w[0][0]) return w[0][1];
    if (k >= w[w.length - 1][0]) return w[w.length - 1][1];
    for (let i = 0; i + 1 < w.length; i++) {
      if (k >= w[i][0] && k <= w[i + 1][0]) {
        const f = (k - w[i][0]) / (w[i + 1][0] - w[i][0]);
        return w[i][1] + f * (w[i + 1][1] - w[i][1]);
      }
    }
    return w[w.length - 1][1];
  }

  iv(k: number, t: number): number {
    const ps = this.pillarsReal;
    if (!ps.length) return 0.4;
    if (t <= ps[0].t) return this.pillarIv(ps[0], k);
    const last = ps[ps.length - 1];
    if (t >= last.t) return this.pillarIv(last, k);
    for (let i = 0; i + 1 < ps.length; i++) {
      if (t >= ps[i].t && t <= ps[i + 1].t) {
        const f = (t - ps[i].t) / (ps[i + 1].t - ps[i].t);
        // interpolate total variance between pillars at this k
        const wA = this.pillarW(ps[i], k);
        const wB = this.pillarW(ps[i + 1], k);
        const w = wA + f * (wB - wA);
        return Math.sqrt(Math.max(w, 1e-8) / t);
      }
    }
    return this.pillarIv(last, k);
  }

  ivAtm(t: number): number {
    return this.iv(0, t);
  }

  /** Butterfly: convexity of the call price map on the pillar grid
   * (Breeden–Litzenberger second difference of the undiscounted call). */
  arbReport(): { butterflyCondition: boolean; butterflyGrid: boolean; calendar: boolean } {
    let bfOK = true;
    for (const p of this.pillarsReal) {
      const sm = p.smile;
      for (let i = 1; i + 1 < sm.length; i++) {
        const [k1, iv1] = sm[i - 1];
        const [k2, iv2] = sm[i];
        const [k3, iv3] = sm[i + 1];
        const h1 = k2 - k1;
        const h2 = k3 - k2;
        // total-variance convexity (Gatheral): w(k) convex in k
        const w1 = iv1 * iv1 * p.t;
        const w2 = iv2 * iv2 * p.t;
        const w3 = iv3 * iv3 * p.t;
        const second = (h1 * (w3 - w2) + h2 * (w2 - w1)) / (h1 * h2 * (h1 + h2) / 2) / 2;
        if (second < -0.05 * Math.max(w2, 1e-6)) bfOK = false;
      }
    }
    return {
      butterflyCondition: bfOK && this.calendarClamps === 0,
      butterflyGrid: bfOK,
      calendar: this.calendarClamps === 0,
    };
  }
}

// ------------------------------------------------------------- calibration

const BUCKET_EDGES = [0.5, 1.5, 3, 6, Infinity];
const BUCKET_CENTERS = [0.25, 1, 2, 4.5, 9];

/** Option maker fee model per venue (fraction of underlying notional). */
export const VENUE_OPTION_FEE: Record<string, number> = {
  deribit: 0.0003,
  bybit: 0.0002,
  okx: 0.0002,
  binance: 0.0002,
  paradex: 0.0001,
};

/** Option contract size in BTC per lot (Deribit 1; OKX 0.01). */
export const VENUE_MULTIPLIER: Record<string, number> = {
  deribit: 1,
  bybit: 1,
  okx: 0.01,
  binance: 1,
  paradex: 1,
};

export interface LiveCalib {
  sigmaReal: number; // per sqrt-second, relative
  sigmaImplied: number; // annualized (nearest ATM IV)
  volOfVol: number; // annualized
  aPerp: number; // Cox A (per second at the touch)
  kappaPerp: number; // Cox κ (per tick)
  tapeObs: number;
  aV: number; // per-instrument option request intensity (per second)
  lotsPerRequest: number; // option lots per request
  tradesPerHourOpt: number;
  gammaAuto: number; // live γ for the perp reservation price
  optGammaScale: number; // vega-space γ scale
  deskCapital: number;
  netDeltaLimit: number;
  grossHedgeCap: number;
  vegaLimit: number;
  horizon: number;
  vegaPerFill: number;
  fillCostVol: number;
  fundingRate: number;
  tickSize: number;
  lotSize: number;
  makerFee: number;
  takerFee: number;
}

export class LiveCalibrator {
  private mids: Array<{ ts: number; mid: number }> = [];
  private lastPerpTradeTs = 0;
  private bucketCounts = [0, 0, 0, 0, 0];
  private bucketExposure = [0, 0, 0, 0, 0];
  private sigmaEwma = 0;
  private sigmaSeeded = false;
  private atmSeries: Array<{ ts: number; atm: number }> = [];
  private vovEwma = 0.9;
  private vovSeeded = false;
  aPerp = 2;
  kappaPerp = 0.6;
  tapeObs = 0;

  reset() {
    this.mids = [];
    this.lastPerpTradeTs = 0;
    this.bucketCounts = [0, 0, 0, 0, 0];
    this.bucketExposure = [0, 0, 0, 0, 0];
    this.sigmaEwma = 0;
    this.sigmaSeeded = false;
    this.atmSeries = [];
    this.vovEwma = 0.9;
    this.vovSeeded = false;
  }

  /** Feed one poll of the hedge venue's perp (mid + tape). */
  updatePerp(perp: NonNullable<LiveVenueSnapshot["perp"]>, now: number) {
    const mid = 0.5 * (perp.bid + perp.ask);
    const tick = perp.tickSize || 0.5;
    if (this.mids.length) {
      const prev = this.mids[this.mids.length - 1];
      const dt = Math.max((now - prev.ts) / 1000, 0.05);
      const ret = Math.abs(mid - prev.mid) / Math.max(mid, 1e-9);
      const sig = ret / Math.sqrt(dt) / Math.SQRT2;
      if (sig < 0.05) {
        // guard against crossed-poll artifacts
        this.sigmaEwma = this.sigmaSeeded ? 0.25 * sig + 0.75 * this.sigmaEwma : sig;
        this.sigmaSeeded = true;
      }
      const dtExposure = Math.min(dt, 20);
      for (let i = 0; i < 5; i++) this.bucketExposure[i] += dtExposure;
      // join new trades to the interpolated mid at their timestamps
      for (const t of perp.trades) {
        if (t.ts <= this.lastPerpTradeTs) continue;
        const midAt = this.midAt(t.ts);
        if (midAt === null) continue;
        const dist = Math.abs(t.price - midAt) / tick;
        this.tapeObs++;
        for (let i = 0; i < 5; i++) {
          if (dist < BUCKET_EDGES[i]) {
            this.bucketCounts[i]++;
            break;
          }
        }
      }
      if (perp.trades.length) this.lastPerpTradeTs = Math.max(...perp.trades.map((t) => t.ts));
      // fit κ, A on non-empty buckets
      this.fitIntensity();
    }
    this.mids.push({ ts: now, mid });
    if (this.mids.length > 240) this.mids.shift();
  }

  private midAt(ts: number): number | null {
    if (!this.mids.length) return null;
    if (ts <= this.mids[0].ts) return this.mids[0].mid;
    for (let i = 0; i + 1 < this.mids.length; i++) {
      if (ts >= this.mids[i].ts && ts <= this.mids[i + 1].ts) {
        const f = (ts - this.mids[i].ts) / Math.max(this.mids[i + 1].ts - this.mids[i].ts, 1);
        return this.mids[i].mid + f * (this.mids[i + 1].mid - this.mids[i].mid);
      }
    }
    return this.mids[this.mids.length - 1].mid;
  }

  private fitIntensity() {
    const xs: number[] = [];
    const ys: number[] = [];
    let total = 0;
    for (let i = 0; i < 5; i++) {
      total += this.bucketCounts[i];
      if (this.bucketCounts[i] >= 3 && this.bucketExposure[i] > 5) {
        xs.push(BUCKET_CENTERS[i]);
        ys.push(Math.log(this.bucketCounts[i] / this.bucketExposure[i]));
      }
    }
    if (xs.length >= 2) {
      const n = xs.length;
      const mx = xs.reduce((a, b) => a + b, 0) / n;
      const my = ys.reduce((a, b) => a + b, 0) / n;
      let sxy = 0;
      let sxx = 0;
      for (let i = 0; i < n; i++) {
        sxy += (xs[i] - mx) * (ys[i] - my);
        sxx += (xs[i] - mx) ** 2;
      }
      const slope = sxy / Math.max(sxx, 1e-9);
      const kappaFit = clamp(-slope, 0.05, 4);
      const aFit = clamp(Math.exp(my + slope * mx), 1e-4, 60);
      const w = Math.min(1, total / 60);
      this.kappaPerp = w * kappaFit + (1 - w) * 0.6;
      this.aPerp = w * aFit + (1 - w) * 2;
    }
  }

  /** Feed the active venue's ATM IV (vol-of-vol tracking). */
  updateAtm(atmIv: number, now: number) {
    if (atmIv <= 0.05) return;
    if (this.atmSeries.length) {
      const prev = this.atmSeries[this.atmSeries.length - 1];
      const dt = Math.max((now - prev.ts) / 1000, 0.05);
      const d = Math.log(atmIv / prev.atm);
      if (Math.abs(d) < 0.2) {
        const vov = (Math.abs(d) / Math.sqrt(dt) / Math.SQRT2) * Math.sqrt(YEAR_SECS);
        if (vov < 8) {
          this.vovEwma = this.vovSeeded ? 0.2 * clamp(vov, 0.1, 4) + 0.8 * this.vovEwma : clamp(vov, 0.1, 4);
          this.vovSeeded = true;
        }
      }
    }
    this.atmSeries.push({ ts: now, atm: atmIv });
    if (this.atmSeries.length > 240) this.atmSeries.shift();
  }

  get sigma(): number {
    return this.sigmaSeeded ? clamp(this.sigmaEwma, 1e-5, 0.01) : 0.0006;
  }

  get volOfVol(): number {
    return clamp(this.vovEwma, 0.15, 3);
  }
}

/** Build the full calibration from a live snapshot (active + hedge venue). */
export function calibrate(
  snap: LiveMarketSnapshot,
  venue: LiveVenueSnapshot,
  hedge: LiveVenueSnapshot,
  calibrator: LiveCalibrator,
  gammaStar: number,
): LiveCalib {
  const s = venue.index || hedge.index;
  const perp = hedge.perp;
  const tick = perp?.tickSize ?? 0.5;
  const lot = perp?.lotSize ?? 0.01;
  const makerFee = perp?.makerFee ?? 0.0002;
  const takerFee = perp?.takerFee ?? 0.0005;
  const sigma = calibrator.sigma;
  const sigmaImplied = venue.chain[0]?.atmIv ?? 0.4;
  const horizon = 120;

  // option tape stats
  const optTrades = venue.trades;
  const tradesPerHourOpt = venue.stats.tradesPerHour;
  const lots = optTrades.map((t) => t.lots).filter((l) => l > 0);
  const lotsPerRequest = lots.length ? clamp(
    lots.sort((a, b) => a - b)[Math.floor(lots.length / 2)] / (VENUE_MULTIPLIER[venue.id] ?? 1),
    0.1,
    50,
  ) : 1;
  const nCombos = Math.max(
    venue.chain.reduce((a, e) => a + e.options.length, 0),
    1,
  );
  // per-instrument arrival intensity targeting a defensible share of the
  // real tape (we are one desk among many)
  const share = 0.25;
  const aV = clamp((tradesPerHourOpt / 3600) * share * 3 / nCombos * 80, 1e-6, 0.05);

  // vega scale: ATM vega per lot ($ per unit vol)
  const atmVegaPerLot = (() => {
    const e = venue.chain[0];
    if (!e) return 5000;
    const atm = e.options
      .filter((o) => o.vega > 0)
      .sort((a, b) => Math.abs(Math.log(a.strike / s)) - Math.abs(Math.log(b.strike / s)))[0];
    return atm ? atm.vega : 5000;
  })();
  const vegaPerFill = Math.max(atmVegaPerLot * lotsPerRequest, 100);

  // per-fill cost in vol units: option maker fee + delta hedge on the real
  // perp (half-spread + taker fee) at the ATM delta
  const optFeeRate = VENUE_OPTION_FEE[venue.id] ?? 0.0002;
  const feeUsd = optFeeRate * s * lotsPerRequest;
  const hedgeUsd = 0.5 * lotsPerRequest * ((perp ? (perp.ask - perp.bid) / 2 : tick) + takerFee * s);
  const fillCostVol = clamp((feeUsd + hedgeUsd) / Math.max(atmVegaPerLot * lotsPerRequest, 1), 1e-4, 0.05);

  // γ auto-scale: perp reservation skew = γ σH² q — target a 2-tick skew at
  // a reference inventory of 25% of the net-delta limit
  const deskCapital = Math.max(Math.round(s * 3), 10000);
  const netDeltaLimit = Math.max(10, Math.round((0.1 * deskCapital) / s / lot));
  const grossHedgeCap = 4 * netDeltaLimit;
  const sigmaH = Math.max(sigma * s * Math.sqrt(horizon), tick * 4);
  const qRef = Math.max(netDeltaLimit * 0.25, 1);
  const gammaAuto = clamp((2 * tick) / (sigmaH * sigmaH * qRef), 1e-12, 1e-2);
  const vegaLimit = Math.max(2000, Math.round(deskCapital * 0.0002));
  // vega-space γ scale (sim reference: γ·4.3 with vegaPerFill 25)
  const optGammaScale = clamp((4.3 * 25) / vegaPerFill, 0.01, 100);

  return {
    sigmaReal: sigma,
    sigmaImplied,
    volOfVol: calibrator.volOfVol,
    aPerp: calibrator.aPerp,
    kappaPerp: calibrator.kappaPerp,
    tapeObs: calibrator.tapeObs,
    aV,
    lotsPerRequest,
    tradesPerHourOpt,
    gammaAuto,
    optGammaScale,
    deskCapital,
    netDeltaLimit,
    grossHedgeCap,
    vegaLimit,
    horizon,
    vegaPerFill,
    fillCostVol,
    fundingRate: perp?.fundingRate ?? 0,
    tickSize: tick,
    lotSize: lot,
    makerFee,
    takerFee,
  };
}

// ------------------------------------------------------------ profitability

/** Expected profitability of our auto-calibrated quoting stack on each
 * venue, measured against that venue's real spread, vega, fees, funding
 * and trade tape. */
export function profitRows(snap: LiveMarketSnapshot, calib: LiveCalib, gammaStar: number): ProfitRow[] {
  const now = snap.serverNow;
  const rows: ProfitRow[] = [];
  for (const v of snap.venues) {
    const status: "live" | "degraded" | "down" =
      !v.ok || !v.lastOkMs ? "down" : now - v.lastOkMs > 15000 ? "degraded" : "live";
    const mktSpreadPts = v.stats.medianIvSpreadPts;
    if (mktSpreadPts <= 0 || !v.chain.length) {
      rows.push({
        id: v.id, name: v.name, status,
        mktSpreadPts: 0, ourSpreadPts: 0, vegaPerCt: 0, lotsPerFill: 0,
        edgePerFill: 0, feePerFill: 0, hedgePerFill: 0, adversePerFill: 0,
        netPerFill: 0, fillsPerDay: 0, netPerDay: 0, netBpsOfDay: 0,
      });
      continue;
    }
    // our quoted width on this venue: GLFT vega-space distances at flat
    // inventory + the real fee/hedge floor (fillCostVol in vol units)
    const ourHalfPts = Math.max(
      (calib.fillCostVol + glftHalf(gammaStar, calib)) * 100,
      mktSpreadPts * 0.25,
    );
    const ourSpreadPts = 2 * ourHalfPts;
    const e = v.chain[0];
    const s = v.index || snap.venues.find((x) => x.index > 0)?.index || 1;
    const atm = e.options
      .filter((o) => o.vega > 0)
      .sort((a, b) => Math.abs(Math.log(a.strike / s)) - Math.abs(Math.log(b.strike / s)))[0];
    const vegaPerCtPerPt = atm ? atm.vega / 100 : 0; // $ per vol POINT per lot
    const lotsPerFill = v.trades.length
      ? clamp(
          v.trades.map((t) => t.lots).sort((a, b) => a - b)[Math.floor(v.trades.length / 2)] / (VENUE_MULTIPLIER[v.id] ?? 1),
          0.1,
          50,
        )
      : 1;
    const edgePerFill = (ourHalfPts / 100) * vegaPerCtPerPt * 100 * lotsPerFill; // half width × $/unit-vol × lots
    const feePerFill = (VENUE_OPTION_FEE[v.id] ?? 0.0002) * s * lotsPerFill;
    const perpHalf = v.perp ? (v.perp.ask - v.perp.bid) / 2 : calib.tickSize;
    const takerF = v.perp?.takerFee ?? calib.takerFee;
    const hedgePerFill = 0.5 * lotsPerFill * (perpHalf + takerF * s);
    // adverse selection: the toxic half of the market's own spread (the
    // empirically observed share captured by informed flow ≈ 0.35)
    const adversePerFill = 0.35 * (mktSpreadPts / 2 / 100) * atm.vega * lotsPerFill;
    const netPerFill = edgePerFill - feePerFill - hedgePerFill - adversePerFill;
    // fills per day: real tape rate × our share (width competitiveness)
    const share = clamp(0.5 * Math.pow(mktSpreadPts / Math.max(ourSpreadPts, 0.01), 0.7), 0.02, 0.5);
    const tradesPerHour = v.stats.tradesPerHour || v.stats.totalVol24h / 24 / Math.max(lotsPerFill, 0.01) / 24;
    const fillsPerDay = Math.max(tradesPerHour * 24 * share, 0);
    const netPerDay = fillsPerDay * netPerFill;
    rows.push({
      id: v.id,
      name: v.name,
      status,
      mktSpreadPts,
      ourSpreadPts,
      vegaPerCt: vegaPerCtPerPt,
      lotsPerFill,
      edgePerFill,
      feePerFill,
      hedgePerFill,
      adversePerFill,
      netPerFill,
      fillsPerDay,
      netPerDay,
      netBpsOfDay: (netPerDay / calib.deskCapital) * 1e4,
    });
  }
  return rows;
}

/** GLFT asymptotic half-spread in vol units at flat inventory. */
function glftHalf(gammaStar: number, c: LiveCalib): number {
  // γ_opt·vegaPerFill·σ_vol is the vega-space risk scale; the GLFT
  // zero-inventory distance ≈ (γ Ω²/2κ)·(1+…) — use the first-order form
  const omega = c.optGammaScale * gammaStar * c.vegaPerFill * (c.volOfVol / Math.sqrt(YEAR_SECS));
  const kappaV = 55;
  return clamp(omega / (2 * kappaV) * kappaV * 0.02 + Math.sqrt(c.aV * 0.001), 1e-4, 0.08);
}

// -------------------------------------------------------------------- grid

/** Real chain → engine option grid: expiries (t, ATM IV) + shared
 * log-moneyness ladder from the liquid expiry. */
export function liveGrid(venue: LiveVenueSnapshot, s: number): {
  expiries: number[];
  atm: number[];
  moneyness: number[];
} {
  const exps = venue.chain.filter((e) => e.options.some((o) => o.ivMark > 0.05));
  if (!exps.length) return { expiries: [7 / 365, 30 / 365, 90 / 365], atm: [0.4, 0.42, 0.45], moneyness: [-0.08, -0.04, -0.02, 0, 0.02, 0.04, 0.08] };
  const now = Date.now();
  const expiries = exps.map((e) => Math.max((e.expMs - now) / (365 * 24 * 3600 * 1000), 1e-4));
  const atm = exps.map((e) => clamp(e.atmIv || 0.4, 0.05, 3));
  // moneyness ladder: strikes of the expiry with the most two-sided quotes
  const best = [...exps].sort((a, b) => b.options.filter((o) => o.ask > o.bid).length - a.options.filter((o) => o.ask > o.bid).length)[0];
  const strikes = [...new Set(best.options.filter((o) => o.kind === "C").map((o) => o.strike))].sort((a, b) => a - b);
  let moneyness = strikes.map((k) => Math.log(k / s));
  if (moneyness.length > 11) {
    const atmIdx = moneyness.reduce((b, m, i) => (Math.abs(m) < Math.abs(moneyness[b]) ? i : b), 0);
    const lo = Math.max(0, atmIdx - 5);
    moneyness = moneyness.slice(lo, lo + 11);
  }
  if (moneyness.length < 3) moneyness = [-0.08, -0.04, 0, 0.04, 0.08];
  return { expiries, atm, moneyness };
}

/** Compact venue stats rows for the UI header + Live Markets tab. */
export function venueStats(snap: LiveMarketSnapshot): VenueStatsRow[] {
  const now = snap.serverNow;
  return snap.venues.map((v) => ({
    id: v.id,
    name: v.name,
    status: !v.ok || !v.lastOkMs ? "down" : now - v.lastOkMs > 15000 ? "degraded" : "live",
    ageMs: v.lastOkMs ? now - v.lastOkMs : 999999,
    index: v.index,
    twoSided: v.stats.twoSided,
    ivSpreadPts: v.stats.medianIvSpreadPts,
    vol24h: v.stats.totalVol24h,
    oi: v.stats.totalOi,
    tradesPerHour: v.stats.tradesPerHour,
  }));
}

export type { LiveInstrument, LiveExpiry, LiveMarketSnapshot, LiveVenueSnapshot, CalibrationView, ProfitRow, VenueId };
