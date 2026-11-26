// Shared helpers for the live venue pollers: fetch with timeout/UA,
// Deribit-style date parsing, IV inversion for inverse (coin-margined)
// premium quotes (validated against Deribit's own IVs: V_usd = p_btc × S),
// and chain statistics.

import { impliedVol, fullGreeks, price } from "../engine/bsm";
import type { LiveExpiry, LiveInstrument, LiveLevel } from "./types";

const MONTHS: Record<string, number> = {
  JAN: 0, FEB: 1, MAR: 2, APR: 3, MAY: 4, JUN: 5,
  JUL: 6, AUG: 7, SEP: 8, OCT: 9, NOV: 10, DEC: 11,
};

const YEAR_MS = 365 * 24 * 3600 * 1000;

/** "27NOV26" → expiry ms at 08:00 UTC (Deribit/Bybit convention). */
export function parseDdmmmyy(s: string): number {
  const m = /^(\d{2})([A-Z]{3})(\d{2})$/.exec(s);
  if (!m) return NaN;
  const [, d, mon, y] = m;
  return Date.UTC(2000 + Number(y), MONTHS[mon], Number(d), 8, 0, 0);
}

/** "261030" (yymmdd) → expiry ms at 08:00 UTC. */
export function parseYymmdd(s: string): number {
  if (!/^\d{6}$/.test(s)) return NaN;
  const y = Number(s.slice(0, 2)), mo = Number(s.slice(2, 4)) - 1, d = Number(s.slice(4, 6));
  return Date.UTC(2000 + y, mo, d, 8, 0, 0);
}

export function labelFor(ms: number): string {
  const d = new Date(ms);
  const mon = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"][d.getUTCMonth()];
  return `${String(d.getUTCDate()).padStart(2, "0")}${mon}${String(d.getUTCFullYear()).slice(2)}`;
}

export async function fetchJson<T>(url: string, timeoutMs = 8000, init?: RequestInit): Promise<T> {
  const ac = new AbortController();
  const timer = setTimeout(() => ac.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      ...init,
      signal: ac.signal,
      cache: "no-store",
      headers: { "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) perpmm-live/1.0", ...(init?.headers ?? {}) },
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return (await res.json()) as T;
  } finally {
    clearTimeout(timer);
  }
}

export function median(xs: number[]): number {
  if (!xs.length) return 0;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

export function clampNum(x: number, lo: number, hi: number): number {
  return Math.min(Math.max(x, lo), hi);
}

/** IV from an inverse (coin-margined) premium: the USD value is p × S. */
export function ivFromInverse(kind: "C" | "P", s: number, k: number, t: number, pBtc: number): number {
  const v = pBtc * s;
  try {
    return impliedVol(kind === "C" ? "call" : "put", s, k, 0, 0, t, v);
  } catch {
    return 0;
  }
}

export function greeksAt(kind: "C" | "P", s: number, k: number, t: number, iv: number) {
  if (!(iv > 0.01) || !(t > 0)) return { vega: 0, delta: 0 };
  const g = fullGreeks(kind === "C" ? "call" : "put", s, k, 0, 0, iv, t);
  return { vega: Math.abs(g.vega), delta: g.delta };
}

/** USD-linear premium for inverse quotes (display + comparison). */
export function inverseUsd(pBtc: number, s: number): number {
  return pBtc * s;
}

/** Black-76-style USD premium for linear venues (r=q=0 forward ≈ spot). */
export function linearPrem(kind: "C" | "P", s: number, k: number, t: number, iv: number): number {
  return price(kind === "C" ? "call" : "put", s, k, 0, 0, iv, t);
}

export interface RawRow {
  sym: string;
  kind: "C" | "P";
  strike: number;
  expMs: number;
  bid?: number;
  ask?: number;
  bidSz?: number;
  askSz?: number;
  mark?: number;
  ivBid?: number;
  ivAsk?: number;
  ivMark?: number;
  vega?: number;
  delta?: number;
  openInterest?: number;
  vol24h?: number;
  ts?: number | null;
  enriched?: boolean;
  pBtc?: { bid: number; ask: number; mark: number };
}

/** Group raw rows into sorted expiries, keep the nearest `maxExp` expiries
 * and `perSide` strikes each side of ATM. */
export function buildChain(rows: RawRow[], s: number, now: number, maxExp = 4, perSide = 14): LiveExpiry[] {
  const byExp = new Map<number, RawRow[]>();
  for (const r of rows) {
    if (!isFinite(r.expMs) || r.expMs <= now) continue;
    const arr = byExp.get(r.expMs) ?? [];
    arr.push(r);
    byExp.set(r.expMs, arr);
  }
  const exps = [...byExp.keys()].sort((a, b) => a - b).slice(0, maxExp);
  const out: LiveExpiry[] = [];
  for (const expMs of exps) {
    const rs = byExp.get(expMs)!;
    const t = Math.max((expMs - now) / YEAR_MS, 1e-4);
    // strike ladder around spot, calls+puts paired
    const strikes = [...new Set(rs.map((r) => r.strike))].sort((a, b) => a - b);
    const atmIdx = strikes.reduce((best, k, i) => (Math.abs(k - s) < Math.abs(strikes[best] - s) ? i : best), 0);
    const lo = Math.max(0, atmIdx - perSide);
    const hi = Math.min(strikes.length, atmIdx + perSide + 1);
    const keep = new Set(strikes.slice(lo, hi));
    const opts: LiveInstrument[] = rs
      .filter((r) => keep.has(r.strike))
      .sort((a, b) => a.strike - b.strike || (a.kind === "C" ? -1 : 1))
      .map((r) => ({
        sym: r.sym,
        kind: r.kind,
        strike: r.strike,
        expMs,
        t,
        bid: r.bid ?? 0,
        ask: r.ask ?? 0,
        bidSz: r.bidSz ?? 0,
        askSz: r.askSz ?? 0,
        mark: r.mark ?? 0,
        pBtc: r.pBtc,
        ivBid: r.ivBid ?? 0,
        ivAsk: r.ivAsk ?? 0,
        ivMark: r.ivMark ?? 0,
        vega: r.vega ?? 0,
        delta: r.delta ?? 0,
        openInterest: r.openInterest ?? 0,
        vol24h: r.vol24h ?? 0,
        ts: r.ts ?? null,
        srv: now,
        szChanged: false,
        enriched: !!r.enriched,
      }));
    const twoSided = opts.filter((o) => o.ivAsk > o.ivBid && o.ivBid > 0);
    const atm = opts.reduce((best, o) =>
      Math.abs(o.strike - s) + (o.kind === "C" ? 0 : 0.25) < Math.abs(best.strike - s) + (best.kind === "C" ? 0 : 0.25) && o.ivMark > 0
        ? o
        : best,
      opts[0]);
    out.push({
      label: labelFor(expMs),
      expMs,
      t,
      options: opts,
      atmIv: atm?.ivMark ?? 0,
      ivSpread: twoSided.length ? median(twoSided.map((o) => (o.ivAsk - o.ivBid) * 100)) : 0,
      totalOi: opts.reduce((a, o) => a + o.openInterest, 0),
    });
  }
  return out;
}

/** Merge size-change flags + per-instrument state from the previous poll. */
export function markChanged(prev: LiveExpiry[] | undefined, next: LiveExpiry[]): LiveExpiry[] {
  if (!prev) return next;
  const prevMap = new Map<string, LiveInstrument>();
  for (const e of prev) for (const o of e.options) prevMap.set(o.sym, o);
  for (const e of next) {
    for (const o of e.options) {
      const p = prevMap.get(o.sym);
      o.szChanged = !!p && (p.bidSz !== o.bidSz || p.askSz !== o.askSz || p.bid !== o.bid || p.ask !== o.ask);
    }
  }
  return next;
}

export function bookFromArrays(bids: Array<[number, number]>, asks: Array<[number, number]>, n = 12): { bids: LiveLevel[]; asks: LiveLevel[] } {
  return {
    bids: bids.slice(0, n).map(([p, sz]) => ({ p, sz })),
    asks: asks.slice(0, n).map(([p, sz]) => ({ p, sz })),
  };
}

/** Rate of trades per hour from a tape — windowed count (last 3 min)
 * when the tape covers it, else span-based (min 60s span). */
export function tradesPerHour(ts: number[]): number {
  if (!ts.length) return 0;
  const now = Date.now();
  const recent = ts.filter((t) => now - t < 180_000).length;
  if (recent >= 2) return recent * 20;
  if (ts.length < 2) return 0;
  const span = Math.max(ts[ts.length - 1] - ts[0], 60_000);
  return Math.min((ts.length / span) * 3600_000, 20_000);
}
