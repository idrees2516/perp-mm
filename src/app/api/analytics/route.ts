// Analytics endpoint: serves the artifacts produced by the RUST engine
// runs — the per-trade performance ledger summary (perf_summary.json:
// net bps/trade, edge, fees, markouts, hit rate, capture ratio per
// strategy), the live-tap Laya head training report (taps_eval.json),
// the advanced-RL power suite results (power_eval.json +
// guided_eval.csv), and the LIVE-PAIRS PROFITABILITY study
// (pairs_eval.json — blue chips / live perps / new listings graded pair
// by pair) with the REAL per-trade ledger of the TRADE_LIVE gate
// winner. The UI's Performance tab renders these next to the
// in-browser real-tape replay so the numbers come from the same engine
// that runs live.

import { NextResponse } from "next/server";
import { readFileSync, existsSync } from "node:fs";
import { join } from "node:path";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

interface PairRow {
  venue: string;
  pair: string;
  kind: string;
  bars: number;
  rows: number;
  head_net_bps: number;
  breakeven_fee_bps: number;
  head: { pred: number; rule: number; oracle: number; keep: number };
  rl: {
    neutral: number;
    head_policy: number;
    ppo: number;
    guided: number;
    sac: number;
    best: string;
    best_pnl: number;
    sharpe_hr: number;
    max_dd: number;
    fills: number;
    fees_usd: number;
  };
  verdict: string;
  reason: string;
}

interface PairsEval {
  pairs: PairRow[];
  economics: { desk_maker_fee_bps: number; lot_usd: number; d0_sigma: number };
  gate: { trade_live: number; watch: number };
}

// ladder-sensitivity study (d0 sweep on the held-out tails)
interface LadderRow {
  d0_sigma: number;
  d0_bps: number;
  fills: number;
  fill_rate: number;
  edge_bps: number;
  fee_bps: number;
  net_bps: number;
  pnl_usd: number;
  sharpe_hr: number;
  max_dd: number;
  mean_abs_inv: number;
}

interface LadderTier {
  fee_tier_bps: number;
  best_net_d0: number;
  best_net_bps: number;
  desk_net_bps: number;
  tight075_net_bps: number;
  tightened_better: boolean;
  widened_better: boolean;
  best_pnl_d0: number;
  best_pnl_usd: number;
  desk_pnl_usd: number;
  tighten_better_pnl: boolean;
  rows: LadderRow[];
}

interface LadderPair {
  venue: string;
  pair: string;
  bars: number;
  sigma_bps: number;
  d0_2sigma_bps: number;
  fee_dominated: boolean;
  major: boolean;
  best_net_d0: number;
  best_net_bps: number;
  best_pnl_d0: number;
  best_pnl_usd: number;
  fill_elasticity: number;
  desk_net_bps: number;
  tightened_better: boolean;
  widened_better: boolean;
  tier_needed_to_tighten: number | null;
  breakeven_fee_075: number;
  breakeven_fee_2sigma: number;
  tier_needed_profitable: number | null;
  rows: LadderRow[];
  tiers?: LadderTier[];
}

interface TierCount {
  fee_tier_bps: number;
  tighten_wins: number;
  widen_wins: number;
  tighten_wins_pnl: number;
  pairs_profitable: number;
  best_pnl_total_usd: number;
  desk_pnl_total_usd: number;
}

interface LadderEval {
  pairs: LadderPair[];
  economics: { desk_maker_fee_bps: number; roundtrip_fee_bps: number; lot_usd: number; desk_d0_sigma: number; sweep: number[]; fee_tiers?: number[] };
  summary: { fee_dominated_majors: number; tighten_better: number; widen_better: number; tier_counts?: TierCount[] };
}

interface PairTradeRow {
  ts: number;
  side: string;
  price: number;
  qty: number;
  fee: number;
  edgeBps: number;
  mk1s: number | null;
  mk5s: number | null;
  mk60s: number | null;
  inv: number;
}

function dataDir(): string {
  return process.env.PERP_MM_DATA ?? "/home/z/my-project/perp-mm/data";
}

function readJson(rel: string): unknown | null {
  const p = join(dataDir(), rel);
  if (!existsSync(p)) return null;
  try {
    return JSON.parse(readFileSync(p, "utf8"));
  } catch {
    return null;
  }
}

function readCsv(rel: string): string | null {
  const p = join(dataDir(), rel);
  if (!existsSync(p)) return null;
  try {
    return readFileSync(p, "utf8");
  } catch {
    return null;
  }
}

// the REAL trades of the first TRADE_LIVE pair (its per-trade ledger)
function pairTradesOf(pairs: PairsEval): { pair: string; venue: string; rows: PairTradeRow[]; summary: { fills: number; fees: number; edgeBps: number; mk5s: number | null; mk60s: number | null } } | null {
  const winner = pairs.pairs.find((p) => p.verdict === "TRADE_LIVE");
  if (!winner) return null;
  const csv = readCsv(`backtest/live_pairs_trades/${winner.venue}__${winner.pair}.csv`);
  if (!csv) return null;
  const lines = csv.trim().split("\n");
  const body = lines.slice(1).filter((l) => l.trim().length > 5);
  const rows: PairTradeRow[] = body.map((l) => {
    const c = l.split(",");
    const num = (s: string | undefined) => (s === undefined || s === "" ? NaN : Number(s));
    const mk = (s: string | undefined) => {
      const v = num(s);
      return isFinite(v) ? v : null;
    };
    return {
      ts: Number(c[0]) / 1e6,
      side: c[1],
      price: num(c[2]),
      qty: num(c[3]),
      fee: num(c[4]),
      edgeBps: num(c[6]),
      mk1s: mk(c[7]),
      mk5s: mk(c[8]),
      mk60s: mk(c[9]),
      inv: num(c[10]),
    };
  });
  const mean = (f: (r: PairTradeRow) => number | null) => {
    const vs = rows.map(f).filter((v): v is number => v !== null && isFinite(v));
    return vs.length ? vs.reduce((a, b) => a + b, 0) / vs.length : null;
  };
  return {
    pair: winner.pair,
    venue: winner.venue,
    rows: rows.slice(-48),
    summary: {
      fills: rows.length,
      fees: rows.reduce((a, r) => a + (isFinite(r.fee) ? r.fee : 0), 0),
      edgeBps: mean((r) => r.edgeBps) ?? 0,
      mk5s: mean((r) => r.mk5s),
      mk60s: mean((r) => r.mk60s),
    },
  };
}

// parse the guided 4-way CSV into rows (policy -> metrics)
function parseCsv(csv: string): Record<string, string>[] {
  const lines = csv.trim().split("\n");
  if (lines.length < 2) return [];
  const header = lines[0].split(",");
  return lines.slice(1).map((l) => {
    const cells = l.split(",");
    const row: Record<string, string> = {};
    header.forEach((h, i) => (row[h] = cells[i] ?? ""));
    return row;
  });
}

export async function GET() {
  const perf = readJson("backtest/perf_summary.json");
  const taps = readJson("laya/taps_eval.json");
  const power = readJson("laya/power_eval.json");
  const guidedCsv = readCsv("laya/guided_eval.csv");
  const guided = guidedCsv ? parseCsv(guidedCsv) : null;
  const layaCurves = readCsv("laya/taps_train.csv");
  const curves = layaCurves ? parseCsv(layaCurves) : null;
  const pairsEval = readJson("laya/pairs_eval.json") as PairsEval | null;
  const pairTrades = pairsEval && Array.isArray(pairsEval.pairs) ? pairTradesOf(pairsEval) : null;
  const ladder = readJson("laya/ladder_eval.json") as LadderEval | null;
  return NextResponse.json(
    {
      perf,
      taps,
      power,
      guided,
      curves,
      pairs: pairsEval,
      pairTrades,
      ladder,
      source: dataDir(),
      generated: new Date().toISOString(),
    },
    { headers: { "Cache-Control": "no-store, max-age=0" } },
  );
}
