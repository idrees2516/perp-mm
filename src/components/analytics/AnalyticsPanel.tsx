"use client";

// The Performance tab: REAL analytics + the real state of the whole
// system's performance.
//
// 1. SYSTEM STATE — what the stack is quoting right now (terminal
//    engine), the RL overlay, live venue count, markout multiplier.
// 2. REAL-TAPE REPLAY — the captured Deribit BTC-PERP tape replayed
//    through the same AS quoting economics in the browser: every trade
//    with price, amount (BTC), fee, edge in bps, 1s/5s/60s markouts in
//    bps, inventory, running PnL — plus the aggregates (net bps/trade,
//    hit rate, capture ratio, equity, Sharpe/hour, max drawdown).
// 3. ENGINE BACKTEST (Rust) — the per-strategy ledger summary from
//    `cargo run -p engine --example perf_ledger` (same metrics, run by
//    the Rust engine on the real-calibrated venue).
// 4. LAYA LIVE-TAP TRAINING — the System-1 heads' held-out accuracy /
//    ECE / temperature vs majority baselines, from `train_taps`.
// 5. ADVANCED RL POWER SUITE — the six-policy held-out table from
//    `power_suite` (PPO+ with CVaR, SAC, Laya-guided variants).
// 6. LIVE PAIRS PROFITABILITY — the cross-pair study (blue chips, live
//    perps, new listings) with the live-trading gate verdicts, from
//    `pairs_profitability`.
// 7. OUR TRADES — the real per-trade ledger (price, fee, edge, markouts)
//    of the gate winner — the real PnL of the trades the policy took.

import { useState, useMemo, useEffect } from "react";
import { replayTape, defaultReplayParams, type ReplayParams, type TradeRow, type TapeBar } from "@/lib/analytics/replay";
import type { EngineSnapshot, TuningScalars } from "@/lib/engine/engine";
import type { LiveMarketState } from "@/lib/engine/useLiveMarket";
import { StatChip, Panel } from "@/components/terminal/charts";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { Activity, Coins, Gauge, Zap } from "lucide-react";

interface RustPerf {
  strategies: Array<Record<string, number | string>>;
}
interface TapHead {
  qid: string;
  kind: string;
  val_accuracy: number;
  val_ece: number;
  tau: number;
  baseline: number;
}
interface TapEval {
  train_rows: number;
  val_rows: number;
  stopped_epoch: number;
  best_val_loss: number;
  train_seconds: number;
  rows_per_second: number;
  decision_us: number;
  heads: TapHead[];
  dataset: Record<string, number>;
}
interface PowerEval {
  held_out: Array<{ policy: string; equity: number; sharpe: number; max_dd: number; abs_inv?: number; fills?: number }>;
  stress: Array<{ policy: string; equity: number; sharpe: number; max_dd: number }>;
  sac_alpha: number;
  sac_target_entropy: number;
}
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
interface PairTrades {
  pair: string;
  venue: string;
  rows: PairTradeRow[];
  summary: { fills: number; fees: number; edgeBps: number; mk5s: number | null; mk60s: number | null };
}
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
interface AnalyticsBundle {
  perf: RustPerf | null;
  taps: TapEval | null;
  power: PowerEval | null;
  guided: Array<Record<string, string>> | null;
  pairs: PairsEval | null;
  pairTrades: PairTrades | null;
  ladder: LadderEval | null;
}

const fmt = (v: number | null, d = 2) => (v === null || v === undefined || !isFinite(v) ? "—" : v.toFixed(d));
const bps = (v: number | null, d = 1) => (v === null || !isFinite(v) ? "…" : `${v > 0 ? "+" : ""}${v.toFixed(d)}`);
const signedTone = (v: number) => (v > 0 ? "text-emerald-400" : v < 0 ? "text-rose-400" : "text-neutral-300");

function equitySvg(path: { t: number; eq: number }[]): string {
  const w = 640;
  const h = 130;
  if (path.length < 2) return "";
  const eqs = path.map((p) => p.eq);
  const min = Math.min(...eqs);
  const max = Math.max(...eqs);
  const range = max - min || 1;
  const xOf = (i: number) => 30 + (i / (path.length - 1)) * (w - 45);
  const yOf = (v: number) => h - 12 - ((v - min) / range) * (h - 24);
  const pts = path.map((p, i) => `${xOf(i).toFixed(1)},${yOf(p.eq).toFixed(1)}`).join(" ");
  const zeroY = yOf(0);
  const inRange = min <= 0 && 0 <= max;
  return `<polyline points="${pts}" fill="none" stroke="#34d399" stroke-width="1.6"/>
    ${inRange ? `<line x1="30" x2="${w - 15}" y1="${zeroY}" y2="${zeroY}" stroke="#52525b" stroke-dasharray="3 3"/>` : ""}
    <text x="32" y="12" fill="#71717a" font-size="9" font-family="monospace">equity (USD) — replay on the real tape</text>`;
}

function MiniBars({ rows, field }: { rows: TradeRow[]; field: "edgeBps" | "markout1sBps" | "markout5sBps" }) {
  const vals = rows
    .slice(-64)
    .map((r) => r[field])
    .filter((v): v is number => v !== null && isFinite(v));
  const maxAbs = Math.max(1, ...vals.map((v) => Math.abs(v)));
  return (
    <svg viewBox="0 0 320 90" className="w-full block">
      {vals.map((v, i) => {
        const x = (i / Math.max(1, vals.length)) * 300;
        const hgt = (Math.abs(v) / maxAbs) * 38;
        return (
          <rect key={i} x={10 + x} y={v >= 0 ? 45 - hgt : 45} width={Math.max(2, 290 / vals.length - 1)} height={hgt} fill={v >= 0 ? "#34d399" : "#fb7185"} opacity={0.85} />
        );
      })}
      <line x1="10" x2="310" y1="45" y2="45" stroke="#3f3f46" strokeWidth="0.6" />
    </svg>
  );
}

export function AnalyticsPanel({
  snap,
  live,
  tuning,
}: {
  snap: EngineSnapshot | null;
  live: LiveMarketState | null;
  tuning: TuningScalars;
}) {
  // ---- the real tape ----
  const [tape, setTape] = useState<{ bars: TapeBar[]; sigmaSec: number; nTrades: number; firstTs: number; lastTs: number } | null>(null);
  const [tapeErr, setTapeErr] = useState<string | null>(null);
  const [nonce, setNonce] = useState(0);
  const [params, setParams] = useState<ReplayParams>({ ...defaultReplayParams });
  // ---- Rust artifacts ----
  const [bundle, setBundle] = useState<AnalyticsBundle | null>(null);
  // selected pair in the ladder-sensitivity sweep strip
  const [ladderSel, setLadderSel] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    fetch("/api/tape", { cache: "no-store" })
      .then((r) => r.json())
      .then((d) => alive && setTape(d))
      .catch((e) => alive && setTapeErr(String(e)));
    fetch("/api/analytics", { cache: "no-store" })
      .then((r) => r.json())
      .then((d) => alive && setBundle(d))
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, []);

  const replay = useMemo(() => {
    if (!tape || tape.bars.length < 100) return null;
    const p = { ...params, sigmaSec: tape.sigmaSec };
    return replayTape(tape.bars, p);
  }, [tape, params, nonce]);

  const lastRows = useMemo(() => (replay ? replay.rows.slice(-26).reverse() : []), [replay]);

  // ---- system state ----
  const q = snap?.quotes;
  const bestBid = q?.bid[0];
  const bestAsk = q?.ask[0];

  return (
    <div className="min-w-0 space-y-3">
      {/* ============ SYSTEM STATE ============ */}
      <Panel title="system state" right={<span className="font-mono text-[10px] text-neutral-500">{live ? `${live.readyCount}/5 venues live · ${live.pollCount} polls` : "live hub…"}</span>}>
        <div className="grid grid-cols-2 gap-1.5 md:grid-cols-4 lg:grid-cols-6">
          <StatChip label="bid" value={bestBid ? fmt(bestBid.p, 1) : "…"} sub={bestBid ? `${bestBid.sz} lots` : ""} tone="pos" />
          <StatChip label="ask" value={bestAsk ? fmt(bestAsk.p, 1) : "…"} sub={bestAsk ? `${bestAsk.sz} lots` : ""} tone="neg" />
          <StatChip label="mid / spot" value={snap ? fmt(snap.spot, 1) : "…"} sub={snap ? `book ${fmt(snap.book.spread, 1)} wide` : ""} />
          <StatChip label="position" value={snap ? `${snap.position > 0 ? "+" : ""}${snap.position}` : "…"} tone={(snap?.position ?? 0) > 0 ? "pos" : (snap?.position ?? 0) < 0 ? "neg" : "neutral"} sub="lots" />
          <StatChip label="rl overlay" value={`×${tuning.spread.toFixed(2)} ×${tuning.skew.toFixed(2)} ×${tuning.size.toFixed(2)}`} tone="accent" sub="spread · skew · size" />
          <StatChip label="markout ×" value={snap ? fmt(snap.markouts.multiplier, 2) : "…"} tone={(snap?.markouts.multiplier ?? 1) > 1.3 ? "warn" : "neutral"} sub={`tox ${((snap?.markouts.toxicity ?? 0) * 100).toFixed(0)}% · resolved ${snap?.markouts.resolved ?? 0}`} />
          <StatChip label="σ fast" value={snap ? `${(snap.micro.sigmaFast * 100).toFixed(3)}%` : "…"} sub="per √s" />
          <StatChip label="equity (sim)" value={snap ? fmt(snap.equity, 2) : "…"} sub={`pnl ${fmt(snap?.pnl.total ?? 0, 3)}`} tone={(snap?.pnl.total ?? 0) > 0 ? "pos" : (snap?.pnl.total ?? 0) < 0 ? "neg" : "neutral"} />
          <StatChip label="spread capture" value={fmt(snap?.pnl.spreadCapture ?? 0, 3)} sub="sim ledger" />
          <StatChip label="fees paid" value={fmt(snap?.pnl.fees ?? 0, 3)} sub="sim ledger" />
          <StatChip label="ladder" value={snap ? `${snap.quotes.bid.length}×${snap.quotes.ask.length}` : "…"} sub="bid×ask levels" />
          <StatChip label="fills (learned κ)" value={`${snap?.learned.fills ?? 0}`} sub={`κ ${fmt(snap?.learned.kappaUsed ?? 0, 2)} · a ${fmt(snap?.learned.aUsed ?? 0, 2)}`} />
        </div>
      </Panel>

      {/* ============ REAL-TAPE REPLAY ============ */}
      <Panel
        title="real-tape replay — deribit BTC-PERP, captured 80k-trade tape"
        right={
          <span className="font-mono text-[10px] text-neutral-500">
            {tape ? `${new Date(tape.firstTs).toISOString().slice(11, 19)} → ${new Date(tape.lastTs).toISOString().slice(11, 19)} UTC · σ ${fmt(tape.sigmaSec, 2)} $/√s · ${tape.bars.length} 1s bars` : tapeErr ? "tape unavailable" : "loading tape…"}
          </span>
        }
      >
        <div className="flex flex-wrap items-center gap-4 text-[10px] text-neutral-400">
          <label className="flex items-center gap-2 font-mono">
            γ {params.gamma.toFixed(2)}
            <Slider
              className="w-28"
              value={[params.gamma]}
              min={0.02}
              max={0.4}
              step={0.01}
              onValueChange={([v]) => setParams((p) => ({ ...p, gamma: v }))}
            />
          </label>
          <label className="flex items-center gap-2 font-mono">
            spread ×{params.spreadMult.toFixed(2)}
            <Slider
              className="w-28"
              value={[params.spreadMult]}
              min={0.5}
              max={4}
              step={0.25}
              onValueChange={([v]) => setParams((p) => ({ ...p, spreadMult: v }))}
            />
          </label>
          <label className="flex items-center gap-2 font-mono">
            size ×{params.sizeMult.toFixed(1)}
            <Slider
              className="w-24"
              value={[params.sizeMult]}
              min={0.5}
              max={2}
              step={0.1}
              onValueChange={([v]) => setParams((p) => ({ ...p, sizeMult: v }))}
            />
          </label>
          <label className="flex items-center gap-2 font-mono">
            levels {params.levels}
            <Slider
              className="w-20"
              value={[params.levels]}
              min={1}
              max={5}
              step={1}
              onValueChange={([v]) => setParams((p) => ({ ...p, levels: v }))}
            />
          </label>
          <Button size="sm" className="h-7 gap-1 text-[10px]" onClick={() => setNonce((n) => n + 1)} disabled={!tape}>
            <Activity className="h-3 w-3" /> re-run replay
          </Button>
          <Button size="sm" variant="outline" className="h-7 gap-1 text-[10px]" onClick={() => setParams({ ...defaultReplayParams })}>
            reset
          </Button>
        </div>

        {replay ? (
          <>
            <div className="mt-3 grid grid-cols-2 gap-1.5 md:grid-cols-4 lg:grid-cols-8">
              <StatChip label="net bps / trade" value={`${replay.summary.netBpsMean > 0 ? "+" : ""}${fmt(replay.summary.netBpsMean, 1)}`} tone={replay.summary.netBpsMean > 0 ? "pos" : "neg"} sub="edge + 1s markout − fee" />
              <StatChip label="edge bps" value={bps(replay.summary.edgeBpsMean)} sub="at fill vs mid" tone={replay.summary.edgeBpsMean > 0 ? "pos" : "neg"} />
              <StatChip label="1s markout" value={bps(replay.summary.markout1sMean)} sub="adverse selection" tone={replay.summary.markout1sMean > 0 ? "pos" : "neg"} />
              <StatChip label="fee bps" value={fmt(replay.summary.feeBpsMean, 2)} sub="maker 1.5bps" />
              <StatChip label="hit rate" value={`${(replay.summary.hitRate1s * 100).toFixed(0)}%`} sub="1s markout ≥ 0" />
              <StatChip label="capture ratio" value={fmt(replay.summary.captureRatio, 2)} tone={replay.summary.captureRatio < 0 ? "neg" : "neutral"} sub="markout ÷ edge" />
              <StatChip label="trades" value={`${replay.summary.nTrades}`} sub={`${fmt(replay.summary.notionalUsd, 0)} USD notional`} />
              <StatChip label="pnl" value={`${replay.summary.pnlUsd > 0 ? "+" : ""}${fmt(replay.summary.pnlUsd, 2)}`} tone={replay.summary.pnlUsd > 0 ? "pos" : "neg"} sub={`sharpe ${fmt(replay.summary.sharpePerHour, 2)}/h · maxDD ${fmt(replay.summary.maxDrawdown, 2)}`} />
            </div>

            <div className="mt-3 grid min-w-0 gap-3 lg:grid-cols-3">
              <div className="lg:col-span-2">
                <svg viewBox="0 0 640 130" className="w-full block rounded border border-neutral-800 bg-neutral-950/60" dangerouslySetInnerHTML={{ __html: equitySvg(replay.equityPath) }} />
              </div>
              <div className="rounded border border-neutral-800 bg-neutral-950/60 p-1.5">
                <div className="mb-1 font-mono text-[9px] text-neutral-500">edge (bps) per trade — last 64</div>
                <MiniBars rows={replay.rows} field="edgeBps" />
                <div className="mb-1 mt-1.5 font-mono text-[9px] text-neutral-500">1s markout (bps) per trade</div>
                <MiniBars rows={replay.rows} field="markout1sBps" />
              </div>
            </div>

            {/* per-trade ledger table */}
            <div className="mt-3 overflow-x-auto rounded border border-neutral-800">
              <table className="w-full font-mono text-[10px]">
                <thead className="bg-neutral-900/80 text-neutral-500">
                  <tr>
                    {["time", "side", "price", "qty (BTC)", "fee", "mid", "edge bps", "1s bps", "5s bps", "60s bps", "inv after", "pnl"].map((h) => (
                      <th key={h} className="px-2 py-1.5 text-left font-normal">
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {lastRows.map((r, i) => (
                    <tr key={i} className="border-t border-neutral-800/60 hover:bg-neutral-900/40">
                      <td className="px-2 py-1 text-neutral-400">{new Date(r.ts).toISOString().slice(11, 19)}</td>
                      <td className={`px-2 py-1 font-semibold ${r.side === "buy" ? "text-emerald-400" : "text-rose-400"}`}>{r.side}</td>
                      <td className="px-2 py-1 text-neutral-200">{fmt(r.price, 1)}</td>
                      <td className="px-2 py-1 text-neutral-300">{fmt(r.qty, 4)}</td>
                      <td className="px-2 py-1 text-neutral-500">{fmt(r.fee * 1000, 2)}m</td>
                      <td className="px-2 py-1 text-neutral-400">{fmt(r.mid, 1)}</td>
                      <td className={`px-2 py-1 ${signedTone(r.edgeBps)}`}>{bps(r.edgeBps)}</td>
                      <td className={`px-2 py-1 ${r.markout1sBps === null ? "text-neutral-600" : signedTone(r.markout1sBps)}`}>{bps(r.markout1sBps)}</td>
                      <td className={`px-2 py-1 ${r.markout5sBps === null ? "text-neutral-600" : signedTone(r.markout5sBps)}`}>{bps(r.markout5sBps)}</td>
                      <td className={`px-2 py-1 ${r.markout60sBps === null ? "text-neutral-600" : signedTone(r.markout60sBps)}`}>{bps(r.markout60sBps)}</td>
                      <td className={`px-2 py-1 ${signedTone(r.inventoryAfter)}`}>{r.inventoryAfter}</td>
                      <td className={`px-2 py-1 ${signedTone(r.pnlAfter)}`}>{fmt(r.pnlAfter, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="mt-1.5 font-mono text-[9px] text-neutral-600">
              tick-crossing fill model: bid filled iff next 1s bar trades ≤ bid; ask filled iff next bar ≥ ask · maker fee {(params.makerFee * 1e4).toFixed(1)} bps · |I| ≤ {params.maxInventory} lots · last {lastRows.length} of {replay.summary.nTrades} trades
            </div>
          </>
        ) : (
          <div className="mt-3 rounded border border-neutral-800 bg-neutral-950/60 p-4 font-mono text-[10px] text-neutral-500">
            {tapeErr ? `tape unavailable: ${tapeErr}` : tape ? "replaying the captured tape…" : "loading the captured Deribit tape (80,000 trades)…"}
          </div>
        )}
      </Panel>

      {/* ============ RUST ENGINE ARTIFACTS ============ */}
      <div className="grid min-w-0 gap-3 lg:grid-cols-2">
        <Panel className="min-w-0" title="engine backtest ledger (rust · real-calibrated venue)" right={<Coins className="h-3.5 w-3.5 text-neutral-600" />}>
          {bundle?.perf?.strategies?.length ? (
            <div className="overflow-x-auto">
              <table className="w-full font-mono text-[10px]">
                <thead className="text-neutral-500">
                  <tr>
                    {["strategy", "trades", "net bps", "edge", "fee", "1s mkt", "hit", "capture", "equity", "sharpe/h", "maxDD"].map((h) => (
                      <th key={h} className="px-2 py-1 text-left font-normal">
                        {h}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {bundle.perf.strategies.map((s) => (
                    <tr key={String(s.strategy)} className="border-t border-neutral-800/60">
                      <td className="px-2 py-1 text-neutral-200">{String(s.strategy)}</td>
                      <td className="px-2 py-1 text-neutral-400">{Number(s.n_trades)}</td>
                      <td className={`px-2 py-1 ${signedTone(Number(s.net_bps))}`}>{fmt(Number(s.net_bps), 1)}</td>
                      <td className={`px-2 py-1 ${signedTone(Number(s.edge_bps))}`}>{fmt(Number(s.edge_bps), 1)}</td>
                      <td className="px-2 py-1 text-neutral-400">{fmt(Number(s.fee_bps), 2)}</td>
                      <td className={`px-2 py-1 ${signedTone(Number(s.markout_1s))}`}>{fmt(Number(s.markout_1s), 1)}</td>
                      <td className="px-2 py-1 text-neutral-400">{(Number(s.hit_rate) * 100).toFixed(0)}%</td>
                      <td className="px-2 py-1 text-neutral-400">{fmt(Number(s.capture_ratio), 2)}</td>
                      <td className={`px-2 py-1 ${signedTone(Number(s.equity))}`}>{fmt(Number(s.equity), 2)}</td>
                      <td className="px-2 py-1 text-neutral-400">{fmt(Number(s.sharpe), 1)}</td>
                      <td className="px-2 py-1 text-neutral-400">{fmt(Number(s.max_dd), 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="mt-1.5 font-mono text-[9px] text-neutral-600">
                from data/backtest/perf_summary.json + perf_trades.csv — `cargo run -p engine --example perf_ledger` · σ calibrated on the captured tape
              </div>
            </div>
          ) : (
            <div className="p-3 font-mono text-[10px] text-neutral-500">run `cargo run --release -p engine --example perf_ledger` to generate the engine ledger</div>
          )}
        </Panel>

        <Panel className="min-w-0" title="laya system-1 — trained on the live-captured taps" right={<Zap className="h-3.5 w-3.5 text-amber-500/70" />}>
          {bundle?.taps ? (
            <div className="space-y-2">
              <div className="grid grid-cols-2 gap-1.5 md:grid-cols-4">
                <StatChip label="supervised rows" value={`${bundle.taps.dataset.supervised}`} sub={`${bundle.taps.dataset.deribit_perp} perp · ${bundle.taps.dataset.dvol} dvol · ${bundle.taps.dataset.options} opt`} />
                <StatChip label="train / val" value={`${bundle.taps.train_rows} / ${bundle.taps.val_rows}`} sub={`early stop @ ${bundle.taps.stopped_epoch}`} />
                <StatChip label="throughput" value={`${bundle.taps.rows_per_second.toFixed(0)} rows/s`} sub={`${bundle.taps.decision_us.toFixed(1)} µs / decision`} tone="accent" />
                <StatChip label="train time" value={`${bundle.taps.train_seconds.toFixed(1)} s`} sub={`val loss ${fmt(bundle.taps.best_val_loss, 3)}`} />
              </div>
              <div className="overflow-x-auto">
                <table className="w-full font-mono text-[10px]">
                  <thead className="text-neutral-500">
                    <tr>
                      {["head", "kind", "held-out acc", "majority", "beats", "τ", "ECE"].map((h) => (
                        <th key={h} className="px-2 py-1 text-left font-normal">
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {bundle.taps.heads.map((h) => (
                      <tr key={h.qid} className="border-t border-neutral-800/60">
                        <td className="px-2 py-1 text-neutral-200">{h.qid}</td>
                        <td className="px-2 py-1 text-neutral-500">{h.kind}</td>
                        <td className="px-2 py-1 text-neutral-300">{(h.val_accuracy * 100).toFixed(1)}%</td>
                        <td className="px-2 py-1 text-neutral-500">{(h.baseline * 100).toFixed(1)}%</td>
                        <td className={`px-2 py-1 ${h.val_accuracy > h.baseline + 1e-6 ? "text-emerald-400" : "text-neutral-500"}`}>{h.val_accuracy > h.baseline + 1e-6 ? "✓" : "—"}</td>
                        <td className="px-2 py-1 text-neutral-400">{h.tau.toFixed(2)}</td>
                        <td className="px-2 py-1 text-neutral-400">{h.val_ece.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="font-mono text-[9px] text-neutral-600">
                time-ordered 70/30 split · minibatch-Adam distillation · early stop · held-out calibration — from data/laya/taps_eval.json
              </div>
            </div>
          ) : (
            <div className="p-3 font-mono text-[10px] text-neutral-500">run `cargo run --release -p rl --example train_taps` to train the heads on the live taps</div>
          )}
        </Panel>
      </div>

      {/* ============ ADVANCED RL POWER SUITE ============ */}
      <Panel title="advanced rl power suite — 6 policies, held-out seeds (rust)" right={<Gauge className="h-3.5 w-3.5 text-emerald-500/70" />}>
        {bundle?.power?.held_out?.length ? (
          <div className="overflow-x-auto">
            <table className="w-full font-mono text-[10px]">
              <thead className="text-neutral-500">
                <tr>
                  {["policy", "equity", "sharpe", "|I|", "maxDD", "fills"].map((h) => (
                    <th key={h} className="px-2 py-1 text-left font-normal">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {bundle.power.held_out.map((p) => (
                  <tr key={p.policy} className="border-t border-neutral-800/60">
                    <td className="px-2 py-1 text-neutral-200">{p.policy.replace(/_/g, " ")}</td>
                    <td className={`px-2 py-1 ${signedTone(p.equity)}`}>{fmt(p.equity, 2)}</td>
                    <td className={`px-2 py-1 ${signedTone(p.sharpe)}`}>{fmt(p.sharpe, 2)}</td>
                    <td className="px-2 py-1 text-neutral-400">{fmt(p.abs_inv ?? 0, 1)}</td>
                    <td className="px-2 py-1 text-neutral-400">{fmt(p.max_dd, 2)}</td>
                    <td className="px-2 py-1 text-neutral-500">{fmt(p.fills ?? 0, 0)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="mt-2 grid gap-1.5 md:grid-cols-2">
              {bundle.power.stress?.map((s) => (
                <div key={s.policy} className="flex items-center justify-between rounded border border-neutral-800 bg-neutral-950/50 px-2 py-1 font-mono text-[10px]">
                  <span className="text-neutral-300">{s.policy.replace(/_/g, " ")}</span>
                  <span className="text-neutral-400">
                    equity <span className={signedTone(s.equity)}>{fmt(s.equity, 2)}</span> · sharpe <span className={signedTone(s.sharpe)}>{fmt(s.sharpe, 2)}</span> · maxDD {fmt(s.max_dd, 2)}
                  </span>
                </div>
              ))}
            </div>
            <div className="mt-1.5 font-mono text-[9px] text-neutral-600">
              PPO+ = orthogonal init · value clip · KL trust region · LR+entropy anneal · CVaR tail weighting (worst 15% ×5) · SAC = twin-Q replay + auto-temperature (α {fmt(bundle.power.sac_alpha, 3)}, target {fmt(bundle.power.sac_target_entropy, 2)} nats) · walk-forward stress = rough-vol regime held-out · from data/laya/power_eval.json
            </div>
          </div>
        ) : (
          <div className="p-3 font-mono text-[10px] text-neutral-500">run `cargo run --release -p rl --example power_suite` to generate the six-policy benchmark</div>
        )}
      </Panel>
      {/* ============ LIVE PAIRS PROFITABILITY (blue chips · perps · new listings) ============ */}
      <Panel
        title="live pairs profitability — blue chips · live perps · new listings"
        right={
          bundle?.pairs ? (
            <span className="font-mono text-[10px] text-neutral-500">
              {bundle.pairs.gate.trade_live} trade_live · {bundle.pairs.gate.watch} watch · desk fee {fmt(bundle.pairs.economics.desk_maker_fee_bps, 1)} bps
            </span>
          ) : undefined
        }
      >
        {bundle?.pairs?.pairs?.length ? (
          <div className="overflow-x-auto">
            <table className="w-full font-mono text-[10px]">
              <thead className="text-neutral-500">
                <tr>
                  {["venue", "pair", "bars", "head bps", "b.e. fee", "neutral", "ppo+", "guided", "sac", "sh/hr", "fills", "verdict"].map((h) => (
                    <th key={h} className="px-2 py-1 text-left font-normal">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...bundle.pairs.pairs]
                  .sort((a, b) => {
                    const rank = (v: string) => (v === "TRADE_LIVE" ? 0 : v.startsWith("WATCH") ? 1 : v.startsWith("PASS") ? 2 : 3);
                    return rank(a.verdict) - rank(b.verdict) || b.head_net_bps - a.head_net_bps;
                  })
                  .map((p) => {
                    const graded = !p.verdict.includes("_THIN") && !p.verdict.startsWith("SKIP");
                    return (
                    <tr key={`${p.venue}-${p.pair}`} className="border-t border-neutral-800/60">
                      <td className="px-2 py-1 text-neutral-400">{p.venue}</td>
                      <td className="px-2 py-1 text-neutral-200">
                        {p.pair.replace(/_/g, "/")}
                        <span className="ml-1 text-neutral-600">{p.kind === "perp" ? "perp" : ""}</span>
                      </td>
                      <td className="px-2 py-1 text-neutral-500">{p.bars || "—"}</td>
                      <td className={`px-2 py-1 ${signedTone(p.head_net_bps)}`}>{p.rows >= 120 ? bps(p.head_net_bps) : "—"}</td>
                      <td className={`px-2 py-1 ${p.breakeven_fee_bps >= 1.5 ? "text-emerald-400/80" : "text-neutral-500"}`}>{p.rows >= 120 ? bps(p.breakeven_fee_bps) : "—"}</td>
                      <td className={`px-2 py-1 ${signedTone(p.rl.neutral)}`}>{graded ? fmt(p.rl.neutral, 1) : "—"}</td>
                      <td className={`px-2 py-1 ${signedTone(p.rl.ppo)}`}>{graded ? fmt(p.rl.ppo, 1) : "—"}</td>
                      <td className={`px-2 py-1 ${signedTone(p.rl.guided)}`}>{graded ? fmt(p.rl.guided, 1) : "—"}</td>
                      <td className={`px-2 py-1 ${signedTone(p.rl.sac)}`}>{graded ? fmt(p.rl.sac, 1) : "—"}</td>
                      <td className={`px-2 py-1 ${signedTone(p.rl.sharpe_hr)}`}>{graded ? fmt(p.rl.sharpe_hr, 2) : "—"}</td>
                      <td className="px-2 py-1 text-neutral-500">{graded ? p.rl.fills : ""}</td>
                      <td className="px-2 py-1">
                        <span
                          className={
                            p.verdict === "TRADE_LIVE"
                              ? "rounded bg-emerald-500/15 px-1.5 py-0.5 font-semibold text-emerald-400"
                              : p.verdict.startsWith("WATCH")
                                ? "rounded bg-amber-500/10 px-1.5 py-0.5 text-amber-400/90"
                                : p.verdict.startsWith("SKIP") || p.verdict.endsWith("_THIN")
                                  ? "rounded bg-neutral-800 px-1.5 py-0.5 text-neutral-500"
                                  : "rounded bg-neutral-800/60 px-1.5 py-0.5 text-neutral-400"
                          }
                        >
                          {p.verdict.replace(/_/g, " ").toLowerCase()}
                        </span>
                      </td>
                    </tr>
                    );
                  })}
              </tbody>
            </table>
            <div className="mt-2 font-mono text-[9px] leading-relaxed text-neutral-600">
              gate: TRADE_LIVE = head net bps ≥ +1.0 AND best RL policy PnL &gt; 0 AND Sharpe/hr &gt; 0.25 AND ≥ 100 fills on the held-out tail · head bps = realized PnL of the trained head's actions per filled notional · b.e. fee = the maker fee the pair's edge could pay (1.5 bps desk fee + net bps / 2) · SAC runs the longer budget (2× PPO+ env steps, 2 updates/step) · from data/laya/pairs_eval.json
            </div>
          </div>
        ) : (
          <div className="p-3 font-mono text-[10px] text-neutral-500">run `cargo run --release -p rl --example pairs_profitability` after `scripts/capture_live_pairs.py` to grade the live pairs</div>
        )}
      </Panel>

      {/* ============ REAL TRADES OF THE GATE WINNER (our trades, real PnL) ============ */}
      {bundle?.pairTrades ? (
        <Panel title={`our trades — ${bundle.pairTrades.venue} ${bundle.pairTrades.pair.replace(/_/g, "/")} (gate winner, held-out tail)`} right={<Coins className="h-3.5 w-3.5 text-amber-500/70" />}>
          <div className="grid grid-cols-2 gap-1.5 md:grid-cols-5">
            <StatChip label="fills" value={`${bundle.pairTrades.summary.fills}`} sub="real fills" />
            <StatChip label="fees paid" value={`$${fmt(bundle.pairTrades.summary.fees, 2)}`} sub="maker" />
            <StatChip label="mean edge" value={`${bps(bundle.pairTrades.summary.edgeBps)} bps`} tone={bundle.pairTrades.summary.edgeBps > 0 ? "pos" : "neg"} sub="vs mid" />
            <StatChip label="mk 5s" value={`${bps(bundle.pairTrades.summary.mk5s)} bps`} tone={(bundle.pairTrades.summary.mk5s ?? 0) > 0 ? "pos" : "neg"} sub="adverse sel." />
            <StatChip label="mk 60s" value={`${bps(bundle.pairTrades.summary.mk60s)} bps`} tone={(bundle.pairTrades.summary.mk60s ?? 0) > 0 ? "pos" : "neg"} sub="trend capture" />
          </div>
          <div className="mt-2 max-h-56 overflow-auto">
            <table className="w-full font-mono text-[10px]">
              <thead className="sticky top-0 bg-neutral-950/95 text-neutral-500">
                <tr>
                  {["time", "side", "price", "qty", "fee", "edge", "mk 1s", "mk 5s", "mk 60s", "inv"].map((h) => (
                    <th key={h} className="px-2 py-1 text-left font-normal">
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...bundle.pairTrades.rows].reverse().map((t, i) => (
                  <tr key={i} className="border-t border-neutral-800/60">
                    <td className="px-2 py-0.5 text-neutral-500">{new Date(t.ts).toLocaleTimeString()}</td>
                    <td className={`px-2 py-0.5 font-semibold ${t.side === "buy" ? "text-emerald-400" : "text-rose-400"}`}>{t.side}</td>
                    <td className="px-2 py-0.5 text-neutral-200">{fmt(t.price, t.price > 100 ? 1 : 4)}</td>
                    <td className="px-2 py-0.5 text-neutral-400">{fmt(t.qty, t.qty > 100 ? 0 : 3)}</td>
                    <td className="px-2 py-0.5 text-neutral-500">${fmt(t.fee, 2)}</td>
                    <td className={`px-2 py-0.5 ${signedTone(t.edgeBps)}`}>{bps(t.edgeBps)}</td>
                    <td className={`px-2 py-0.5 ${t.mk1s === null ? "text-neutral-600" : signedTone(t.mk1s)}`}>{bps(t.mk1s)}</td>
                    <td className={`px-2 py-0.5 ${t.mk5s === null ? "text-neutral-600" : signedTone(t.mk5s)}`}>{bps(t.mk5s)}</td>
                    <td className={`px-2 py-0.5 ${t.mk60s === null ? "text-neutral-600" : signedTone(t.mk60s)}`}>{bps(t.mk60s)}</td>
                    <td className="px-2 py-0.5 text-neutral-400">{t.inv > 0 ? `+${t.inv}` : `${t.inv}`}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-1.5 font-mono text-[9px] text-neutral-600">
            the per-trade ledger of the live-trading gate winner — every fill the policy actually took on the held-out tape: price, fee, edge vs mid, 1s/5s/60s markouts, inventory after — from data/backtest/live_pairs_trades/
          </div>
        </Panel>
      ) : null}

      {/* ============ LADDER-DISTANCE SENSITIVITY (d0 < 2σ on fee-dominated majors) ============ */}
      {bundle?.ladder && bundle.ladder.pairs.length > 0 ? (
        <LadderSection eval={bundle.ladder} sel={ladderSel} setSel={setLadderSel} />
      ) : null}
    </div>
  );
}

/** The d0-sweep × fee-tier section: fee-dominated-major verdicts, the
 *  whole-book tier matrix, and the full sweep of the selected pair at the
 *  selected fee tier — the fill-rate sensitivity + lower-fee-tier test
 *  asked for by the desk. */
function LadderSection({ eval: lad, sel, setSel }: { eval: LadderEval; sel: string | null; setSel: (v: string | null) => void }) {
  const fdm = lad.pairs.filter((p) => p.fee_dominated && p.major);
  const others = lad.pairs.filter((p) => !(p.fee_dominated && p.major));
  const key = (p: LadderPair) => `${p.venue}__${p.pair}`;
  // when no fee-dominated majors exist in this capture, the verdict table
  // covers the WHOLE book (σ / 2σ-edge / b.e. fee / tier-to-profit are
  // meaningful for every pair)
  const tablePairs = fdm.length > 0 ? fdm : lad.pairs;
  const selPair = tablePairs.find((p) => key(p) === sel) ?? tablePairs[0] ?? null;
  const desk = lad.economics.desk_d0_sigma;
  const feeTiers = lad.economics.fee_tiers ?? [lad.economics.desk_maker_fee_bps];
  const [tierSel, setTierSel] = useState<number>(lad.economics.desk_maker_fee_bps);
  const tierRows = selPair?.tiers?.find((t) => Math.abs(t.fee_tier_bps - tierSel) < 1e-9)?.rows ?? selPair?.rows ?? [];
  const tierCounts = lad.summary.tier_counts ?? [];
  // color scale for the net-bps cells: red (negative) -> neutral -> green
  const cellTone = (v: number) =>
    v > 0.15
      ? "bg-emerald-500/25 text-emerald-300"
      : v < -0.15
        ? "bg-rose-500/20 text-rose-300"
        : "bg-neutral-800/60 text-neutral-400";
  return (
    <Panel
      title="ladder × fee-tier sensitivity — tighten d0 below 2σ, re-priced at 6 maker-fee tiers (desk → rebate)"
      right={<Badge variant="outline" className="text-[9px] border-neutral-700 text-neutral-400">{lad.pairs.length} tapes × {feeTiers.length} tiers × {lad.economics.sweep.length} d0</Badge>}
    >
      <div className="grid grid-cols-2 gap-1.5 md:grid-cols-4">
        <StatChip label="fee-dom majors" value={`${fdm.length}`} sub={`of ${lad.pairs.length} tapes swept`} />
        <StatChip label="tighten wins (PnL)" value={`${tierCounts[0]?.tighten_wins_pnl ?? lad.summary.tighten_better}/${lad.pairs.length}`} tone={(tierCounts[0]?.tighten_wins_pnl ?? 0) > 0 ? "pos" : "neutral"} sub={`at desk ${lad.economics.desk_maker_fee_bps.toFixed(1)} bps → ${(tierCounts[tierCounts.length - 1]?.tighten_wins_pnl ?? 0)} at rebate`} />
        <StatChip label="pairs profitable" value={`${tierCounts[0]?.pairs_profitable ?? 0}/${lad.pairs.length}`} tone={(tierCounts[0]?.pairs_profitable ?? 0) > 0 ? "pos" : "warn"} sub={`best-d0 PnL > 0 → ${tierCounts[tierCounts.length - 1]?.pairs_profitable ?? 0} at rebate tier`} />
        <StatChip label="round-trip fee" value={`${lad.economics.roundtrip_fee_bps.toFixed(1)} bps`} sub={`maker ${lad.economics.desk_maker_fee_bps.toFixed(1)} × 2 (desk)`} />
      </div>
      <div className="mt-2 font-mono text-[10px] leading-relaxed text-neutral-500">
        fee-dominated = the 2σ quoted edge (σ·2 in bps) sits inside the {lad.economics.roundtrip_fee_bps.toFixed(1)} bps round-trip maker fee — pure spread capture cannot pay the fee. Fills never depend on the fee, so every (tier, d0) cell is the SAME fill sequence re-priced exactly. Tiers grounded in public VIP schedules (Kraken Pro 0.00% top maker, OKX VIP maker rebates, Gate/Bitget VIP from 0.10% base); the 1.5 bps desk rate is an MM-program assumption.
      </div>

      {/* ---- the whole-book tier matrix: the lower-fee-tier answer ---- */}
      {tierCounts.length > 0 ? (
        <div className="mt-3 overflow-x-auto">
          <div className="mb-1 font-mono text-[10px] text-neutral-300">the whole book per fee tier (neutral policy, held-out tails, best-d0 per pair vs the desk 2σ)</div>
          <table className="w-full font-mono text-[10px] min-w-[640px]">
            <thead className="text-neutral-500">
              <tr>
                {["maker fee tier", "best-d0 PnL total", "desk-2σ PnL total", "pairs profitable", "tighten wins (PnL)", "widen wins (net)"].map((h) => (
                  <th key={h} className="px-2 py-1 text-left font-normal">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {tierCounts.map((t) => (
                <tr key={t.fee_tier_bps} className={`cursor-pointer border-t border-neutral-800/60 ${Math.abs(t.fee_tier_bps - tierSel) < 1e-9 ? "bg-neutral-800/40" : "hover:bg-neutral-800/20"}`} onClick={() => setTierSel(t.fee_tier_bps)}>
                  <td className="px-2 py-1 text-neutral-200 font-semibold">{t.fee_tier_bps > 0 ? `${t.fee_tier_bps.toFixed(2)} bps` : t.fee_tier_bps === 0 ? "0.00 (zero-maker)" : `rebate ${t.fee_tier_bps.toFixed(2)}`}{Math.abs(t.fee_tier_bps - lad.economics.desk_maker_fee_bps) < 1e-9 ? " (desk)" : ""}</td>
                  <td className={`px-2 py-1 ${signedTone(t.best_pnl_total_usd)}`}>{fmt(t.best_pnl_total_usd, 0)} USD</td>
                  <td className={`px-2 py-1 ${signedTone(t.desk_pnl_total_usd)}`}>{fmt(t.desk_pnl_total_usd, 0)} USD</td>
                  <td className="px-2 py-1 text-neutral-300">{t.pairs_profitable}/{lad.pairs.length}</td>
                  <td className="px-2 py-1 text-emerald-400/90">{t.tighten_wins_pnl}/{lad.pairs.length}</td>
                  <td className="px-2 py-1 text-amber-400/80">{t.widen_wins}/{fdm.length || lad.pairs.length}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mt-1 font-mono text-[9px] text-neutral-600">click a tier row to re-price the per-pair sweep below at that tier</div>
        </div>
      ) : null}

      {/* ---- the fee-tier chip selector ---- */}
      <div className="mt-3 flex flex-wrap items-center gap-1">
        <span className="mr-1 font-mono text-[10px] text-neutral-500">fee tier:</span>
        {feeTiers.map((f) => (
          <button
            key={f}
            onClick={() => setTierSel(f)}
            className={`rounded px-2 py-0.5 font-mono text-[10px] ${Math.abs(f - tierSel) < 1e-9 ? "bg-sky-500/20 text-sky-300" : "bg-neutral-800/60 text-neutral-400 hover:bg-neutral-800"}`}
          >
            {f > 0 ? `${f.toFixed(2)}bps` : f === 0 ? "0bps" : `reb ${Math.abs(f).toFixed(2)}`}
          </button>
        ))}
      </div>

      {tablePairs.length > 0 ? (
        <div className="mt-3 overflow-x-auto">
          <div className="mb-1 font-mono text-[10px] text-neutral-300">{fdm.length > 0 ? "fee-dominated majors — tighten or widen? (click a row to load its sweep)" : "all pairs — no fee-dominated majors in this capture (click a row to load its sweep)"}</div>
          <table className="w-full font-mono text-[10px] min-w-[720px]">
            <thead className="text-neutral-500">
              <tr>
                {["venue", "pair", "σ bps", "2σ edge", "best d0", "net @ best", "net @ desk 2σ", "b.e. fee @0.75σ", "tier to profit", "verdict"].map((h) => (
                  <th key={h} className="px-2 py-1 text-left font-normal">{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {tablePairs.map((p) => {
                const k = key(p);
                const active = selPair && key(selPair) === k;
                return (
                  <tr
                    key={k}
                    onClick={() => setSel(k)}
                    className={`cursor-pointer border-t border-neutral-800/60 ${active ? "bg-neutral-800/40" : "hover:bg-neutral-800/20"}`}
                  >
                    <td className="px-2 py-1 text-neutral-400">{p.venue}</td>
                    <td className="px-2 py-1 text-neutral-200 font-semibold">{p.pair.replace("_", "/")}</td>
                    <td className="px-2 py-1 text-neutral-400">{fmt(p.sigma_bps, 2)}</td>
                    <td className="px-2 py-1 text-amber-400/90">{fmt(p.d0_2sigma_bps, 2)} bps</td>
                    <td className="px-2 py-1 text-neutral-300">{p.best_net_d0.toFixed(2)}σ</td>
                    <td className={`px-2 py-1 ${signedTone(p.best_net_bps)}`}>{bps(p.best_net_bps)} bps</td>
                    <td className={`px-2 py-1 ${signedTone(p.desk_net_bps)}`}>{bps(p.desk_net_bps)} bps</td>
                    <td className="px-2 py-1 text-sky-400/90">{fmt(p.breakeven_fee_075, 2)} bps</td>
                    <td className="px-2 py-1 text-neutral-300">{p.tier_needed_profitable === null ? "never" : `≤ ${p.tier_needed_profitable.toFixed(2)} bps`}</td>
                    <td className="px-2 py-1">
                      <span className={p.tightened_better ? "rounded bg-emerald-500/15 px-1.5 py-0.5 text-emerald-400" : p.widened_better ? "rounded bg-amber-500/10 px-1.5 py-0.5 text-amber-400/90" : "rounded bg-neutral-800 px-1.5 py-0.5 text-neutral-500"}>
                        {p.tightened_better ? "tighten wins" : p.widened_better ? "widen wins" : "desk default"}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="mt-3 font-mono text-[10px] text-neutral-500">no fee-dominated majors in this capture (all 2σ edges clear the round-trip fee)</div>
      )}

      {selPair && (
        <div className="mt-3">
          <div className="mb-1.5 flex items-baseline justify-between font-mono text-[10px]">
            <span className="text-neutral-300">
              {selPair.venue} {selPair.pair.replace("_", "/")} — the full sweep at {tierSel > 0 ? `${tierSel.toFixed(2)} bps` : tierSel === 0 ? "zero maker fee" : `rebate ${Math.abs(tierSel).toFixed(2)} bps`} (neutral policy, held-out tail, {selPair.bars} bars)
            </span>
            <span className="text-neutral-600">click a row above to switch pair · a tier row to switch fee tier</span>
          </div>
          {/* net-bps strip: one cell per d0 in the sweep (at the selected tier) */}
          <div className="flex gap-0.5">
            {tierRows.map((r) => (
              <div key={r.d0_sigma} className={`flex-1 rounded px-1 py-1 text-center ${cellTone(r.net_bps)}`} title={`d0 ${r.d0_sigma}σ · net ${r.net_bps.toFixed(2)} bps · ${r.fills} fills`}>
                <div className="text-[9px] text-neutral-500">{r.d0_sigma.toFixed(2)}σ{Math.abs(r.d0_sigma - desk) < 1e-9 ? " ·" : ""}</div>
                <div className="text-[10px] font-semibold">{r.net_bps >= 0 ? "+" : ""}{r.net_bps.toFixed(1)}</div>
                <div className="text-[9px] text-neutral-500">{r.fills}f</div>
              </div>
            ))}
          </div>
          <div className="mt-2 overflow-x-auto">
            <table className="w-full font-mono text-[10px] min-w-[680px]">
              <thead className="text-neutral-500">
                <tr>
                  {["d0", "d0 bps", "fills", "fills/100b", "edge bps", "fee bps", "net bps", "pnl $", "sh/hr", "mkdd $"].map((h) => (
                    <th key={h} className="px-2 py-1 text-left font-normal">{h}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {tierRows.map((r) => (
                  <tr key={r.d0_sigma} className={`border-t border-neutral-800/60 ${Math.abs(r.d0_sigma - desk) < 1e-9 ? "bg-neutral-800/30" : ""}`}>
                    <td className="px-2 py-0.5 text-neutral-300">{r.d0_sigma.toFixed(2)}σ{Math.abs(r.d0_sigma - desk) < 1e-9 ? " (desk)" : ""}</td>
                    <td className="px-2 py-0.5 text-amber-400/90">{fmt(r.d0_bps, 2)}</td>
                    <td className="px-2 py-0.5 text-neutral-300">{r.fills}</td>
                    <td className="px-2 py-0.5 text-neutral-400">{fmt(r.fill_rate, 2)}</td>
                    <td className="px-2 py-0.5 text-neutral-300">{fmt(r.edge_bps, 2)}</td>
                    <td className="px-2 py-0.5 text-rose-400/80">{fmt(r.fee_bps, 2)}</td>
                    <td className={`px-2 py-0.5 font-semibold ${signedTone(r.net_bps)}`}>{bps(r.net_bps, 2)}</td>
                    <td className={`px-2 py-0.5 ${signedTone(r.pnl_usd)}`}>{fmt(r.pnl_usd, 1)}</td>
                    <td className={`px-2 py-0.5 ${signedTone(r.sharpe_hr)}`}>{fmt(r.sharpe_hr, 2)}</td>
                    <td className="px-2 py-0.5 text-neutral-500">{fmt(r.max_dd, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="mt-1.5 font-mono text-[9px] leading-relaxed text-neutral-600">
            net bps = edge + 1s markout − maker fee per fill · fills/100b = fills per 100 held-out bars · the 7 RL actions nudge the multipliers on top of this base distance (tighten ×0.89 / widen ×1.12 per press) — from data/laya/ladder_eval.json · non-fee-dominated tapes swept too: {others.length} more in ladder_sensitivity.csv
          </div>
        </div>
      )}
    </Panel>
  );
}
