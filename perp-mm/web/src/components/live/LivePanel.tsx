"use client";

// Live Exchanges panel — the real-market layer: multi-exchange option CLOB
// connectivity (Deribit / Bybit / OKX / Binance / Paradex + modeled Derive),
// the real option chain, the auto-calibration card (σ, Cox A/κ, γ, limits —
// measured against the real tape) and the per-venue expected profitability
// of our auto-calibrated quoting stack (spread capture vs fees vs hedge
// cost vs adverse selection).

import { useMemo, useState } from "react";
import { Panel, StatChip, DepthLadder, Sparkline } from "@/components/terminal/charts";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Zap, Landmark, Coins, Cable, Crosshair, ArrowRightCircle } from "lucide-react";
import type { LiveMarketState } from "@/lib/engine/useLiveMarket";
import type { LiveCalib } from "@/lib/engine/live";
import type { LiveExpiry, LiveInstrument } from "@/lib/live/types";
import { VENUE_MATRIX } from "@/lib/live/venueMatrix";

const fmt = (v: number, d = 2) => (isFinite(v) ? v.toFixed(d) : "—");
const usd = (v: number) => (isFinite(v) ? v.toLocaleString("en-US", { maximumFractionDigits: 0 }) : "—");
const pct = (v: number, d = 2) => (isFinite(v) ? `${(v * 100).toFixed(d)}%` : "—");
const ago = (ms: number) => {
  if (!isFinite(ms)) return "—";
  if (ms < 1000) return `${ms}ms`;
  if (ms < 60000) return `${(ms / 1000).toFixed(1)}s`;
  return `${Math.floor(ms / 60000)}m`;
};

const STATUS_TONE: Record<string, string> = {
  live: "text-emerald-400",
  degraded: "text-amber-400",
  down: "text-rose-400",
};

function StatusDot({ status }: { status: "live" | "degraded" | "down" }) {
  const color = status === "live" ? "bg-emerald-400" : status === "degraded" ? "bg-amber-400" : "bg-rose-500";
  return <span className={`inline-block h-1.5 w-1.5 rounded-full ${color} ${status === "live" ? "animate-pulse" : ""}`} />;
}

export function LivePanel({
  live,
  onApplyCalib,
}: {
  live: LiveMarketState;
  onApplyCalib: (calib: LiveCalib) => void;
}) {
  const snap = live.snap;
  const [expIdx, setExpIdx] = useState(0);
  const [chainView, setChainView] = useState<"calls" | "puts">("calls");

  const active = useMemo(
    () => snap?.venues.find((v) => v.id === live.activeVenue) ?? snap?.venues.find((v) => v.ok && v.chain.length),
    [snap, live.activeVenue],
  );
  const hedge = useMemo(() => snap?.venues.find((v) => v.id === live.hedgeVenue), [snap, live.hedgeVenue]);

  const expiry: LiveExpiry | null = active?.chain[Math.min(expIdx, (active?.chain.length ?? 1) - 1)] ?? null;
  const chainRows = useMemo<LiveInstrument[]>(() => {
    if (!expiry || !active) return [];
    const s = active.index || 1;
    const rows = expiry.options.filter((o) => o.kind === (chainView === "calls" ? "C" : "P"));
    // center ~12 rows on the ATM strike
    const atmIdx = rows.reduce((b, o, i) => (Math.abs(Math.log(o.strike / s)) < Math.abs(Math.log(rows[b].strike / s)) ? i : b), 0);
    const lo = Math.max(0, atmIdx - 6);
    return rows.slice(lo, lo + 13);
  }, [expiry, active, chainView]);

  return (
    <div className="space-y-3">
      {/* ------------------------------------------------ connectivity */}
      <Panel
        title="exchange connectivity · public option CLOB feeds"
        right={
          <div className="flex items-center gap-2 text-[9px] font-mono text-neutral-500">
            <span>{live.readyCount}/5 live</span>
            <span>·</span>
            <span>{live.pollCount} polls</span>
            {live.error && <span className="text-rose-400">{live.error}</span>}
          </div>
        }
      >
        <div className="overflow-x-auto">
          <table className="w-full text-[10px] font-mono min-w-[720px]">
            <thead>
              <tr className="text-left text-neutral-500">
                <th className="font-normal py-1 pr-2">venue</th>
                <th className="font-normal pr-2">status</th>
                <th className="font-normal pr-2 text-right">index</th>
                <th className="font-normal pr-2 text-right">age</th>
                <th className="font-normal pr-2 text-right">iv spread pts</th>
                <th className="font-normal pr-2 text-right">2-sided</th>
                <th className="font-normal pr-2 text-right">oi</th>
                <th className="font-normal pr-2 text-right">vol 24h</th>
                <th className="font-normal pr-2 text-right">trades/h</th>
                <th className="font-normal pr-2 text-right">poll</th>
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {live.venueRows.map((r) => (
                <tr
                  key={r.id}
                  className={`border-t border-neutral-800/60 cursor-pointer ${r.id === live.activeVenue ? "bg-emerald-500/5" : ""}`}
                  onClick={() => r.status !== "down" && live.setActiveVenue(r.id)}
                >
                  <td className="py-1 pr-2 text-neutral-200 flex items-center gap-1.5">
                    <StatusDot status={r.status} />
                    {r.name}
                  </td>
                  <td className={`pr-2 ${STATUS_TONE[r.status]}`}>{r.status}</td>
                  <td className="pr-2 text-right text-neutral-300">{usd(r.index)}</td>
                  <td className="pr-2 text-right text-neutral-400">{r.status === "down" ? "—" : ago(r.ageMs)}</td>
                  <td className="pr-2 text-right text-neutral-300">{r.ivSpreadPts ? fmt(r.ivSpreadPts, 1) : "—"}</td>
                  <td className="pr-2 text-right text-neutral-400">{r.twoSided || "—"}</td>
                  <td className="pr-2 text-right text-neutral-400">{usd(r.oi)}</td>
                  <td className="pr-2 text-right text-neutral-400">{usd(r.vol24h)}</td>
                  <td className="pr-2 text-right text-neutral-400">{r.tradesPerHour ? fmt(r.tradesPerHour, 0) : "—"}</td>
                  <td className="pr-2 text-right text-neutral-500">{snap?.venues.find((v) => v.id === r.id)?.pollMs?.toFixed(0) ?? "—"}ms</td>
                </tr>
              ))}
              {!live.venueRows.length && (
                <tr>
                  <td colSpan={10} className="py-3 text-neutral-500">connecting to exchanges…</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        {snap?.venues.find((v) => v.id === "derive")?.note && (
          <p className="text-[9px] leading-relaxed text-neutral-500 mt-2">
            <span className="text-neutral-400">Derive (modeled):</span> {snap.venues.find((v) => v.id === "derive")?.note}
          </p>
        )}

        {/* ---------------------------------------- connectivity matrix (the full adapter catalog — mirrors crates/xconn::venues()) */}
        <div className="mt-2 overflow-x-auto">
          <table className="w-full text-[9px] font-mono">
            <thead>
              <tr className="text-left text-neutral-500">
                <th className="font-normal py-1 pr-2">adapter</th>
                <th className="font-normal pr-2">family</th>
                <th className="font-normal pr-2">status</th>
                <th className="font-normal pr-2 text-right">maker/taker</th>
                <th className="font-normal pr-2">auth</th>
                <th className="font-normal">note</th>
              </tr>
            </thead>
            <tbody>
              {VENUE_MATRIX.map((row) => {
                const polled = row.polled ? snap?.venues.find((v) => v.id === row.polled) : undefined;
                const live = polled && polled.ok && polled.lastOkMs && snap! && snap!.serverNow - polled.lastOkMs < 15000;
                const status = live ? "live" : row.polled ? "down" : row.liveVerified ? "verified" : "geofenced";
                const tone =
                  status === "live" ? "text-emerald-400" : status === "down" ? "text-rose-400" : status === "verified" ? "text-sky-400" : "text-amber-400";
                return (
                  <tr key={row.id} className="border-t border-neutral-800/60">
                    <td className="py-0.5 pr-2 text-neutral-200">{row.name}</td>
                    <td className="pr-2 text-neutral-400">{row.family}</td>
                    <td className={`pr-2 ${tone}`}>
                      {status === "live" ? "● live poll" : status === "down" ? "○ polling…" : status === "verified" ? "◇ adapter verified" : "△ geofenced/modeled"}
                    </td>
                    <td className="pr-2 text-right text-neutral-400">
                      {(row.fees[0] * 100).toFixed(3)}% / {(row.fees[1] * 100).toFixed(3)}%
                    </td>
                    <td className="pr-2 text-neutral-500">{row.auth}</td>
                    <td className="text-neutral-500">{row.note}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          <p className="text-[9px] leading-relaxed text-neutral-500 mt-1.5">
            {VENUE_MATRIX.length} venue adapters in the Rust connector crate (7 CEX/DEX + 2 RFQ networks + 3 perp DEXs + 2 spot CLOBs) —
            {VENUE_MATRIX.filter((r) => r.liveVerified).length} verified against production REST from this host · fees are documented base tiers ·
            the engine normalizes them all to one BookSnapshot/Ticker/FeeModel surface.
          </p>
        </div>
      </Panel>

      <div className="grid gap-3 lg:grid-cols-3">
        {/* ------------------------------------------------ perp + funding */}
        <Panel title={`perp hedge venue · ${hedge?.name ?? "—"}`} right={hedge?.perp ? <Badge variant="outline" className="text-[9px] border-neutral-700 text-neutral-400">{hedge.perp.fundingEst ? "funding est." : "funding public"}</Badge> : null}>
          {hedge?.perp ? (
            <div className="space-y-2.5">
              <div className="flex flex-wrap gap-x-4 gap-y-1.5">
                <StatChip label="bid" value={fmt(hedge.perp.bid, 1)} tone="pos" sub={`sz ${fmt(hedge.perp.bidSz, 1)}`} />
                <StatChip label="ask" value={fmt(hedge.perp.ask, 1)} tone="neg" sub={`sz ${fmt(hedge.perp.askSz, 1)}`} />
                <StatChip label="mark / index" value={fmt(hedge.perp.mark, 1)} sub={`idx ${fmt(hedge.perp.index, 1)}`} />
                <StatChip label="funding" value={pct(hedge.perp.fundingRate, 4)} tone={hedge.perp.fundingRate > 0 ? "warn" : "accent"} sub={hedge.perp.nextFundingMs ? `next ${ago(hedge.perp.nextFundingMs - snap!.serverNow)}` : "per interval"} />
                <StatChip label="tick / lot" value={`${fmt(hedge.perp.tickSize, 2)}`} sub={`lot ${fmt(hedge.perp.lotSize, 3)}`} />
              </div>
              <DepthLadder
                bid={hedge.perp.book.bids.slice(0, 6).map((l) => ({ p: l.p, sz: l.sz }))}
                ask={hedge.perp.book.asks.slice(0, 6).map((l) => ({ p: l.p, sz: l.sz }))}
                mid={0.5 * (hedge.perp.bid + hedge.perp.ask)}
                tickLabel={`perp book · ${hedge.perp.trades.length} tape prints this poll · feeds the Cox MLE (A, κ)`}
              />
            </div>
          ) : (
            <div className="text-[10px] text-neutral-500">waiting for a live perp book…</div>
          )}
        </Panel>

        {/* ------------------------------------------------ calibration */}
        <Panel title="auto-calibration · measured from the real tape" right={<Cable className="h-3 w-3 text-neutral-500" />}>
          {live.calib ? (
            <div className="space-y-2.5">
              <div className="flex flex-wrap gap-x-4 gap-y-1.5">
                <StatChip label="σ realized" value={pct(live.calib.sigmaReal * 100, 2)} sub="per sqrt-s, relative" tone="accent" />
                <StatChip label="σ implied" value={pct(live.calib.sigmaImplied, 1)} sub="nearest ATM IV" />
                <StatChip label="vol-of-vol" value={fmt(live.calib.volOfVol, 2)} sub="ATM IV tracking" />
                <StatChip label="Cox A / κ" value={`${fmt(live.calib.aPerp, 2)} / ${fmt(live.calib.kappaPerp, 2)}`} sub={`${live.calib.tapeObs} prints`} />
                <StatChip label="γ auto" value={live.calib.gammaAuto.toExponential(1)} sub="2-tick skew @ ¼ limit" />
                <StatChip label="vega / fill" value={`$${usd(live.calib.vegaPerFill)}`} sub={`fill cost ${fmt(live.calib.fillCostVol * 100, 2)} vol pts`} />
                <StatChip label="aV" value={live.calib.aV.toExponential(1)} sub={`${fmt(live.calib.tradesPerHourOpt, 0)} opt trades/h`} />
                <StatChip label="desk capital" value={`$${usd(live.calib.deskCapital)}`} sub={`Δ lim ${usd(live.calib.netDeltaLimit)} · vega lim $${usd(live.calib.vegaLimit)}`} />
              </div>
              <Button size="sm" className="h-7 px-2.5 text-[11px]" onClick={() => onApplyCalib(live.calib!)}>
                <ArrowRightCircle className="h-3 w-3 mr-1" />
                apply calibration to terminal
              </Button>
              <p className="text-[9px] leading-relaxed text-neutral-500">
                Writes the option-side scalars (ATM σ, vega/fill, fill-cost floor, arrival intensity) and the risk limits into the
                live engine — the quoting stack then runs on real measured values instead of desk priors.
              </p>
            </div>
          ) : (
            <div className="text-[10px] text-neutral-500">calibrating against the live tape…</div>
          )}
        </Panel>

        {/* ------------------------------------------------ live chain */}
        <Panel title={`real option chain · ${active?.name ?? "—"}`} right={<Badge variant="outline" className="text-[9px] border-neutral-700 text-neutral-400">{expiry ? expiry.label : "—"}</Badge>}>
          <div className="flex flex-wrap gap-1 mb-2">
            {(active?.chain ?? []).slice(0, 6).map((e, i) => (
              <button
                key={e.label}
                onClick={() => setExpIdx(i)}
                className={`px-1.5 py-0.5 rounded text-[9px] font-mono border ${
                  i === Math.min(expIdx, (active?.chain.length ?? 1) - 1)
                    ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-300"
                    : "border-neutral-800 text-neutral-500 hover:text-neutral-300"
                }`}
              >
                {e.label}
              </button>
            ))}
            <button
              onClick={() => setChainView(chainView === "calls" ? "puts" : "calls")}
              className={`px-1.5 py-0.5 rounded text-[9px] font-mono border ${
                chainView === "calls" ? "border-emerald-500/50 bg-emerald-500/10 text-emerald-300" : "border-rose-500/40 bg-rose-500/10 text-rose-300"
              }`}
            >
              {chainView === "calls" ? "CALLS" : "PUTS"}
            </button>
          </div>
          <div className="overflow-x-auto max-h-72 overflow-y-auto">
            <table className="w-full text-[9px] font-mono min-w-[420px]">
              <thead className="sticky top-0 bg-neutral-900">
                <tr className="text-left text-neutral-500">
                  <th className="font-normal py-1 pr-2">strike</th>
                  <th className="font-normal pr-2 text-right">bid</th>
                  <th className="font-normal pr-2 text-right">ask</th>
                  <th className="font-normal pr-2 text-right">sz b/a</th>
                  <th className="font-normal pr-2 text-right">iv b/a</th>
                  <th className="font-normal pr-2 text-right">mark</th>
                  <th className="font-normal pr-2 text-right">vega</th>
                  <th className="font-normal pr-2 text-right">δ</th>
                  <th className="font-normal text-right">oi</th>
                </tr>
              </thead>
              <tbody className="tabular-nums">
                {chainRows.map((o) => {
                  const atm = active && Math.abs(Math.log(o.strike / (active.index || 1))) < 0.02;
                  return (
                    <tr key={o.sym} className={`border-t border-neutral-800/40 ${atm ? "bg-emerald-500/5" : ""}`}>
                      <td className={`py-0.5 pr-2 ${atm ? "text-emerald-300" : "text-neutral-300"}`}>{usd(o.strike)}{atm ? " ←" : ""}</td>
                      <td className="py-0.5 pr-2 text-right text-emerald-400/90">{fmt(o.bid, o.bid < 100 ? 2 : 0)}</td>
                      <td className="py-0.5 pr-2 text-right text-rose-400/90">{fmt(o.ask, o.ask < 100 ? 2 : 0)}</td>
                      <td className="py-0.5 pr-2 text-right text-neutral-500">{fmt(o.bidSz, 1)}/{fmt(o.askSz, 1)}</td>
                      <td className="py-0.5 pr-2 text-right text-neutral-300">{pct(o.ivBid, 1)} / {pct(o.ivAsk, 1)}</td>
                      <td className="py-0.5 pr-2 text-right text-neutral-400">{fmt(o.mark, o.mark < 100 ? 2 : 0)}</td>
                      <td className="py-0.5 pr-2 text-right text-neutral-400">${fmt(o.vega, 0)}</td>
                      <td className="py-0.5 pr-2 text-right text-neutral-500">{fmt(o.delta, 2)}</td>
                      <td className="py-0.5 text-right text-neutral-500">{usd(o.openInterest)}</td>
                    </tr>
                  );
                })}
                {!chainRows.length && (
                  <tr>
                    <td colSpan={9} className="py-3 text-neutral-500">no live chain on this venue…</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>

      {/* ------------------------------------------------ profitability */}
      <Panel
        title="expected profitability of the auto-calibrated quoting stack · per venue, measured against real spreads / fees / tape"
        right={<Coins className="h-3 w-3 text-neutral-500" />}
      >
        <div className="overflow-x-auto">
          <table className="w-full text-[10px] font-mono min-w-[860px]">
            <thead>
              <tr className="text-left text-neutral-500">
                <th className="font-normal py-1 pr-2">venue</th>
                <th className="font-normal pr-2 text-right">mkt spread</th>
                <th className="font-normal pr-2 text-right">our spread</th>
                <th className="font-normal pr-2 text-right">vega / ct</th>
                <th className="font-normal pr-2 text-right">lots / fill</th>
                <th className="font-normal pr-2 text-right">edge / fill</th>
                <th className="font-normal pr-2 text-right">fee</th>
                <th className="font-normal pr-2 text-right">hedge</th>
                <th className="font-normal pr-2 text-right">adverse</th>
                <th className="font-normal pr-2 text-right">net / fill</th>
                <th className="font-normal pr-2 text-right">fills / day</th>
                <th className="font-normal pr-2 text-right">net / day</th>
                <th className="font-normal text-right">bps / day</th>
              </tr>
            </thead>
            <tbody className="tabular-nums">
              {live.profit.map((r) => (
                <tr key={r.id} className={`border-t border-neutral-800/60 ${r.netPerDay > 0 ? "" : "opacity-60"}`}>
                  <td className="py-1 pr-2 text-neutral-200">
                    <span className={`inline-block h-1.5 w-1.5 rounded-full mr-1.5 ${r.status === "live" ? "bg-emerald-400" : r.status === "degraded" ? "bg-amber-400" : "bg-rose-500"}`} />
                    {r.name}
                  </td>
                  <td className="pr-2 text-right text-neutral-300">{r.mktSpreadPts ? `${fmt(r.mktSpreadPts, 1)} pts` : "—"}</td>
                  <td className="pr-2 text-right text-accent" style={{ color: "#5eead4" }}>{r.ourSpreadPts ? `${fmt(r.ourSpreadPts, 1)} pts` : "—"}</td>
                  <td className="pr-2 text-right text-neutral-400">${fmt(r.vegaPerCt, 0)}</td>
                  <td className="pr-2 text-right text-neutral-400">{fmt(r.lotsPerFill, 1)}</td>
                  <td className="pr-2 text-right text-emerald-400/90">${fmt(r.edgePerFill, 0)}</td>
                  <td className="pr-2 text-right text-rose-400/70">${fmt(r.feePerFill, 0)}</td>
                  <td className="pr-2 text-right text-rose-400/70">${fmt(r.hedgePerFill, 0)}</td>
                  <td className="pr-2 text-right text-rose-400/70">${fmt(r.adversePerFill, 0)}</td>
                  <td className={`pr-2 text-right ${r.netPerFill > 0 ? "text-emerald-300" : "text-rose-300"}`}>${fmt(r.netPerFill, 0)}</td>
                  <td className="pr-2 text-right text-neutral-400">{fmt(r.fillsPerDay, 0)}</td>
                  <td className={`pr-2 text-right ${r.netPerDay > 0 ? "text-emerald-300" : "text-neutral-400"}`}>${usd(r.netPerDay)}</td>
                  <td className={`text-right ${r.netBpsOfDay > 0 ? "text-emerald-300" : "text-neutral-500"}`}>{fmt(r.netBpsOfDay, 1)}</td>
                </tr>
              ))}
              {!live.profit.length && (
                <tr>
                  <td colSpan={13} className="py-3 text-neutral-500">waiting for live venue economics…</td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
        <div className="grid gap-3 md:grid-cols-2 mt-3">
          <p className="text-[9px] leading-relaxed text-neutral-500">
            Edge = ½ our quoted IV width × ATM vega × lots; adverse = 0.35 × ½ the venue's OWN observed IV spread × vega × lots
            (the informed-flow share); fills/day = real tape rate × our share at our quoted width. Fee fractions verified per venue;
            hedge = ½ perp spread + taker fee on the delta hedge. Our width = GLFT first-order distance + the real fee/hedge floor.
          </p>
          <div className="flex flex-wrap gap-1.5">
            {live.profit.filter((r) => r.netPerDay > 0).length > 0 && (
              <div className="rounded border border-emerald-900/40 bg-emerald-950/20 px-2.5 py-1.5 flex items-center gap-2">
                <Landmark className="h-3 w-3 text-emerald-400" />
                <span className="text-[10px] text-emerald-300 font-mono">
                  best venue: {[...live.profit].sort((a, b) => b.netPerDay - a.netPerDay)[0].name} · ${usd([...live.profit].sort((a, b) => b.netPerDay - a.netPerDay)[0].netPerDay)}/day
                </span>
              </div>
            )}
            <div className="rounded border border-neutral-800 bg-neutral-900/50 px-2.5 py-1.5 flex items-center gap-2">
              <Crosshair className="h-3 w-3 text-amber-400" />
              <span className="text-[10px] text-neutral-400 font-mono">
                deploy where fees are lowest first: maker-rebate tiers &gt; RFQ maker side &gt; MM-program venues
              </span>
            </div>
          </div>
        </div>
      </Panel>
    </div>
  );
}
