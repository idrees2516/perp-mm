"use client";

// The Production tab: the production-readiness layer, live from the
// Rust prod-stack run (`cargo run --release -p prod --example
// prod_stack` — the full P0 stack driven over a real captured tape
// with the four incidents injected: sequence gap, rate-limit 429,
// feed staleness + kill latch, kill drill). Every number on this tab
// comes from that Rust session via /api/production:
//
// 1. KILL SWITCH — state, active trigger, thresholds, the escalation
//    ladder, drill grading (trigger-to-flat vs the 5s criterion).
// 2. PRE-TRADE GATE — checked/accepted/rejected + reject codes.
// 3. RATE GOVERNOR — per-class budget bars (cancels protected).
// 4. FEED WATCHDOG + LATENCY — staleness/gap events, per-feed age,
//    tick→quote / quote→ack / fill-lag percentiles.
// 5. RECONCILIATION — passes, drift classes, phantom/orphan counts.
// 6. SECRETS — trade-only scope (withdrawal refused at boot),
//    rotation status, IP allowlist.
// 7. POLICY SAFETY — registry versions, per-pair pins, walk-forward
//    streaks (3 consecutive windows), canary state.
// 8. DRIFT — predicted vs realized markouts + fill ratios, verdict.
// 9. SHADOW MODE — predicted vs conservative fills per pair (the
//    replay-optimism measurement), verdicts.
// 10. FEES — the six-tier schedule, per-pair pins, round-trip bps.
// 11. ATTRIBUTION — spread/inventory/fees/rebates/funding split.
// 12. COMPLIANCE — Q2T, lifetimes, STP, fill-size ratios + violations.
// 13. ALERTS + AUDIT — the deduped alert feed and the JSONL tail.
// 14. READINESS — the P0/P1/P2 checklist with what is implemented
//     vs partial vs external (MM agreements, entity/KYC).

import { useEffect, useState } from "react";
import { StatChip, Panel } from "@/components/terminal/charts";
import { ShieldCheck, Siren, Gauge, Radar, KeyRound, FlaskConical, TrendingDown, Eye, Coins, Scale, ScrollText, ListChecks, Zap } from "lucide-react";

const fmt = (v: number | null | undefined, d = 2) =>
  v === null || v === undefined || !isFinite(v as number) ? "—" : (v as number).toFixed(d);
const tone = (v: number) => (v > 0 ? "text-emerald-400" : v < 0 ? "text-rose-400" : "text-neutral-300");

interface KillEvent {
  ts_ns: number;
  tripped: boolean;
  trigger: { code: string; desc: string } | null;
  note: string;
}
interface KillSnapshot {
  state: "armed" | "tripped";
  trigger: { code: string; desc: string } | null;
  events: KillEvent[];
  last_drill: { duration_ms: number | null; passed: boolean | null } | null;
  drills_passed: number;
  drills_total: number;
  escalation: string[];
  thresholds: Record<string, number>;
}
interface ProdState {
  generated_ns: number;
  session: { venue: string; pair: string; bars: number; mode: string };
  kill: KillSnapshot;
  pretrade: { checked: number; accepted: number; rejected: number; by_code: Record<string, number> };
  ratelimit: Array<{ class: string; usable: number; cap: number; granted: number; denied: number }>;
  watchdog: { staleness_events: number; resnapshot_events: number; feeds: Array<{ feed: string; age_ms: number; stale: boolean }>; feeds_tracked: number };
  latency: Array<{ label: string; n: number; p50_us: number | null; p95_us: number | null; p99_us: number | null }>;
  recon: { passes: number; drift_total: number; clean: boolean; phantoms: number; orphans: number; drifts: Array<{ code: string; severity: string }> };
  secrets: Array<{ venue: string; scopes: string; withdrawal_scope: boolean; ip_allowlisted: boolean; rotation: string }>;
  policy: {
    neutral_fallback: string;
    effective: string;
    versions: Array<{ id: string; hash: string; windows: number; mean_pnl: number }>;
    pins: Array<{ pair: string; version: string }>;
    walk_forward: Array<{ pair: string; streak: number; promotable: boolean; history: Array<{ window: string; pass: boolean }> }>;
    canary: { state: string; pair: string; realized_pnl: number; markout_samples: number };
  };
  drift: { rows: Array<{ metric: string; n: number; predicted: number; realized: number; divergence: number }>; verdict: string };
  shadow: Array<{ pair: string; bars: number; predicted_fills: number; predicted_net: number; conservative_fills: number; conservative_net: number; fill_ratio: number; verdict: string }>;
  fees: { tiers: Array<{ venue: string; tier: string; maker_bps: number; taker_bps: number }>; pins: Array<{ venue: string; pair: string; tier: string }>; roundtrip_maker_bps: number };
  attribution: {
    day: string;
    rows: Array<{ pair: string; fills: number; spread: number; inventory: number; fees: number; rebates: number; funding: number; net: number }>;
    totals: { spread: number; inventory: number; fees: number; rebates: number; funding: number; net: number };
  };
  compliance: {
    rows: Array<{ pair: string; placed: number; canceled: number; fills: number; q2t: number; median_lifetime_ms: number; stp_hits: number; fill_size_ratio: number }>;
    violations: Array<{ pair: string; code: string; detail: string }>;
  };
  alerts: Array<{ ts_ns: number; key: string; severity: string; message: string; suppressed: number }>;
  audit_tail: string[];
  circuit: Array<{ venue: string; state: string }>;
  wal: { lines: number; path: string };
  readiness: Array<{ item: string; layer: string; priority: string; status: string; detail: string }>;
}
interface ProdResponse {
  ready: boolean;
  reason?: string;
  state?: ProdState;
  wal?: { lines: number; bytes: number | null; first: string | null; last: string | null };
}

const statusChip = (status: string) =>
  status === "implemented"
    ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
    : status === "partial"
      ? "bg-amber-500/15 text-amber-300 border-amber-500/30"
      : status === "external"
        ? "bg-sky-500/15 text-sky-300 border-sky-500/30"
        : "bg-neutral-700/40 text-neutral-400 border-neutral-600/40";

const priorityChip = (p: string) =>
  p === "P0" ? "bg-rose-500/15 text-rose-300 border-rose-500/30" : p === "P1" ? "bg-amber-500/15 text-amber-300 border-amber-500/30" : "bg-neutral-600/30 text-neutral-300 border-neutral-500/30";

export function ProductionPanel() {
  const [data, setData] = useState<ProdResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const load = () =>
      fetch("/api/production", { cache: "no-store" })
        .then((r) => r.json())
        .then((d: ProdResponse) => alive && setData(d))
        .catch((e) => alive && setErr(String(e)));
    load();
    const iv = setInterval(load, 15_000);
    return () => {
      alive = false;
      clearInterval(iv);
    };
  }, []);

  if (err) {
    return (
      <div className="rounded border border-rose-500/30 bg-rose-500/10 p-3 font-mono text-xs text-rose-300">
        production api error: {err}
      </div>
    );
  }
  if (!data) {
    return <div className="rounded border border-neutral-800 bg-neutral-900/50 p-3 font-mono text-xs text-neutral-500">production state loading…</div>;
  }
  if (!data.ready || !data.state) {
    return (
      <div className="rounded border border-amber-500/30 bg-amber-500/10 p-3 font-mono text-xs text-amber-300">
        {data.reason}
      </div>
    );
  }
  const s = data.state;
  const kill = s.kill;
  const tripped = kill.state === "tripped";

  return (
    <div className="min-w-0 space-y-3">
      {/* ============ SESSION + KILL ============ */}
      <Panel
        title="production session"
        right={<span className="font-mono text-[10px] text-neutral-500">{s.session.mode} mode · {s.session.venue} {s.session.pair} · {s.session.bars} bars</span>}
      >
        <div className="grid grid-cols-2 gap-1.5 md:grid-cols-4 lg:grid-cols-7">
          <div className={`col-span-2 rounded border p-2 ${tripped ? "border-rose-500/50 bg-rose-500/10" : "border-emerald-500/40 bg-emerald-500/10"}`}>
            <div className="flex items-center gap-2">
              {tripped ? <Siren className="h-4 w-4 text-rose-400" /> : <ShieldCheck className="h-4 w-4 text-emerald-400" />}
              <div>
                <div className={`font-mono text-sm font-bold ${tripped ? "text-rose-300" : "text-emerald-300"}`}>
                  KILL SWITCH: {kill.state.toUpperCase()}
                </div>
                <div className="font-mono text-[10px] text-neutral-400">
                  {kill.trigger ? `${kill.trigger.code} — ${kill.trigger.desc}` : "no trigger · quoting allowed"}
                </div>
              </div>
            </div>
          </div>
          <StatChip label="drills" value={`${kill.drills_passed}/${kill.drills_total}`} tone={kill.drills_passed === kill.drills_total && kill.drills_total > 0 ? "pos" : "warn"} sub={kill.last_drill?.duration_ms != null ? `last ${kill.last_drill.duration_ms}ms vs 5000ms` : "not run"} />
          <StatChip label="drawdown limit" value={fmt(kill.thresholds?.drawdown_limit, 0)} sub="quote units" />
          <StatChip label="vol spike ×" value={fmt(kill.thresholds?.vol_spike_mult, 1)} sub="sigma vs baseline" />
          <StatChip label="feed budget" value={`${kill.thresholds?.max_feed_age_ms ?? "—"}ms`} sub="staleness pull" />
          <StatChip label="markout floor" value={fmt(kill.thresholds?.markout_floor_bps, 1)} sub="bps rolling" />
        </div>
        <div className="mt-2 grid gap-2 md:grid-cols-2">
          <div>
            <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-neutral-500">escalation ladder (on trip)</div>
            <ol className="space-y-0.5">
              {kill.escalation.map((e, i) => (
                <li key={i} className="font-mono text-[10px] text-neutral-300">
                  <span className="mr-1 text-rose-400">{i + 1}.</span>
                  {e}
                </li>
              ))}
            </ol>
          </div>
          <div>
            <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-neutral-500">recent kill events</div>
            <div className="max-h-24 space-y-0.5 overflow-y-auto">
              {kill.events.slice(0, 8).map((e, i) => (
                <div key={i} className="font-mono text-[10px]">
                  <span className={e.tripped ? "text-rose-400" : "text-emerald-400"}>{e.tripped ? "TRIP" : "CLR "}</span>{" "}
                  <span className="text-neutral-300">{e.trigger?.code ?? "—"} {e.note}</span>
                </div>
              ))}
              {kill.events.length === 0 && <div className="font-mono text-[10px] text-neutral-600">clean session — no trips</div>}
            </div>
          </div>
        </div>
      </Panel>

      {/* ============ EXECUTION LAYER ============ */}
      <Panel title="execution layer" right={<span className="font-mono text-[10px] text-neutral-500">gate · governor · watchdog · latency · recon</span>}>
        <div className="grid gap-3 lg:grid-cols-2">
          {/* pre-trade */}
          <div>
            <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-neutral-500">
              <Gauge className="h-3 w-3" /> pre-trade gate (fail-closed)
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              <StatChip label="checked" value={String(s.pretrade.checked)} />
              <StatChip label="accepted" value={String(s.pretrade.accepted)} tone="pos" />
              <StatChip label="rejected" value={String(s.pretrade.rejected)} tone={s.pretrade.rejected > 0 ? "warn" : "neutral"} />
            </div>
            <div className="mt-1 flex flex-wrap gap-1">
              {Object.entries(s.pretrade.by_code).map(([code, n]) => (
                <span key={code} className="rounded border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9px] text-amber-300">
                  {code}: {n}
                </span>
              ))}
              {Object.keys(s.pretrade.by_code).length === 0 && <span className="font-mono text-[9px] text-neutral-600">no rejections</span>}
            </div>
          </div>
          {/* watchdog + latency */}
          <div>
            <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-neutral-500">
              <Radar className="h-3 w-3" /> feed watchdog + latency
            </div>
            <div className="grid grid-cols-2 gap-1.5 md:grid-cols-4">
              <StatChip label="staleness" value={String(s.watchdog.staleness_events)} tone={s.watchdog.staleness_events > 0 ? "warn" : "neutral"} sub="pull-quote events" />
              <StatChip label="seq gaps" value={String(s.watchdog.resnapshot_events)} tone={s.watchdog.resnapshot_events > 0 ? "warn" : "neutral"} sub="resnapshots" />
              <StatChip label="tick→quote" value={s.latency[0]?.p50_us != null ? `${fmt(s.latency[0].p50_us, 0)}µs` : "—"} sub={`p99 ${s.latency[0]?.p99_us != null ? `${fmt(s.latency[0].p99_us, 0)}µs` : "—"}`} />
              <StatChip label="quote→ack" value={s.latency[1]?.p50_us != null ? `${fmt(s.latency[1].p50_us, 0)}µs` : "—"} sub={`p99 ${s.latency[1]?.p99_us != null ? `${fmt(s.latency[1].p99_us, 0)}µs` : "—"}`} />
            </div>
            <div className="mt-1 space-y-0.5">
              {s.watchdog.feeds.map((f) => (
                <div key={f.feed} className="flex items-center justify-between font-mono text-[10px]">
                  <span className="text-neutral-300">{f.feed}</span>
                  <span className={f.stale ? "text-rose-400" : "text-emerald-400"}>{f.stale ? "STALE — quotes pulled" : `fresh · ${f.age_ms}ms`}</span>
                </div>
              ))}
            </div>
          </div>
          {/* rate governor */}
          <div className="lg:col-span-2">
            <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-neutral-500">rate-limit governor ({s.session.venue}) — cancels outrank orders when budget is low</div>
            <div className="grid gap-1.5 md:grid-cols-3 lg:grid-cols-6">
              {s.ratelimit.map((r) => {
                const pct = r.cap > 0 ? Math.min(100, (r.usable / r.cap) * 100) : 0;
                const isCancel = r.class === "cancel" || r.class === "cancel_all";
                return (
                  <div key={r.class} className="rounded border border-neutral-800 bg-neutral-900/50 p-1.5">
                    <div className="flex items-baseline justify-between">
                      <span className={`font-mono text-[10px] ${isCancel ? "text-emerald-300" : "text-neutral-300"}`}>{r.class}</span>
                      <span className="font-mono text-[9px] text-neutral-500">{r.granted}/{r.denied}</span>
                    </div>
                    <div className="mt-1 h-1.5 overflow-hidden rounded bg-neutral-800">
                      <div className={`h-full ${isCancel ? "bg-emerald-500" : pct < 25 ? "bg-rose-500" : "bg-sky-500"}`} style={{ width: `${pct}%` }} />
                    </div>
                    <div className="mt-0.5 font-mono text-[9px] text-neutral-500">{fmt(r.usable, 0)} / {fmt(r.cap, 0)} tokens</div>
                  </div>
                );
              })}
            </div>
          </div>
          {/* recon */}
          <div className="lg:col-span-2">
            <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-neutral-500">reconciliation — local journal vs exchange truth</div>
            <div className="grid grid-cols-2 gap-1.5 md:grid-cols-5">
              <StatChip label="passes" value={String(s.recon.passes)} sub="continuous loop" />
              <StatChip label="drifts found" value={String(s.recon.drift_total)} tone={s.recon.drift_total > 0 ? "warn" : "pos"} />
              <StatChip label="phantoms" value={String(s.recon.phantoms)} tone={s.recon.phantoms > 0 ? "neg" : "pos"} sub="mark canceled" />
              <StatChip label="orphans" value={String(s.recon.orphans)} tone={s.recon.orphans > 0 ? "neg" : "pos"} sub="cancel on venue" />
              <StatChip label="last pass" value={s.recon.clean ? "CLEAN" : "DRIFT"} tone={s.recon.clean ? "pos" : "neg"} sub={s.recon.drifts.map((d) => d.code).join(", ") || "no drift"} />
            </div>
          </div>
        </div>
      </Panel>

      {/* ============ SECURITY + POLICY ============ */}
      <Panel title="security & rl deployment safety" right={<span className="font-mono text-[10px] text-neutral-500">trade-only keys · registry · walk-forward · canary · drift</span>}>
        <div className="grid gap-3 lg:grid-cols-2">
          <div>
            <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-neutral-500">
              <KeyRound className="h-3 w-3" /> secrets vault
            </div>
            {s.secrets.map((c) => (
              <div key={c.venue} className="rounded border border-neutral-800 bg-neutral-900/50 p-2 font-mono text-[10px]">
                <div className="flex items-center justify-between">
                  <span className="text-neutral-200">{c.venue}</span>
                  <span className={c.rotation === "overdue" ? "text-rose-400" : c.rotation === "due" ? "text-amber-400" : "text-emerald-400"}>rotation: {c.rotation}</span>
                </div>
                <div className="mt-0.5 flex flex-wrap gap-1">
                  <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-1 text-emerald-300">scopes: {c.scopes}</span>
                  <span className={`rounded border px-1 ${c.withdrawal_scope ? "border-rose-500/40 bg-rose-500/10 text-rose-300" : "border-neutral-600/40 bg-neutral-800/40 text-neutral-400"}`}>
                    withdrawal: {c.withdrawal_scope ? "REFUSES TO BOOT" : "absent (correct)"}
                  </span>
                  <span className={`rounded border px-1 ${c.ip_allowlisted ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300" : "border-rose-500/40 bg-rose-500/10 text-rose-300"}`}>
                    IP allowlist: {c.ip_allowlisted ? "ok" : "missing — live entry blocked"}
                  </span>
                </div>
              </div>
            ))}
            <div className="mt-2 rounded border border-neutral-800 bg-neutral-900/50 p-2">
              <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-neutral-500">
                <Eye className="h-3 w-3" /> drift monitor (realized vs replayed)
              </div>
              {s.drift.rows.length === 0 && <div className="font-mono text-[10px] text-neutral-600">insufficient samples</div>}
              {s.drift.rows.map((r) => (
                <div key={r.metric} className="flex items-center justify-between font-mono text-[10px]">
                  <span className="text-neutral-300">{r.metric}</span>
                  <span>
                    <span className="text-sky-400">pred {fmt(r.predicted)}</span>{" "}
                    <span className="text-amber-400">real {fmt(r.realized)}</span>{" "}
                    <span className={r.divergence > 1.5 ? "text-rose-400" : r.divergence > 1.25 ? "text-amber-400" : "text-emerald-400"}>
                      {fmt(r.divergence, 2)}× (n={r.n})
                    </span>
                  </span>
                </div>
              ))}
              <div className="mt-1 font-mono text-[10px]">
                verdict:{" "}
                <span className={s.drift.verdict === "ok" ? "text-emerald-400" : s.drift.verdict === "warn" ? "text-amber-400" : "text-rose-400"}>
                  {s.drift.verdict === "pull_policy" ? "PULL POLICY — neutral ladder active" : s.drift.verdict}
                </span>
              </div>
            </div>
          </div>
          <div>
            <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-neutral-500">
              <FlaskConical className="h-3 w-3" /> policy registry + walk-forward gate
            </div>
            <div className="rounded border border-neutral-800 bg-neutral-900/50 p-2">
              <div className="grid grid-cols-2 gap-1.5 md:grid-cols-4">
                <StatChip label="effective" value={s.policy.effective} tone="accent" sub={`fallback: ${s.policy.neutral_fallback}`} />
                <StatChip label="versions" value={String(s.policy.versions.length)} sub={s.policy.versions.map((v) => v.id.replace("ppo-", "")).join(", ")} />
                <StatChip label="pinned pairs" value={String(s.policy.pins.length)} sub={s.policy.pins.map((p) => p.pair).join(", ")} />
                <StatChip label="canary" value={s.policy.canary.state} tone={s.policy.canary.state === "aborted" ? "neg" : s.policy.canary.state === "promoted" ? "pos" : "neutral"} sub={`${s.policy.canary.pair} · pnl ${fmt(s.policy.canary.realized_pnl, 1)}`} />
              </div>
              {s.policy.walk_forward.map((wf) => (
                <div key={wf.pair} className="mt-2">
                  <div className="flex items-center justify-between font-mono text-[10px]">
                    <span className="text-neutral-300">{wf.pair}</span>
                    <span className={wf.promotable ? "text-emerald-400" : "text-neutral-400"}>
                      streak {wf.streak}/3 {wf.promotable ? "— PROMOTABLE" : ""}
                    </span>
                  </div>
                  <div className="mt-0.5 flex gap-1">
                    {wf.history.map((h) => (
                      <span key={h.window} className={`rounded px-1 py-0.5 font-mono text-[9px] ${h.pass ? "bg-emerald-500/15 text-emerald-300" : "bg-rose-500/15 text-rose-300"}`} title={h.window}>
                        {h.pass ? "PASS" : "FAIL"}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
            {/* shadow */}
            <div className="mt-2 rounded border border-neutral-800 bg-neutral-900/50 p-2">
              <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-neutral-500">shadow mode — replay optimism measured</div>
              <table className="w-full font-mono text-[10px]">
                <thead>
                  <tr className="text-neutral-500">
                    <th className="text-left">pair</th>
                    <th className="text-right">pred fills</th>
                    <th className="text-right">cons fills</th>
                    <th className="text-right">ratio</th>
                    <th className="text-right">pred net</th>
                    <th className="text-right">cons net</th>
                    <th className="text-right">verdict</th>
                  </tr>
                </thead>
                <tbody>
                  {s.shadow.map((r) => (
                    <tr key={r.pair} className="border-t border-neutral-800/60">
                      <td className="py-0.5 text-neutral-200">{r.pair}</td>
                      <td className="text-right text-sky-300">{r.predicted_fills}</td>
                      <td className="text-right text-sky-300">{r.conservative_fills}</td>
                      <td className="text-right text-amber-300">{fmt(r.fill_ratio)}</td>
                      <td className={`text-right ${tone(r.predicted_net)}`}>{fmt(r.predicted_net, 1)}</td>
                      <td className={`text-right ${tone(r.conservative_net)}`}>{fmt(r.conservative_net, 1)}</td>
                      <td className={`text-right ${r.verdict === "CANARY_CANDIDATE" ? "text-emerald-400" : r.verdict === "SHADOW_FAIL" ? "text-rose-400" : "text-neutral-400"}`}>
                        {r.verdict}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </Panel>

      {/* ============ ECONOMICS ============ */}
      <Panel title="economics — attribution · fees · compliance" right={<span className="font-mono text-[10px] text-neutral-500">day {s.attribution.day}</span>}>
        <div className="grid gap-3 lg:grid-cols-3">
          {/* attribution */}
          <div className="lg:col-span-1">
            <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-neutral-500">
              <Coins className="h-3 w-3" /> PnL attribution
            </div>
            <div className="rounded border border-neutral-800 bg-neutral-900/50 p-2">
              {(() => {
                const t = s.attribution.totals;
                const rows = [
                  ["spread capture", t.spread],
                  ["inventory", t.inventory],
                  ["fees", -t.fees],
                  ["rebates", t.rebates],
                  ["funding", t.funding],
                ] as Array<[string, number]>;
                const maxAbs = Math.max(...rows.map(([, v]) => Math.abs(v)), 1);
                return (
                  <>
                    {rows.map(([label, v]) => (
                      <div key={label} className="flex items-center gap-1.5 py-0.5">
                        <span className="w-24 font-mono text-[10px] text-neutral-400">{label}</span>
                        <div className="relative h-2 flex-1 rounded bg-neutral-800">
                          <div className={`absolute top-0 h-full rounded ${v >= 0 ? "bg-emerald-500 left-1/2" : "bg-rose-500"}`} style={{ width: `${(Math.abs(v) / maxAbs) * 50}%`, ...(v >= 0 ? { left: "50%" } : { right: "50%", left: `${50 - (Math.abs(v) / maxAbs) * 50}%` }) }} />
                          <div className="absolute left-1/2 top-0 h-full w-px bg-neutral-600" />
                        </div>
                        <span className={`w-16 text-right font-mono text-[10px] ${tone(v)}`}>{fmt(v, 2)}</span>
                      </div>
                    ))}
                    <div className="mt-1 flex items-center justify-between border-t border-neutral-800 pt-1">
                      <span className="font-mono text-[10px] text-neutral-300">NET</span>
                      <span className={`font-mono text-xs font-bold ${tone(t.net)}`}>{fmt(t.net, 2)}</span>
                    </div>
                    {s.attribution.rows.map((r) => (
                      <div key={r.pair} className="mt-1 font-mono text-[9px] text-neutral-500">
                        {r.pair}: {r.fills} fills · spread {fmt(r.spread, 2)} · inv {fmt(r.inventory, 2)} · fees -{fmt(r.fees, 2)} → net {fmt(r.net, 2)}
                      </div>
                    ))}
                  </>
                );
              })()}
            </div>
          </div>
          {/* fees */}
          <div className="lg:col-span-1">
            <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-neutral-500">
              <Scale className="h-3 w-3" /> fee tiers (the six-tier study)
            </div>
            <div className="rounded border border-neutral-800 bg-neutral-900/50 p-2">
              <table className="w-full font-mono text-[10px]">
                <thead>
                  <tr className="text-neutral-500">
                    <th className="text-left">tier</th>
                    <th className="text-right">maker bps</th>
                    <th className="text-right">taker bps</th>
                    <th className="text-right">rt maker</th>
                  </tr>
                </thead>
                <tbody>
                  {s.fees.tiers.map((t) => {
                    const pinned = s.fees.pins.some((p) => p.tier === t.tier);
                    return (
                      <tr key={t.tier} className={`border-t border-neutral-800/60 ${pinned ? "bg-sky-500/10" : ""}`}>
                        <td className="py-0.5 text-neutral-200">
                          {t.tier} {pinned && <span className="text-sky-400">●</span>}
                        </td>
                        <td className="text-right text-neutral-300">{fmt(t.maker_bps, 2)}</td>
                        <td className="text-right text-neutral-500">{fmt(t.taker_bps, 2)}</td>
                        <td className={`text-right ${t.maker_bps * 2 <= 2 ? "text-emerald-400" : "text-neutral-400"}`}>{fmt(t.maker_bps * 2, 2)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              <div className="mt-1 font-mono text-[9px] text-neutral-500">● = pinned pair tier · round-trip maker on {s.session.pair}: {fmt(s.fees.roundtrip_maker_bps, 2)} bps</div>
            </div>
          </div>
          {/* compliance */}
          <div className="lg:col-span-1">
            <div className="mb-1 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-neutral-500">
              <ScrollText className="h-3 w-3" /> market conduct
            </div>
            <div className="rounded border border-neutral-800 bg-neutral-900/50 p-2">
              {s.compliance.rows.map((r) => (
                <div key={r.pair} className="font-mono text-[10px]">
                  <div className="flex justify-between text-neutral-300">
                    <span>{r.pair}</span>
                    <span>
                      placed {r.placed} · filled {r.fills} · Q2T{" "}
                      <span className={r.q2t > 10 ? "text-amber-400" : "text-emerald-400"}>{fmt(r.q2t, 1)}</span>
                    </span>
                  </div>
                  <div className="text-neutral-500">
                    median cancel life {r.median_lifetime_ms}ms · STP {r.stp_hits} · traded/displayed {fmt(r.fill_size_ratio, 3)}
                  </div>
                </div>
              ))}
              {s.compliance.violations.map((v, i) => (
                <div key={i} className="mt-1 rounded border border-amber-500/30 bg-amber-500/10 px-1.5 py-0.5 font-mono text-[9px] text-amber-300">
                  {v.code}: {v.detail} ({v.pair})
                </div>
              ))}
              {s.compliance.violations.length === 0 && <div className="mt-1 font-mono text-[9px] text-emerald-400">no conduct violations</div>}
            </div>
          </div>
        </div>
      </Panel>

      {/* ============ ALERTS + AUDIT + WAL ============ */}
      <Panel title="alerts · audit trail · order journal" right={<span className="font-mono text-[10px] text-neutral-500">{data.wal ? `WAL ${data.wal.lines} events (${data.wal.first} → ${data.wal.last})` : ""}</span>}>
        <div className="grid gap-3 lg:grid-cols-2">
          <div>
            <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-neutral-500">alert feed (deduped · escalated)</div>
            <div className="max-h-40 space-y-1 overflow-y-auto">
              {s.alerts.map((a, i) => (
                <div key={i} className={`rounded border px-1.5 py-1 font-mono text-[10px] ${a.severity === "critical" ? "border-rose-500/40 bg-rose-500/10 text-rose-300" : a.severity === "warn" ? "border-amber-500/30 bg-amber-500/10 text-amber-300" : "border-neutral-700 bg-neutral-900/60 text-neutral-300"}`}>
                  <span className="mr-1 font-bold">{a.severity.toUpperCase()}</span> {a.key}
                  <span className="ml-1 text-neutral-500">{a.message}{a.suppressed > 0 ? ` · ${a.suppressed} suppressed` : ""}</span>
                </div>
              ))}
              {s.alerts.length === 0 && <div className="font-mono text-[10px] text-neutral-600">no alerts</div>}
            </div>
          </div>
          <div>
            <div className="mb-1 font-mono text-[10px] uppercase tracking-wider text-neutral-500">audit trail (JSONL tail — replayable)</div>
            <div className="max-h-40 space-y-0.5 overflow-y-auto rounded border border-neutral-800 bg-neutral-950/60 p-1.5">
              {s.audit_tail.slice().reverse().map((l, i) => (
                <div key={i} className="font-mono text-[9px] text-neutral-400">
                  <span className="text-neutral-600">{l.slice(0, 60)}</span>
                </div>
              ))}
            </div>
            <div className="mt-1 flex flex-wrap gap-1">
              {s.circuit.map((c) => (
                <span key={c.venue} className={`rounded border px-1.5 py-0.5 font-mono text-[9px] ${c.state === "closed" ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300" : "border-rose-500/40 bg-rose-500/10 text-rose-300"}`}>
                  breaker {c.venue}: {c.state}
                </span>
              ))}
            </div>
          </div>
        </div>
      </Panel>

      {/* ============ READINESS CHECKLIST ============ */}
      <Panel title="production readiness checklist" right={<span className="font-mono text-[10px] text-neutral-500">implemented · partial · external · pending</span>}>
        <div className="space-y-1">
          {["P0", "P1", "P2"].map((p) => (
            <div key={p}>
              <div className="mb-0.5 flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-neutral-400">
                <ListChecks className="h-3 w-3" /> {p} {p === "P0" ? "— blocks any live order" : p === "P1" ? "— before scaling beyond canary" : "— durable 24/7 operation"}
              </div>
              <div className="grid gap-1 md:grid-cols-2">
                {s.readiness
                  .filter((r) => r.priority === p)
                  .map((r) => (
                    <div key={r.item} className="flex items-start justify-between gap-2 rounded border border-neutral-800 bg-neutral-900/50 px-2 py-1">
                      <div className="min-w-0">
                        <div className="truncate font-mono text-[10px] text-neutral-200">{r.item}</div>
                        <div className="truncate font-mono text-[9px] text-neutral-500" title={r.detail}>
                          {r.layer} — {r.detail}
                        </div>
                      </div>
                      <span className={`flex-none rounded border px-1.5 py-0.5 font-mono text-[9px] ${statusChip(r.status)}`}>{r.status}</span>
                    </div>
                  ))}
              </div>
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}
