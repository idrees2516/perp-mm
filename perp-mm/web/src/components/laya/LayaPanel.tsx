"use client";

// Laya · System-1 decision console — the open-weight System-1 decision
// model (convaiinnovations / NandhaKishorM, Apache-2.0) distilled into
// this stack, running LIVE in the browser: it reads the terminal's
// market state once per decision and answers the typed question set
// (regime / widen / lean / toxicity / inventory pressure / action
// prior) in a single forward pass with calibrated probabilities.
//
// What you can do here:
//   · watch the System-1 read the LIVE terminal state (2 µs passes)
//   · probe it with synthetic states (calm / vol / long inventory / …)
//   · distill it on a regime-switching tape and watch the reliability
//     diagram + per-head ECE sharpen (online distillation)
//   · see how its answers feed the RL policy (the wiring + the
//     measured four-way comparison from the Rust experiment)

import { useCallback, useMemo, useRef, useState } from "react";
import { Panel, StatChip } from "@/components/terminal/charts";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Brain, Play, RotateCcw, Zap, ArrowRightCircle, Gauge, FlaskConical, Network, ArrowDownUp } from "lucide-react";
import type { EngineSnapshot, TuningScalars } from "@/lib/engine/engine";
import { scaleTuning, NEUTRAL_TUNING } from "@/lib/engine/engine";
import { MarketAdvisor, marketFromObs, type MarketState, ACTION_LABELS, REGIME_LABELS, type AdvisorOut } from "@/lib/laya/layaCore";
import { Rng } from "@/lib/engine/math";

const fmt = (v: number, d = 2) => (isFinite(v) ? v.toFixed(d) : "—");
const vp = (v: number, d = 0) => (isFinite(v) ? `${(v * 100).toFixed(d)}%` : "—");
const clipObs = (v: number) => (isFinite(v) ? Math.max(-3, Math.min(3, v)) : 0);

/** The 8-dim estimator state from the live terminal (the TuneEnv recipe). */
function obsFromSnap(s: EngineSnapshot): number[] {
  const tick = 0.5;
  return [
    clipObs(s.micro.sigmaFast / 5e-4 - 1),
    clipObs(2 * s.micro.imbalance - 1),
    clipObs(s.position / 20),
    clipObs(s.book.spread / (tick * 10)),
    clipObs(s.micro.ofi / 20),
    clipObs((s.micro.microPrice - (s.book.bid + s.book.ask) / 2) / (tick * 5)),
    s.micro.jumpExceed ? 1 : 0,
    0.5,
  ];
}

const PROBES: Array<{ label: string; obs: number[] }> = [
  { label: "calm flat", obs: [0, 0, 0, 0.4, 0, 0, 0, 0.5] },
  { label: "vol regime ×2", obs: [2, 0, 0, 0.4, 0, 0, 0, 0.5] },
  { label: "long inventory", obs: [0, 0, 0.8, 0.4, 0, 0, 0, 0.5] },
  { label: "buy pressure", obs: [0, 0.8, 0, 0.4, 0.5, 0.3, 0, 0.5] },
  { label: "jump + vol", obs: [2, 0, 0, 0.4, 1.0, 0, 1, 0.3] },
];

/** The measured four-way comparison (Rust `laya_guided` example, real-
 * calibrated venue, 20 held-out seeds — data/laya/guided_eval.csv). */
const FOUR_WAY: Array<{ policy: string; equity: number; sharpe: number; maxDd: number; tone: string }> = [
  { policy: "neutral (1,1,1)", equity: 0.102, sharpe: 0.92, maxDd: 0.048, tone: "text-neutral-300" },
  { policy: "Laya-only (System-1)", equity: 0.209, sharpe: 1.10, maxDd: 0.057, tone: "text-amber-300" },
  { policy: "vanilla PPO", equity: 0.012, sharpe: 0.23, maxDd: 0.065, tone: "text-neutral-400" },
  { policy: "Laya-guided PPO", equity: 0.124, sharpe: 1.10, maxDd: 0.043, tone: "text-emerald-300" },
];

function ProbBar({ label, p, hi }: { label: string; p: number; hi: boolean }) {
  return (
    <div className="flex items-center gap-1.5">
      <span className={`w-14 shrink-0 text-[9px] font-mono ${hi ? "text-emerald-300" : "text-neutral-500"}`}>{label}</span>
      <div className="relative h-2 flex-1 rounded-sm bg-neutral-800 overflow-hidden">
        <div className="absolute inset-y-0 left-0 rounded-sm" style={{ width: `${Math.min(100, p * 100)}%`, background: hi ? "#34d399" : "#52525b" }} />
      </div>
      <span className={`w-8 shrink-0 text-right text-[9px] font-mono ${hi ? "text-emerald-300" : "text-neutral-500"}`}>{vp(p, 0)}</span>
    </div>
  );
}

function Gate({ on, label, p }: { on: boolean; label: string; p: number }) {
  return (
    <div className="rounded border border-neutral-800 bg-neutral-900/50 px-2 py-1">
      <div className="flex items-center justify-between gap-2">
        <span className="text-[9px] font-mono text-neutral-500">{label}</span>
        <span className={`text-[9px] font-mono ${on ? "text-amber-300" : "text-neutral-400"}`}>{on ? "YES" : "no"}</span>
      </div>
      <div className="mt-1 h-1.5 rounded bg-neutral-800 overflow-hidden">
        <div className="h-full" style={{ width: `${Math.min(100, p * 100)}%`, background: on ? "#f59e0b" : "#52525b" }} />
      </div>
    </div>
  );
}

function ReliabilityDiagram({ rel, ece }: { rel: Array<{ bin: number; conf: number; acc: number }>; ece: number }) {
  const w = 260;
  const h = 150;
  const x = (v: number) => 22 + v * (w - 34);
  const y = (v: number) => h - 16 - v * (h - 28);
  return (
    <svg viewBox={`0 0 ${w} ${h}`} className="w-full block">
      <rect x={22} y={y(1)} width={w - 34} height={y(0) - y(1)} fill="#0a0a0a" stroke="#27272a" strokeWidth={0.5} />
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke="#3f3f46" strokeWidth={0.7} strokeDasharray="3 3" />
      <text x={x(0.5)} y={y(1) - 3} textAnchor="middle" fill="#71717a" fontSize={8} fontFamily="monospace">
        perfect calibration
      </text>
      {/* bars: bin width ∝ confidence bucket */}
      {rel.map((r, i) => (
        <g key={i}>
          <rect
            x={x(i / 10) + 1}
            y={y(r.acc)}
            width={Math.max(1, (w - 34) / 10 - 3)}
            height={Math.max(0, y(0) - y(r.acc))}
            fill={Math.abs(r.acc - r.conf) < 0.1 ? "#34d39955" : "#f59e0b55"}
          />
          <circle cx={x(i / 10 + 0.05)} cy={y(r.conf)} r={1.6} fill="#e4e4e7" />
        </g>
      ))}
      <text x={4} y={y(0.5)} fill="#a1a1aa" fontSize={8} fontFamily="monospace" transform={`rotate(-90 10 ${y(0.5)})`} textAnchor="middle">
        accuracy
      </text>
      <text x={x(0.5)} y={h - 4} textAnchor="middle" fill="#71717a" fontSize={8} fontFamily="monospace">
        confidence · ECE {fmt(ece, 3)}
      </text>
    </svg>
  );
}

export function LayaPanel({
  snap,
  onApply,
}: {
  snap: EngineSnapshot | null;
  onApply: (tuning: TuningScalars, note: string) => void;
}) {
  const advisorRef = useRef<MarketAdvisor | null>(null);
  if (!advisorRef.current) advisorRef.current = new MarketAdvisor(20261122n);
  const advisor = advisorRef.current;

  const [probe, setProbe] = useState<number | null>(null);
  const [decTick, setDecTick] = useState(0);

  // ---- the live decision (single forward pass per render tick) ----
  const liveObs = useMemo(() => (snap ? obsFromSnap(snap) : PROBES[0].obs), [snap]);
  const obs = probe === null ? liveObs : PROBES[probe].obs;
  const state: MarketState = marketFromObs(obs, "terminal", "BTC-PERP");
  const out: AdvisorOut = useMemo(() => advisor.decide(state), [advisor, state, decTick]);
  const lines = advisor.describe(state, out);

  // ---- distillation demo state ----
  const [distill, setDistill] = useState<{ running: boolean; losses: number[]; regimeAcc: number; done: number }>({
    running: false,
    losses: [],
    regimeAcc: 0,
    done: 0,
  });

  /** Replay a regime-switching tape through learnFromTransition — the
   * honest demo of the online-distillation loop (labels come from the
   * realized next state, exactly like the RL env's step()). */
  const runTape = useCallback(
    (steps: number) => {
      setDistill((d) => ({ ...d, running: true }));
      // chunk so the UI paints
      const rng = new Rng(777n);
      let prev = marketFromObs([0, 0, 0, 0.4, 0, 0, 0, 1], "tape", "BTC-PERP");
      let regime = 0; // 0 calm, 1 chop, 2 trend, 3 jumpy
      let hold = 6;
      const losses: number[] = [];
      let done = 0;
      const tickFn = () => {
        const iters = Math.min(40, steps - done);
        for (let i = 0; i < iters; i++) {
          // regime-switching tape: persistence + occasional jumps
          if (--hold <= 0) {
            regime = [0, 1, 2, 3][Math.floor(rng.uniform() * 4)];
            hold = 4 + Math.floor(rng.uniform() * 10);
          }
          const sr = regime === 3 ? 1.8 + rng.uniform() * 0.4 : regime === 2 ? 0.5 : regime === 1 ? 0.2 : 0.0;
          const imb = regime === 2 ? 0.7 : 0;
          const jump = regime === 3 && rng.uniform() < 0.4;
          const next = marketFromObs([sr, imb, 0.1 * rng.uniform(), 0.4, regime === 3 ? 1.5 : 0.1, 0, jump ? 1 : 0, 1], "tape", "BTC-PERP");
          const action = Math.floor(rng.uniform() * 7);
          const reward = rng.uniform() * 0.02 - 0.01;
          advisor.learnFromTransition(prev, next, action, reward);
          prev = next;
          done++;
        }
        losses.push(advisor.laya.calib[0].accuracy());
        const acc = advisor.laya.calib[0].accuracy();
        setDistill({ running: done < steps, losses: [...losses.slice(-120)], regimeAcc: acc, done });
        if (done < steps) setTimeout(tickFn, 0);
      };
      setTimeout(tickFn, 0);
      setDecTick((t) => t + 1);
    },
    [advisor],
  );

  const resetHeads = useCallback(() => {
    advisorRef.current = new MarketAdvisor(20261122n + BigInt(Math.floor(Math.random() * 1000)));
    setDistill({ running: false, losses: [], regimeAcc: 0, done: 0 });
    setDecTick((t) => t + 1);
  }, []);

  const applyPrior = useCallback(() => {
    // map the System-1's suggested action to the tuning nudge (same
    // multipliers as the RL action space: keep / widen / tighten /
    // skew± / size±)
    const e: Array<[number, number, number]> = [
      [1, 1, 1],
      [1.12, 1, 1],
      [0.89, 1, 1],
      [1, 1.12, 1],
      [1, 0.89, 1],
      [1, 1, 1.15],
      [1, 1, 0.87],
    ];
    const [s, k, q] = e[out.action];
    onApply(scaleTuning(NEUTRAL_TUNING, s, k, q), `Laya System-1 prior · ${ACTION_LABELS[out.action]} (${vp(out.actionConf)} conf)`);
  }, [out, onApply]);

  const ls = advisor.laya.stats;
  const headRows = advisor.laya.questions().map((q, i) => ({
    id: q.id,
    kind: q.kind,
    tau: advisor.laya.calib[i].tau,
    acc: advisor.laya.calib[i].accuracy(),
    ece: advisor.laya.calib[i].ece(),
  }));

  return (
    <div className="grid gap-3 lg:grid-cols-3">
      {/* ================= decision console ================= */}
      <Panel
        title="System-1 decision console"
        className="lg:col-span-2"
        right={
          <div className="flex items-center gap-2">
            <Badge variant="outline" className="text-[9px] font-mono border-emerald-500/30 text-emerald-300">
              <Zap className="mr-1 h-2.5 w-2.5" />
              {fmt(out.latencyUs, 0)} µs · single pass
            </Badge>
            <Badge variant="outline" className="text-[9px] font-mono">
              {ls.decisions} decisions
            </Badge>
          </div>
        }
      >
        <div className="flex flex-wrap gap-1 mb-2">
          <Button
            size="sm"
            variant={probe === null ? "default" : "outline"}
            className="h-6 px-2 text-[10px]"
            onClick={() => setProbe(null)}
          >
            <Play className="mr-1 h-2.5 w-2.5" /> live terminal state
          </Button>
          {PROBES.map((p, i) => (
            <Button key={p.label} size="sm" variant={probe === i ? "default" : "outline"} className="h-6 px-2 text-[10px]" onClick={() => setProbe(i)}>
              {p.label}
            </Button>
          ))}
        </div>

        <div className="grid gap-2 sm:grid-cols-2">
          {/* regime choice head */}
          <div className="rounded border border-neutral-800 bg-neutral-900/50 p-2">
            <div className="flex justify-between font-mono text-[9px] mb-1.5">
              <span className="text-neutral-400">regime · choice head</span>
              <span className="text-emerald-300">{REGIME_LABELS[out.regime]}</span>
            </div>
            {REGIME_LABELS.map((l, i) => (
              <ProbBar key={l} label={l} p={out.regimeProbs[i] ?? 0} hi={i === out.regime} />
            ))}
          </div>

          {/* action choice head (the RL prior) */}
          <div className="rounded border border-neutral-800 bg-neutral-900/50 p-2">
            <div className="flex justify-between font-mono text-[9px] mb-1.5">
              <span className="text-neutral-400">action prior · choice head (7 RL actions)</span>
              <span className="text-amber-300">
                {ACTION_LABELS[out.action]} · {vp(out.actionConf)}
              </span>
            </div>
            {ACTION_LABELS.map((l, i) => (
              <ProbBar key={l} label={l} p={out.actionProbs[i] ?? 0} hi={i === out.action} />
            ))}
          </div>

          {/* bool gates */}
          <div className="rounded border border-neutral-800 bg-neutral-900/50 p-2">
            <div className="font-mono text-[9px] mb-1.5 text-neutral-400">typed gates · bool heads</div>
            <div className="grid grid-cols-2 gap-1.5">
              <Gate on={out.widen} label="widen quotes" p={out.widenP} />
              <Gate on={out.lean} label="lean passive" p={out.leanP} />
            </div>
          </div>

          {/* score heads */}
          <div className="rounded border border-neutral-800 bg-neutral-900/50 p-2">
            <div className="font-mono text-[9px] mb-1.5 text-neutral-400">typed scores · sigmoid heads</div>
            <ProbBar label="toxicity" p={out.toxicity} hi={out.toxicity > 0.5} />
            <ProbBar label="inv press" p={out.invPressure} hi={out.invPressure > 0.5} />
          </div>
        </div>

        <div className="mt-2 rounded border border-neutral-800 bg-black/40 p-2 font-mono text-[10px] leading-5 text-neutral-300">
          {lines.map((l, i) => (
            <div key={i} className={i === 3 ? "text-amber-300" : ""}>
              {l}
            </div>
          ))}
        </div>

        <div className="mt-2 flex items-center gap-2">
          <Button size="sm" className="h-7 text-[10px]" onClick={applyPrior}>
            <ArrowRightCircle className="mr-1 h-3 w-3" />
            apply prior to terminal
          </Button>
          <span className="text-[9px] text-neutral-500">
            the suggested action maps to the same spread/skew/size multipliers the RL policy controls
          </span>
        </div>
      </Panel>

      {/* ================= calibration ================= */}
      <Panel
        title="Heads · calibration"
        right={
          <div className="flex gap-1">
            <Button size="sm" variant="outline" className="h-6 px-2 text-[10px]" disabled={distill.running} onClick={() => runTape(400)}>
              <FlaskConical className="mr-1 h-2.5 w-2.5" /> distill 400 steps
            </Button>
            <Button size="sm" variant="outline" className="h-6 px-2 text-[10px]" onClick={resetHeads}>
              <RotateCcw className="mr-1 h-2.5 w-2.5" />
            </Button>
          </div>
        }
      >
        <ReliabilityDiagram rel={advisor.laya.calib[0].reliability()} ece={advisor.laya.calib[0].ece()} />
        <div className="mt-1 grid grid-cols-6 gap-1 font-mono text-[9px] text-neutral-500">
          <span>head</span>
          <span>τ</span>
          <span>acc</span>
          <span className="col-span-2">ECE</span>
          <span className="text-right">{distill.done} learned</span>
        </div>
        {headRows.map((h) => (
          <div key={h.id} className="grid grid-cols-6 gap-1 font-mono text-[9px] py-0.5 border-t border-neutral-800/60">
            <span className="text-neutral-300">{h.id}</span>
            <span className="text-neutral-400">{fmt(h.tau)}</span>
            <span className={h.acc > 0.7 ? "text-emerald-400" : "text-neutral-400"}>{fmt(h.acc)}</span>
            <span className={h.ece < 0.05 ? "text-emerald-400" : h.ece < 0.1 ? "text-amber-400" : "text-rose-400"}>{fmt(h.ece, 3)}</span>
            <span className="col-span-2 text-right text-neutral-500">{h.kind}</span>
          </div>
        ))}
        {distill.losses.length > 1 && (
          <div className="mt-1 font-mono text-[9px] text-neutral-500">
            tape distillation: loss EMA {fmt(distill.losses[distill.losses.length - 1], 3)} · regime accuracy {vp(distill.regimeAcc)} ·{" "}
            {distill.running ? "running…" : "done"}
          </div>
        )}
      </Panel>

      {/* ================= wiring into RL ================= */}
      <Panel
        title="Laya → RL wiring (crates/rl/src/guided.rs)"
        className="lg:col-span-2"
        right={<Badge variant="outline" className="text-[9px] font-mono border-amber-500/30 text-amber-300"><Network className="mr-1 h-2.5 w-2.5" />obs 8 → 15 · β prior · distill</Badge>}
      >
        <div className="grid gap-2 sm:grid-cols-3">
          <div className="rounded border border-neutral-800 bg-neutral-900/50 p-2">
            <div className="font-mono text-[9px] text-neutral-400 mb-1">1 · state augmentation</div>
            <p className="text-[10px] text-neutral-300 leading-4">
              The policy observation grows by the 7 System-1 features — regime probabilities, widen gate, toxicity,
              inventory pressure. The agent sees what the veteran sees, pre-compressed to calibrated probabilities.
            </p>
          </div>
          <div className="rounded border border-neutral-800 bg-neutral-900/50 p-2">
            <div className="font-mono text-[9px] text-neutral-400 mb-1">2 · prior agreement</div>
            <p className="text-[10px] text-neutral-300 leading-4">
              Reward gains β·conf·1[a = suggested]: contradicting a confident System-1 costs, unless outcomes prove it
              wrong — the sample-level KL-to-prior term.
            </p>
          </div>
          <div className="rounded border border-neutral-800 bg-neutral-900/50 p-2">
            <div className="font-mono text-[9px] text-neutral-400 mb-1">3 · outcome distillation</div>
            <p className="text-[10px] text-neutral-300 leading-4">
              Every realized transition distills hindsight labels back into the heads (inverse-nudge rule for actions) —
              the System-1 sharpens while the policy trains on top of it.
            </p>
          </div>
        </div>

        <div className="mt-2 rounded border border-neutral-800 bg-neutral-900/50 p-2">
          <div className="font-mono text-[9px] text-neutral-400 mb-1.5">
            measured on the real-calibrated venue (Rust <span className="text-neutral-300">laya_guided</span> · 20 held-out seeds ·
            Deribit-tape σ, real fees/funding)
          </div>
          <div className="grid grid-cols-4 gap-2">
            {FOUR_WAY.map((r) => (
              <div key={r.policy} className="rounded border border-neutral-800 bg-black/40 p-2">
                <div className={`font-mono text-[9px] ${r.tone}`}>{r.policy}</div>
                <div className="mt-1 grid grid-cols-3 gap-1 font-mono text-[10px]">
                  <StatChip label="eq" value={fmt(r.equity, 3)} tone={r.sharpe >= 1 ? "pos" : "neutral"} />
                  <StatChip label="sharpe" value={fmt(r.sharpe)} tone={r.sharpe >= 1 ? "pos" : "neutral"} />
                  <StatChip label="maxDD" value={fmt(r.maxDd, 3)} tone={r.maxDd <= 0.045 ? "pos" : "warn"} />
                </div>
              </div>
            ))}
          </div>
          <div className="mt-1.5 text-[9px] text-neutral-500 font-mono">
            Laya-guided PPO: Sharpe ×4.7 vs vanilla PPO, lowest max drawdown of all four · System-1 single-pass latency
            2.1 µs mean (36,365 decisions in the training run)
          </div>
        </div>
      </Panel>

      {/* ================= architecture ================= */}
      <Panel title="The core, distilled" right={<Gauge className="h-3 w-3 text-neutral-500" />}>
        <div className="space-y-1.5 font-mono text-[9px] text-neutral-400">
          <div className="flex justify-between">
            <span>source model</span>
            <span className="text-neutral-300">Laya · Apache-2.0 · convaiinnovations / NandhaKishorM</span>
          </div>
          <div className="flex justify-between">
            <span>family</span>
            <span className="text-neutral-300">System 1 (Kahneman) — non-generative</span>
          </div>
          <div className="flex justify-between">
            <span>pass</span>
            <span className="text-emerald-300">ONE forward pass · no decode loop</span>
          </div>
          <div className="flex justify-between">
            <span>encoder</span>
            <span className="text-neutral-300">numeric proj + hashed token bag → r (H1 24 → H 16)</span>
          </div>
          <div className="flex justify-between">
            <span>heads</span>
            <span className="text-neutral-300">choice softmax · score sigmoid · bool 2-way</span>
          </div>
          <div className="flex justify-between">
            <span>calibration</span>
            <span className="text-neutral-300">per-head τ + 10-bin reliability · ECE tracked</span>
          </div>
          <div className="flex justify-between">
            <span>router</span>
            <span className="text-neutral-300">schema→head · batch shares encodings</span>
          </div>
          <div className="flex justify-between">
            <span>training</span>
            <span className="text-neutral-300">online distillation · one Adam step / transition</span>
          </div>
          <div className="flex justify-between">
            <span>params</span>
            <span className="text-neutral-300">~10⁴ (0.4B in the original; the market core is small)</span>
          </div>
          <div className="flex justify-between">
            <span>parity</span>
            <span className="text-emerald-300">Rust crates/laya ↔ TS lib/laya/layaCore.ts</span>
          </div>
        </div>
        <div className="mt-2 border-t border-neutral-800 pt-2">
          <div className="font-mono text-[9px] text-neutral-500 mb-1">
            <ArrowDownUp className="mr-1 inline h-2.5 w-2.5" />
            why a System-1 model for market making
          </div>
          <p className="text-[10px] text-neutral-400 leading-4">
            The decision loop is typed and frequent — every decision clock tick asks a fixed set of small questions
            over a fixed state. That is exactly the regime where non-autoregressive decision models beat generative
            LLMs: microsecond latency, calibrated probabilities on every answer, and online distillation from
            realized outcomes instead of prompt engineering.
          </p>
        </div>
      </Panel>
    </div>
  );
}
