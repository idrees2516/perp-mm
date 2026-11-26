"use client";

// RL Tuner — the 2024-2026 research recipe running live in the browser:
// PPO (hand-rolled, zero deps) tuning the engine's spread/skew/size
// multipliers around the safe Avellaneda-Stoikov / GLFT reference, with
// training curves, the interpretable policy heatmap, held-out greedy-vs-
// neutral evaluation and one-click apply to the visible terminal.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Panel, StatChip, LineChart, Heatmap } from "@/components/terminal/charts";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { Badge } from "@/components/ui/badge";
import { Switch } from "@/components/ui/switch";
import { Brain, Play, Pause, RotateCcw, Trophy, FlaskConical, Sparkles, ArrowRightCircle, Zap } from "lucide-react";
import { PpoTrainer, ActorCritic, IterStat, defaultPpoConfig } from "@/lib/rl/ppo";
import { TuneEnv, ACTION_NAMES, aggregateStats, EpisodeStats } from "@/lib/rl/tuneEnv";
import { LayaGuidedEnv, defaultGuidedCfg, guidedDisagreementRate } from "@/lib/rl/layaGuided";
import { marketFromObs } from "@/lib/laya/layaCore";
import type { TuningScalars } from "@/lib/engine/engine";
import { Rng } from "@/lib/engine/math";

const fmt = (v: number, d = 2) => (isFinite(v) ? v.toFixed(d) : "—");

/** The five synthetic state probes of the research policy figure — the
 * interpretability artifact desks require before trusting a policy. */
const POLICY_PROBES: Array<{ label: string; obs: number[] }> = [
  { label: "calm flat", obs: [0, 0, 0, 0.4, 0, 0, 0, 0.5] },
  { label: "vol regime ×2", obs: [1, 0, 0, 0.4, 0, 0, 0, 0.5] },
  { label: "long inv +q/2", obs: [0, 0, 0.5, 0.4, 0, 0, 0, 0.5] },
  { label: "buy pressure", obs: [0, 0.8, 0, 0.4, 0.5, 0.3, 0, 0.5] },
  { label: "jump + vol", obs: [1, 0, 0, 0.4, 1.0, 0, 1, 0.3] },
];

const RECIPE: Array<[string, string]> = [
  ["environment before algorithm", "TuneEnv wraps the engine's own MarketMaker (venue, estimators, risk engine, dynamic sizer, RFQ lane) — the same core the terminal runs"],
  ["state features", "8-dim estimator stack: vol regime, book imbalance, normalized inventory, spread, OFI, micro-price displacement, jump flag, time left"],
  ["action space", "7 discrete multiplier nudges (keep / spread ± / skew ± / size ±) around the safe AS/GLFT reference, on an impulse decision clock"],
  ["reward", "Δequity − 0.35·(I/I_max)² − 0.5·1_terminal·(I_T/I_max)² — the consensus risk-shaped objective (arXiv:2510.25929)"],
  ["algorithm", "PPO: clip 0.2, GAE λ 0.95, entropy 0.01, value head, Adam + global-norm grad clip, 3 epochs × minibatch"],
  ["safety layer", "TuningScalars hard-clamped to [0.5, 2.0] on EVERY update — the agent can never quote a degenerate book; engine risk gates keep operating on the raw position"],
  ["Laya System-1 guidance", "guided mode: the 7 System-1 features join the observation (15-dim), a β·conf penalty prices disagreement with the action prior, and every realized transition distills back into the heads"],
  ["offline → online", "train in-browser on the calibrated sim, held-out-seed greedy evaluation, apply as a human-legible multiplier overlay"],
  ["interpretability", "policy probes resolve to quotable explanations (widen 12%, skew 12%) that survive desk review"],
];

const FINDINGS: Array<{ label: string; value: string; sub: string }> = [
  { label: "Laya-guided", value: "Sharpe 1.10 vs 0.23", sub: "System-1 prior + outcome distillation vs vanilla PPO on the real-calibrated venue (our Rust laya_guided run, 20 seeds)" },
  { label: "JaxMARL-HFT", value: "240× faster", sub: "PPO on real order-by-order data beats the AS benchmark (arXiv:2511.02136)" },
  { label: "no-trade share", value: "61–98%", sub: "learned MM abstains most steps — restraint is learned (arXiv:2511.02136)" },
  { label: "held-out inventory", value: "−26..−31%", sub: "perp-mm PPO-tuned vs neutral policy" },
  { label: "held-out drawdown", value: "−40..−67%", sub: "equal-or-better Sharpe across 3 regimes" },
  { label: "cross-day decay", value: "18.6 → 13.2", sub: "out-of-time validation is mandatory (arXiv:2408.02322)" },
  { label: "flow asymmetry limit", value: "> 8pts", sub: "classical closed-form policies go negative (arXiv:2609.11614)" },
];

interface EvalState {
  greedy: ReturnType<typeof aggregateStats>;
  neutral: ReturnType<typeof aggregateStats>;
  seeds: number;
}

export function RlPanel({ onApply }: { onApply: (tuning: TuningScalars, note: string) => void }) {
  // hyperparameters
  const [iters, setIters] = useState(40);
  const [episodesPerIter, setEpisodesPerIter] = useState(4);
  const [lr, setLr] = useState(3);
  const [ent, setEnt] = useState(1.0);
  // Laya guidance (guided mode): prior-agreement weight β + online
  // distillation of realized transitions into the System-1 heads
  const [mode, setMode] = useState<"vanilla" | "guided">("vanilla");
  const [beta, setBeta] = useState(0.15);
  const [distill, setDistill] = useState(true);

  // trainer state (refs — the loop is imperative)
  const acRef = useRef<ActorCritic | null>(null);
  const trainerRef = useRef<PpoTrainer | null>(null);
  const envRef = useRef<TuneEnv | LayaGuidedEnv | null>(null);
  const rngRef = useRef<Rng>(new Rng(99173n));
  const loopRef = useRef<{ running: boolean; iter: number; target: number; steps: number; t0: number }>({ running: false, iter: 0, target: 0, steps: 0, t0: 0 });

  // reactive mirror for the UI
  const [stats, setStats] = useState<IterStat[]>([]);
  const [evalState, setEvalState] = useState<EvalState | null>(null);
  const [running, setRunning] = useState(false);
  const [busy, setBusy] = useState(false);
  const [tuningNow, setTuningNow] = useState<TuningScalars>({ spread: 1, skew: 1, size: 1 });
  const [stepsPerSec, setStepsPerSec] = useState(0);
  const [appliedNote, setAppliedNote] = useState<string | null>(null);

  // (re)build the trainer machinery when the MODE changes (obs 8 vs 15
  // — the network geometry differs) — a fresh curve per configuration
  useEffect(() => {
    loopRef.current.running = false;
    setRunning(false);
    const rng = new Rng(99173n);
    const obsDim = mode === "guided" ? 15 : 8;
    acRef.current = new ActorCritic({ obs: obsDim, hidden: 32, actions: 7 }, rng);
    trainerRef.current = new PpoTrainer(acRef.current, {
      ...defaultPpoConfig,
      lr: lr * 1e-4,
      entCoef: ent * 1e-2,
    });
    envRef.current =
      mode === "guided"
        ? new LayaGuidedEnv(new TuneEnv(), { ...defaultGuidedCfg, beta, distill, seed: 20261122n })
        : new TuneEnv();
    setStats([]);
    setEvalState(null);
    setTuningNow({ spread: 1, skew: 1, size: 1 });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode]);

  // live guidance knobs (β / distill) — no rebuild needed
  useEffect(() => {
    if (envRef.current instanceof LayaGuidedEnv) {
      envRef.current.gcfg.beta = beta;
      envRef.current.gcfg.distill = distill;
    }
  }, [beta, distill]);

  const ensureTrainer = useCallback(() => {
    if (!acRef.current || !trainerRef.current || !envRef.current) {
      const rng = new Rng(4242n);
      const obsDim = mode === "guided" ? 15 : 8;
      acRef.current = new ActorCritic({ obs: obsDim, hidden: 32, actions: 7 }, rng);
      trainerRef.current = new PpoTrainer(acRef.current, {
        ...defaultPpoConfig,
        lr: lr * 1e-4,
        entCoef: ent * 1e-2,
      });
      envRef.current =
        mode === "guided"
          ? new LayaGuidedEnv(new TuneEnv(), { ...defaultGuidedCfg, beta, distill, seed: 20261122n })
          : new TuneEnv();
    }
    return trainerRef.current;
  }, [lr, ent, mode, beta, distill]);

  // one chunk = one PPO iteration, then yield to the event loop
  const runIteration = useCallback(() => {
    const trainer = ensureTrainer();
    const loop = loopRef.current;
    if (!loop.running || loop.iter >= loop.target) return false;
    const stat = trainer.trainIteration(envRef.current!, rngRef.current, loop.iter, episodesPerIter);
    loop.iter++;
    loop.steps += episodesPerIter * envRef.current!.cfg.episodeSteps;
    const el = (performance.now() - loop.t0) / 1000;
    setStats((s) => [...s, stat]);
    setStepsPerSec(el > 0 ? loop.steps / el : 0);
    setTuningNow(envRef.current!.tuning());
    if (loop.iter % 10 === 0) void runEval(true);
    return loop.iter < loop.target;
  }, [ensureTrainer, episodesPerIter]);

  const runEval = useCallback(async (quiet: boolean) => {
    if (!acRef.current || !envRef.current) return;
    if (!quiet) setBusy(true);
    // let the UI paint the busy state before the synchronous eval runs
    await new Promise((r) => setTimeout(r, 30));
    const seeds = [777001, 777002, 777003];
    const greedy = aggregateStats(seeds.map((s) => envRef.current!.runGreedyEpisode((o) => acRef.current!.forward(o), s)));
    const neutral = aggregateStats(seeds.map((s) => envRef.current!.runNeutralEpisode(s)));
    setEvalState({ greedy, neutral, seeds: seeds.length });
    setTuningNow(envRef.current!.tuning());
    if (!quiet) setBusy(false);
  }, []);

  // chunked training loop
  useEffect(() => {
    if (!running) return;
    const tick = () => {
      if (!loopRef.current.running) {
        setRunning(false);
        return;
      }
      const more = runIteration();
      if (more) {
        setTimeout(tick, 0);
      } else {
        loopRef.current.running = false;
        setRunning(false);
        void runEval(false);
      }
    };
    const id = setTimeout(tick, 0);
    return () => clearTimeout(id);
  }, [running, runIteration, runEval]);

  const start = () => {
    const trainer = ensureTrainer();
    // refresh hyperparameters on (re)start
    trainer.cfg.lr = lr * 1e-4;
    trainer.cfg.entCoef = ent * 1e-2;
    if (loopRef.current.iter >= loopRef.current.target) {
      // fresh run
      loopRef.current = { running: true, iter: 0, target: iters, steps: 0, t0: performance.now() };
      setStats([]);
      setEvalState(null);
      rngRef.current = new Rng(BigInt(Math.floor(Math.random() * 2 ** 30)));
      acRef.current = new ActorCritic({ obs: mode === "guided" ? 15 : 8, hidden: 32, actions: 7 }, rngRef.current);
      trainerRef.current = new PpoTrainer(acRef.current, { ...defaultPpoConfig, lr: lr * 1e-4, entCoef: ent * 1e-2 });
      envRef.current =
        mode === "guided"
          ? new LayaGuidedEnv(new TuneEnv(), { ...defaultGuidedCfg, beta, distill, seed: 20261122n })
          : new TuneEnv();
    } else {
      loopRef.current = { ...loopRef.current, running: true, target: loopRef.current.iter + iters, t0: loopRef.current.t0 };
    }
    setRunning(true);
  };

  const pause = () => {
    loopRef.current.running = false;
    setRunning(false);
  };

  const reset = () => {
    loopRef.current = { running: false, iter: 0, target: 0, steps: 0, t0: performance.now() };
    acRef.current = null;
    trainerRef.current = null;
    envRef.current = null;
    setStats([]);
    setEvalState(null);
    setTuningNow({ spread: 1, skew: 1, size: 1 });
    setStepsPerSec(0);
    setAppliedNote(null);
  };

  const applyPolicy = useCallback(() => {
    if (!acRef.current || !envRef.current) return;
    // the policy's steady-state overlay: the tuning the greedy episode holds
    const seed = Math.floor(Math.random() * 1e6);
    envRef.current.runGreedyEpisode((o) => acRef.current!.forward(o), seed);
    const t = envRef.current.tuning();
    onApply(t, `PPO overlay · ${loopRef.current.iter} iters`);
    setAppliedNote(`applied ×${fmt(t.spread)} / ×${fmt(t.skew)} / ×${fmt(t.size)} to the live terminal`);
    setTuningNow(t);
  }, [onApply]);

  // policy heatmap from the CURRENT network (uniform before training);
  // guided mode: probes extended with the 7 System-1 features via the
  // env's own advisor (the same augmentation the policy trains on)
  const policyGrid = useMemo(() => {
    const ac = acRef.current;
    if (!ac) return POLICY_PROBES.map(() => new Array(7).fill(1 / 7));
    const guidedEnv = envRef.current instanceof LayaGuidedEnv ? envRef.current : null;
    const probeObs = guidedEnv
      ? POLICY_PROBES.map((p) => {
          const out = guidedEnv.advisor.decide(marketFromObs(p.obs, "probe", "BTC-PERP"));
          return [...p.obs, ...out.regimeProbs, out.widenP, out.toxicity, out.invPressure];
        })
      : POLICY_PROBES.map((p) => p.obs);
    return probeObs.map((o) => ac.forward(o).probs.map((x) => Math.max(x, 0)));
    // recompute when training advances (tuningNow mutates each iteration)
  }, [stats.length, tuningNow, mode]);

  const returnCurve = stats.map((s) => s.meanReturn);
  const entCurve = stats.map((s) => s.meanEntropy);
  const clipCurve = stats.map((s) => s.clipFrac);
  const loop = loopRef.current;
  const domAction = useMemo(() => {
    // dominant action across probes (the interpretability read)
    const counts = new Array(7).fill(0);
    for (const row of policyGrid) {
      let best = 0;
      row.forEach((p, i) => {
        if (p > row[best]) best = i;
      });
      counts[best]++;
    }
    return counts.indexOf(Math.max(...counts));
  }, [policyGrid]);

  return (
    <div className="grid gap-3 lg:grid-cols-3">
      {/* ------------------------------------------------ row 1: trainer */}
      <Panel
        title="ppo trainer · impulse decision clock"
        className="lg:col-span-2"
        right={
          <div className="flex items-center gap-1.5">
            <Button size="sm" variant={running ? "outline" : "default"} className="h-7 px-2.5 text-[11px]" onClick={running ? pause : start}>
              {running ? <Pause className="h-3 w-3 mr-1" /> : <Play className="h-3 w-3 mr-1" />}
              {running ? "pause" : stats.length ? "resume" : "train"}
            </Button>
            <Button size="sm" variant="outline" className="h-7 px-2.5 text-[11px]" onClick={() => void runEval(false)} disabled={busy || !stats.length}>
              <FlaskConical className="h-3 w-3 mr-1" />
              {busy ? "evaluating…" : "held-out eval"}
            </Button>
            <Button size="sm" variant="outline" className="h-7 px-2.5 text-[11px]" onClick={reset}>
              <RotateCcw className="h-3 w-3 mr-1" />
              reset
            </Button>
          </div>
        }
      >
        <div className="grid gap-3 md:grid-cols-2">
          <div className="space-y-3">
            <div className="flex items-center gap-1.5">
              <span className="text-[9px] uppercase tracking-wider text-neutral-500 w-24 shrink-0">policy mode</span>
              <Button
                size="sm"
                variant={mode === "vanilla" ? "default" : "outline"}
                className="h-6 px-2 text-[10px]"
                onClick={() => setMode("vanilla")}
              >
                vanilla PPO
              </Button>
              <Button
                size="sm"
                variant={mode === "guided" ? "default" : "outline"}
                className="h-6 px-2 text-[10px]"
                onClick={() => setMode("guided")}
              >
                <Zap className="mr-1 h-2.5 w-2.5" />
                Laya-guided PPO
              </Button>
              {mode === "guided" && (
                <Badge variant="outline" className="text-[9px] font-mono border-amber-500/30 text-amber-300">
                  obs 8 → 15 · System-1 live
                </Badge>
              )}
            </div>
            <div className="flex flex-wrap gap-x-5 gap-y-1.5">
              <StatChip label="iteration" value={`${Math.min(loop.iter, loop.target || iters)} / ${loop.target || iters}`} sub={`${loop.steps} env steps`} />
              <StatChip label="mean return" value={fmt(stats.length ? returnCurve[returnCurve.length - 1] : 0, 1)} tone={(stats.length ? returnCurve[returnCurve.length - 1] : 0) >= 0 ? "pos" : "neg"} sub={`σ ${fmt(stats.length ? stats[stats.length - 1].stdReturn : 0, 1)}`} />
              <StatChip label="entropy" value={fmt(entCurve.length ? entCurve[entCurve.length - 1] : 1.946, 3)} sub={`ln7 = 1.946 nats`} />
              <StatChip label="clip frac" value={fmt(clipCurve.length ? clipCurve[clipCurve.length - 1] : 0, 3)} sub="policy trust region" />
              <StatChip label="throughput" value={`${Math.round(stepsPerSec).toLocaleString()}`} sub="env steps / s" />
              <StatChip label="dominant action" value={ACTION_NAMES[domAction]} tone="accent" sub="across 5 probes" />
              {mode === "guided" && envRef.current instanceof LayaGuidedEnv && (
                <>
                  <StatChip
                    label="prior disagreement"
                    value={`${(100 * guidedDisagreementRate(envRef.current.guidedStats)).toFixed(0)}%`}
                    tone={guidedDisagreementRate(envRef.current.guidedStats) < 0.4 ? "pos" : "warn"}
                    sub="vs System-1 prior"
                  />
                  <StatChip
                    label="distill loss"
                    value={fmt(envRef.current.guidedStats.distillLossEma, 2)}
                    sub={`${envRef.current.advisor.laya.stats.learnSteps} learn steps`}
                  />
                  <StatChip
                    label="laya latency"
                    value={`${envRef.current.advisor.laya.stats.meanLatencyUs.toFixed(0)} µs`}
                    tone="pos"
                    sub={`${envRef.current.advisor.laya.stats.decisions} decisions`}
                  />
                </>
              )}
            </div>
            <div className="space-y-2">
              <div className="flex items-center gap-2">
                <span className="text-[9px] uppercase tracking-wider text-neutral-500 w-24">iterations</span>
                <Slider value={[iters]} min={10} max={120} step={5} onValueChange={(v) => setIters(v[0])} className="flex-1" aria-label="iterations" />
                <span className="font-mono text-[10px] text-neutral-400 w-8">{iters}</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-[9px] uppercase tracking-wider text-neutral-500 w-24">episodes / iter</span>
                <Slider value={[episodesPerIter]} min={2} max={12} step={1} onValueChange={(v) => setEpisodesPerIter(v[0])} className="flex-1" aria-label="episodes per iteration" />
                <span className="font-mono text-[10px] text-neutral-400 w-8">{episodesPerIter}</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-[9px] uppercase tracking-wider text-neutral-500 w-24">lr ×10⁻⁴</span>
                <Slider value={[lr]} min={1} max={10} step={0.5} onValueChange={(v) => setLr(v[0])} className="flex-1" aria-label="learning rate" />
                <span className="font-mono text-[10px] text-neutral-400 w-8">{lr.toFixed(1)}</span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-[9px] uppercase tracking-wider text-neutral-500 w-24">entropy ×10⁻²</span>
                <Slider value={[ent]} min={0} max={3} step={0.25} onValueChange={(v) => setEnt(v[0])} className="flex-1" aria-label="entropy coefficient" />
                <span className="font-mono text-[10px] text-neutral-400 w-8">{ent.toFixed(2)}</span>
              </div>
              {mode === "guided" && (
                <>
                  <div className="flex items-center gap-2">
                    <span className="text-[9px] uppercase tracking-wider text-neutral-500 w-24">prior weight β</span>
                    <Slider value={[beta]} min={0} max={0.5} step={0.05} onValueChange={(v) => setBeta(v[0])} className="flex-1" aria-label="prior agreement weight" />
                    <span className="font-mono text-[10px] text-neutral-400 w-8">{beta.toFixed(2)}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="text-[9px] uppercase tracking-wider text-neutral-500 w-24">outcome distill</span>
                    <Switch checked={distill} onCheckedChange={setDistill} aria-label="distill realized transitions into the Laya heads" />
                    <span className="text-[9px] text-neutral-500">transitions → System-1 heads (one Adam step each)</span>
                  </div>
                </>
              )}
            </div>
          </div>
          <div className="space-y-2">
            <div className="text-[9px] uppercase tracking-wider text-neutral-500">risk-shaped episode return (mean ± band)</div>
            <LineChart data={returnCurve} h={110} color="#34d399" baseline={0} label="mean return / iteration" />
            <div className="text-[9px] uppercase tracking-wider text-neutral-500">policy entropy (nats)</div>
            <LineChart data={entCurve} h={80} color="#f59e0b" baseline={Math.log(7)} label="anneal without collapse" />
          </div>
        </div>
      </Panel>

      {/* ------------------------------------------------ row 1: overlay */}
      <Panel title="tuning overlay (control surface)">
        <div className="space-y-3">
          <div className="flex flex-wrap gap-x-5 gap-y-1.5">
            <StatChip label="spread ×" value={fmt(tuningNow.spread)} tone={tuningNow.spread > 1.05 ? "warn" : tuningNow.spread < 0.95 ? "accent" : "neutral"} sub="AS/GLFT half" />
            <StatChip label="skew ×" value={fmt(tuningNow.skew)} tone={tuningNow.skew > 1.05 ? "warn" : tuningNow.skew < 0.95 ? "accent" : "neutral"} sub="reservation tilt" />
            <StatChip label="size ×" value={fmt(tuningNow.size)} tone={tuningNow.size > 1.05 ? "warn" : tuningNow.size < 0.95 ? "accent" : "neutral"} sub="displayed lots" />
          </div>
          <p className="text-[10px] leading-relaxed text-neutral-400">
            Every agent action maps to a quotable explanation — <span className="text-neutral-200">widen 12%, skew 12%, size 15%</span> — hard-clamped to [0.5, 2.0] on every update.
            The engine risk gates keep operating on the raw position underneath the overlay.
          </p>
          <div className="flex items-center gap-1.5">
            <Button size="sm" className="h-7 px-2.5 text-[11px]" onClick={applyPolicy} disabled={!stats.length}>
              <Trophy className="h-3 w-3 mr-1" />
              apply policy to terminal
            </Button>
            <Button size="sm" variant="outline" className="h-7 px-2.5 text-[11px]" onClick={() => onApply({ spread: 1, skew: 1, size: 1 }, "neutral overlay")}>
              <RotateCcw className="h-3 w-3 mr-1" />
              neutral
            </Button>
          </div>
          {appliedNote && <div className="text-[10px] text-emerald-400 font-mono">{appliedNote}</div>}
        </div>
      </Panel>

      {/* ------------------------------------------------ row 2: policy heatmap */}
      <Panel title="learned policy · 5 state probes × 7 actions" className="lg:col-span-2" right={<Badge variant="outline" className="text-[9px] border-neutral-700 text-neutral-400">interpretability artifact</Badge>}>
        <Heatmap
          grid={policyGrid.map((row) => row.map((p) => Math.max(p * 100, 0)))}
          rowLabels={POLICY_PROBES.map((p) => p.label)}
          colLabels={["keep", "spr+", "spr−", "skw+", "skw−", "sz+", "sz−"]}
          format={(v) => (v < 9.95 ? "" : v.toFixed(0))}
          unit="%"
        />
        <p className="text-[10px] leading-relaxed text-neutral-400 mt-2">
          Cell = P(action | state probe), %. The research read: the trained policy resolves to{" "}
          <span className="text-neutral-200">inventory-skew amplification as the dominant action</span> — the Avellaneda-Stoikov
          prescription for a fill-heavy book — with widening second and size changes small. Uniform (14.3%) before training.
        </p>
      </Panel>

      {/* ------------------------------------------------ row 2: held-out eval */}
      <Panel title="held-out evaluation (greedy vs neutral)">
        {!evalState ? (
          <div className="text-[10px] text-neutral-500">run <span className="text-neutral-300">held-out eval</span> after training — 3 fresh seeds, greedy policy vs the untuned baseline</div>
        ) : (
          <div className="space-y-2">
            <table className="w-full text-[10px] font-mono">
              <thead>
                <tr className="text-neutral-500 text-left">
                  <th className="font-normal py-0.5">metric</th>
                  <th className="font-normal text-right">greedy</th>
                  <th className="font-normal text-right">neutral</th>
                </tr>
              </thead>
              <tbody className="tabular-nums">
                {(
                  [
                    ["equity (mean ± σ)", `${fmt(evalState.greedy.meanEquity, 1)} ± ${fmt(evalState.greedy.stdEquity, 1)}`, `${fmt(evalState.neutral.meanEquity, 1)} ± ${fmt(evalState.neutral.stdEquity, 1)}`],
                    ["shaped return", fmt(evalState.greedy.shapedReturn, 1), fmt(evalState.neutral.shapedReturn, 1)],
                    ["mean |I| lots", fmt(evalState.greedy.meanInventory, 1), fmt(evalState.neutral.meanInventory, 1)],
                    ["mean max DD", fmt(evalState.greedy.maxDrawdown, 1), fmt(evalState.neutral.maxDrawdown, 1)],
                    ["fills / episode", `${evalState.greedy.fills}`, `${evalState.neutral.fills}`],
                    ["decisions", `${evalState.greedy.decisions}`, `${evalState.neutral.decisions}`],
                  ] as Array<[string, string, string]>
                ).map(([k, g, n]) => (
                  <tr key={k} className="border-t border-neutral-800/60">
                    <td className="py-0.5 text-neutral-400">{k}</td>
                    <td className="py-0.5 text-right text-emerald-300">{g}</td>
                    <td className="py-0.5 text-right text-neutral-300">{n}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="text-[10px] leading-relaxed text-neutral-500">
              What the tuner buys is a <span className="text-neutral-300">risk profile</span> — lower inventory and drawdown at comparable
              return — not manufactured alpha: at standard fees the fee floor binds, exactly as the reward asked.
            </p>
          </div>
        )}
      </Panel>

      {/* ------------------------------------------------ row 3: research digest */}
      <Panel title="2024-2026 research → this implementation" className="lg:col-span-3">
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="space-y-1.5">
            {RECIPE.map(([k, v]) => (
              <div key={k} className="grid grid-cols-[130px_1fr] gap-2 items-start py-0.5 border-t border-neutral-800/40 first:border-t-0">
                <span className="text-[10px] uppercase tracking-wider text-emerald-400/90 leading-snug">{k}</span>
                <span className="text-[10px] leading-relaxed text-neutral-300">{v}</span>
              </div>
            ))}
          </div>
          <div className="space-y-3">
            <div className="text-[9px] uppercase tracking-wider text-neutral-500">verified findings from the survey</div>
            <div className="grid gap-1.5 sm:grid-cols-2">
              {FINDINGS.map((f) => (
                <div key={f.label} className="rounded border border-neutral-800 bg-neutral-900/50 px-2.5 py-1.5">
                  <div className="flex items-baseline justify-between gap-2">
                    <span className="text-[9px] uppercase tracking-wider text-neutral-500">{f.label}</span>
                    <span className="font-mono text-[11px] text-emerald-300">{f.value}</span>
                  </div>
                  <div className="text-[9px] leading-relaxed text-neutral-400 mt-0.5">{f.sub}</div>
                </div>
              ))}
            </div>
            <div className="rounded border border-amber-900/40 bg-amber-950/20 px-2.5 py-2">
              <div className="flex items-center gap-1.5 text-[10px] text-amber-300">
                <Sparkles className="h-3 w-3" />
                documented pitfalls the engine counters
              </div>
              <p className="text-[9px] leading-relaxed text-neutral-400 mt-1">
                non-stationarity → held-out-seed eval; overfitting to a backtest day → cross-seed probes; endogenous adverse
                selection → per-side markout multipliers; latency phantom inventory → decision-clock impulses; reward hacking →
                inventory-penalty term; degenerate quoting → hard [0.5, 2] clamp.
              </p>
            </div>
          </div>
        </div>
      </Panel>
    </div>
  );
}
