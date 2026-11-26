// The market-making tuning environment (port of the Rust rl::env::TuneEnv):
// a gym-style wrapper over the SAME MarketMaker engine the terminal runs —
// simulated venue, estimator stack, risk engine, dynamic sizer, strategies.
//
// The agent's decision clock is every `decisionEvery` engine steps
// (impulse-control style, not per-event — arXiv:2510.26438), acting on the
// engine's TuningScalars control surface.
//
// Observation (8 dims, clipped to [-3, 3]) — the estimator-stack features
// the 2024-26 literature flags as the state that matters: vol regime
// (sigma ratio), book imbalance, normalized inventory, spread, OFI,
// micro-price displacement, jump flag, time left.
//
// Action space: 7 discrete adjustments (keep / spread ±12% / skew ±12% /
// size ±15%) — multiplicative nudges around the safe AS/GLFT reference.
//
// Reward (the consensus 2025-26 objective): Δequity − ζ(I/I_max)² −
// η·1_terminal·(I_T/I_max)² — mark-to-market PnL with a quadratic
// inventory penalty and a terminal liquidation penalty (arXiv:2510.25929).

import { MarketMaker, TuningScalars, scaleTuning, NEUTRAL_TUNING } from "@/lib/engine/engine";
import { Rng } from "@/lib/engine/math";
import { microPrice } from "@/lib/engine/micro";
import type { Env } from "./ppo";

export const N_ACTIONS = 7;

export const ACTION_NAMES = ["keep", "spread +12%", "spread −11%", "skew +12%", "skew −11%", "size +15%", "size −13%"];

/** Action effects on (spread, skew, size): KEEP / widen / tighten / amplify / dampen / up / down. */
export function actionEffect(action: number): [number, number, number] {
  switch (action) {
    case 1: return [1.12, 1.0, 1.0];
    case 2: return [0.89, 1.0, 1.0];
    case 3: return [1.0, 1.12, 1.0];
    case 4: return [1.0, 0.89, 1.0];
    case 5: return [1.0, 1.0, 1.15];
    case 6: return [1.0, 1.0, 0.87];
    default: return [1.0, 1.0, 1.0];
  }
}

/** Inventory-penalty configuration for the reward (research defaults). */
export interface RewardCfg {
  /** Quadratic inventory penalty weight per decision step. */
  zeta: number;
  /** Terminal inventory penalty weight. */
  eta: number;
}

export const defaultRewardCfg: RewardCfg = { zeta: 0.35, eta: 0.5 };

export interface EpisodeStats {
  finalEquity: number;
  meanInventory: number;
  maxInventory: number;
  fills: number;
  maxDrawdown: number;
  decisions: number;
  /** Risk-shaped episode return (what the agent optimizes). */
  shapedReturn: number;
}

export interface TuneEnvConfig {
  episodeSteps: number;
  decisionEvery: number;
  strategy: "as" | "volsurf" | "ladder" | "micro" | "queue" | "static" | "hjb" | "optmm";
  reward: RewardCfg;
  /** Normalizing sigma for the vol-ratio observation. */
  sigmaRef: number;
}

export const defaultTuneEnvConfig: TuneEnvConfig = {
  episodeSteps: 360, // 6 simulated minutes at dt=1
  decisionEvery: 30, // one agent decision per 30 engine steps
  strategy: "volsurf",
  reward: { ...defaultRewardCfg },
  sigmaRef: 5e-4,
};

const clipObs = (v: number) => (isFinite(v) ? Math.max(-3, Math.min(3, v)) : 0);

/** The market-making tuning environment over the engine's own MarketMaker. */
export class TuneEnv implements Env {
  private mm: MarketMaker | null = null;
  private steps = 0;
  private decisions = 0;
  private lastEquity = 0;
  private episode = 0;
  private peakEq = 0;
  private shapedReturn = 0;

  constructor(public cfg: TuneEnvConfig = { ...defaultTuneEnvConfig }) {}

  obsDim(): number {
    return 8;
  }

  nActions(): number {
    return N_ACTIONS;
  }

  /** Current tuning scalars (observability + apply-to-terminal). */
  tuning(): TuningScalars {
    return this.mm ? { ...this.mm.tuning } : { ...NEUTRAL_TUNING };
  }

  private resetSeed(seed: number): number[] {
    this.episode++;
    const mm = new MarketMaker(seed);
    mm.strategy = this.cfg.strategy;
    this.mm = mm;
    this.lastEquity = mm.totalEquity();
    this.peakEq = this.lastEquity;
    this.steps = 0;
    this.decisions = 0;
    this.shapedReturn = 0;
    return this.observe();
  }

  reset(rng: Rng): number[] {
    // episode seeds are fresh randomness from the trainer's rng
    return this.resetSeed(Math.floor(rng.uniform() * 2 ** 31));
  }

  private observe(): number[] {
    const mm = this.mm;
    if (!mm) return new Array<number>(8).fill(0);
    const v = mm.venue;
    const tick = v.cfg.tickSize;
    const inv = v.position;
    const qMax = Math.max(mm.netDeltaLimit, 1);
    const mp = microPrice(v.top.bid, v.top.ask, v.top.bidSz, v.top.askSz);
    return [
      clipObs(mm.sigmaFast.value / Math.max(this.cfg.sigmaRef, 1e-9) - 1),
      clipObs(2 * (v.top.bidSz / Math.max(1, v.top.bidSz + v.top.askSz)) - 1),
      clipObs(inv / qMax),
      clipObs(v.spread / (tick * 10)),
      clipObs(mm.ofi.value / 20),
      clipObs((mp - v.mid) / (tick * 5)),
      mm.jumps.stat() > 3.5 ? 1 : 0,
      (this.cfg.episodeSteps - this.steps) / this.cfg.episodeSteps,
    ];
  }

  step(action: number, _rng: Rng): { obs: number[]; reward: number; done: boolean } {
    const mm = this.mm;
    if (!mm) return { obs: new Array<number>(8).fill(0), reward: 0, done: true };
    // 1) apply the action to the control surface (clamped inside)
    const [ds, dk, dq] = actionEffect(action);
    mm.tuning = scaleTuning(mm.tuning, ds, dk, dq);
    // 2) advance the decision window
    let invSqSum = 0;
    let invN = 0;
    for (let i = 0; i < this.cfg.decisionEvery; i++) {
      mm.step(1.0);
      const inv = mm.venue.position;
      invSqSum += inv * inv;
      invN++;
      if (mm.halted) break;
    }
    const equity = mm.totalEquity();
    const invNow = mm.venue.position;
    this.steps += this.cfg.decisionEvery;
    this.decisions++;
    this.peakEq = Math.max(this.peakEq, equity);
    const done = this.steps >= this.cfg.episodeSteps;
    // 3) reward: risk-adjusted PnL (quadratic inventory penalty)
    const dEq = equity - this.lastEquity;
    this.lastEquity = equity;
    this.shapedReturn += dEq;
    const qMax = Math.max(mm.netDeltaLimit, 1);
    const meanInvSq = invSqSum / Math.max(invN, 1) / (qMax * qMax);
    const terminal = done ? this.cfg.reward.eta * Math.pow(invNow / qMax, 2) : 0;
    const reward = dEq - this.cfg.reward.zeta * meanInvSq - terminal;
    return { obs: this.observe(), reward, done };
  }

  /** Episode diagnostics at the current state. */
  stats(): EpisodeStats {
    const mm = this.mm;
    return {
      finalEquity: mm ? mm.totalEquity() : 0,
      meanInventory: mm ? Math.abs(mm.venue.position) : 0,
      maxInventory: mm ? Math.abs(mm.venue.position) : 0,
      fills: mm ? mm.fillCount : 0,
      maxDrawdown: mm ? Math.max(this.peakEq - mm.totalEquity(), 0) : 0,
      decisions: this.decisions,
      shapedReturn: this.shapedReturn,
    };
  }

  /** Greedy (argmax) episode runner for evaluation. */
  runGreedyEpisode(acForward: (obs: number[]) => { probs: number[] }, seed: number): EpisodeStats {
    const rng = new Rng(BigInt(seed) ^ 0xa5a5n);
    let obs = this.resetSeed(seed);
    for (;;) {
      const f = acForward(obs);
      let best = 0;
      for (let i = 1; i < f.probs.length; i++) if (f.probs[i] > f.probs[best]) best = i;
      const { obs: nobs, done } = this.step(best, rng);
      obs = nobs;
      if (done) break;
    }
    return this.stats();
  }

  /** Neutral-policy episode (tuning = 1,1,1) for baseline comparison. */
  runNeutralEpisode(seed: number): EpisodeStats {
    const rng = new Rng(BigInt(seed) ^ 0xa5a5n);
    let obs = this.resetSeed(seed);
    for (;;) {
      const { obs: nobs, done } = this.step(0, rng);
      obs = nobs;
      if (done) break;
    }
    return this.stats();
  }
}

/** Mean/std over an array. */
export function meanStd(xs: number[]): { mean: number; std: number } {
  if (!xs.length) return { mean: 0, std: 0 };
  const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
  const std = Math.sqrt(xs.reduce((a, x) => a + (x - mean) * (x - mean), 0) / xs.length);
  return { mean, std };
}

/** Aggregate eval stats over several held-out seeds. */
export function aggregateStats(statList: EpisodeStats[]): EpisodeStats & { meanEquity: number; stdEquity: number } {
  const eq = statList.map((s) => s.finalEquity);
  const { mean, std } = meanStd(eq);
  return {
    meanEquity: mean,
    stdEquity: std,
    finalEquity: mean,
    meanInventory: statList.reduce((a, s) => a + s.meanInventory, 0) / Math.max(statList.length, 1),
    maxInventory: Math.max(...statList.map((s) => s.maxInventory), 0),
    fills: Math.round(statList.reduce((a, s) => a + s.fills, 0) / Math.max(statList.length, 1)),
    maxDrawdown: statList.reduce((a, s) => a + s.maxDrawdown, 0) / Math.max(statList.length, 1),
    decisions: statList.length ? statList[0].decisions : 0,
    shapedReturn: statList.reduce((a, s) => a + s.shapedReturn, 0) / Math.max(statList.length, 1),
  };
}
